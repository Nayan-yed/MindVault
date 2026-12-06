# Phase 2 Plan & Design Notes (Document Ingestion)

This document records the approved Phase 2 architecture decisions, invariants, and milestone notes so none are lost across branches.

## Scope

- **2.1 (`phase-2/2.1-pdf-eval`, merged):** Benchmark `pypdfium2`, `pypdf`, and `pdfplumber` on local samples → selected **`pypdfium2`** (Apache-2.0 / BSD-3-Clause). See [pdf-extractor-evaluation.md](./pdf-extractor-evaluation.md).
- **2.2 (`phase-2/2.2-celery-jobs`):** Valkey (`valkey/valkey:8.1.3-alpine`) + Celery worker + Celery Beat reaper + Postgres-backed `ingestion_jobs` with atomic lease claiming, attempt-on-claim, safe transient retry release, and stale-job recovery.
- **2.3 (`phase-2/2.3-extractors`):** Extractors & text cleaning for PDF (`pypdfium2`), DOCX (`python-docx`), TXT, MD (`markdown-it-py`), and HTML (`beautifulsoup4` + `lxml`) with page/section provenance and hard safety limits.
- **2.4 (`phase-2/2.4-chunking`):** Structure-aware chunker using the real `BAAI/bge-small-en-v1.5` tokenizer (`tokenizers`, no `torch`, hard cap `<= 512` tokens including overlap and special tokens), `chunks` table with composite-FK user isolation, atomic version swap, and provenance metadata.
- **2.5 (`phase-2/2.5-ui-cleanup`):** Status UI with bounded polling, chunk viewer, reprocess action, and cleanup of soft-deleted files/chunks (retaining soft-deleted `documents` row with `file_deleted_at`) and orphaned storage blobs.
- **No embeddings in Phase 2.** Full-text `chunks.tsv` column is deferred to a Phase 3 migration.

## Key Invariants & Additions

### Milestone 2.2
- `ingestion_jobs` has `UNIQUE (document_id, version)` and partial unique index `(document_id) WHERE status IN ('queued', 'running')`.
- Workers atomically claim jobs with a unique `lease_token` and `lease_expires_at`, incrementing `attempt_count` **at claim time** so repeated worker crashes cannot loop forever.
- Workers that lose their lease must never commit results or mutate `documents`/`chunks`.
- For transient errors, the worker releases the lease and sets the job back to `queued` under a `lease_token` check **before** scheduling the retry so the retry can claim it.
- Periodic reaper recovers stale `queued` jobs (using persisted `dispatch_count` and `last_dispatched_at` with configurable backlog-safe thresholds) and expired-lease `running` jobs.
- **Status rule:** Never mark `documents.status = 'ready'` in 2.2 or 2.3 — only in 2.4 after chunks are persisted. A failed reprocess must preserve the previous `active_version` readable.

### Milestone 2.3 Notes (Recorded from 2.1)
- **`\x02` hyphen glyphs:** `pypdfium2` emits ASCII control character `\x02` for some hyphen glyphs (observed on `06_Paper.pdf`). The cleaner must include a tested normalization rule for `\x02` hyphens.
- **Running headers & footers:** Running headers and footers repeat across pages. Implement a conservative repeated-header/footer detection rule with dedicated unit tests (avoiding false positives on short documents or genuine repeated headings).
- **No OCR and no table structure in Phase 2:** Image-only/scanned PDFs with `0` extractable characters after cleaning fail deterministically with `NO_EXTRACTABLE_TEXT`. Linear text extraction is used for PDF tables.
- **Hard limits:** Configurable limits on PDF page count (`MINDVAULT_MAX_PDF_PAGES`), extracted text size (`MINDVAULT_MAX_EXTRACTED_TEXT_CHARS`), and DOCX uncompressed ZIP size (`MINDVAULT_MAX_DOCX_UNCOMPRESSED_BYTES`).

### Milestone 2.4 Notes
- `char_start` (inclusive) and `char_end` (exclusive) are 0-based Python `str` Unicode codepoint offsets into `canonical_text` (`canonical_text[char_start:char_end] == chunk.content`).
- Record `extractor_name`, `extractor_version`, and `cleaner_version` per document version so `char_start`/`char_end` offsets remain interpretable after extractor or cleaner upgrades.
- Full-text `tsv` column is left for a Phase 3 migration.
