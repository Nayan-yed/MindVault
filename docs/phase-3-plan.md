# Phase 3 Plan & Design Notes (Embeddings & Search)

This document records the approved Phase 3 architecture decisions, invariants, and milestone notes.

## Scope & Decisions

- **Model:** `BAAI/bge-small-en-v1.5` only (`384` dims, CLS pooling, L2-normalized, cosine similarity, MIT licence, pinned revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`).
- **Weight handling:** Fetched at Docker image build time with SHA-256 verification; **never committed to Git**, **never downloaded at runtime or in CI**.
- **Query instruction prefix:** Apply the BGE query prefix (`"Represent this sentence for searching relevant passages: "`) to **queries only**, never to stored passages/chunks. Make the prefix configurable and measure with vs without it in 3.4.
- **Ingestion pipeline:** Embedding runs as a dedicated `embedding` stage inside the ingestion job **before** the atomic version swap, so a document becomes `ready` only when it is searchable and a failed reprocess keeps the previous active version readable and searchable.
- **Worker lifecycle:** Load the embedding model once per Celery worker process (lazy singleton per process); account for cold-start cost when tuning `worker_max_tasks_per_child`. With Celery `--concurrency=1`, periodic maintenance tasks (`reap_stale_ingestion_jobs`, `cleanup_storage_and_deleted_docs`) do not run while a long embedding job occupies the worker slot (expired Beat tasks are discarded by their `expires` option); moving maintenance tasks to a separate queue/worker is a planned follow-up.
- **Testing & CI:** Host `pytest` uses a clearly named deterministic 384-d unit-norm `DeterministicFakeEmbedder` so CI never downloads weights; E2E runs against the built Docker image with a real-model golden-vector parity test (within tolerance).

## Milestones

- **3.1 (`phase-3/3.1-embedding-spike`):** Compare `onnxruntime` (no `torch`) vs `sentence-transformers` on CPU-only `torch` in temporary host venvs (installed size, cold start, throughput on sample chunks, peak RSS memory, output parity), delete temp venvs, build Docker image **only for the winner**, and record real numbers in `docs/embedding-backend-evaluation.md`.
- **3.2 (`phase-3/3.2-embeddings-schema`):**
  - Alembic migration `0005`: `chunk_embeddings` (384-d vector, `model` column, HNSW cosine index, composite owner FK + `ON DELETE CASCADE` from `chunks.id`), `chunks.tsv` generated `tsvector` column (`'english'` config) + GIN index, `'embedding'` stage + `embedding_model` on `ingestion_jobs`.
  - Note: PostgreSQL `'english'` `tsvector` stemming is English-centric and has reduced recall for French/Spanish/non-English text (documented limitation; vector search covers multilingual semantics within BGE's training distribution).
  - Idempotent backfill command/task that embeds active-version chunks missing embeddings without re-extracting, plus a UI hint for documents not yet indexed.
- **3.3 (`phase-3/3.3-search-api`):**
  - `VectorStore` protocol (`upsert`, `search`, `delete_by_document`) with only `PgVectorStore`.
  - `POST /api/v1/search` (`mode`: `vector` | `keyword`, `top_k`, filters: `document_ids`, `collection_id`, `page_start`/`page_end`), always user-scoped.
  - Verify installed `pgvector` supports `hnsw.iterative_scan`; benchmark `relaxed_order` vs `strict_order` vs exact sequential scan (recall, p50/p95, `EXPLAIN ANALYZE`, filtered queries).
- **3.4 (`phase-3/3.4-search-eval`):**
  - Evaluation runner (`--questions <path>`, never commit question file) supporting JSONL schema:
    `{"id", "question", "expected": [{"document": "<title>", "pages": [1]}], "answerable": true|false}`.
  - Hit = result from that document whose `[page_start, page_end]` overlaps `expected[].pages`.
  - Unanswerable (`expected: []`, `answerable: false`): report top scores separately, exclude from Recall@K / MRR.
  - Measure vector (with & without BGE query prefix) and keyword modes.
- **3.5 (`phase-3/3.5-search-ui`):** Minimal static-shell `/search` page (plain-text rendering, no `dangerouslySetInnerHTML`) + UI hint for unindexed documents + Playwright E2E test.
- **3.4b (`phase-3/3.4b-hybrid-eval`):** Eval-only RRF (`hybrid_rrf_k60_d50`) with paired bootstrap CIs vs `vector_prefix_auto`; **not adopted** (paired `ΔMRR@10` 95% CI `[-0.0734, +0.0957]` included zero and p95 latency was `377.79 ms > 250 ms`).
- **3.6 (`phase-3/3.6-closeout`):** README Phase 3 documentation, [Phase 3 Exit Checklist](phase-3-exit-checklist.md), evaluation question how-to, and fresh-clone end-to-end verification.

## Follow-Ups (Deferred Beyond Phase 3)

1. **Separate maintenance queue for Celery Beat:** With `--concurrency=1`, long embedding jobs occupy the sole worker slot so periodic `reap_stale_ingestion_jobs` and `cleanup_storage_and_deleted_docs` tasks are discarded on expiry until the embedding finishes. Routing maintenance tasks to a dedicated lightweight queue/worker resolves this without raising embedding memory usage.
2. **Neighbour-chunk context (`chunk_index ± 1`):** Phase 3.4b's exact `chunk_index` miss analysis showed that **5 of 5 (100%)** of `vector_prefix_auto`'s top-10 misses already retrieve an exact adjacent chunk (`chunk_index ± 1`) in the right document. Expanding retrieved chunks with adjacent neighbour context (or small windowing at RAG assembly time in Phase 4) is higher-leverage than lexical fusion.
3. **Grow the evaluation question set to 100+ questions:** Current baseline has `60` answerable and `10` unanswerable questions (`n = 70`), leaving wide bootstrap CIs (~±8–12 pp) and too few unanswerables to calibrate any threshold. Expanding to 100+ diverse questions (including 30+ unanswerables) will tighten CIs for Phase 4 retrieval/RAG comparisons.
4. **Answerability / grounded abstention check for Phase 4:** Unanswerable in-domain questions achieve top-1 cosine similarities up to `0.7652` (AUROC `0.6267` vs all answerable), proving a single retrieval score cutoff cannot safely abstain. Phase 4 RAG should implement LLM-level grounded verification and citation checking rather than relying on retrieval score thresholds.
