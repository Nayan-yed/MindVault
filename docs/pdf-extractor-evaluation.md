# Phase 2.1 — Permissively Licensed PDF Extractor Evaluation

**Date:** 2026-12-06  
**Branch:** `phase-2/2.1-pdf-eval`  
**Script:** [backend/scripts/pdf_eval.py](../backend/scripts/pdf_eval.py)  
**Scoring unit tests:** [backend/tests/test_pdf_eval.py](../backend/tests/test_pdf_eval.py)

> **Note on sample data:** No sample PDFs, reference texts, or extracted texts are committed to this repository. All measurements below were produced by running `pdf_eval.py` in an isolated ephemeral `uv` environment (`uv run --no-project --python 3.12 --with pypdfium2 --with pypdf --with pdfplumber ...`) against the local sample corpus (`6` PDFs, `5` UTF-8 reference files, `3` timed runs per PDF).

---

## 1. Candidates & Licences

| Library | Measured Version | Licence | Backend Engine |
|---|---|---|---|
| `pypdfium2` | `5.15.2` | Apache-2.0 / BSD-3-Clause | Google PDFium (C++ binary wheel) |
| `pypdf` | `7.2.0` | BSD-3-Clause | Pure Python PDF parser |
| `pdfplumber` | `0.11.11` (`pdfminer.six` `20260107`) | MIT (`Pillow` MIT-CMU) | `pdfminer.six` layout engine |

All three are permissively licensed and compatible with MindVault AI's [Apache License 2.0](../LICENSE).

---

## 2. Methodology & Sample Notes

- **Normalization rules** (applied identically to reference and extracted text):
  - Unicode NFC normalization; strip BOM (`\ufeff`), zero-width space (`\u200b`), and soft hyphen (`\u00ad`).
  - Strip table-of-contents dot leaders (`.....`, `. . . .`, `…`).
  - Treat both `\t` and `|` as cell separators (normalized for both prose and table-row scoring).
  - Ignore line wrapping by collapsing whitespace for prose accuracy metrics.
- **Metrics:**
  - **Char Sim (%):** `SequenceMatcher` character similarity ratio.
  - **Word Order (%):** `SequenceMatcher` word-sequence ratio (sensitive to multi-column reading order).
  - **Bag F1 (%):** Multiset word F1 (order-independent).
  - **Order Gap (%):** `Bag F1 − Word Order`; a large positive gap indicates words were extracted in scrambled reading order.
  - **Table Cell Recall (%):** In-order recall of reference table cells (lines with `\t` or `|`).
  - **Row Line Pres. (%):** Percentage of reference table rows whose cells all appear in order on a single line.
  - **Speed:** Median full-document wall-clock time across `3` runs (`ms`) and throughput (`pages/s`).
- **Synthetic test file caveat:** `05_Novel.pdf` (scored on viewer page `15` against `novel_page15.txt`) and `03_Scanned.pdf` (no reference file; expected to yield no extractable text) are **synthetic test files**. Results on these two files do not represent real published books or real scanner output.

---

## 3. Measured Results

### 3.1 Text Accuracy & Reading Order

| Sample (Scored Page) | Library | Char Sim | Word Order | Bag F1 | Order Gap | Ref / Ext Words |
|---|---|---:|---:|---:|---:|---:|
| `01_Tables.pdf` (p. 1) | `pypdfium2` | **100.00%** | **100.00%** | **100.00%** | `0.00%` | `184 / 184` |
| `01_Tables.pdf` (p. 1) | `pypdf` | **100.00%** | **100.00%** | **100.00%** | `0.00%` | `184 / 184` |
| `01_Tables.pdf` (p. 1) | `pdfplumber` | `91.79%` | `94.02%` | `100.00%` | `5.98%` | `184 / 184` |
| `02_Book_Excerpt.pdf` (p. 1) | `pypdfium2` | `99.97%` | `99.37%` | `99.37%` | `0.00%` | `237 / 238` |
| `02_Book_Excerpt.pdf` (p. 1) | `pypdf` | `99.97%` | `99.37%` | `99.37%` | `0.00%` | `237 / 238` |
| `02_Book_Excerpt.pdf` (p. 1) | `pdfplumber` | `99.97%` | `99.37%` | `99.37%` | `0.00%` | `237 / 238` |
| `04_NonEnglish.pdf` (p. 1) | `pypdfium2` | **100.00%** | **100.00%** | **100.00%** | `0.00%` | `178 / 178` |
| `04_NonEnglish.pdf` (p. 1) | `pypdf` | **100.00%** | **100.00%** | **100.00%** | `0.00%` | `178 / 178` |
| `04_NonEnglish.pdf` (p. 1) | `pdfplumber` | **100.00%** | **100.00%** | **100.00%** | `0.00%` | `178 / 178` |
| `05_Novel.pdf` *(synthetic)* (p. 15) | `pypdfium2` | **100.00%** | **100.00%** | **100.00%** | `0.00%` | `132 / 132` |
| `05_Novel.pdf` *(synthetic)* (p. 15) | `pypdf` | **100.00%** | **100.00%** | **100.00%** | `0.00%` | `132 / 132` |
| `05_Novel.pdf` *(synthetic)* (p. 15) | `pdfplumber` | **100.00%** | **100.00%** | **100.00%** | `0.00%` | `132 / 132` |
| `06_Paper.pdf` (p. 2) | `pypdfium2` | `81.74%` | **80.47%** | **80.91%** | `0.45%` | `1054 / 743` |
| `06_Paper.pdf` (p. 2) | `pypdf` | **81.76%** | `80.33%` | `80.89%` | `0.56%` | `1054 / 746` |
| `06_Paper.pdf` (p. 2) | `pdfplumber` | `39.33%` | `28.09%` | `48.98%` | `20.90%` | `1054 / 420` |

> **Diff explanation for `06_Paper.pdf` (p. 2):** Diffing `pypdfium2`'s page-2 output against `paper_page2.txt` accounts for 100% of the `81.74%` raw score gap:
> 1. **Reference includes page-1 text (`329` words):** `ref[0:329]` is the opening of Section I from viewer **page 1** of `06_Paper.pdf`, not page 2.
> 2. **Running header & footer (`18` extra words):** `pypdfium2` extracted page 2's running header (`14` words) and page footer (`4` words), which `paper_page2.txt` omitted.
> 3. **Hyphen glyph encoding (`3` words):** Three hyphenated words in the PDF's font map emitted ASCII control character `\x02` instead of `-` (to be handled in the Phase 2.3 text cleaner).
>
> Comparing only page 2's body (`725` words, `5,856` chars), `pypdfium2` achieved **99.95% char similarity** and **99.59% word-order accuracy** (`0.00%` order gap). By contrast, `pdfplumber` suffered severe two-column reading-order scrambling (`20.90%` order gap) and merged adjacent words across columns (`420` words vs `743`–`746`).

### 3.2 Table Extraction

| Sample (Ref Rows / Cells) | Library | Text Cell Recall | Row Line Pres. | Structured `extract_tables()` Cell Recall |
|---|---|---:|---:|---:|
| `01_Tables.pdf` (`11` rows / `62` cells) | `pypdfium2` | **100.00%** | `9.09%` | N/A |
| `01_Tables.pdf` (`11` rows / `62` cells) | `pypdf` | **100.00%** | `9.09%` | N/A |
| `01_Tables.pdf` (`11` rows / `62` cells) | `pdfplumber` | `82.26%` | `9.09%` | `79.03%` |
| `06_Paper.pdf` (`6` rows / `12` cells) | `pypdfium2` | **58.33%** | **66.67%** | N/A |
| `06_Paper.pdf` (`6` rows / `12` cells) | `pypdf` | **58.33%** | **66.67%** | N/A |
| `06_Paper.pdf` (`6` rows / `12` cells) | `pdfplumber` | `33.33%` | `0.00%` | `0.00%` |

### 3.3 Scanned PDF Behaviour (`03_Scanned.pdf`, synthetic, 1 page)

| Library | Pages | Raw Chars | Non-Whitespace Chars | Words | Empty? | Median Time |
|---|---:|---:|---:|---:|---|---:|
| `pypdfium2` | `1` | `0` | `0` | `0` | `true` | `1.36 ms` |
| `pypdf` | `1` | `0` | `0` | `0` | `true` | `1.91 ms` |
| `pdfplumber` | `1` | `0` | `0` | `0` | `true` | `3.67 ms` |

All three libraries return empty text (`0` characters) on the synthetic image-only PDF, confirming that an empty-after-cleaning check reliably detects un-OCR'd scanned PDFs.

### 3.4 Extraction Speed (Full Document, Median of 3 Runs)

| Sample | Pages | `pypdfium2` | `pypdf` | `pdfplumber` |
|---|---:|---:|---:|---:|
| `01_Tables.pdf` | `4` | **30.79 ms** (`129.9 p/s`) | `170.45 ms` (`23.5 p/s`) | `909.02 ms` (`4.4 p/s`) |
| `02_Book_Excerpt.pdf` | `3` | **16.42 ms** (`182.7 p/s`) | `101.10 ms` (`29.7 p/s`) | `247.65 ms` (`12.1 p/s`) |
| `03_Scanned.pdf` *(synthetic)* | `1` | **1.36 ms** (`735.3 p/s`) | `1.91 ms` (`523.6 p/s`) | `3.67 ms` (`272.5 p/s`) |
| `04_NonEnglish.pdf` | `3` | **23.80 ms** (`126.1 p/s`) | `179.78 ms` (`16.7 p/s`) | `295.30 ms` (`10.2 p/s`) |
| `05_Novel.pdf` *(synthetic)* | `20` | **26.56 ms** (`753.0 p/s`) | `171.63 ms` (`116.5 p/s`) | `1,285.29 ms` (`15.6 p/s`) |
| `06_Paper.pdf` | `7` | **79.92 ms** (`87.6 p/s`) | `477.19 ms` (`14.7 p/s`) | `3,947.57 ms` (`1.8 p/s`) |
| **Total (all 6 PDFs)** | **38** | **178.85 ms** (`212.5 p/s`) | **1,102.06 ms** (`34.5 p/s`, `6.2×` slower) | **6,688.50 ms** (`5.7 p/s`, `37.4×` slower) |

---

## 4. Recommendation: `pypdfium2`

**Adopt `pypdfium2` (Apache-2.0 / BSD-3-Clause) as the Phase 2.3 PDF extractor.**

1. **Accuracy & reading order:** Tied for highest accuracy across all 5 scored PDFs (`100%` on tables, non-English, and novel; `99.97%` on book excerpt; `80.47%` word-order accuracy with `0.45%` order gap on the multi-column paper).
2. **Speed:** `6.2×` faster than `pypdf` and `37.4×` faster than `pdfplumber` across the full 38-page corpus (`178.85 ms` total vs `1.10 s` and `6.69 s`). This keeps Celery ingestion latency low even near the 25 MB / 500-page limit.
3. **Clean scanned-PDF detection:** Returns `0` characters in `1.36 ms` on `03_Scanned.pdf`, enabling deterministic `NO_EXTRACTABLE_TEXT` errors.
4. **Licence:** Fully permissive (`Apache-2.0` / `BSD-3-Clause`), no AGPL obligations.

### Known Limits of This Evaluation

- **Small sample size:** Only **5 reference pages** were scored (plus `1` unscored scanned PDF), which is a directional sanity check rather than a broad statistical benchmark.
- **Synthetic test files:** `05_Novel.pdf` and `03_Scanned.pdf` are synthetic test files and do not represent real published book layouts or real scanner output.
- **Tiny table samples:** Tabular scoring covered only `11` rows / `62` cells in `01_Tables.pdf` and `6` rows / `12` cells in `06_Paper.pdf`, which does not exercise complex merged-cell or multi-page tables.
- **Reference boundary differences:** `paper_page2.txt` included `329` words from page 1 and omitted page 2's running header and footer; both raw and body-aligned figures are reported above for transparency.

### Known Limitations & Mitigations for Phase 2.3+

- **No structured table serialization:** `pypdfium2` extracts linear text (`100%` in-order cell recall on `01_Tables.pdf`), but wrapped multi-line table cells split across lines (`9.09%` single-line row preservation) without explicit `|` column delimiters. Acceptable for Phase 2 RAG chunking; if structured table-QA is needed later, a targeted table parser can be layered on.
- **Native C++ dependency (PDFium):** Unlike pure-Python `pypdf`, `pypdfium2` bundles native `libpdfium` wheels (~4 MiB). We must explicitly `.close()` `textpage`, `page`, and `doc` objects in `try/finally` blocks and configure `worker_max_tasks_per_child` in Celery so native memory is reclaimed.
- **No OCR:** Image-only/scanned PDFs produce `0` extracted characters. In 2.3, empty cleaned output fails deterministically with `NO_EXTRACTABLE_TEXT` (OCR deferred beyond Phase 2).
- **Encrypted PDFs:** Password-protected PDFs raise `PdfiumError` on open and will be mapped to a deterministic `ENCRYPTED_PDF` error code in 2.3.
- **Font hyphen control characters:** As observed on `06_Paper.pdf`, some PDFs encode hyphens as `\x02`; the Phase 2.3 cleaner will normalize control-char hyphens cleanly.
