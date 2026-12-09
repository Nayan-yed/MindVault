# Search Evaluation Baseline (Phase 3.4)

This document records the Phase 3.4 retrieval quality and latency baseline for MindVault AI's search pipeline (`POST /api/v1/search` — Phase 3.3). All numbers below are **aggregate statistics only**; no question text, document titles, or document excerpts are included.

---

## 1. Evaluation Setup & Methodology

- **Runner:** `backend/app/eval/search_eval.py` (CLI wrapper: `backend/scripts/eval_search.py`).
- **Execution command (no credentials on CLI, external questions mounted read-only):**
  ```powershell
  docker compose run --rm --no-deps `
    -v C:\mindvault-samples\eval:/eval:ro `
    -v "${PWD}\backend\.eval_outputs:/eval-out" `
    api python -m app.eval.search_eval `
    --questions /eval/questions.all.jsonl `
    --repeats 3 `
    --misses-out /eval-out/misses.jsonl
  ```
- **Read-only guarantee:** Every database transaction is opened with `SET TRANSACTION READ ONLY`.
- **No duplicated search SQL:** All production modes (`vector_prefix_auto`, `vector_noprefix_auto`, `vector_prefix_exact`, `keyword_and`) call `app.services.search_service.execute_search(...)` directly. Only `keyword_or` is an eval-only query; the production Search API is unchanged.
- **Corpus snapshot:** 11 active documents with chunks, **627 active chunks** (627 embedded with `BAAI/bge-small-en-v1.5`, 384-d unit-normalized cosine). Because the corpus is small (627 rows), PostgreSQL evaluates `auto` and `exact` identically; large-scale HNSW recall characteristics are separately documented in [docs/phase-3-plan.md](phase-3-plan.md).
- **Question set:** **70 questions** total — **60 answerable**, **10 unanswerable** (`expected: []`), grouped by question-ID prefix:
  - `q` prefix: 35 answerable, 6 unanswerable (41 total)
  - `r` prefix: 25 answerable, 4 unanswerable (29 total)
  - *(Note: per-question misses and per-document diagnostics are written only to the local git-ignored `--misses-out` file, never committed.)*
- **Hit definitions:**
  - **Page-level hit (`Recall@k`, `MRR@10`):** A returned chunk from an expected document whose `[page_start, page_end]` range overlaps at least one expected page.
  - **Document-level hit (`DocRecall@k`):** A returned chunk from an expected document on any page.
- **Confidence intervals:** 95% percentile bootstrap confidence intervals (2,000 resamples, fixed seed `42`).
- **Latency protocol:** Celery worker verified idle before the run (`0.58%` CPU, `120.1 MiB` RAM). For each mode, the first 3 queries are run as warmup and discarded, followed by **3 timed repetitions per query** (`n = 210` timed queries per mode, `top_k = 10`).

---

## 2. Overall Answerable Metrics (`n = 60`)

Values are reported as `mean [95% CI low, 95% CI high]`.

| Mode | Recall@1 | Recall@5 | Recall@10 | DocRecall@1 | DocRecall@5 | DocRecall@10 | MRR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vector_prefix_auto` | **0.6167** [0.5000, 0.7333] | **0.8667** [0.7833, 0.9500] | **0.9167** [0.8333, 0.9833] | 0.8333 [0.7333, 0.9167] | **0.9833** [0.9500, 1.0000] | **1.0000** [1.0000, 1.0000] | **0.7310** [0.6408, 0.8193] |
| `vector_noprefix_auto` | 0.5667 [0.4500, 0.6833] | 0.8500 [0.7500, 0.9333] | 0.9000 [0.8167, 0.9667] | **0.8500** [0.7667, 0.9333] | 0.9667 [0.9167, 1.0000] | 0.9833 [0.9500, 1.0000] | 0.6963 [0.6019, 0.7856] |
| `vector_prefix_exact` | **0.6167** [0.5000, 0.7333] | **0.8667** [0.7833, 0.9500] | **0.9167** [0.8333, 0.9833] | 0.8333 [0.7333, 0.9167] | **0.9833** [0.9500, 1.0000] | **1.0000** [1.0000, 1.0000] | **0.7310** [0.6408, 0.8193] |
| `keyword_and` (API) | 0.0500 [0.0000, 0.1167] | 0.0500 [0.0000, 0.1167] | 0.0500 [0.0000, 0.1167] | 0.0500 [0.0000, 0.1167] | 0.0500 [0.0000, 0.1167] | 0.0500 [0.0000, 0.1167] | 0.0500 [0.0000, 0.1167] |
| `keyword_or` (eval-only) | 0.5000 [0.3667, 0.6167] | 0.7500 [0.6333, 0.8667] | 0.8500 [0.7500, 0.9333] | 0.7000 [0.5833, 0.8167] | 0.8500 [0.7500, 0.9333] | 0.9167 [0.8500, 0.9833] | 0.6208 [0.5173, 0.7232] |

---

## 3. Breakdown by Question-ID Prefix (`q` vs `r`)

### Prefix `q` (`n = 35` answerable)

| Mode | Recall@1 | Recall@5 | Recall@10 | DocRecall@1 | DocRecall@5 | DocRecall@10 | MRR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vector_prefix_auto` | 0.6286 [0.4857, 0.7714] | 0.8286 [0.6857, 0.9429] | 0.8857 [0.7714, 0.9714] | 0.8000 [0.6571, 0.9143] | 0.9714 [0.9143, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.7188 [0.5929, 0.8410] |
| `vector_noprefix_auto` | 0.5143 [0.3714, 0.6857] | 0.8000 [0.6571, 0.9143] | 0.8571 [0.7429, 0.9714] | 0.8000 [0.6571, 0.9143] | 0.9429 [0.8571, 1.0000] | 0.9714 [0.9143, 1.0000] | 0.6556 [0.5333, 0.7762] |
| `vector_prefix_exact` | 0.6286 [0.4857, 0.7714] | 0.8286 [0.6857, 0.9429] | 0.8857 [0.7714, 0.9714] | 0.8000 [0.6571, 0.9143] | 0.9714 [0.9143, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.7188 [0.5929, 0.8410] |
| `keyword_and` (API) | 0.0857 [0.0000, 0.2000] | 0.0857 [0.0000, 0.2000] | 0.0857 [0.0000, 0.2000] | 0.0857 [0.0000, 0.2000] | 0.0857 [0.0000, 0.2000] | 0.0857 [0.0000, 0.2000] | 0.0857 [0.0000, 0.2000] |
| `keyword_or` (eval-only) | 0.4857 [0.3143, 0.6571] | 0.6857 [0.5143, 0.8286] | 0.8286 [0.7143, 0.9429] | 0.6571 [0.4857, 0.8000] | 0.7714 [0.6286, 0.9143] | 0.8571 [0.7429, 0.9714] | 0.6061 [0.4667, 0.7437] |

### Prefix `r` (`n = 25` answerable, paraphrased)

| Mode | Recall@1 | Recall@5 | Recall@10 | DocRecall@1 | DocRecall@5 | DocRecall@10 | MRR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vector_prefix_auto` | 0.6000 [0.4000, 0.8000] | 0.9200 [0.8000, 1.0000] | 0.9600 [0.8800, 1.0000] | 0.8800 [0.7600, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.7480 [0.6133, 0.8733] |
| `vector_noprefix_auto` | 0.6400 [0.4400, 0.8400] | 0.9200 [0.8000, 1.0000] | 0.9600 [0.8800, 1.0000] | 0.9200 [0.8000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.7533 [0.6120, 0.8813] |
| `vector_prefix_exact` | 0.6000 [0.4000, 0.8000] | 0.9200 [0.8000, 1.0000] | 0.9600 [0.8800, 1.0000] | 0.8800 [0.7600, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.7480 [0.6133, 0.8733] |
| `keyword_and` (API) | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| `keyword_or` (eval-only) | 0.5200 [0.3200, 0.7200] | 0.8400 [0.6800, 0.9600] | 0.8800 [0.7600, 1.0000] | 0.7600 [0.6000, 0.9200] | 0.9600 [0.8800, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.6413 [0.4833, 0.7947] |

---

## 4. Latency (`n = 210` timed runs per mode, worker idle)

| Mode | Timed Runs (`n`) | Repeats / Query | Warmup Discarded | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector_prefix_auto` | 210 | 3 | 3 | 67.73 | 168.79 |
| `vector_noprefix_auto` | 210 | 3 | 3 | 47.83 | 84.67 |
| `vector_prefix_exact` | 210 | 3 | 3 | 50.43 | 99.62 |
| `keyword_and` (API) | 210 | 3 | 3 | 9.70 | 15.66 |
| `keyword_or` (eval-only) | 210 | 3 | 3 | 25.94 | 60.19 |

*Note:* Vector latency is dominated by CPU ONNX query embedding (`MINDVAULT_QUERY_EMBEDDING_THREADS=2`); on a 627-chunk corpus, the PostgreSQL vector scan takes a few milliseconds. `vector_noprefix_auto` is slightly faster than `vector_prefix_auto` because the input sequence is shorter by the BGE instruction prefix tokens.

---

## 5. Unanswerable Questions & Score-Threshold Analysis (`n = 10`)

> **Important:** With only `n = 10` unanswerable questions, **`n` is too small to recommend a production score threshold**. The figures below are exploratory diagnostics only.

### Top-1 Score Distribution on Unanswerable Questions

| Mode | `n` | Zero-Result Count | Top-1 Min | Top-1 Median | Top-1 Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector_prefix_auto` | 10 | 0 | 0.4814 | 0.6565 | 0.7652 |
| `vector_noprefix_auto` | 10 | 0 | 0.4855 | 0.6862 | 0.7781 |
| `vector_prefix_exact` | 10 | 0 | 0.4814 | 0.6565 | 0.7652 |
| `keyword_and` (API) | 10 | 10 | — | — | — |
| `keyword_or` (eval-only) | 10 | 0 | 0.4000 | 0.9000 | 3.6000 |

### Single-Threshold Separability: vs All Answerable (`n_pos = 60`, `n_neg = 10`)

| Mode | `n_pos` / `n_neg` | AUROC | Best `tau` (F1) | Best F1 | TPR @ Best | FPR @ Best |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vector_prefix_auto` | 60 / 10 | 0.6267 | 0.5221 | 0.9449 | 1.0000 | 0.7000 |
| `vector_noprefix_auto` | 60 / 10 | 0.6650 | 0.5525 | 0.9449 | 1.0000 | 0.7000 |
| `vector_prefix_exact` | 60 / 10 | 0.6267 | 0.5221 | 0.9449 | 1.0000 | 0.7000 |
| `keyword_and` (API) | 60 / 10 | 0.5250 | 0.0000 | 0.9231 | 1.0000 | 1.0000 |
| `keyword_or` (eval-only) | 60 / 10 | 0.6450 | 0.5500 | 0.9291 | 0.9833 | 0.8000 |

### Single-Threshold Separability: vs Correct-Top-1 Only (`n_neg = 10`)

| Mode | `n_pos` / `n_neg` | AUROC | Best `tau` (F1) | Best F1 | TPR @ Best | FPR @ Best |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vector_prefix_auto` | 37 / 10 | 0.6703 | 0.5221 | 0.9136 | 1.0000 | 0.7000 |
| `vector_noprefix_auto` | 34 / 10 | 0.7118 | 0.5525 | 0.9067 | 1.0000 | 0.7000 |
| `vector_prefix_exact` | 37 / 10 | 0.6703 | 0.5221 | 0.9136 | 1.0000 | 0.7000 |
| `keyword_and` (API) | 3 / 10 | 1.0000 | 0.0009 | 1.0000 | 1.0000 | 0.0000 |
| `keyword_or` (eval-only) | 30 / 10 | 0.6667 | 0.6500 | 0.8955 | 1.0000 | 0.7000 |

---

## 6. Key Findings & Implications for Phase 3.5 / Phase 4

1. **Vector search with the BGE query prefix is the strongest baseline (`Recall@10 = 0.9167`, `DocRecall@10 = 1.0000`, `MRR@10 = 0.7310`).**
   - Keeping the BGE query prefix improves overall `Recall@1` by +5.0 percentage points (`0.6167` vs `0.5667`) and `MRR@10` by +0.0347 (`0.7310` vs `0.6963`), driven by the `q` subset (`0.6286` vs `0.5143` Recall@1), though 95% CIs overlap at `n = 60`.
   - `vector_prefix_auto` and `vector_prefix_exact` produce identical retrieval results on this 627-chunk corpus.
2. **Document-level recall is near-ceiling (`DocRecall@5 = 0.9833`, `DocRecall@10 = 1.0000`), while `Recall@1` is `0.6167`.**
   - Most rank-1 misses still land inside the right document (often an adjacent or topically similar passage), meaning Phase 3.5 hybrid fusion or light reranking has meaningful headroom to lift top-1/top-5 precision.
3. **`keyword_and` (`websearch_to_tsquery`) collapses on natural-language questions (`Recall@10 = 0.0500`, `0.0000` on paraphrased `r`), whereas `keyword_or` recovers `Recall@10 = 0.8500` (`MRR@10 = 0.6208`).**
   - Requiring every non-stopword lexeme of a full question to appear in a single chunk makes `keyword_and` unsuitable as a standalone lexical leg for natural-language RAG queries.
   - For Phase 3.5 hybrid search (Reciprocal Rank Fusion), the lexical leg should use an OR/relaxed query formulation (or fallback from AND to OR) so lexical matches actually contribute signal to fusion.
4. **A single cosine-similarity threshold cannot cleanly separate in-domain unanswerable questions (`AUROC = 0.6267` vs all answerable, `0.6703` vs correct-top-1).**
   - Because unanswerable questions reference topics present in the corpus, their top-1 cosine scores reach `0.7652` (median `0.6565`), causing a 70% false-positive rate at the F1-optimal cutoff.
   - Furthermore, `n = 10` unanswerable questions is too small to calibrate or recommend a production threshold; Phase 4 RAG abstention must rely on grounded generation checks rather than a hard retrieval score threshold alone.
