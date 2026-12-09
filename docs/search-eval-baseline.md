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

---

## 7. Phase 3.4b: Eval-Only Hybrid Retrieval (`hybrid_rrf_k60_d50`)

### 7.1 Pre-Registered Adoption Rule & Confirmatory Verdict

- **Rule:** Adopt hybrid retrieval into `POST /api/v1/search` **only if** both:
  1. The **confirmatory** paired 95% bootstrap CI for `ΔMRR@10` (`hybrid_rrf_k60_d50 - vector_prefix_auto`) strictly excludes zero (`ci95_low > 0.0`), **and**
  2. End-to-end **p95 latency stays under `250 ms`** (both legs + RRF fusion, idle worker, 3 warmup queries discarded, 3 timed repeats per query, `n = 210`).
- **Verdict:** **`NOT ADOPTED`** (failed both criteria):
  - `ΔMRR@10 = +0.0118`, paired 95% CI **`[-0.0734, +0.0957]`** (includes zero).
  - End-to-end latency (`n = 210`): **p50 = `187.21 ms`**, **p95 = `377.79 ms`** (exceeds `250 ms`; both vector and `keyword_or` legs ran sequentially on the same host with zero active ingestion jobs).
- No Search API or schema changes were made; `hybrid_rrf_k60_d50` remains eval-only.

### 7.2 Exact Miss Categorisation for `vector_prefix_auto` (Counts Only)

Inspected against active `chunks.chunk_index` in PostgreSQL (read-only). Rank-1 misses inspect rank 1; top-5 misses inspect top 5; **top-10 misses inspect all 10 results**.

| Slice | Inspected `k` | Total Misses | `wrong_doc` | `right_doc_wrong_page` | Exact `chunk_index ± 1` | Page `± 1` (non-adj chunk) | Non-adjacent |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rank-1 misses** | 1 | 23 (`q`: 13, `r`: 10) | 10 (`q`: 7, `r`: 3) | 13 (`q`: 6, `r`: 7) | 5 (`q`: 3, `r`: 2) | 0 | 8 (`q`: 3, `r`: 5) |
| **Top-5 misses** | 5 | 8 (`q`: 6, `r`: 2) | 1 (`q`: 1, `r`: 0) | 7 (`q`: 5, `r`: 2) | 4 (`q`: 3, `r`: 1) | 0 | 3 (`q`: 2, `r`: 1) |
| **Top-10 misses** | **10** | 5 (`q`: 4, `r`: 1) | 0 (`q`: 0, `r`: 0) | 5 (`q`: 4, `r`: 1) | **5** (`q`: 4, `r`: 1) | 0 | **0** |

*Takeaway:* When inspecting all 10 results, **5 of 5 (100%)** of `vector_prefix_auto`'s top-10 misses already retrieve an exact adjacent chunk (`chunk_index ± 1`) from the right document.

### 7.3 Confirmatory Comparison: `hybrid_rrf_k60_d50` vs `vector_prefix_auto`

Absolute metrics for `hybrid_rrf_k60_d50` (`k = 60`, candidate depth `50` per leg):

| Group | `n` | Recall@1 | Recall@5 | Recall@10 | DocRecall@1 | DocRecall@5 | DocRecall@10 | MRR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** | 60 | 0.6500 [0.5333, 0.7667] | 0.8500 [0.7500, 0.9333] | 0.9167 [0.8333, 0.9833] | 0.8833 [0.8000, 0.9667] | 0.9500 [0.8833, 1.0000] | 0.9833 [0.9500, 1.0000] | 0.7428 [0.6471, 0.8322] |
| Prefix `q` | 35 | 0.6286 [0.4571, 0.8000] | 0.8000 [0.6571, 0.9143] | 0.9143 [0.8286, 1.0000] | 0.8286 [0.6857, 0.9429] | 0.9143 [0.8286, 1.0000] | 0.9714 [0.9143, 1.0000] | 0.7139 [0.5841, 0.8414] |
| Prefix `r` | 25 | 0.6800 [0.4800, 0.8400] | 0.9200 [0.8000, 1.0000] | 0.9200 [0.8000, 1.0000] | 0.9600 [0.8800, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.7833 [0.6333, 0.9000] |

Paired bootstrap 95% CIs on per-question differences (`hybrid_rrf_k60_d50 - vector_prefix_auto`, **confirmatory**):

| Group | `n` | ΔRecall@1 | ΔRecall@5 | ΔRecall@10 | ΔMRR@10 | Excludes 0 (MRR@10)? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall (confirmatory)** | 60 | +0.0333 [-0.1000, +0.1667] | -0.0167 [-0.1000, +0.0667] | 0.0000 [-0.0667, +0.0667] | +0.0118 [-0.0734, +0.0957] | **No** |
| Prefix `q` (exploratory subgroup) | 35 | 0.0000 [-0.1714, +0.1714] | -0.0286 [-0.1429, +0.0857] | +0.0286 [-0.0571, +0.1429] | -0.0049 [-0.1301, +0.1155] | No |
| Prefix `r` (exploratory subgroup) | 25 | +0.0800 [-0.1200, +0.2800] | 0.0000 [-0.1200, +0.1200] | -0.0400 [-0.1200, 0.0000] | +0.0353 [-0.0813, +0.1493] | No |

- **Unanswerable diagnostics (`hybrid_rrf_k60_d50`, `n = 10`):** 0/10 zero-results; top-1 RRF score min `0.026496`, median `0.032022`, max `0.032787` (rank-derived fusion scores, not relevance scores); AUROC `0.6392` vs all answerable (`n_pos = 60, n_neg = 10`) and `0.7103` vs correct-top-1 only (`n_pos = 39, n_neg = 10`). `n` is too small to recommend a threshold.

### 7.4 Exploratory Paired Comparisons vs `vector_prefix_auto` (`n = 60`)

> **Exploratory only** — not used for adoption decisions.

| Mode (Exploratory) | ΔRecall@1 | ΔRecall@5 | ΔRecall@10 | ΔMRR@10 | Latency p50 / p95 (`n=210`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector_noprefix_auto` | -0.0500 [-0.1167, +0.0167] | -0.0167 [-0.0500, 0.0000] | -0.0167 [-0.0500, 0.0000] | -0.0347 [-0.0723, +0.0020] | 78.51 / 148.22 ms |
| `vector_prefix_exact` | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 92.77 / 199.55 ms |
| `keyword_and` (API) | -0.5667 [-0.7000, -0.4333] | -0.8167 [-0.9167, -0.7167] | -0.8667 [-0.9500, -0.7833] | -0.6810 [-0.7826, -0.5774] | 15.78 / 29.87 ms |
| `keyword_or` (eval-only) | -0.1167 [-0.2667, +0.0333] | -0.1167 [-0.2333, 0.0000] | -0.0667 [-0.1833, +0.0500] | -0.1102 [-0.2223, +0.0064] | 46.74 / 127.66 ms |

*(Same-run `vector_prefix_auto` reference latency: p50 `93.10 ms`, p95 `173.74 ms`, `n = 210`.)*

### 7.5 Exploratory RRF Sensitivity Table (`k ∈ {20, 60}`, `depth ∈ {20, 50, 100}`)

> **Exploratory only — never used to choose the production config.**

| Config (Exploratory) | Recall@1 | Recall@5 | Recall@10 | DocRecall@10 | MRR@10 | ΔRecall@1 vs baseline | ΔMRR@10 vs baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `k=20, depth=20` | 0.6500 | 0.8667 | 0.9500 | 1.0000 | 0.7520 | +0.0333 [-0.1000, +0.1667] | +0.0210 [-0.0551, +0.0987] |
| `k=20, depth=50` | 0.6500 | 0.8667 | 0.9833 | 1.0000 | 0.7497 | +0.0333 [-0.1000, +0.1667] | +0.0187 [-0.0645, +0.1010] |
| `k=20, depth=100` | 0.6500 | 0.8833 | 0.9667 | 0.9833 | 0.7453 | +0.0333 [-0.1000, +0.1667] | +0.0143 [-0.0686, +0.0983] |
| `k=60, depth=20` | 0.6500 | 0.8500 | 0.9333 | 1.0000 | 0.7487 | +0.0333 [-0.1000, +0.1667] | +0.0177 [-0.0604, +0.0965] |
| `k=60, depth=50` (confirmatory) | 0.6500 | 0.8500 | 0.9167 | 0.9833 | 0.7428 | +0.0333 [-0.1000, +0.1667] | +0.0118 [-0.0734, +0.0957] |
| `k=60, depth=100` | 0.6500 | 0.8333 | 0.9000 | 0.9667 | 0.7391 | +0.0333 [-0.1000, +0.1667] | +0.0081 [-0.0809, +0.0964] |

All six exploratory settings have paired `ΔMRR@10` 95% CIs that straddle zero, reinforcing the **`NOT ADOPTED`** decision.

---

## 8. How to Add Evaluation Questions

### Storage & Privacy Rules
- **Keep question files strictly outside the repository** (for example, `C:\mindvault-samples\eval\questions.all.jsonl`). Never commit question files, document titles, or chunk excerpts to Git, and never bake them into Docker images.
- Mount the external directory read-only (`-v C:\mindvault-samples\eval:/eval:ro`) when running `app.eval.search_eval`.
- Per-question misses (which contain document titles) must only be written to a local git-ignored path (`--misses-out /eval-out/misses.jsonl`, mapped to `backend/.eval_outputs/`). Only aggregate numbers may be committed to `docs/search-eval-baseline.md`.

### JSONL Format
One JSON object per line (UTF-8, with or without BOM):

```json
{"id": "q01", "question": "Paraphrased question answerable from a single passage?", "expected": [{"document": "Exact Document Title", "pages": [4, 5]}], "answerable": true}
{"id": "r26", "question": "In-domain topic question not answered in your corpus?", "expected": [], "answerable": false}
```

### Authoring Guidelines
1. **Unique IDs with prefix grouping:** Use a consistent alphabetic prefix (e.g., `q01..`, `r01..`) so the runner can report subgroup metrics automatically. Duplicate IDs fail validation.
2. **Exact Unicode document titles:** `expected[].document` must match `documents.title` in the target account character-for-character (including Unicode en-dashes `–`). The runner fails loudly listing any unknown title before running queries.
3. **1-based expected pages:** `expected[].pages` must be a non-empty list of integers `>= 1` for `answerable: true`, and `expected` must be `[]` for `answerable: false`.
4. **Paraphrase, don't copy:** Write questions in your own words rather than copying verbatim phrases from the chunk so lexical overlap does not artificially inflate recall.
5. **Include in-domain unanswerables:** Add questions about topics mentioned in your library that are not actually answered by your documents (`answerable: false, expected: []`) to test abstention diagnostics.

