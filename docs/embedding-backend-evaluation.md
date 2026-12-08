# Phase 3.1 — Embedding Backend Spike Evaluation

**Date:** 2026-12-07  
**Branch:** `phase-3/3.1-embedding-spike`  
**Script:** [backend/scripts/embedding_spike.py](../backend/scripts/embedding_spike.py)  
**Unit tests:** [backend/tests/test_embedding_spike.py](../backend/tests/test_embedding_spike.py)

> **Model & Licence Provenance:**  
> `BAAI/bge-small-en-v1.5` (`384` dims, CLS pooling, L2-normalized, cosine similarity), **MIT License** (see [backend/app/ingestion/assets/bge-small-en-v1.5/LICENSE](../backend/app/ingestion/assets/bge-small-en-v1.5/LICENSE)).  
> Pinned Hugging Face revision: `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.  
> - `onnx/model.onnx`: `133,093,490` bytes (`126.9 MiB`), SHA-256 `828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35`  
> - `model.safetensors`: `133,466,304` bytes (`127.3 MiB`), SHA-256 `3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad`  
> Weights are fetched at Docker image build time with SHA-256 verification and are **never** committed to Git or downloaded at runtime / in CI.

---

## 1. Host Venv Comparison (42 Real Sample Chunks + 5 Prefixed Queries)

Both candidates were installed into clean, isolated temporary host virtual environments (deleted immediately after measuring) and benchmarked on the `42` real chunks produced by the Phase 2.4 chunker across the `5` extractable sample PDFs (`01_Tables.pdf`: `2`, `02_Book_Excerpt.pdf`: `2`, `03_Scanned.pdf`: `0`, `04_NonEnglish.pdf`: `3`, `05_Novel.pdf`: `16`, `06_Paper.pdf`: `19`) plus `5` queries prefixed with `"Represent this sentence for searching relevant passages: "`.

| Metric | ONNX Runtime (`onnxruntime==1.32.0`, `numpy==2.5.5`, `tokenizers==0.23.3`) | `sentence-transformers==6.3.0` + `torch==2.15.0+cpu` (`transformers==5.26.0`) | Winner |
|---|---:|---:|---|
| Licences | MIT (`onnxruntime`), BSD-3-Clause (`numpy`), Apache-2.0 (`tokenizers`) | Apache-2.0 (`sentence-transformers`), BSD-3-Clause (`torch`) | Both permissive |
| Installed venv size | **116.71 MB** (`21` packages) | `777.12 MB` (`48` packages) | **ONNX (`6.7×` smaller)** |
| Cold-start load time | **739.39 ms** | `2,101.55 ms` | **ONNX (`2.8×` faster)** |
| Batch throughput (`42` chunks, batch `16`, median of `3` runs) | `21,396.31 ms` (`1.96 chunks/s`) | **17,456.27 ms** (`2.41 chunks/s`) | PyTorch (`1.23×` faster)* |
| Single-query latency (median of `5` queries) | **19.17 ms** | `78.81 ms` | **ONNX (`4.1×` faster)** |
| Peak RSS memory (Windows host) | **650.66 MiB** | `770.89 MiB` | **ONNX (`120 MiB` less)** |
| Output dimensions | `384` | `384` | Tie |

*\*Note on batch throughput:* `sentence-transformers` sorts chunks by token length before batching to minimize padding waste, whereas the spike's minimal ONNX loop padded each sequential 16-chunk slice to the longest chunk in the slice. In Milestone 3.2, sorting batches by token length inside the ONNX embedder will close this gap while keeping all of ONNX's size, cold-start, query-latency, and memory advantages.

### Output Parity (ONNX Runtime vs CPU PyTorch)

| Dataset | Count | Min Cosine | Mean Cosine | Max Cosine | Max L2 Diff |
|---|---:|---:|---:|---:|---:|
| Sample PDF passages | `42` | **`1.000000`** | **`1.000000`** | **`1.000000`** | **`0.000001`** |
| Prefixed search queries | `5` | **`1.000000`** | **`1.000000`** | **`1.000000`** | **`0.000001`** |

Outputs are numerically identical to `1e-6`.

---

## 2. Winner-Only Docker Image Measurement (`onnxruntime`)

Built a temporary Docker image extending `mindvault-api:local` (`43.82 GB` free on `C:` pre-build) with `onnxruntime==1.32.0`, `numpy==2.5.5`, and `onnx/model.onnx` fetched and SHA-256 verified at build time, then ran inference completely offline (`docker run --rm --network=none`) and deleted the temporary image:

| Metric | Measured Value |
|---|---|
| Baseline `mindvault-api:local` image size | `435 MB` |
| Spike ONNX image size (`mindvault-api-onnx-spike:test`) | `886 MB` *(includes a `chown -R` layer on the `133 MB` model; 3.2's multi-stage `COPY --chown` will save ~`133 MB`, bringing the real delta to ~`+320 MB`)* |
| Uncached Docker build time (wheel + `133 MB` weight download) | `145.16 s` *(cached on subsequent app-code rebuilds)* |
| Offline container (`--network=none`) cold-start load time | **`829.59 ms`** |
| Offline container single-query latency | **`14.21 ms`** |
| Offline container peak RSS (`ru_maxrss`) | **`240.03 MiB`** |

---

## 3. Worker Lifecycle & `worker_max_tasks_per_child` Impact

- **Load once per worker process:** The ONNX `InferenceSession` and `Tokenizer` are loaded lazily as a per-process singleton on the first embedding task (or first `/search` query in the API process) and reused across all subsequent tasks in that process.
- **Interaction with `worker_max_tasks_per_child`:**
  - Currently `docker-compose.yml` configures `--max-tasks-per-child=100` to reclaim native `libpdfium` memory periodically.
  - Because ONNX Runtime cold start in Linux is only **`~830 ms`** (vs `2.1 s` for PyTorch), recycling a worker process every `100` tasks amortizes to **`~8.3 ms` per task** — negligible compared to multi-second document ingestion.
  - Keeping `--max-tasks-per-child=100` (with `--concurrency=2`, ~`240 MiB` RSS per worker process = ~`480 MiB` combined) bounds native memory safely without hurting throughput.

---

## 4. Recommendation

**Adopt ONNX Runtime (`onnxruntime` MIT + `numpy` BSD-3-Clause + existing `tokenizers` Apache-2.0, no `torch`) for Milestone 3.2+.**

- **Exact mathematical parity** with `sentence-transformers` (`min_cosine = 1.000000`, `max_l2_diff = 1e-6`).
- **`6.7×` smaller dependency footprint** (`116.71 MB` vs `777.12 MB`), crucial for CI speed and local disk space.
- **`4.1×` faster single-query latency** (`14.21 ms` in Linux container, `19.17 ms` on Windows) for responsive `POST /api/v1/search`.
- **`2.8×` faster cold start** (`830 ms` in container) and **`240 MiB` Linux container RSS**.
- **Runtime hygiene note for 3.2:** Set `ort.set_default_logger_severity(3)` to silence ONNX Runtime's harmless telemetry-ID warning under our non-root `--no-create-home` container user.

---

## 5. Phase 3.2 Container Tuning (Batch Size, Arena Flags & Thread Count)

All measurements below were run inside isolated offline `mindvault-api:local` containers (`--network=none`, 4 vCPUs, 512-token worst-case inputs, 5 runs per configuration).

### Batch Size & Arena / Memory Pattern (`intra_op_threads = 4`)

| `batch_size` | `enable_cpu_mem_arena` & `enable_mem_pattern` | Median batch (s) | Median `chunks/s` | Peak RSS (MiB) |
|---:|:---:|---:|---:|---:|
| `4` | `True` (default) | `2.809` | `1.424` | `441.0` |
| `4` | `False` | `1.906` | `2.099` | `457.2` |
| **`8`** | **`True` (default)** | **`3.425`** | **`2.336`** | **`670.6`** |
| `8` | `False` | `5.896` | `1.357` | `697.6` |
| `16` | `True` (default) | `6.692` | `2.391` | `1,123.8` |
| `16` | `False` | `7.586` | `2.109` | `989.8` |

### Intra-Op Thread Sweep (`batch_size = 8`, default arena/mem_pattern)

| `intra_op_threads` | Median batch (s) | Median `chunks/s` | Peak RSS (MiB) |
|---:|---:|---:|---:|
| `1` | `7.648` | `1.046` | `674.4` |
| `2` | `3.971` | `2.015` | `676.5` |
| `3` | `4.492` | `1.781` | `670.0` |
| **`4`** | **`3.472`** | **`2.304`** | **`658.3`** |

### Selected Production Defaults & Budgets

- **Batch & threading:** `MINDVAULT_EMBEDDING_BATCH_SIZE=8`, `enable_cpu_mem_arena=True` / `enable_mem_pattern=True`, `MINDVAULT_EMBEDDING_INTRA_OP_THREADS=4`, Celery `--concurrency=1`, `mem_limit: 2g` on `worker` (keeps peak total Compose stack memory around `1.08 GiB`, well within the `4 GB` budget on a `6.2 GB` Docker host).
- **Continuation & timeout budgets:**
  - `MINDVAULT_MAX_EMBEDDING_SECONDS=300` (per-task slice budget before releasing lease and re-dispatching a continuation without consuming an attempt)
  - `MINDVAULT_MAX_EMBEDDING_TOTAL_SECONDS=7200` (cumulative wall-clock cap → permanent `EMBEDDING_TIMEOUT`)
  - `MINDVAULT_MAX_EMBEDDING_CONTINUATIONS=30` (maximum continuations per job → permanent `EMBEDDING_TIMEOUT`)
  - `run_ingestion_job`: `soft_time_limit=480`, `time_limit=540`; Valkey `visibility_timeout=3600`
- **Variance note:** Run-to-run batch latency showed noticeable variance across repeated identical runs (for example `6.91 s–21.77 s` on 16×512 and `3.29 s–5.49 s` on 8×512). The root cause of this variance is **unexplained**; timeouts and lease heartbeats are sized conservatively so occasional slower batches do not cause false lease expiry.

---

## 6. Phase 3.3 Vector Search Benchmarks (`pgvector 0.8.7`)

- **Small corpus (587 real embedded chunks):** PostgreSQL's planner chooses a sequential scan + top-N heapsort (`p50 = 10–23 ms`, `Recall@10 = 1.000`). Small-corpus results are **not predictive** of large-scale HNSW behaviour.
- **Structured 30k-vector synthetic benchmark (`mindvault_bench_30k`, deleted after run):** `30,000` vectors synthesized from convex combinations of real embeddings + `sigma = 0.02` noise (L2-renormalized), HNSW `m=16, ef_construction=64, vector_cosine_ops` built in `17.72 s` (`maintenance_work_mem = '512MB'`, `max_parallel_maintenance_workers = 0`), evaluated over 25 noisy queries (`top_k = 10`, `hnsw.iterative_scan = relaxed_order`, `hnsw.max_scan_tuples = 20000`):

| Mode | `ef_search` | `Recall@10` | `p50` (ms) | `p95` (ms) | `EXPLAIN ANALYZE` (`actual time`) |
|---|---:|---:|---:|---:|---|
| Exact scan | — | `1.000` | `43.91` | `58.43` | `Sort (top-N heapsort)` on seq scan (`56.52 ms`) |
| HNSW `relaxed_order` | `40` | `1.000` | `2.02` | `4.53` | HNSW + `Incremental Sort` (`0.47 ms`) |
| **HNSW `relaxed_order`** | **`64`** | **`1.000`** | **`2.43`** | **`4.51`** | HNSW + `Incremental Sort` (`0.80 ms`) |
| HNSW `relaxed_order` | `100` | `1.000` | `3.41` | `5.33` | HNSW + `Incremental Sort` (`1.41 ms`) |
| HNSW `relaxed_order` | `200` | `1.000` | `4.19` | `6.94` | HNSW + `Incremental Sort` (`2.29 ms`) |
| HNSW `relaxed_order` | `400` | `1.000` | `6.38` | `11.00` | HNSW + `Incremental Sort` (`7.68 ms`) |

- **Selected defaults & caveat:** `MINDVAULT_HNSW_EF_SEARCH=64`, `MINDVAULT_HNSW_ITERATIVE_SCAN=relaxed_order`, `MINDVAULT_HNSW_MAX_SCAN_TUPLES=20000`, and `MINDVAULT_VECTOR_SEARCH_STRATEGY=auto` (set to `exact` to force exact scan if HNSW recall ever proves poor). **Large-scale unfiltered recall is only as validated as this 30k synthetic run** (an earlier 100k run with `sigma = 0.15` per dimension yielded `0.175` recall@10; that distribution was noise-dominated and its recall behaviour was not independently diagnosed).
