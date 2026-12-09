# Phase 3 Exit Checklist

This checklist records completion evidence for MindVault AI Phase 3 (Milestones `3.1`–`3.6`: Embeddings & Search).
Checks rerun on `phase-3/3.6-closeout` are listed separately from earlier milestone verification evidence.

## 1. Checks Rerun Now (2026-12-09, branch `phase-3/3.6-closeout`)

| Check | Status | Command / Evidence |
|---|---|---|
| Backend formatting | Passed | `uv run ruff format --check .` → `105 files already formatted` |
| Backend linting | Passed | `uv run ruff check .` → `All checks passed!` |
| Backend strict typing | Passed | `uv run mypy --no-incremental app tests scripts/eval_search.py` → `Success: no issues found in 94 source files` |
| Migration/model parity | Passed | `uv run alembic upgrade head` + `uv run alembic check` → `No new upgrade operations detected.` |
| Backend test suite (real `mindvault_test`) | Passed | Fresh temp venv (`uv sync --frozen --offline`) → `pytest -v`: `120 passed` (including `test_search.py`, `test_eval_search.py`, `test_embeddings.py`, and `test_fake_embedding_backend_rejected_in_production`) |
| Offline real ONNX golden-vector parity | Passed | `docker run --rm --network=none mindvault-api:local python -m app.ingestion.golden_check` → `Golden ONNX check PASSED: passage_cosine=1.000000 (max_diff=5.00e-08), query_cosine=1.000000 (max_diff=4.99e-08)` |
| Frontend lint | Passed | `cd frontend && npm run lint` → `eslint` exited `0` |
| Frontend type check | Passed | `cd frontend && npm run typecheck` → `tsc --noEmit` exited `0` |
| Frontend production build | Passed | `cd frontend && npm run build` → `next build` exited `0`; all 9 routes (including `/search`) compiled as static shells (`cacheComponents: true`) |
| Fresh-clone isolated stack walkthrough | Passed | Fresh clone of `origin/main` (`0e4505c`) in temp folder with `-p mindvault-fresh-p3` and ports `5434`/`6380`/`8001`/`3001` (ephemeral secrets generated silently): `migrate` exited `0`; `postgres`, `valkey`, `api`, `worker`, `web` all `healthy`; `/api/v1/health/live` & `/ready` → `200`; `POST /api/v1/auth/register` → `201`; `POST /api/v1/documents` (synthetic `.txt`) → `201`; indexed by real ONNX worker in `17.78s` (`status=ready, active_version=1, chunk_count=1, indexed_chunk_count=1, is_indexed=True`); `POST /api/v1/search` (`vector` & `keyword`) → `200`, `total_returned=1`, `top_doc_match=True` |

## 2. Earlier Phase 3 Milestone Evidence (Historical Runs with Date & PR/Commit)

| Milestone | Requirement | Date | PR / Commit | Recorded Evidence |
|---|---|---|---|---|
| 3.1 Embedding Spike | Compare ONNX Runtime vs `sentence-transformers` (PyTorch CPU), bake winning weights at build time with SHA-256 verification, offline golden parity | 2026-12-07 | [docs/embedding-backend-evaluation.md](embedding-backend-evaluation.md) | ONNX Runtime (`BAAI/bge-small-en-v1.5`, pinned `5c38ec7c...`) selected over PyTorch CPU; weights baked into `/app/models/bge-small-en-v1.5`; offline `golden_check` passes under `--network=none` |
| 3.2 Embedding Pipeline & Backfill | Migration `0005` (`chunk_embeddings` HNSW, `chunks.tsv` GIN, `embedding` stage), resumable continuations, memory/thread tuning, idempotent backfill, stuck-doc reprocess | 2026-12-08 | Merged to `main` (prior to `d914030`) | `alembic upgrade -> downgrade -> upgrade -> check` passed; real-worker continuation test (`MINDVAULT_MAX_EMBEDDING_SECONDS=20`) completed with `attempt_count` unchanged and zero duplicate rows; defaults tuned (`batch=8`, `intra_op_threads=4`, `--concurrency=1`, `mem_limit=2g`); backfill & real corpus embedded cleanly |
| 3.3 Search API | `VectorStore` protocol + `PgVectorStore`, `POST /api/v1/search` (`vector` & `keyword`), `set_config` HNSW knobs, `MINDVAULT_VECTOR_SEARCH_STRATEGY`, semaphore, privacy logs, 30k synthetic recall benchmark, `search_smoke.ps1` | 2026-12-08 | PR #9 (`d914030`) | Cross-user isolation, soft-deleted & staged-version exclusion, filters, `401`/`403`/`422`/`503`, semaphore concurrency, and privacy log tests passed; 30k synthetic benchmark validated `ef_search=64` |
| 3.4 Search Eval Baseline | Read-only `app.eval.search_eval` (`SET TRANSACTION READ ONLY`), external mounted JSONL, exact Unicode title check, bootstrap 95% CIs, prefix breakdown, unanswerable diagnostics, UTF-8 `search_smoke.ps1` | 2026-12-08 | PR #10 (`bd90bc8`) | Real evaluation on 70 questions (`60` answerable, `10` unanswerable; `627` active chunks): `vector_prefix_auto` achieved `Recall@1=0.6167`, `Recall@10=0.9167`, `DocRecall@10=1.0000`, `MRR@10=0.7310` ([docs/search-eval-baseline.md](search-eval-baseline.md)) |
| 3.4b Hybrid Eval (Eval-Only) | Eval-only RRF (`hybrid_rrf_k60_d50`), paired bootstrap CIs vs `vector_prefix_auto`, exact `chunk_index ± 1` miss categorisation across all 10 results, exploratory sensitivity grid | 2026-12-09 | PR #11 (`1ac8b3d`) | Pre-registered confirmatory verdict: **`NOT ADOPTED`** (`ΔMRR@10 = +0.0118 [-0.0734, +0.0957]` included zero; end-to-end p95 `377.79 ms > 250 ms`); exact miss recount showed `5/5` top-10 vector misses have `chunk_index ± 1` adjacency |
| 3.5 Search UI & Playwright E2E | `/search` static shell, plain-text snippets, single-doc conditional page range, drawer `"Result was on page N."`, fake-embedder production guard, `e2e/search.spec.ts`, CI E2E `fake` backend | 2026-12-09 | PR #12 (`0e4505c`) | Full Playwright E2E suite passed (`8 passed` in `32.0s`, `search.spec.ts` in `6.1s`) covering synthetic doc upload, Semantic & Keyword search, `<script>`/`<b>` plain-text escaping, URL/console privacy assertions, and `422`/`503`/`403`/network error states |

## 3. Deferred Follow-Ups & Phase 4 Readiness

- **Deferred follow-ups** are tracked in [docs/phase-3-plan.md](phase-3-plan.md): separate Celery maintenance queue, neighbour-chunk context (`chunk_index ± 1`), expanding the evaluation set to 100+ questions, and LLM-level answerability/grounding checks for Phase 4.
- **No private data in Git:** All evaluation question files remain strictly outside the repository, and per-question misses remain in git-ignored `backend/.eval_outputs/`.
