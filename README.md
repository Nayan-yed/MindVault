# MindVault AI

An AI "second brain": upload documents and notes, search them, ask questions with cited answers, explore a knowledge graph, and use an AI agent with MCP tools.

Licensed under the [Apache License 2.0](./LICENSE).

## Architecture

```mermaid
flowchart LR
  Browser["Browser (Next.js Client)"]
  Web["Next.js Web (:3000)<br/>Static shells + /api/* proxy (30mb)"]
  API["FastAPI API (:8000)<br/>RequestId -> OriginCheck -> BodyLimit<br/>Routes -> Services -> Models / FileStorage"]
  PG[("PostgreSQL 17 + pgvector<br/>(Source of Truth)")]
  Vol[("uploads volume<br/>(/data/uploads)")]

  Browser -- "Same-origin HTTP + HttpOnly cookies" --> Web
  Web -- "Internal rewrite http://api:8000/api/*" --> API
  API -- "SQLAlchemy 2 (async) + psycopg 3" --> PG
  API -- "FileStorage interface" --> Vol
```

- **Modular monolith** with separate `backend/` and `frontend/` folders
- **Backend:** Python 3.12 (`uv`), FastAPI, Pydantic, SQLAlchemy 2 (async) + psycopg 3, Alembic
- **Frontend:** Next.js 16 (App Router, TypeScript, Tailwind CSS) proxying `/api/*` to FastAPI so auth cookies stay first-party
- **Database:** PostgreSQL 17 + `pgvector` (`pgvector/pgvector:pg17`) as the single source of truth and only vector store
- **Later phases:** Redis + Celery, Sentence Transformers (`BAAI/bge-small-en-v1.5`), Neo4j (rebuildable copy), LangGraph, Python MCP SDK

## Quick Start (Fresh Clone with Docker Compose)

### Prerequisites
- Docker Desktop (with Compose v2)
- Optional for local host tooling: Python 3.12 + `uv`, Node.js 24+ + `npm`

### 1. Clone and configure `.env`

```bash
git clone https://github.com/Nayan-yed/MindVault.git
cd MindVault
cp .env.example .env
```

`.env.example` intentionally leaves `MINDVAULT_JWT_SECRET` **blank** so an unchanged copy cannot start the API with a known secret. Generate a 32+ character random secret and set it in `.env` (and update `POSTGRES_PASSWORD` if desired):

- **PowerShell:**
  ```powershell
  python -c "import secrets; print('MINDVAULT_JWT_SECRET=' + secrets.token_urlsafe(48))"
  ```
- **Bash / zsh:**
  ```bash
  python3 -c "import secrets; print('MINDVAULT_JWT_SECRET=' + secrets.token_urlsafe(48))"
  ```

> **Host Port Note (`POSTGRES_PORT=5433`):** `.env.example` publishes PostgreSQL on `127.0.0.1:5433` instead of `5432`, because port `5432` is frequently occupied by a local PostgreSQL service or reserved by Windows/Hyper-V. Inside Docker Compose, `api` and `migrate` still talk to `postgres:5432`.

### 2. Build and start the stack

```bash
docker compose up --build -d
```

Startup order is enforced automatically: `postgres` (healthy) → `migrate` (`alembic upgrade head`, exits `0`) → `api` (healthy) → `web` (healthy).

### 3. Verify and open the app

```bash
docker compose ps -a
curl http://127.0.0.1:8000/api/v1/health/live
curl http://127.0.0.1:8000/api/v1/health/ready
curl http://127.0.0.1:3000/api/v1/health/live
curl http://127.0.0.1:3000/api/v1/health/ready
```

- **Web UI:** [http://127.0.0.1:3000](http://127.0.0.1:3000)
- **Interactive API Docs (OpenAPI / Swagger):** [http://127.0.0.1:8000/api/docs](http://127.0.0.1:8000/api/docs)

## Running Tests Locally

### Backend (`backend/`)

Ensure PostgreSQL is running (`docker compose up -d postgres`). Point `MINDVAULT_DATABASE_URL` at port `5433` with the password from your `.env`. `pytest` automatically targets a separate `*_test` database (`mindvault_test`, or `MINDVAULT_TEST_DATABASE_URL`) and refuses destructive operations unless the database name ends in `_test`:

- **PowerShell:**
  ```powershell
  cd backend
  $env:MINDVAULT_DATABASE_URL = "postgresql+psycopg://mindvault:<your-postgres-password>@127.0.0.1:5433/mindvault"
  uv sync --frozen
  uv run ruff format --check .
  uv run ruff check .
  uv run mypy
  uv run alembic check
  uv run pytest -v
  ```
- **Bash / zsh:**
  ```bash
  cd backend
  export MINDVAULT_DATABASE_URL="postgresql+psycopg://mindvault:<your-postgres-password>@127.0.0.1:5433/mindvault"
  uv sync --frozen
  uv run ruff format --check .
  uv run ruff check .
  uv run mypy
  uv run alembic check
  uv run pytest -v
  ```

### Frontend (`frontend/`)

```bash
cd frontend
npm ci
npm run lint
npm run typecheck
npm run build
```

### Browser E2E Tests (Playwright)

Run Playwright against a **separate** Compose project so your development volumes stay untouched:

```bash
docker compose stop
docker compose -p mindvault-e2e up --build -d
cd frontend && npm run test:e2e
cd .. && docker compose -p mindvault-e2e down -v
docker compose start
```

## Security, Storage & Known Phase 1 Limitations

- **Auth & cookies:** Argon2id password hashing (offloaded to worker threads + dummy hash on unknown email to equalize login timing), 15-minute HS256 JWT (`mv_access`, `Path=/api`), rotating opaque refresh token (`mv_refresh`, `Path=/api/v1/auth`), both `HttpOnly; SameSite=Lax` (`MINDVAULT_COOKIE_SECURE` defaults to `true`, set `false` for local HTTP). State-changing `/api/*` requests require a valid `Origin` header.
- **Stateless access token window:** Logout revokes the refresh family and clears cookies, but an already-copied access JWT remains valid until its 15-minute `exp` unless the user is deactivated (`is_active = false`), which is rejected immediately.
- **Rate limiting (single-process):** Login and registration use a bounded-memory in-memory sliding-window limiter (assumes one API process; moves to Redis in Phase 2). `MINDVAULT_TRUSTED_PROXY_CIDRS` defaults to empty so `X-Forwarded-For` is ignored; behind Next.js, all browser traffic shares the proxy IP, so the IP-only login limit (`60/60s`) is much higher than the `(IP, email)` limit (`5/60s`). This means someone can temporarily block logins for a known email until the window expires. Registration returns `409` for existing emails (UX trade-off).
- **Plain HTTP on non-localhost unsupported:** Cross-tab refresh/logout serialization uses the Web Locks API (`navigator.locks`), which requires a secure context (HTTPS or `localhost`/`127.0.0.1`). Production deployments must use HTTPS with `MINDVAULT_COOKIE_SECURE=true`.
- **Server caching (`cacheComponents: true`):** All Next.js routes compile as static shells; all authenticated API calls run exclusively in Client Components (`cache: "no-store"`), preventing per-user data caching on the server.
- **Uploads & orphan files:** Unauthenticated uploads are rejected (`401`) before multipart parsing; oversized payloads are rejected (`413`) before buffering (`BodySizeLimitMiddleware` + `experimental.proxyClientMaxBodySize: "30mb"`). Normal failures clean up temp and final files, but an abrupt process crash (`SIGKILL`/OOM) can leave an orphan blob on disk (reclaimed by a Phase 2 sweep job). Documents remain in `"uploaded"` status until Phase 2 ingestion.

## Licence & Phase 2 PDF Extraction Policy

- MindVault AI is licensed under the **Apache License 2.0** ([LICENSE](./LICENSE)).
- Because **PyMuPDF (`fitz`)** is dual-licensed under AGPL-3.0 or a paid commercial licence, **PyMuPDF will not be added**. In Phase 2, we will benchmark and compare permissively licensed PDF extractors (e.g., `pypdfium2`, `pypdf`, `pdfplumber`/`pdfminer.six`) on representative sample PDFs before selecting one.

## Phase 3: Embeddings & Search

- **Baked offline embedding model:** `BAAI/bge-small-en-v1.5` (384-d cosine, ONNX Runtime CPU, pinned revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`) is downloaded and SHA-256 verified at Docker image build time (`/app/models/bge-small-en-v1.5`). Weights are never committed to Git and never downloaded at runtime. Verify offline parity anytime with:
  ```bash
  docker run --rm --network=none mindvault-api:local python -m app.ingestion.golden_check
  ```
- **Ingestion & backfill:** New uploads and reprocesses run an `embedding` stage before the atomic version swap (with resumable continuations under `MINDVAULT_MAX_EMBEDDING_SECONDS` and a hard cap at `MINDVAULT_MAX_EMBEDDING_TOTAL_SECONDS`). For documents ingested before Phase 3, run the idempotent backfill:
  ```powershell
  # Dry run (shows missing active-version chunk embeddings without writing)
  docker compose run --rm --no-deps api python -m app.workers.backfill_embeddings --dry-run

  # Real backfill
  docker compose run --rm --no-deps api python -m app.workers.backfill_embeddings
  ```
- **Search API & UI:**
  - API: `POST /api/v1/search` (`mode: "vector" | "keyword"`, `top_k: 1..50`, optional `filters: { document_ids, collection_id, page_start, page_end }`), strictly scoped to the authenticated user's active, non-deleted chunks (`chunks.version = documents.active_version`). Query text is never logged.
  - Web UI: `/search` — Semantic (default) and Keyword ("exact words", PostgreSQL `websearch_to_tsquery` AND semantics) modes, optional collection/document filters, plain-text snippets (no raw scores or answerability claims), and no query text in the URL.
- **Interactive smoke script (PowerShell):**
  ```powershell
  .\backend\scripts\search_smoke.ps1 "attention mechanism" "transformer scaling"
  ```
  Prompts for email/password (`SecureString`, never stored or logged), authenticates with the required `Origin` header, and prints top vector & keyword results decoded as UTF-8.
- **Running search evaluation (without committing private data):**
  Keep question JSONL files strictly outside the repository (e.g., `C:\mindvault-samples\eval\`) and mount them read-only at runtime. See [How to Add Evaluation Questions](./docs/search-eval-baseline.md#8-how-to-add-evaluation-questions) for the schema and privacy rules.
  ```powershell
  docker compose run --rm --no-deps `
    -v C:\mindvault-samples\eval:/eval:ro `
    -v "${PWD}\backend\.eval_outputs:/eval-out" `
    api python -m app.eval.search_eval `
    --questions /eval/questions.all.jsonl `
    --repeats 3 `
    --misses-out /eval-out/misses.jsonl
  ```
- **Phase 3 environment variables:**

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MINDVAULT_EMBEDDING_BACKEND` | `onnx` | `onnx` (production) or `fake` (rejected outside `development`/`test`) |
| `MINDVAULT_EMBEDDING_MODEL_DIR` | `/app/models/bge-small-en-v1.5` | Baked ONNX model + tokenizer directory |
| `MINDVAULT_EMBEDDING_MODEL_NAME` | `BAAI/bge-small-en-v1.5` | Model identifier stored in `chunk_embeddings.model` |
| `MINDVAULT_EMBEDDING_BATCH_SIZE` | `8` | Worker embedding batch size (tuned for ~2 GB worker budget) |
| `MINDVAULT_EMBEDDING_INTRA_OP_THREADS` | `4` | ONNX intra-op threads in Celery worker (`--concurrency=1`) |
| `MINDVAULT_EMBEDDING_QUERY_PREFIX` | `Represent this sentence for searching relevant passages: ` | Applied to search queries only (never stored passages) |
| `MINDVAULT_MAX_EMBEDDING_SECONDS` | `300` | Per-task wall-clock budget before resumable continuation |
| `MINDVAULT_MAX_EMBEDDING_TOTAL_SECONDS` | `7200` | Total cumulative wall-clock budget before `EMBEDDING_TIMEOUT` |
| `MINDVAULT_MAX_EMBEDDING_CONTINUATIONS` | `30` | Maximum continuations per ingestion job |
| `MINDVAULT_QUERY_EMBEDDING_THREADS` | `2` | ONNX intra-op threads for API query embeddings |
| `MINDVAULT_QUERY_EMBEDDING_MAX_CONCURRENCY` | `2` | Semaphore bounding concurrent query embeddings in API |
| `MINDVAULT_VECTOR_SEARCH_STRATEGY` | `auto` | `auto` (pgvector HNSW) or `exact` (forces exact scan) |
| `MINDVAULT_HNSW_EF_SEARCH` | `64` | Transaction-local `hnsw.ef_search` |
| `MINDVAULT_HNSW_MAX_SCAN_TUPLES` | `20000` | Transaction-local `hnsw.max_scan_tuples` |
| `MINDVAULT_HNSW_ITERATIVE_SCAN` | `relaxed_order` | Transaction-local `hnsw.iterative_scan` (`relaxed_order`/`strict_order`/`off`) |

## Phase 1 Progress

- [x] **1.1 Scaffold:** project layout, typed config, JSON logging with request IDs, `/api/v1/health/live` & `/ready`, Dockerfiles, `docker-compose.yml`, Next.js `/api/*` proxy, `.env.example`
- [x] **1.2 Schema:** `users`, `refresh_tokens`, `collections`, `documents`, `collection_documents`, `pgvector` extension, `updated_at` triggers, composite owner FKs, `alembic check`
- [x] **1.3 Auth:** register, login, refresh rotation (user-row lock + family revocation), logout, GET/PATCH `/users/me`, Argon2id, HS256 JWT, `HttpOnly` cookies, Origin check, rate limiting
- [x] **1.4 Documents & Collections:** upload/list/read/rename/delete/download, `FileStorage` interface, pre-buffering 25 MB limit, content validation, SHA-256 dedup (`409`), cursor pagination, collection CRUD & membership, cross-user `404` isolation
- [x] **1.5 Minimal UI:** register, login, logout, protected documents & collections pages, cross-tab Web Lock refresh/logout, user-switch guard, Playwright E2E suite
- [x] **1.6 CI & Docs:** GitHub Actions CI (`backend`, `frontend`, `e2e`), Apache-2.0 licence, updated README, and [Phase 1 Exit Checklist](./docs/phase-1-exit-checklist.md)
