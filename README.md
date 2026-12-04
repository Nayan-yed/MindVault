# MindVault AI

An AI "second brain": upload documents and notes, search them, ask questions with cited answers, explore a knowledge graph, and use an AI agent with MCP tools.

## Architecture

- **Modular monolith** with separate `backend/` and `frontend/` directories
- **Backend:** Python 3.12 (`uv`), FastAPI, Pydantic, SQLAlchemy 2 (async) + psycopg 3, Alembic
- **Frontend:** Next.js (App Router, TypeScript, Tailwind CSS) proxying `/api/*` to FastAPI so auth cookies stay first-party
- **Database:** PostgreSQL 17 + `pgvector` (`pgvector/pgvector:pg17`) as the single source of truth and only vector store
- **Later phases:** Redis + Celery, Sentence Transformers (`BAAI/bge-small-en-v1.5`), Neo4j (rebuildable copy), LangGraph, Python MCP SDK

## Repository Structure

```text
.
├─ .env.example          # Environment variable template (copy to .env)
├─ docker-compose.yml    # postgres -> migrate -> api -> web
├─ backend/
│  ├─ alembic/           # Async Alembic migrations
│  ├─ app/
│  │  ├─ api/v1/routes/  # Thin HTTP routers (health, ...)
│  │  ├─ core/           # Settings, JSON logging, request context, error handlers
│  │  ├─ db/             # Async SQLAlchemy engine, session factory, declarative Base
│  │  ├─ middleware/     # Pure-ASGI RequestIdMiddleware
│  │  └─ main.py         # create_app() factory
│  ├─ tests/             # pytest suite against real PostgreSQL
│  ├─ Dockerfile
│  └─ pyproject.toml
└─ frontend/
   ├─ src/app/           # Next.js App Router pages and layout
   ├─ src/components/    # UI components
   ├─ next.config.ts     # output: "standalone" + /api/* rewrite proxy
   ├─ Dockerfile
   └─ package.json
```

## Quick Start (Docker Compose)

1. Copy `.env.example` to `.env` and set a random `MINDVAULT_JWT_SECRET` (32+ characters — left blank in `.env.example` so an unchanged copy cannot start the API with a known secret):
   ```bash
   cp .env.example .env
   python -c "import secrets; print('MINDVAULT_JWT_SECRET=' + secrets.token_urlsafe(48))"
   ```
   > **Port note:** `.env.example` sets `POSTGRES_PORT=5433` because port `5432` is often already in use by a local PostgreSQL service or reserved by Windows/Hyper-V. Inside Docker Compose, `api` and `migrate` still talk to `postgres:5432`.
2. Build and start the stack:
   ```bash
   docker compose up --build -d
   ```
   Startup order is enforced automatically: `postgres` (healthy) → `migrate` (`alembic upgrade head`, exits 0) → `api` (healthy) → `web` (healthy).
3. Verify the services:
   ```bash
   docker compose ps -a
   curl http://127.0.0.1:8000/api/v1/health/live
   curl http://127.0.0.1:8000/api/v1/health/ready
   curl http://127.0.0.1:3000/api/v1/health/live
   curl http://127.0.0.1:3000/api/v1/health/ready
   ```
   Open [http://127.0.0.1:3000](http://127.0.0.1:3000) to view the frontend status page, or [http://127.0.0.1:8000/api/docs](http://127.0.0.1:8000/api/docs) for OpenAPI docs.

## Local Development & Verification

### Backend (`backend/`)

Requires Python 3.12 (`uv`) and PostgreSQL running (e.g. `docker compose up -d postgres`).

When running `pytest` or `alembic` from the host, point `MINDVAULT_DATABASE_URL` at the host-published Postgres port (`5433` by default in `.env.example`) and matching credentials from `.env`. `pytest` automatically targets a separate `*_test` database (`mindvault_test`, or `MINDVAULT_TEST_DATABASE_URL`) and refuses destructive operations on any database whose name does not end in `_test`:

- **PowerShell:**
  ```powershell
  cd backend
  $env:MINDVAULT_DATABASE_URL = "postgresql+psycopg://mindvault:change-me@localhost:5433/mindvault"
  uv sync
  uv run ruff check .
  uv run ruff format --check .
  uv run mypy
  uv run alembic check
  uv run pytest -v
  ```
- **Bash / zsh:**
  ```bash
  cd backend
  export MINDVAULT_DATABASE_URL="postgresql+psycopg://mindvault:change-me@localhost:5433/mindvault"
  uv sync
  uv run ruff check .
  uv run ruff format --check .
  uv run mypy
  uv run alembic check
  uv run pytest -v
  ```

### Frontend (`frontend/`)

Requires Node.js 24+ and npm.

```bash
cd frontend
npm ci
npm run lint
npm run typecheck
npm run build
```

## Auth & Security Notes (Milestone 1.3)

- **Cookies & CSRF:** Access (`mv_access`, 15 min, `Path=/api`) and refresh (`mv_refresh`, 14 days, `Path=/api/v1/auth`) tokens are stored in `HttpOnly; SameSite=Lax` cookies (`Secure` configurable via `MINDVAULT_COOKIE_SECURE`). All state-changing `/api/*` requests (`POST`, `PUT`, `PATCH`, `DELETE`) require a valid `Origin` header matching `MINDVAULT_ALLOWED_ORIGINS` (falling back to `Referer` origin only when `Origin` is absent).
- **Refresh rotation & concurrency:** Both `/api/v1/auth/refresh` and `/api/v1/auth/logout` lock the token owner's `users` row `FOR UPDATE` before re-reading the token under the lock. Reusing any rotated token revokes the entire token family and commits before returning `401`. Because reuse detection is strict, the Milestone 1.5 frontend must ensure only one refresh runs at a time, including across browser tabs.
- **Logout & access token lifetime:** Logout revokes the refresh family and clears cookies. Because access tokens are stateless JWTs, an already-copied access token stays valid until its 15-minute `exp` unless the user is deactivated (`is_active = false`), which is rejected immediately on every request.
- **Registration:** Returns `409 Conflict` for an existing email (trades email-existence privacy on sign-up for clear UX); login never reveals whether an email exists or is inactive, including through timing.
- **Rate limiting:** Login and registration use an in-memory, bounded-key sliding-window limiter (assumes a **single API process**; moves to Redis in a later phase). `MINDVAULT_TRUSTED_PROXY_CIDRS` is kept empty by default so `X-Forwarded-For` is ignored. Behind the Next.js `/api/*` proxy, all browser traffic therefore shares the proxy container's IP: the IP-only login limit (`60/60s`) is set much higher than the `(IP, email)` limit (`5/60s`). Note that this makes the `(IP, email)` bucket effectively global per email behind the proxy, meaning someone can temporarily block logins for a known email until the window expires.

## Documents, Storage & Proxy Limits (Milestone 1.4)

- **Storage interface & volume:** File storage sits behind `FileStorage` (`LocalFileStorage` in Phase 1). Storage keys are server-generated (`{user_id}/{uuid4}{ext}`) with strict root-containment checks (`is_relative_to`) to prevent path traversal. In Docker Compose, the named `uploads` volume is mounted at `/data/uploads` and owned by the non-root `app` user so files survive container restarts.
- **Upload size limits:** FastAPI rejects unauthenticated uploads (`401`) before parsing multipart bodies, and `BodySizeLimitMiddleware` rejects oversized bodies (`413`) before Starlette buffers them. Next.js `next.config.ts` sets `experimental.proxyClientMaxBodySize: "30mb"` (overriding the 10 MB default) so 25 MB uploads + multipart overhead pass through the `:3000` proxy while >25 MB payloads are rejected cleanly.
- **Orphan-file note:** All normal failure paths (validation errors, duplicate SHA-256 `409`, non-duplicate DB errors, client disconnects, and task cancellation) clean up temporary and promoted files. However, an abrupt process crash (`SIGKILL`/OOM) between file promotion and DB commit (or between DB soft-delete and storage delete) can still leave an orphan blob on disk, to be reclaimed by a Phase 2 sweep job.
- **Downloads:** Served as `Content-Disposition: attachment` with `X-Content-Type-Options: nosniff` and `Content-Security-Policy: sandbox` so uploaded HTML cannot execute scripts on our origin.

## Minimal UI & Cross-Tab Auth (Milestone 1.5)

- **Server caching (`cacheComponents: true`):** All routes (`/`, `/login`, `/register`, `/documents`, `/collections`) compile as static shells; all authenticated API calls run exclusively in Client Components (`credentials: "same-origin"`, `cache: "no-store"`), so no per-user data is cached or shared on the server.
- **No tokens in JavaScript:** `mv_access` and `mv_refresh` remain `HttpOnly`. Cross-tab coordination uses only non-sensitive metadata (`userId` and timestamps) in `localStorage` (with an in-memory fallback if storage is blocked).
- **Single-flight refresh & logout locking:** Both refresh and logout acquire the same Web Lock (`mindvault-auth-refresh`) and broadcast `login`/`logout` events via `BroadcastChannel`. Only `401` from `/auth/refresh` logs the user out; `5xx`, `429`, and network errors keep the session and display a retryable error banner. If the signed-in user changes in another tab, stale data is cleared and in-flight requests/uploads are never retried under the new user.
- **Plain HTTP note:** Plain HTTP on a **non-localhost address** is unsupported — the Web Locks API requires a secure context (HTTPS or `localhost`/`127.0.0.1`), and production deployments must set `MINDVAULT_COOKIE_SECURE=true`. If Web Locks is unavailable, the client logs a one-time warning and falls back to an in-tab mutex.
- **Browser E2E tests:** Run against a separate Compose project (`docker compose -p mindvault-e2e up --build -d`) via `cd frontend && npm run test:e2e`.

## Phase 1 Progress

- [x] **1.1 Scaffold:** project layout, typed config, JSON logging with request IDs, `/api/v1/health/live` & `/ready`, Dockerfiles, `docker-compose.yml`, Next.js `/api/*` proxy, `.env.example`
- [x] **1.2 Schema:** users, refresh tokens, collections, documents, collection_documents, `pgvector` extension, `updated_at` triggers, composite owner FKs, `alembic check`
- [x] **1.3 Auth:** register, login, refresh rotation (user-row lock + family revocation), logout, GET/PATCH `/users/me`, Argon2id, HS256 JWT, `HttpOnly` cookies, Origin check, rate limiting
- [x] **1.4 Documents & Collections:** upload/list/read/rename/delete/download, storage interface, pre-buffering 25 MB limit, content validation, SHA-256 dedup (`409`), cursor pagination, collection CRUD & membership, cross-user `404` isolation
- [x] **1.5 Minimal UI:** register, login, logout, protected documents & collections pages, cross-tab Web Lock refresh/logout, user-switch guard, Playwright E2E suite
- [ ] **1.6 CI & Docs:** GitHub Actions pipeline
