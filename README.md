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

1. Copy `.env.example` to `.env` and adjust values if needed:
   ```bash
   cp .env.example .env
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

## Phase 1 Progress

- [x] **1.1 Scaffold:** project layout, typed config, JSON logging with request IDs, `/api/v1/health/live` & `/ready`, Dockerfiles, `docker-compose.yml`, Next.js `/api/*` proxy, `.env.example`
- [x] **1.2 Schema:** users, refresh tokens, collections, documents, collection_documents, `pgvector` extension, `updated_at` triggers, composite owner FKs, `alembic check`
- [ ] **1.3 Auth:** Argon2id, JWT + rotating refresh cookies, Origin check, token reuse detection, login rate limiting
- [ ] **1.4 Documents & Collections:** upload/download/CRUD, SHA-256 deduplication, ownership isolation
- [ ] **1.5 Minimal UI:** register, login, documents, collections
- [ ] **1.6 CI & Docs:** GitHub Actions pipeline
