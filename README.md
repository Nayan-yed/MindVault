# MindVault AI

MindVault AI is a self-hosted, privacy-first document library, semantic search engine, and grounded question-answering assistant. Upload documents, search them locally with offline ONNX embeddings or PostgreSQL full-text search, and ask questions with verifiable page-level citations and explicit refusal when your library does not contain the answer.

Licensed under the [Apache License 2.0](./LICENSE).

---

## Architecture

```mermaid
flowchart LR
  Browser["Browser (Next.js Client)"]
  Web["web (:3000)<br/>Next.js 16 static shells + /api/* proxy"]
  API["api (:8000)<br/>FastAPI (async) + local query embedder<br/>Auth / Search / Conversations / RAG"]
  Worker["worker (Celery, concurrency=1)<br/>Extraction -> Chunking -> ONNX Embed"]
  Beat["beat (Celery Beat)<br/>Lease reaper + soft-delete cleanup"]
  Valkey[("valkey (:6379)<br/>Queue broker")]
  PG[("postgres (pgvector:pg17)<br/>Single source of truth<br/>Users, Docs, Chunks, HNSW, Chats")]
  Vol[("uploads volume<br/>(/data/uploads)")]
  Gemini["Google Gemini API<br/>(Optional cloud LLM; opt-in per user)"]

  Browser -- "Same-origin HTTP + HttpOnly cookies" --> Web
  Web -- "Internal rewrite http://api:8000/api/*" --> API
  API -- "SQLAlchemy 2 (async) + psycopg 3" --> PG
  API -- "LocalFileStorage" --> Vol
  API -- "Enqueue ingestion jobs" --> Valkey
  API -. "Opt-in RAG calls ONLY (GEMINI_API_KEY)" .-> Gemini
  Valkey --> Worker
  Beat --> Valkey
  Worker --> PG
  Worker --> Vol
```

---

## Features Built Today (Phases 1–4)

- **Authentication & multi-user isolation:** Email/password registration and login (`Argon2id`), short-lived JWT access tokens + rotating refresh tokens in `HttpOnly` SameSite cookies, CSRF `Origin` checks, per-IP/email rate limiting, and owner-scoped composite foreign keys in PostgreSQL (`404` on cross-user access).
- **Documents & collections:** Upload, download, rename, soft-delete, and organize documents into collections (PDF, DOCX, TXT, MD, HTML, up to 25 MB).
- **Async ingestion & versioning:** Celery + Valkey background worker with lease heartbeats, resumable embedding continuations, versioned chunks (`420` target tokens / `64` overlap / `512` hard cap using the real `bge-small-en-v1.5` tokenizer), atomic active-version swap on reprocess, and a chunk-viewer drawer.
- **Offline local embeddings & hybrid-ready search:** `BAAI/bge-small-en-v1.5` ONNX weights baked into the backend image (runs fully offline). `/search` supports **Semantic** search (pgvector HNSW cosine with `hnsw.iterative_scan=relaxed_order`) and **Keyword** search (`websearch_to_tsquery` + GIN index), with collection, document, and page-range filters.
- **Grounded Chat UI (`/chat`, non-streaming):**
  - Conversation list (create, select, delete, auto-titled from the first question).
  - Explicit per-user **Cloud AI consent dialog** (`PATCH /api/v1/users/me`) before sending document excerpts to Google's free-tier Gemini API, plus a one-click revoke toggle.
  - Inline clickable `[cN]` citation chips and a **Sources** list linking to the document viewer at that page (`document removed` shown as plain text if deleted).
  - Calm refusal styling when passages cannot answer the question; plain-text rendering only (never `dangerouslySetInnerHTML`).
  - Per-user daily call cap in PostgreSQL (Pacific midnight window), client-side RPM/TPM pacing, and plain-language error handling with bounded retry.
- **Reproducible evaluation harnesses:** Read-only search evaluation (`app.eval.search_eval`) and resumable, consent-gated, quota-aware RAG evaluation (`app.eval.rag_eval` with `--dry-run` via `FakeLLMProvider`).

---

## Tech Choices & Why

| Layer | Choice | Why |
|---|---|---|
| **Database & Vectors** | PostgreSQL 17 + `pgvector` | Single source of truth for relational data, full-text (`tsvector` + GIN), and 384-d HNSW vectors — no separate vector DB to sync. |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (ONNX Runtime) | Fast CPU inference (~2.3 chunks/s at ~671 MiB RSS), baked into the Docker image so ingestion and search work 100% offline. |
| **Backend** | Python 3.12 (`uv`), FastAPI, SQLAlchemy 2 (async), psycopg 3, Alembic | Strict typing (`mypy`), lockfile reproducibility (`uv sync --frozen`), and clean async I/O without holding DB transactions across LLM calls. |
| **Background jobs** | Celery + Valkey | Reliable async ingestion with heartbeats, continuations, and periodic lease reaping / soft-delete purge. |
| **Frontend** | Next.js 16 (App Router, TypeScript, Tailwind CSS) | First-party `/api/*` proxy keeps `HttpOnly` auth cookies same-origin with zero token storage in `localStorage`. |
| **LLM Provider** | `LLMProvider` interface (`GeminiProvider` + `FakeLLMProvider`) | Model ID chosen per environment (never hardcoded); CI and Playwright E2E run deterministically on `FakeLLMProvider` with zero cloud calls. |

---

## Quick Start (Fresh Clone)

### Prerequisites
- Docker Desktop (with Docker Compose v2)
- Optional for local host tooling: Python 3.12 + `uv`, Node.js 24+ + `npm`

### 1. Clone and create `.env`

```powershell
git clone https://github.com/Nayan-yed/MindVault.git
cd MindVault
Copy-Item .env.example .env
```

Generate strong random values for `POSTGRES_PASSWORD` and `MINDVAULT_JWT_SECRET` (at least 32 characters) and set them in `.env` (update `MINDVAULT_DATABASE_URL` to match `POSTGRES_PASSWORD`).

### 2. Configure Gemini API key (optional — required only for live `/chat`)

Add your Google AI Studio key and preferred model settings to `.env`:

```env
MINDVAULT_LLM_PROVIDER=gemini
MINDVAULT_LLM_MODEL=gemini-3-flash-preview
MINDVAULT_LLM_THINKING_LEVEL=LOW
MINDVAULT_LLM_THINKING_TOKEN_RESERVE=1536
MINDVAULT_LLM_USER_DAILY_LIMIT=15
GEMINI_API_KEY=<your-google-ai-studio-key>
```

> **Security note:** `.env` is git-ignored and must **never** be committed. `docker-compose.yml` passes `GEMINI_API_KEY` and `MINDVAULT_LLM_*` **only** to the `api` container (never `web`, `worker`, or `beat`).

### 3. Build and start the stack

```powershell
docker compose up --build -d
```

Start order is enforced automatically: `postgres` (healthy) → `migrate` (Alembic `upgrade head`, exits 0) → `api`, `worker`, `beat`, and `web`.

Open **http://localhost:3000** in your browser.

---

## Demo Walkthrough (Synthetic Sample Documents)

1. **Register & upload:** Open `http://localhost:3000/register`, create an account, and upload a document on `/documents`. Watch the status progress from `Queued` → `Processing` → `Ready · v1`.
2. **Search (`/search`):** Run a **Semantic** query (default) or **Keyword** query (`websearch_to_tsquery` exact-word semantics), filter by collection or document, and click a result to inspect its chunks in `/documents`.
3. **Consent & ask (`/chat`):** Navigate to **Chat** in the top bar and submit your first question.
   - Because `llm_cloud_consent` starts disabled, MindVault displays an explicit consent dialog explaining that retrieved document excerpts are sent to Google's free-tier Gemini API (where prompts may be used by Google to improve products and reviewed by humans).
   - Click **Enable** (persisted via `PATCH /api/v1/users/me`; revocable anytime via the **Cloud AI: On / Off** button).
4. **Citations & refusal:** Grounded answers include clickable `[cN]` chips and a **Sources** list linking to the cited document and page; deleted sources appear as plain-text `document removed`. Questions not covered by your documents render in a calm refusal card with no citations.

### Screenshots (Synthetic Data Only)

| Grounded Answer & Citations | Unanswerable Refusal |
|---|---|
| ![Grounded chat answer with citations](docs/screenshots/chat-answer.png) | ![Refusal card with no citations](docs/screenshots/chat-refusal.png) |

| Transient Error & Retry | Phone Layout (`390px`) |
|---|---|
| ![Transient error banner with Retry](docs/screenshots/chat-error.png) | ![Responsive phone layout](docs/screenshots/chat-phone.png) |

---

## Evaluation & Smoke Scripts

- **Search baseline (Phase 3):** See [docs/search-eval-baseline.md](docs/search-eval-baseline.md) for aggregate metrics on `app.eval.search_eval`.
- **RAG baseline (Phase 4):** Phase 4 evaluation results are **partial/pending** — the results table in [docs/phase-4-results.md](docs/phase-4-results.md) is filled from the author's local run against external question files (never committed). No placeholder or estimated numbers are included.
- **Interactive smoke scripts:** [backend/scripts/search_smoke.ps1](backend/scripts/search_smoke.ps1) and [backend/scripts/rag_smoke.ps1](backend/scripts/rag_smoke.ps1) prompt for credentials interactively (`SecureString`) without storing secrets.

---

## Limitations

1. **Single-turn follow-up retrieval:** Retrieval currently embeds only the current question; pronoun-only follow-ups (e.g., *"How does it handle failures?"*) may retrieve poorly until multi-turn context is added in Milestone 4.5.
2. **Free-tier quotas & preview model:** `gemini-3-flash-preview` is a preview model subject to change, and Google's free tier is capped at ~20 requests/day (configure `MINDVAULT_LLM_USER_DAILY_LIMIT=15` to stay within budget).
3. **Small evaluation `n`:** The Phase 4 evaluation subset (20 questions, including small unanswerable `n`) produces wide Wilson 95% confidence intervals; treat metrics as directional rather than definitive.
4. **Deferred Phase 4 features:** SSE streaming (4.5) and Notes as Documents (4.7) are not built yet.
5. **Chunk-boundary misses:** Phase 3 error analysis showed some retrieval misses occur when an answer spans adjacent chunks (neighbour-chunk expansion is a future follow-up).
6. **Similarity scores cannot flag unanswerables:** Phase 3 evaluation found vector similarity alone does not reliably separate answerable from unanswerable queries (AUROC ~0.63–0.67); refusal relies on the model `VERDICT:` line and citation-presence invariants.

---

## Roadmap (Not Built Yet)

The following milestones and phases are **planned / deferred and not yet implemented**:

- **Milestone 4.5 (Deferred):** SSE token streaming (`POST /conversations/{id}/messages/stream`), multi-turn follow-up retrieval without extra LLM calls, and stale `streaming` message cleanup.
- **Milestone 4.7 (Deferred):** Notes as Documents (`source_type='note'`, CRUD API, Notes UI, and "Save answer as note").
- **Phases 5–8 (Not Built):** Neo4j knowledge graph (rebuildable projection), LangGraph multi-step agent, Python MCP server, and production hardening / deployment packaging.

---

## Licence

[Apache License 2.0](./LICENSE)
