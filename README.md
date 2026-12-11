# MindVault AI

MindVault AI is a self-hosted, privacy-first document library, semantic search engine, and grounded question-answering assistant. Upload documents, search them locally with offline ONNX embeddings or PostgreSQL full-text search, and ask questions with verifiable page-level citations and explicit refusal when your library does not contain the answer.

Licensed under the [Apache License 2.0](./LICENSE).

---

## Architecture

```mermaid
flowchart LR
  Browser["Browser (Next.js Client)"]
  Web["web (:3000)<br/>Next.js 16 static shells + /api/* proxy"]
  API["api (:8000)<br/>FastAPI (async) + local query embedder<br/>Auth / Search / Conversations / RAG / Agent"]
  MCP["MCP Client (optional, stdio)<br/>python -m app.mcp.server (read-only)"]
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
  API -. "Opt-in RAG / Agent calls ONLY (GEMINI_API_KEY)" .-> Gemini
  MCP -. "Read-only service layer (--user-email)" .-> PG
  Valkey --> Worker
  Beat --> Valkey
  Worker --> PG
  Worker --> Vol
```

---

## Features Built Today (Phases 1–7, Reduced Scope for 5–7)

- **Authentication & multi-user isolation:** Email/password registration and login (`Argon2id`), short-lived JWT access tokens + rotating refresh tokens in `HttpOnly` SameSite cookies, CSRF `Origin` checks, per-IP/email rate limiting, and owner-scoped composite foreign keys in PostgreSQL (`404` on cross-user access).
- **Documents & collections:** Upload, download, rename, soft-delete, and organize documents into collections (PDF, DOCX, TXT, MD, HTML, up to 25 MB).
- **Async ingestion & versioning:** Celery + Valkey background worker with lease heartbeats, resumable embedding continuations, versioned chunks (`420` target tokens / `64` overlap / `512` hard cap using the real `bge-small-en-v1.5` tokenizer), atomic active-version swap on reprocess, and a chunk-viewer drawer.
- **Offline local embeddings & semantic/keyword search:** `BAAI/bge-small-en-v1.5` ONNX weights baked into the backend image (runs fully offline). `/search` supports **Semantic** search (pgvector HNSW cosine with `hnsw.iterative_scan=relaxed_order`) and **Keyword** search (`websearch_to_tsquery` + GIN index), with collection, document, and page-range filters. Hybrid RRF was evaluated offline in Phase 3.4b and **not adopted**.
- **Grounded Chat UI (`/chat`, non-streaming):**
  - Conversation list (create, select, delete, auto-titled from the first question).
  - Explicit per-user **Cloud AI consent dialog** (`PATCH /api/v1/users/me`) before sending document excerpts to Google's free-tier Gemini API, plus a one-click revoke toggle.
  - Inline clickable `[cN]` citation chips and a **Sources** list linking to the document viewer at that page (`document removed` shown as plain text if deleted).
  - Calm refusal styling when passages cannot answer the question; plain-text rendering only (never `dangerouslySetInnerHTML`).
  - Per-user daily call cap in PostgreSQL (Pacific midnight window), client-side RPM/TPM pacing, and plain-language error handling with bounded retry.
- **Neighbour-chunk context (Phase 5.1 — evaluated, not adopted):** Optional overlap-merged neighbour-chunk expansion (`MINDVAULT_RAG_NEIGHBOUR_CHUNKS=false` default) was implemented behind a flag and evaluated offline across 4 arms under the 2,500-token context cap; because the paired 95% confidence interval against plain top-5 included zero, it was **not adopted** as default (see [docs/phase-5-results.md](docs/phase-5-results.md)).
- **LangGraph agent mode (Phase 6.1 — reduced scope):** Optional `mode="agent"` on `POST /api/v1/conversations/{id}/messages` (and `-Mode agent` on [backend/scripts/rag_smoke.ps1](backend/scripts/rag_smoke.ps1)) runs a small deterministic-gated LangGraph `StateGraph` (`router -> retrieve -> answer -> verify -> <= 1 deterministic query-rewrite retry -> finalize`) enforcing **at most 2 LLM calls per question** (normally 1; 0 on deterministic refusal) with **in-memory checkpoints** (`BoundedInMemorySaver`, cleared after finalize; not durable across restarts). Shares the exact same auth, ownership, consent, and daily-quota controls as `mode="rag"`. See [docs/phase-6-results.md](docs/phase-6-results.md).
- **Read-only MCP server (Phase 7.1 — reduced scope):** Stdio MCP server (`python -m app.mcp.server`, official `mcp` Python SDK) exposing only three read-only tools (`list_documents`, `search_documents`, `ask_documents`) scoped to a single explicit `--user-email`. See [docs/mcp-server.md](docs/mcp-server.md).
  > **Client-egress warning:** Tool outputs from **all three tools** (including `list_documents` and `search_documents`, which send nothing to Gemini) are sent to the MCP client's AI provider (e.g. Anthropic for Claude Desktop / Claude Code) — a **second cloud hop** not covered by `llm_cloud_consent`. The server refuses to start without an explicit `--acknowledge-client-egress` flag.
- **Reproducible evaluation harnesses:** Read-only search evaluation (`app.eval.search_eval`), offline neighbour-context comparison (`app.eval.neighbour_eval`), and resumable, consent-gated, quota-aware RAG evaluation (`app.eval.rag_eval` with `--dry-run` via `FakeLLMProvider`).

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
| **Agent & MCP** | `langgraph==1.3.2` (MIT) + official `mcp` Python SDK | Quota-bounded 1-retry graph (`<= 2` LLM calls, in-memory checkpoints keeping Alembic drift-free) and strictly read-only stdio MCP server. |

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

## Evaluation, Agent, MCP & Smoke Scripts

- **Search baseline (Phase 3):** See [docs/search-eval-baseline.md](docs/search-eval-baseline.md) for aggregate metrics on `app.eval.search_eval` (including the 3.4b hybrid RRF evaluation — not adopted).
- **RAG baseline (Phase 4):** Phase 4 evaluation results are **partial/pending** — the results table in [docs/phase-4-results.md](docs/phase-4-results.md) is filled from the author's local run against external question files (never committed). No placeholder or estimated numbers are included.
- **Neighbour-chunk context (Phase 5.1):** See [docs/phase-5-results.md](docs/phase-5-results.md) (4-arm offline comparison; verdict: **not adopted**).
- **LangGraph agent mode (Phase 6.1):** See [docs/phase-6-results.md](docs/phase-6-results.md) (`FakeLLMProvider` measurements + optional `<= 5` live-question table).
- **Read-only MCP server (Phase 7.1):** See [docs/mcp-server.md](docs/mcp-server.md) for Windows + Docker Compose setup, `claude_desktop_config.json` / `claude mcp add` snippets, and the client-egress warning.
- **Interactive smoke scripts:** [backend/scripts/search_smoke.ps1](backend/scripts/search_smoke.ps1) and [backend/scripts/rag_smoke.ps1](backend/scripts/rag_smoke.ps1) (supports `-Mode rag|agent`, default `rag`) prompt for credentials interactively (`SecureString`) without storing secrets.

---

## Limitations

1. **Single-turn follow-up retrieval:** Retrieval currently embeds only the current question; pronoun-only follow-ups (e.g., *"How does it handle failures?"*) may retrieve poorly until multi-turn context is added in Milestone 4.5.
2. **Free-tier quotas & preview model:** `gemini-3-flash-preview` is a preview model subject to change, and Google's free tier is capped at ~20 requests/day (configure `MINDVAULT_LLM_USER_DAILY_LIMIT=15` to stay within budget; `mode="agent"` uses at most 2 LLM calls per question).
3. **Small evaluation `n`:** The Phase 4 evaluation subset (20 questions, including small unanswerable `n`) produces wide Wilson 95% confidence intervals; treat metrics as directional rather than definitive.
4. **Chunk-boundary misses:** Phase 3 error analysis showed some retrieval misses occur when an answer spans adjacent chunks. Phase 5.1 evaluated neighbour-chunk expansion offline under the 2,500-token cap and did not adopt it (paired 95% CI vs plain top-5 included zero).
5. **Similarity scores cannot flag unanswerables:** Phase 3 evaluation found vector similarity alone does not reliably separate answerable from unanswerable queries (AUROC ~0.63–0.67); refusal relies on the model `VERDICT:` line and citation-presence invariants. In `mode="agent"`, the `top_score < 0.55` check is an untuned heuristic that triggers at most one deterministic query-rewrite retry.
6. **In-memory agent checkpoints only:** `mode="agent"` uses `BoundedInMemorySaver` (cleared after `finalize`, LRU-capped at 256 threads); checkpoints are not persisted across API restarts.
7. **MCP client egress:** Connecting an external MCP client (such as Claude Desktop or Claude Code) sends tool results from `list_documents`, `search_documents`, and `ask_documents` to that client's AI provider — a second cloud hop outside `llm_cloud_consent`.

---

## Roadmap & What Is NOT Built

The following features and phases are **not built** (deferred, out of scope, or rejected after evaluation):

- **Hybrid search (RRF):** Evaluated offline in Phase 3.4b and **rejected / not adopted** (paired 95% CI vs vector-only included zero).
- **Neighbour-chunk context enabled by default:** Evaluated offline in Phase 5.1 and **not adopted** (paired 95% CI vs plain top-5 included zero; flag defaults to `false`).
- **Neo4j knowledge graph & reranker (Phase 5):** Not built.
- **Durable agent checkpoints (PostgreSQL checkpointer), LLM tool-calling / ReAct loops, and agent UI (Phase 6):** Not built (6.1 is a deterministic-gated 1-retry graph with in-memory checkpoints only).
- **MCP write tools and external integrations (GitHub, Notion, web search) (Phase 7):** Not built (7.1 is strictly read-only over local MindVault documents).
- **SSE streaming & multi-turn follow-up retrieval (Milestone 4.5):** Deferred / not built.
- **Notes as Documents (Milestone 4.7):** Deferred / not built.
- **Production hardening & deployment packaging (Phase 8):** Not built.

---

## Licence

[Apache License 2.0](./LICENSE)
