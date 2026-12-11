# Phase 4 Plan & Design Proposal (RAG, Citations, Streaming, Chat UI & Notes)

> **Status:** Approved with amendments; Milestone 4.1 in progress on `phase-4/4.1-llm-provider`.

This document defines the architecture, quota-aware provider design, consent gate, token budget, streaming format, refusal strategy, milestone breakdown, and risks for MindVault AI **Phase 4 (Retrieval-Augmented Generation)**.

---

## 1. Provider Architecture, Consent Gate & Free-Tier Constraints

### 1.1 `LLMProvider` Interface
All model calls go behind a single typed `LLMProvider` protocol (`backend/app/adapters/llm.py`):
- `provider_name: str`, `model_name: str`
- `generate(request: LLMRequest) -> LLMResponse` (returns text payload, `prompt_tokens`, `completion_tokens`, `total_tokens`, `latency_ms`, `finish_reason`)
- `stream(request: LLMRequest) -> AsyncIterator[LLMStreamEvent]` (yields token deltas and final usage/finish metadata)

Two implementations:
1. **`GeminiProvider`** (Google Gemini API, free tier first):
   - Configured strictly from environment variables (`MINDVAULT_LLM_PROVIDER=gemini`, `MINDVAULT_LLM_MODEL=<model-id>`, `MINDVAULT_GEMINI_API_KEY: SecretStr`).
   - Passed **only to the `api` service** in `docker-compose.yml` (never to `web`, `worker`, `beat`, or `migrate`); `.env.example` contains only a blank placeholder. API key is **never printed, never logged, and never committed**.
2. **`FakeLLMProvider`** (`MINDVAULT_LLM_PROVIDER=fake`):
   - Deterministic test/CI provider returning grounded answers in the streaming verdict+citation format (plus test hooks for refusal and quota errors).
   - **Production guard:** Startup `Settings` validator rejects `MINDVAULT_LLM_PROVIDER=fake` outside `development` or `test` (mirroring the Phase 3.5 `MINDVAULT_EMBEDDING_BACKEND=fake` guard).
   - **CI & Playwright E2E use `FakeLLMProvider` exclusively** — zero real external API calls in CI. Real calls happen only in manual spikes and documented evaluation runs.

### 1.2 Per-User Cloud LLM Consent Gate
Because `GeminiProvider` sends retrieved document excerpts to Google's external API:
- Store a per-user boolean flag in `users.settings` (e.g., `llm_cloud_consent: true`, defaulting to `false`).
- Until the user grants consent, all LLM answering endpoints (non-streaming and streaming) return **`403`** with error code **`llm_consent_required`** before invoking the provider.
- The UI displays a clear external-egress notice explaining that retrieved document excerpts are sent to the Google Gemini API, with an explicit opt-in action and a settings control to **revoke consent** at any time (via existing `PATCH /api/v1/users/me`).
- **`FakeLLMProvider` is exempt** from the consent gate so automated tests, CI, and offline local dev run without friction (dedicated API tests still verify the `403 llm_consent_required` gate).

### 1.3 Observed Google AI Studio Free-Tier Limits
Free-tier quotas observed in AI Studio (`RPM` / `TPM` / `RPD`):

| Candidate Model | Requests / min (RPM) | Tokens / min (TPM) | Requests / day (RPD) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Gemini 3 Flash** | 5 | 250K | 20 | Very tight daily cap (`20 RPD`); high TPM |
| **Gemini 2.5 Flash-Lite** | 10 | 250K | 20 | Very tight daily cap (`20 RPD`); high TPM |
| **Gemma 4 31B** | 30 | 16K | 14.4K | High daily cap (`14.4K RPD`), but tight **`16K TPM`** |
| Other models | — | — | — | None on free tier |

### 1.4 Token Budget & Achievable Throughput Table
Default per-answer budget (using existing chunks: target `420` tokens, overlap `64`, cap `512`):

| Budget Component | Allocation | Notes |
| :--- | :---: | :--- |
| Chunks per answer (`top_k`) | **5 chunks** (max `6`) | `5 × ~420` tokens ≈ `2,100` tokens (hard context cap: **`2,500` tokens**) |
| System instructions & delimiters | ~`350` tokens | Static prompt + `<retrieved_passages>` tags |
| Conversation history window | **`0`–`600` tokens** | `0` on turn 1; bounded last 2–3 turns on follow-ups (oldest dropped first) |
| Current user question | max **`250` tokens** | Validated before dispatch |
| Max output tokens (`max_output_tokens`) | **`600` tokens** | Bounded completion budget |
| **Total estimated tokens / request** | **`3,700`–`4,300` tokens** | `~3,700` single-turn · `~4,300` multi-turn with full history |

**Achievable sustained request rate against free-tier limits:**

| Model | Binding Constraint | Achievable RPM (at `3.7K–4.3K` tok/req) | Daily Ceiling |
| :--- | :--- | :---: | :---: |
| **Gemma 4 31B** (`30 RPM / 16K TPM / 14.4K RPD`) | **TPM (`16K`)** | **`3–4 req/min`** (`3` multi-turn, `4` single-turn) | `14,400 / day` |
| **Gemini 3 Flash** (`5 RPM / 250K TPM / 20 RPD`) | **RPM (`5`) & RPD (`20`)** | **`5 req/min`** (TPM would allow ~58) | **`20 / day`** |
| **Gemini 2.5 Flash-Lite** (`10 RPM / 250K TPM / 20 RPD`) | **RPM (`10`) & RPD (`20`)** | **`10 req/min`** (TPM would allow ~58) | **`20 / day`** |

### 1.5 Quota Controls, Caching Decision & Privacy Logging
- **Model from config only:** `MINDVAULT_LLM_MODEL` is always read from env, never hardcoded.
- **No silent fallback between models:** Only the explicitly configured `MINDVAULT_LLM_MODEL` is called; any fallback requires an explicit opt-in setting (`MINDVAULT_LLM_FALLBACK_MODEL`, default `None`).
- **Client-side pacing (RPM + TPM):** Process-local async pacer enforces configurable `MINDVAULT_LLM_RPM_LIMIT` and `MINDVAULT_LLM_TPM_LIMIT` before dispatch (estimating input + reserved output tokens, reconciled with actual response usage).
- **Per-user daily cap (included — PostgreSQL):** Stored in a small PostgreSQL table `llm_daily_usage` (`user_id`, `usage_day`, `model`, `calls`, `tokens`; **no prompt or answer text**), not Valkey. The daily window is aligned to **Pacific midnight (`America/Los_Angeles`)** to match Google AI Studio's free-tier daily quota reset. Enforced via configurable `MINDVAULT_LLM_USER_DAILY_LIMIT` (returns `429` with `code="llm_user_daily_limit_reached"`, `retryable: false`) so one user cannot exhaust a shared free-tier RPD.
- **Answer cache by content hash (explicitly deferred):** Deferred beyond Phase 4. Multi-turn history, document/collection filters, and prompt/model iterations make cache invalidation error-prone; we will revisit only if quota pressure warrants it after Phase 4.
- **Explicit upstream quota error codes:**
  - `llm_rate_limited` (`429`, `retryable: true`, `Retry-After` if provided): transient RPM/TPM limit.
  - `llm_daily_quota_exhausted` (`429`, `retryable: false`): upstream daily RPD quota exhausted.
  - `llm_unavailable` (`503`, `retryable: true`): upstream outage, timeout, or missing key.
- **Privacy-safe logging:** Log `provider`, `model`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `latency_ms`, `outcome`/`error_code`, and `request_id` only. **Never log prompt text, chunk text, or answer text.**
- **Model-labelled evaluations:** Every evaluation output is labelled with the exact `model_id` used.

---

## 2. Streaming Output Format, Prompt Injection & Citations

### 2.1 Streaming-Compatible Output Format (No JSON Mode Required)
To stream tokens immediately without buffering a full JSON blob—and to work uniformly even on models that lack structured JSON mode (tested in 4.1)—the primary wire format is a **two-part plain-text stream**:
```text
VERDICT: ANSWERABLE
<plain-text answer with inline passage markers like [c1] and [c2]>
```
or:
```text
VERDICT: UNANSWERABLE
The retrieved passages do not contain enough information to answer this question.
```
- **Streaming flow:** The server buffers only until the first newline (`VERDICT: ...`), emits `event: meta` (including verdict), streams body `event: token` deltas live, and at completion parses `[cN]` markers, validates them against the retrieved passage map, enforces the citation-presence invariant, and emits `event: citations` + `event: done`.
- **Non-JSON fallback & malformed handling:** Because this verdict-line + `[cN]` format does not depend on provider JSON mode, it works identically on Gemma and Gemini models. If a model emits a malformed `VERDICT:` line, **no automatic retry** is performed by default (preserving free-tier quota); the parser flags `malformed=True` and treats the response conservatively (unverified/refusal unless valid `[cN]` citations are present, logged as a format-fallback metric without text).

### 2.2 Prompt-Injection Stance: Retrieved Text Is Data
- All retrieved chunks, document titles, and filenames are untrusted **data**, never instructions.
- System rules live in `system_instruction` (or a fenced top-level preamble if a candidate model lacks native `system_instruction`, verified in 4.1).
- Retrieved passages are wrapped in `<retrieved_passages><passage id="c1" ...>...</passage></retrieved_passages>` with literal closing tags escaped inside chunk text; system instructions explicitly direct the model to ignore any instructions inside `<retrieved_passages>`.
- UI renders plain text / sanitized Markdown only (no `dangerouslySetInnerHTML`).

### 2.3 Stable Document-Level Citations (Handling Reprocess & Delete)
- Retrieved chunks are mapped per request as `c1..ck` and validated server-side against the exact retrieved set for that user (`user_id`, `chunks.version = documents.active_version`, `documents.deleted_at IS NULL`). Unknown or fabricated markers are dropped.
- **Persisted citation schema (`messages.citations` JSONB):** Stores **`document_id` + page range** (`document_id`, `document_title_snapshot`, `document_version`, `page_start`, `page_end`, `marker`), **NOT `chunk_id`** (because chunk IDs are replaced when a document is reprocessed).
- **Read-time handling on historical messages:**
  - If the referenced document was **soft-deleted or purged** (`deleted_at IS NOT NULL` or missing) → render as **`"Source removed"`** (non-clickable, no stale title link).
  - If the referenced document was **reprocessed** (`active_version != document_version`) → link still opens `/documents?doc=<id>&page=<page_start>` with a subtle indicator (`"Document updated since this answer"`).

---

## 3. Answerability, Refusal & Evaluation Privacy

Phase 3.4 showed cosine similarity does not separate in-domain unanswerable questions (AUROC `0.63–0.67`). Refusal therefore uses a **two-stage grounded gate** (no similarity cutoff):
1. **Zero-context short-circuit:** If retrieval returns 0 chunks, return `refused: true` (`no_context`) without calling the LLM.
2. **Model verdict + citation-presence invariant:** Model emits `VERDICT: UNANSWERABLE` when evidence is insufficient; if it emits `VERDICT: ANSWERABLE` with **zero valid retrieved `[cN]` citations**, the server downgrades/flags the response as ungrounded refusal.

### Evaluation Metrics & Privacy Default
- **Primary refusal metric:** **False-refusal rate** on answerable questions (guards against overly cautious refusals), reported alongside **unanswerable refusal rate** (`n = 10` — explicitly noted as too small for tight statistical claims), **citation validity rate**, and **cited page-hit rate**, always labelled by exact `model_id`.
- **Default to `q`-set only + consent check:** Because `rag_eval` sends retrieved chunks to Google's free-tier API, it checks the target user's `llm_cloud_consent` flag before any real cloud call (failing loudly if unset; `FakeLLMProvider` exempt) and defaults to evaluating **`q`-prefix questions only** (sample/synthetic documents). Including `r`-prefix questions (personal documents) requires an explicit opt-in CLI flag (e.g., `--include-personal-r-set`).

---

## 4. Follow-Up Retrieval Without Extra LLM Calls

- To preserve the `20 RPD` / `16K TPM` budgets, follow-up retrieval uses **zero extra LLM calls**: combine the previous user question and current user question (`prev_user_question + "\n" + current_question`, truncated to `<= 256` tokens so it stays well within BGE's 512-token limit) as the query to `execute_search`.
- **Documented limitations:**
  - Handles simple continuations and pronoun references ("What about its trade-offs?", "Explain that formula").
  - Degrades on abrupt topic switches within the same conversation (the prior question dilutes the query embedding) or dependencies older than the previous turn; users can start a new conversation when switching topics.

---

## 5. Milestones, Status & Exit Checks

| Milestone | Scope | Status | Notes |
|---|---|---|---|
| **4.1** | `LLMProvider`, `GeminiProvider`, `FakeLLMProvider`, RPM/TPM pacer, daily usage table, spike | **Done** | Merged (PR #14). |
| **4.2** | `conversations` & `messages` schema (migration `0007`), `seq` ordering, CRUD API | **Done** | Merged (PR #15). |
| **4.3 / 4.3b / 4.3c** | Non-streaming grounded answering, consent endpoint, smoke script, thinking output cap & full `MINDVAULT_LLM_*` Compose pass-through | **Done** | Merged (PR #16, #17, #18). |
| **4.4** | Refusal hardening + resumable, consent-gated, quota-aware `app.eval.rag_eval` | **Done** | Merged (PR #19). |
| **4.5** | SSE token streaming & multi-turn follow-up history | **Deferred (not built)** | Deferred to keep Phase 4 focused and avoid premature SSE proxy/history complexity. |
| **4.6** | Non-streaming `/chat` UI with consent dialog, citations, error mapping, unit tests, and Playwright E2E | **Done** | Merged (PR #20). |
| **4.7** | Notes as Documents (`source_type='note'`, Notes API/UI) | **Deferred (not built)** | Deferred to keep Phase 4 closeout clean and self-contained. |
| **4.8** | Phase 4 closeout (README rewrite, `docs/phase-4-results.md` template, hygiene audit, isolated fresh-clone verification) | **Done** | Current milestone (`phase-4/4.8-closeout`). |

### Milestone Details

- **4.1 LLM Provider & Free-Tier Spike (`phase-4/4.1-llm-provider`):**
  - `LLMProvider`, `GeminiProvider`, `FakeLLMProvider` (with production guard), RPM/TPM client-side pacer, PostgreSQL `llm_daily_usage` table (Alembic migration `0006`, Pacific midnight `America/Los_Angeles` reset window, no text), consent gate helper (`403 llm_consent_required`), quota error mapping (`llm_rate_limited`, `llm_daily_quota_exhausted`), privacy-safe token/latency logging. Pass `MINDVAULT_GEMINI_API_KEY` only to `api` in `docker-compose.yml` and keep only a blank placeholder in `.env.example`.
  - **Real-call spike** (a handful of tiny synthetic prompts, key never printed): list available model IDs, test `system_instruction` + JSON-output support across Gemini 3 Flash, Gemini 2.5 Flash-Lite, and Gemma 4 31B, record **Gemma-vs-BGE token ratio** from usage metadata, and record the **rate of malformed `VERDICT:` lines** (no automatic retry on malformed output); report in `docs/llm-provider-evaluation.md`.
- **4.2 Conversations & Messages Schema (`phase-4/4.2-conversations-schema`):**
  - Alembic migration `0007`: `conversations` + `messages` (composite owner FKs, `citations` JSONB storing `document_id` + page + version, `updated_at` triggers) + CRUD endpoints & cross-user `404` tests.
- **4.3 Grounded Answering & Citation Validation (`phase-4/4.3-rag-answer`):**
  - Non-streaming `POST /api/v1/conversations/{id}/messages`: consent gate (`403 llm_consent_required`), existing `execute_search` (`top_k=5`, context cap `2,500` tokens), data-fenced prompt, verdict-line + `[cN]` parser, server-side citation validation storing `document_id` + page, read-time `"Source removed"` / `"Document updated"` handling, and privacy/injection/quota tests (`FakeLLMProvider`).
- **4.4 Answerability, Refusal & RAG Eval (`phase-4/4.4-rag-eval`):**
  - Refusal & verdict invariants (`ANSWERABLE` with no valid citations → `refused`/`malformed`; `UNANSWERABLE` with citations → dropped & logged) + resumable `app.eval.rag_eval`.
  - **DB write policy:** User lookup, active-title validation, and passage retrieval execute under `SET TRANSACTION READ ONLY`. The **only** permitted DB write is `llm_daily_usage` (via `reserve_daily_llm_call` / `record_daily_llm_tokens` / `release_daily_llm_call`) so per-user daily caps remain truthful; zero rows are written to `conversations` or `messages`.
  - **Safety & scoping:** Refuses to start (unless `--report-only`) without `--ids`/`--ids-file` or `--max-calls`. Defaults to `q`-set only (`--include-personal-r-set` required for `r`-set). Checks `llm_cloud_consent` before any cloud call (`--dry-run` with `FakeLLMProvider` is exempt).
  - **Phase 4 evaluation subset (20 IDs, sample/synthetic docs only — no novels or scanned samples):**
    `q01,q02,q05,q06,q07,q09,q11,q13,q15,q16,q18,q21,q24,q28,q36,q37,q38,q39,q40,q41`
  - **Resumable run & report commands (results stay outside the repo in `C:\mindvault-samples\eval\`; no real results committed):**
    ```powershell
    # Run / resume up to 15 calls per day (skips already-answered IDs on re-run):
    docker compose run --rm --no-deps -v C:\mindvault-samples\eval:/eval api `
      python -m app.eval.rag_eval `
        --questions /eval/questions.all.jsonl `
        --results /eval/rag_results.gemini-3-flash.jsonl `
        --ids q01,q02,q05,q06,q07,q09,q11,q13,q15,q16,q18,q21,q24,q28,q36,q37,q38,q39,q40,q41 `
        --max-calls 15

    # Print aggregate report + miss IDs from existing local results (no DB/LLM calls):
    docker compose run --rm --no-deps -v C:\mindvault-samples\eval:/eval api `
      python -m app.eval.rag_eval `
        --questions /eval/questions.all.jsonl `
        --results /eval/rag_results.gemini-3-flash.jsonl `
        --ids q01,q02,q05,q06,q07,q09,q11,q13,q15,q16,q18,q21,q24,q28,q36,q37,q38,q39,q40,q41 `
        --report-only
    ```
- **4.5 SSE Streaming & Multi-Turn Follow-Ups (`phase-4/4.5-streaming-followups`):**
  - `POST /api/v1/conversations/{id}/messages/stream` (`text/event-stream`, `X-Accel-Buffering: no`, verdict-first streaming + end-of-stream citation validation + disconnect cancellation), no-LLM-call follow-up retrieval (previous + current user question), bounded history window (`<= 600` tokens), a periodic/startup cleanup marking stale `status = 'streaming'` messages as `status = 'failed'`, and Next.js `:3000` SSE proxy verification.
- **4.6 Chat UI with Citation Links (`phase-4/4.6-chat-ui`):** *(Non-streaming; 4.5 streaming and 4.7 notes deferred)*
  - `/chat` page linked from main nav (`ProtectedShell`): responsive conversation sidebar (new, select, delete, auto-title from first question), single-in-flight-per-conversation message thread + composer, explicit Cloud AI consent dialog (`PATCH /api/v1/users/me` with free-tier/human-review disclosure + sidebar revoke toggle; enforced by API even with `FakeLLMProvider`), plain-text safe rendering (no `dangerouslySetInnerHTML`), clickable `[cN]` chips + Sources list linking to `/documents?doc=<id>&page=<N>` (`"document removed"` non-link for soft-deleted docs), calm refusal styling, plain-language error mapping (one retry on `llm_output_truncated` then `"try rephrasing"`), backend retry deduplication so retrying a failed turn leaves zero duplicate questions, `chat-errors.test.ts` unit tests, and Playwright E2E (`frontend/e2e/chat.spec.ts` using `FakeLLMProvider` in CI only).
- **4.7 Notes as Documents (`phase-4/4.7-notes`):**
  - Expand `documents.source_type` check constraint (`'file'`, `'note'`) via Alembic migration so a Note **is** a Document: supports versioning (`active_version`), chunking (`420` target / `64` overlap / `512` cap), ONNX embedding, and search/RAG retrieval out of the box.
  - `/api/v1/notes` CRUD + minimal Notes UI (create/edit/delete notes + `"Save answer as note"` action from `/chat`) + tests & Playwright E2E.
- **4.8 Phase 4 Closeout (`phase-4/4.8-closeout`):**
  - README Phase 4 section, `docs/phase-4-exit-checklist.md`, isolated fresh-clone verification, fresh-lockfile CI.

---

## 6. Risks & What We Will NOT Change

### Risks
1. **Free-tier quota asymmetry:** `20 RPD` on Gemini 3 Flash / 2.5 Flash-Lite vs `16K TPM` (`3–4 req/min`) on Gemma 4 31B; enforced via client-side RPM/TPM pacer + per-user daily cap.
2. **Model capability gaps:** Gemma 4 31B may lack native `system_instruction` or JSON mode; mitigated by 4.1's real-call spike and our JSON-free verdict-line streaming format.
3. **Indirect prompt injection:** Structural fencing + server-side citation validation + plain-text UI limit blast radius, though LLM-layer prompt injection cannot be eliminated with 100% certainty.
4. **Follow-up retrieval dilution:** Combining previous + current user questions without an LLM rewrite can dilute embeddings on abrupt topic switches.
5. **Small unanswerable set (`n = 10`):** Wide uncertainty on unanswerable refusal rate; false-refusal rate on answerable questions is the primary metric.
6. **SSE proxy buffering:** Next.js `rewrites()` may buffer SSE; verified explicitly in 4.5.
7. **External data egress:** Mitigated by per-user opt-in/revocable consent gate (`403 llm_consent_required`) and `q`-set-only eval default.

### Limitations & Known Gaps (Phase 4 Closeout)
1. **Single-turn follow-up retrieval:** Retrieval embeds only the current question; pronoun-only follow-ups may retrieve poorly until Milestone 4.5 adds multi-turn context.
2. **Free-tier quotas & preview model:** `gemini-3-flash-preview` is a preview model with ~20 requests/day on the free tier (`MINDVAULT_LLM_USER_DAILY_LIMIT=15` recommended).
3. **Small evaluation `n`:** The 20-ID Phase 4 subset (with small unanswerable `n`) produces wide Wilson 95% CIs; results are directional.
4. **Deferred features:** SSE streaming (4.5) and Notes as Documents (4.7) are deferred and not built.
5. **Chunk-boundary misses (Phase 3):** Some retrieval misses occur when an answer spans adjacent chunks.
6. **Similarity scores cannot flag unanswerables:** Phase 3 evaluation showed cosine similarity AUROC ~0.63–0.67 on unanswerables; refusal relies on model `VERDICT:` + citation-presence invariants.

### Roadmap (Not Built Yet)
- **Milestone 4.5 (Deferred):** SSE streaming, multi-turn follow-up retrieval, stale `streaming` cleanup.
- **Milestone 4.7 (Deferred):** Notes as Documents (`source_type='note'`, Notes CRUD + UI).
- **Phase 5 (Reduced Scope — 5.1 Done, NOT ADOPTED):** Optional neighbour-chunk context expansion (`MINDVAULT_RAG_NEIGHBOUR_CHUNKS=false` default) evaluated offline in a 4-arm comparison (`docs/phase-5-results.md`); not adopted because paired 95% CI vs baseline included zero. Neo4j knowledge graph and reranker are **not built**.
- **Phase 6 (Reduced Scope — 6.1 Done):** Small LangGraph agent (`app.agent.graph`, `docs/phase-6-results.md`) exposed via `mode="agent"` on `POST /api/v1/conversations/{id}/messages` (`router -> retrieve -> answer -> verify -> <=1 deterministic rewrite retry -> finalize`, max 2 LLM calls, `BoundedInMemorySaver` in-memory checkpointing, privacy-safe counters). LLM tool-calling, external integrations, write actions, durable Postgres checkpointing, and new UI are **not built**.
- **Phase 7 (Reduced Scope — 7.1 Done):** Read-only MCP server over stdio (`app.mcp.server`, `docs/mcp-server.md`) exposing `list_documents`, `search_documents`, and `ask_documents` with `--user-email` scoping and mandatory `--acknowledge-client-egress`. Write tools and external integrations (GitHub/Notion/web) are **not built**.
- **Phase 8 (Not Built):** Production deployment packaging.

### What We Will NOT Change in Phase 4
- **Retrieval & ranking:** `POST /api/v1/search`, `PgVectorStore`, HNSW parameters, and vector-only retrieval stay unchanged (no hybrid RRF, no reranker).
- **Embeddings & chunking:** `BAAI/bge-small-en-v1.5` ONNX weights, existing chunking parameters (**target `420` tokens, overlap `64` tokens, hard cap `512` tokens**), `chunk_embeddings`, and backfill stay unchanged.
- **No silent model fallback:** Explicit config only.
- **No Phase 5+ scope:** No Neo4j knowledge graph, no LangGraph agent, and no MCP server.
