# Phase 6.1 Results — Small LangGraph Agent over RAG (Reduced Scope)

## 1. Architecture & Scope Summary

Phase 6.1 adds a small, quota-safe LangGraph `StateGraph` (`backend/app/agent/graph.py`) exposed via an optional `mode: "rag" | "agent"` parameter (default `"rag"`) on the existing `POST /api/v1/conversations/{id}/messages` endpoint, plus `-Mode rag|agent` on `backend/scripts/rag_smoke.ps1`.

- **Dependency & licence:** `langgraph==1.3.2` pinned in `backend/pyproject.toml` and `backend/uv.lock` (**MIT**; transitive `langgraph-checkpoint==4.3.2`, `langgraph-prebuilt==1.1.3`, `langgraph-sdk==0.4.16`, and `langchain-core==1.9.4` are all **MIT**).
- **Free-tier call ceiling:** At most **2 LLM calls per question** (normally 1; 0 on deterministic refusal or `question_too_long`). The retry limit (`MAX_AGENT_RETRIES = 1`) is enforced in graph state (`retry_count >= 1` routes unconditionally to `finalize`), never by prompt.
- **Deterministic router:** The `router` node is a **deterministic gate with three outcomes** (`no_documents`, `question_too_long`, `needs_retrieval`) and uses **0 LLM calls**. Therefore, "routing measured" below means **counts per deterministic outcome**, not an LLM classifier accuracy score.
- **Untuned weak-retrieval heuristic:** On a clean `UNANSWERABLE` refusal, `verify` checks `top_score < 0.55` or `passage_count < 2`. Phase 3 evaluation showed cosine similarity scores cannot separate unanswerable questions (AUROC ~0.63–0.67). Accordingly, `0.55` is an **untuned heuristic** that only triggers at most one deterministic query-rewrite retry (skipped if the rewrite is a no-op). We record how often it fires (`weak_retrieval_heuristic_fired`) and how often the retry recovers (`weak_retrieval_retry_recovered`); we do **not** tune this threshold.
- **Checkpointing (in-memory only):** Uses `BoundedInMemorySaver` (subclass of LangGraph's `InMemorySaver`) rather than PostgreSQL tables so `alembic check` remains drift-free with zero schema collisions. Completed runs call `adelete_thread(thread_id)` immediately after `finalize`, and active threads are LRU-bounded (`max_threads=256`) so memory never grows unbounded across conversations. Durable cross-restart checkpointing is **not built**.
- **Auth, consent, quota, and privacy parity:** Reuses the exact same cookie auth, Origin/CSRF protection, conversation ownership (`404` on other users), `llm_cloud_consent` check (`403 llm_consent_required`, enforced even with `FakeLLMProvider`), `llm_daily_usage` reserve/record/release per LLM call, and privacy-safe logging (counts/outcomes only; zero question, answer, or chunk text).

---

## 2. Deterministic Test-Suite Measurements (`FakeLLMProvider` Only)

All counts below come directly from `backend/tests/test_agent_graph.py` (`5 passed`, zero real Gemini calls). No numbers are extrapolated.

| Test Scenario | Runs | Router Outcome(s) | LLM Calls (Max/Run) | Verify / Retry Outcome | Heuristic Fired / Recovered |
| --- | ---: | --- | ---: | --- | ---: |
| `test_agent_deterministic_router_outcomes_and_metrics` | 3 | `no_documents`: 1, `question_too_long`: 1, `needs_retrieval`: 1 | 1 total (max 1) | 0 retries; 1 `complete`, 1 `refused`, 1 `failed` | 0 / 0 |
| `test_agent_hard_retry_limit_and_verify_recovery_paths` (A: perpetual malformed) | 1 | `needs_retrieval`: 1 | 2 (max 2) | Hard cap enforced: 1 retry, stopped at `malformed` | 0 / 0 |
| `test_agent_hard_retry_limit_and_verify_recovery_paths` (B: fabricated `[c99]` -> `[c1]`) | 1 | `needs_retrieval`: 1 | 2 (max 2) | `verify_failed` -> 1 retry -> recovered (`complete`) | 0 / 0 |
| `test_agent_hard_retry_limit_and_verify_recovery_paths` (C: truncated -> `[c1]`) | 1 | `needs_retrieval`: 1 | 2 (max 2) | `verify_failed` -> 1 retry -> recovered (`complete`) | 0 / 0 |
| `test_agent_hard_retry_limit_and_verify_recovery_paths` (D: weak-retrieval refusal) | 1 | `needs_retrieval`: 1 | 2 (max 2) | `weak_retrieval_refusal` -> 1 retry -> recovered (`complete`) | 1 / 1 |
| `test_agent_hard_retry_limit_and_verify_recovery_paths` (E: no-op rewrite on weak refusal) | 1 | `needs_retrieval`: 1 | 1 (max 1) | Rewrite unchanged -> skipped 2nd LLM call (`refused`) | 0 / 0 |
| `test_agent_checkpoint_resume_and_bounded_memory` (interrupt & resume) | 1 | `needs_retrieval`: 1 | 1 (max 1) | Interrupted before `verify`, resumed from `InMemorySaver` without re-running `answer` | 0 / 0 |
| `test_agent_checkpoint_resume_and_bounded_memory` (bounded cleanup) | 42 | `needs_retrieval`: 42 | 42 (max 1) | 30 normal runs -> `0` threads/writes/blobs retained; 12 uncleaned runs -> LRU capped at `<= 4` | 0 / 0 |
| `test_agent_http_consent_quota_ownership_and_privacy_logs` | 2 | `no_documents`: 1, `needs_retrieval`: 1 | 1 (max 1) | `403 llm_consent_required`, `404` cross-user, `429 llm_user_daily_limit_reached`, 1-slot cap respected, zero text in logs/metrics | 0 / 0 |

---

## 3. Optional Live Smoke Run (`<= 5` Questions — Pending Author Run)

No live Gemini calls were made during implementation or CI. To run up to 5 live questions locally through the agent:

```powershell
.\backend\scripts\rag_smoke.ps1 -Mode agent "Your question here"
```

| Field | Value |
| --- | --- |
| Model / Thinking Level | TODO (filled from author's local run) |
| Questions Run (`n <= 5`) | TODO |
| Router Outcomes (`no_documents` / `question_too_long` / `needs_retrieval`) | TODO |
| Final Outcomes (`complete` / `refused` / `truncated` / `malformed` / `failed`) | TODO |
| Retries Triggered (`verify_failed` / `weak_retrieval_refusal`) & Recovered | TODO |
| Total LLM Calls (`<= 2 * n`) | TODO |

---

## 4. What Is NOT Built

- **No LLM tool-calling / ReAct loop:** The LLM never chooses or invokes tools; routing, retrieval, query rewriting, and verification are deterministic Python nodes.
- **No external integrations or write actions:** No web search, GitHub, Notion, or mutating/write tools.
- **No durable PostgreSQL checkpointer:** Checkpoints live in memory (`BoundedInMemorySaver`) and are cleared after `finalize` (not persisted across API restarts).
- **No streaming or new frontend UI:** Default `/chat` continues using `mode="rag"`; SSE streaming remains deferred (Milestone 4.5).
- **No retrieval or embedding changes:** Uses the existing `retrieve_passages` / `execute_search` vector pipeline unchanged.
