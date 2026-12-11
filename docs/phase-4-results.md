# Phase 4 — RAG Evaluation Results (Template)

> **Status:** Partial / pending. The tables below are intentionally left as explicit `TODO` placeholders to be filled from the author's local resumable evaluation run. **No numbers are invented, estimated, or extrapolated.**

---

## 1. Evaluation Setup

- **Runner:** `backend/app/eval/rag_eval.py` (`python -m app.eval.rag_eval`)
- **DB Write Discipline:** User lookup, active document title validation, and passage retrieval execute under `SET TRANSACTION READ ONLY`. The **only** permitted DB write is `llm_daily_usage` (via `reserve_daily_llm_call` / `record_daily_llm_tokens` / `release_daily_llm_call`) so per-user daily caps stay truthful; zero rows are written to `conversations` or `messages`.
- **Consent Gate:** Requires `users.settings["llm_cloud_consent"] == true` before any cloud LLM call (`--dry-run` with `FakeLLMProvider` is exempt).
- **Privacy:** Question files and per-question results JSONL stay outside the repo (`C:\mindvault-samples\eval\`). Neither the results file nor committed reports contain question text, document titles, chunk text, or model answers.
- **Model Isolation:** Results are strictly per `(model_id, thinking_level, thinking_budget)`. Never combine rows from different models in one table.

### Model Configuration

| Field | Value |
|---|---|
| `model_id` | `gemini-3-flash-preview` |
| `MINDVAULT_LLM_THINKING_LEVEL` | `LOW` |
| `MINDVAULT_LLM_THINKING_BUDGET` | *(unset)* |
| `MINDVAULT_LLM_THINKING_TOKEN_RESERVE` | `1536` (`effective maxOutputTokens = 2136`) |
| `MINDVAULT_LLM_USER_DAILY_LIMIT` | `15` |
| Retrieval | `execute_search` (`mode="vector"`, `top_k=5`, context cap `2,500` tokens) |
| Run dates (UTC) | `TODO` |

---

## 2. Fixed 20-ID Evaluation Subset (Sample / Synthetic Docs Only)

All 20 IDs come from the `q`-set (sample/synthetic documents only; no personal `r`-set documents, novels, or scanned PDFs):

```text
q01,q02,q05,q06,q07,q09,q11,q13,q15,q16,q18,q21,q24,q28,q36,q37,q38,q39,q40,q41
```

### Run / Resume / Report Commands

```powershell
# Run or resume (stops cleanly at --max-calls 15 or per-user daily limit; skips completed IDs):
docker compose run --rm --no-deps -v C:\mindvault-samples\eval:/eval api `
  python -m app.eval.rag_eval `
    --questions /eval/questions.all.jsonl `
    --results /eval/rag_results.gemini-3-flash.jsonl `
    --ids q01,q02,q05,q06,q07,q09,q11,q13,q15,q16,q18,q21,q24,q28,q36,q37,q38,q39,q40,q41 `
    --max-calls 15

# Print aggregate metrics and miss IDs from existing local results (no DB/LLM calls):
docker compose run --rm --no-deps -v C:\mindvault-samples\eval:/eval api `
  python -m app.eval.rag_eval `
    --questions /eval/questions.all.jsonl `
    --results /eval/rag_results.gemini-3-flash.jsonl `
    --ids q01,q02,q05,q06,q07,q09,q11,q13,q15,q16,q18,q21,q24,q28,q36,q37,q38,q39,q40,q41 `
    --report-only
```

---

## 3. Metric Definitions

All proportions report exact `k / n`, percentage, and **Wilson 95% confidence interval**:

- **False-refusal rate (PRIMARY, answerable questions):** Fraction of answerable questions where the system returned `refused` (`VERDICT: UNANSWERABLE`) or `zero_context`.
- **Unusable-answer rate (answerable questions):** Fraction of answerable questions ending in `malformed` (invalid `VERDICT:` or `ANSWERABLE` with 0 valid citations) or `truncated` (`finishReason == MAX_TOKENS`).
- **Combined no-usable-answer rate (answerable questions):** `(false_refusal + unusable) / n_answerable`.
- **Citation correctness (answered answerable questions):** Fraction of `complete` answers whose server-validated citations include at least one citation matching an expected `(document, overlapping page range)`.
- **False-answer rate (unanswerable questions):** Fraction of unanswerable questions where the system returned `complete` instead of refusing. *(Small `n`; interpret Wilson CI cautiously.)*
- **Citation marker validity:** Fraction of raw `[cN]` markers emitted by the model that refer to an actual retrieved passage (plus per-answer all-valid rate).
- **Tokens & latency:** Median (`p50`) `prompt_tokens`, `completion_tokens`, `thinking_tokens`, and `latency_ms` (`p50` / `p95`).

---

## 4. Results (`gemini-3-flash-preview`, `thinking_level=LOW`)

> **TODO:** Fill every row below from `--report-only` output after completing the local run. State exact `n_answered` and `n_remaining`.

- **Progress:** `TODO` answered / `20` total (`TODO` remaining)
- **Dates (UTC):** `TODO`

| Metric | `k / n` | Rate (%) | Wilson 95% CI |
|---|---:|---:|---:|
| Answerable — False refusal **(PRIMARY)** | `TODO` | `TODO` | `TODO` |
| Answerable — Unusable (`malformed` + `truncated`) | `TODO` | `TODO` | `TODO` |
| Answerable — Combined no usable answer | `TODO` | `TODO` | `TODO` |
| Answerable — Citation correctness (among answered) | `TODO` | `TODO` | `TODO` |
| Unanswerable — False answer rate *(small n)* | `TODO` | `TODO` | `TODO` |
| Citation marker validity (all emitted markers) | `TODO` | `TODO` | `TODO` |
| Answers with all citations valid | `TODO` | `TODO` | `TODO` |

| Counts / Tokens / Latency | Value |
|---|---:|
| Truncated count (`MAX_TOKENS`) | `TODO` |
| Malformed count | `TODO` |
| Prompt tokens (`p50`) | `TODO` |
| Completion tokens (`p50`) | `TODO` |
| Thinking tokens (`p50`) | `TODO` |
| Latency (`p50` / `p95`, ms) | `TODO` |

### Miss IDs (No Question or Answer Text)

| Category | Question IDs |
|---|---|
| `false_refusal` | `TODO` |
| `false_answer` | `TODO` |
| `wrong_citation` | `TODO` |
| `unusable` (`malformed` / `truncated`) | `TODO` |
