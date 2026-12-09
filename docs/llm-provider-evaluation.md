# Phase 4.1 LLM Provider Evaluation & Real-Call Spike

**Date:** 2026-12-09  
**Branch:** `phase-4/4.1-llm-provider`  
**Endpoint:** Google Gemini API (`https://generativelanguage.googleapis.com/v1beta`)  
**Key handling:** Read from `GEMINI_API_KEY` environment variable, sent exclusively in the `x-goog-api-key` header, never printed or logged.

---

## 1. Available Models Listed (`GET /v1beta/models`)

`GET /v1beta/models?pageSize=100` returned **50** models advertising `generateContent`, including the candidate models matching AI Studio's free tier:

- `gemini-3-flash-preview`
- `gemini-2.5-flash-lite`
- `gemma-4-31b-it` (also `gemma-4-26b-a4b-it`)
- Additional listed IDs (no free-tier quota shown in AI Studio): `gemini-3.1-pro-preview`, `gemini-3.1-flash-lite`, `gemini-3.1-flash-lite-preview`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`.

---

## 2. Real-Call Spike Results (Tiny Synthetic Prompts)

Prompts tested (purely synthetic, no user documents):
- **Call A (`sys_verdict_ans`):** `system_instruction` enforcing `VERDICT: ANSWERABLE|UNANSWERABLE` + `[c1]` citation on a 1-sentence passage about water's boiling point (`123` BGE tokens across system + user text).
- **Call B (`sys_verdict_unans`):** Same `system_instruction` + passage, asking for Europa's surface gravity (unanswerable).
- **Call C (`json_mode`):** `response_mime_type="application/json"` with `max_output_tokens=100`.
- **Malformed handling:** No automatic retry on malformed `VERDICT:` lines.

| Candidate Model ID | `system_instruction` | `VERDICT:` Malformed Rate | Call A (Answerable) | Call B (Unanswerable) | Call C (`application/json`) | Prompt Token Ratio vs BGE (`123` BGE tok) |
| :--- | :---: | :---: | :--- | :--- | :--- | :---: |
| **`gemini-3-flash-preview`** | **Supported** | **0 / 2 (anecdotal)** | `200 OK` · `ANSWERABLE`, cites `["c1"]` · `prompt=128`, `completion=25`, `total=231` · `2,942 ms` | `200 OK` · `UNANSWERABLE`, cites `[]` · `prompt=129`, `completion=26`, `total=232` · `3,484 ms` | `200 OK`, **`valid_json=false`** (`prompt=31`, `completion=0`, `total=128`, `11,408 ms` — see note below) | **`1.041`** (`128 / 123`) |
| **`gemini-2.5-flash-lite`** | Failed (`404` / net) | Unmeasured | Network error | `HTTP 404` | `HTTP 404` | Unmeasured |
| **`gemma-4-31b-it`** | Failed (`503` / net) | Unmeasured | `HTTP 503` / timeout (2 attempts) | `HTTP 503` / timeout (2 attempts) | `HTTP 503` / timeout (2 attempts) | Unmeasured (upstream 503) |

---

## 3. Key Findings & Impact on Phase 4

1. **`gemini-3-flash-preview` supports `system_instruction` and followed the `VERDICT:` + `[c1]` format on both calls (0/2 malformed — anecdotal only at `n = 2`, not a reliable rate estimate):**
   - Correctly answered with `[c1]` on Call A and refused (`UNANSWERABLE`, `[]`) on Call B without any retries.
   - Prompt tokenization closely tracks MindVault's BGE tokenizer (**ratio `1.041`** on the synthetic prompt: `128` Gemini prompt tokens vs `123` BGE tokens).
2. **Hidden thinking tokens matter for `max_output_tokens`, truncation, and TPM pacing:**
   - On `gemini-3-flash-preview`, `totalTokenCount` exceeded `promptTokenCount + candidatesTokenCount` by ~`77–97` tokens per call (`231 - 128 - 25 = 78` on Call A; `232 - 129 - 26 = 77` on Call B; `128 - 31 - 0 = 97` on Call C).
   - On Call C (`max_output_tokens=100` with `response_mime_type="application/json"`), thinking tokens exhausted the `100`-token output cap before any JSON text was emitted (`completion=0`, `valid_json=false`).
   - **Hardening applied:**
     - `finishReason == "MAX_TOKENS"` is mapped to `LLMOutputTruncatedError` (`502`, `code="llm_output_truncated"`) on both `generate()` and `stream()` so truncated answers are never presented as complete.
     - `thinkingConfig` is exposed via mutually exclusive config settings (`MINDVAULT_LLM_THINKING_LEVEL` for Gemini 3 Flash `MINIMAL|LOW|MEDIUM|HIGH`, or `MINDVAULT_LLM_THINKING_BUDGET` for Gemini 2.5), plus `MINDVAULT_LLM_THINKING_TOKEN_RESERVE` (default `256`) added to TPM pacing estimates.
     - `thinking_tokens` (`usageMetadata.thoughtsTokenCount`, with fallback `total - prompt - completion`) is recorded in `LLMResponse` and structured usage logs (counts only).
3. **Free-tier availability is noisy (`503` on `gemma-4-31b-it`, `404` on `gemini-2.5-flash-lite`):**
   - **`gemma-4-31b-it` must be re-probed at another time:** it was listed in `/v1beta/models` but returned `HTTP 503` / connection timeouts during this spike window, so Gemma-vs-BGE token ratio, `system_instruction`/JSON support, and Gemma `VERDICT:` malformed rate remain **unmeasured** (no numbers were invented; no additional Gemini daily quota was spent).
   - `gemini-2.5-flash-lite` returned `HTTP 404` on `:generateContent` despite appearing in `/v1beta/models`.
   - `GeminiProvider.generate()` applies bounded retries (`max_retries=2`, exponential backoff with jitter) for transient `502`/`503`/`504` and network timeouts only (never retrying `429`, never retrying streaming calls, logging `attempts` as a count only).
