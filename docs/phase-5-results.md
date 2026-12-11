# Phase 5 — Neighbour-Chunk Context Evaluation Results

**Verdict: `NOT ADOPTED`** — `MINDVAULT_RAG_NEIGHBOUR_CHUNKS` remains `false` and `MINDVAULT_RAG_TOP_K` remains `5` by default.

---

## 1. Setup & Pre-Registered Adoption Rule

- **Runner:** `backend/app/eval/neighbour_eval.py` (`SET TRANSACTION READ ONLY`, zero LLM calls, idle worker)
- **Dataset:** 70 total questions (`questions.all.jsonl` + `questions.real.draft.jsonl` outside the repo), **`n = 60` answerable** (`35` `q`-set + `25` `r`-set)
- **Context cap:** `2,500` tokens across all four arms (core hits reserved first in rank order; remaining budget allocated to `chunk_index ±1` neighbours merged via exact `char_start`/`char_end` offsets without duplicating the 64-token overlap)
- **Latency protocol:** `3` warm-up queries (discarded) + `3` timed repeats per question (`n = 180` latency samples per arm)
- **Pre-registered adoption rule (stated before running):** Adopt a neighbour arm (B or C) **only if**:
  1. Its `context-hit` beats Arm A **and** the paired 95% bootstrap CI (`2,000` resamples, seed `42`) for `(Arm - Arm A)` **excludes zero** (`ci_low > 0`), **AND**
  2. It is **not worse than Arm D** at equal tokens (`context-hit(Arm) >= context-hit(D)`), **AND**
  3. Its end-to-end `p95` latency stays within **`+25%`** of Arm A `p95` (`<= 79.42 ms`).

---

## 2. Four-Arm Comparison (`n = 60` Answerable, `2,500`-Token Cap)

| Arm | Config | Context-Hit (95% CI) | `q`-set (`n=35`) | `r`-set (`n=25`) | Mean Tokens (p50) | Mean Passages | Latency p50 / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| **A** | `plain_top5` (baseline) | `0.8667` `[0.7833, 0.9500]` | `0.8286` | `0.9200` | `2,000.2` (`2,006.0`) | `5.0` | `28.82` / `63.54` |
| **B** | `top5_neighbours` | `0.8667` `[0.7833, 0.9500]` | `0.8286` | `0.9200` | `2,333.5` (`2,378.0`) | `5.0` | `29.71` / `49.83` |
| **C** | `top3_neighbours` | `0.9000` `[0.8167, 0.9667]` | `0.8571` | `0.9600` | `2,102.6` (`2,218.5`) | `3.0` | `33.90` / `55.58` |
| **D** | `plain_top5_token_matched` (`k=5`*) | `0.8667` `[0.7833, 0.9500]` | `0.8286` | `0.9200` | `2,000.2` (`2,006.0`) | `5.0` | `26.84` / `38.90` |

*\*Arm D token sweep (`k = 1..10`, mean tokens under `2,500`-token cap): `k=1: 396.8`, `k=2: 794.1`, `k=3: 1186.1`, `k=4: 1589.4`, `k=5: 2000.2`, `k=6: 2230.4`, `k=7: 2258.5`, `k=8: 2263.0`, `k=9: 2264.4`, `k=10: 2264.4`. `k=5` (`2,000.2`) was closest to Arm C's `2,102.6` tokens (`|Δ| = 102.4` vs `127.8` for `k=6`).*

---

## 3. Paired Bootstrap & Adoption Checks

| Arm | Δ vs Arm A (95% CI) | Beats A & CI > 0? | Δ vs Arm D (95% CI) | Not worse than D? | p95 ≤ 79.42 ms? | Verdict |
|---|---:|:---:|---:|:---:|:---:|---|
| **B** (`top5_neighbours`) | `+0.0000` `[0.0000, 0.0000]` | **No** | `+0.0000` `[0.0000, 0.0000]` | Yes | Yes (`49.83 ms`) | **NOT ADOPTED** |
| **C** (`top3_neighbours`) | `+0.0333` `[-0.0333, +0.1000]` | **No** | `+0.0333` `[-0.0333, +0.1000]` | Yes | Yes (`55.58 ms`) | **NOT ADOPTED** |

### Why Neither Arm Was Adopted

1. **Arm B (`top5_neighbours`):** Five plain chunks already consume `2,000.2` of the `2,500`-token budget, leaving room for at most ~1 neighbour. That added `+333` tokens on average without changing a single context-hit (`52/60` vs `52/60`).
2. **Arm C (`top3_neighbours`):** Trading ranks 4–5 for `±1` neighbours around ranks 1–3 raised the point estimate by `+0.0333` (`54/60` vs `52/60`), but the paired 95% bootstrap CI `[-0.0333, +0.1000]` crosses zero — some boundary-split questions gained a hit while others lost a hit previously found at rank 4 or 5.

---

## 4. Citation Page-Range Widening (Reported Separately — Not Comparable to Plain)

Attaching `±1` neighbours widens each passage's `(page_start, page_end)` span, so citation page-overlap metrics on neighbour arms are **not directly comparable** to plain single-chunk hits:

| Arm | Type | Mean Citation Page Span (pages / passage) |
|---|---|---:|
| **A** (`plain_top5`) | Plain | `1.38` |
| **D** (`plain_top5_token_matched`) | Plain | `1.38` |
| **B** (`top5_neighbours`) | Neighbour-expanded | `1.55` |
| **C** (`top3_neighbours`) | Neighbour-expanded | `2.15` |

---

## 5. Decision

Keep `MINDVAULT_RAG_NEIGHBOUR_CHUNKS=false` and `MINDVAULT_RAG_TOP_K=5` as defaults. The feature remains available behind the explicit env flag for future experiments on a larger question set (`100+` questions).
