# Phase 1 Exit Checklist

This checklist records completion evidence for MindVault AI Phase 1 (Milestones `1.1`–`1.6`).
Checks rerun on `phase-1/1.6-ci` are listed separately from earlier milestone verification evidence.

## 1. Checks Rerun Now (2026-12-05, branch `phase-1/1.6-ci`)

| Check | Status | Evidence |
|---|---|---|
| Backend formatting (`ruff format --check .`) | Passed | `56 files already formatted` |
| Backend linting (`ruff check .`) | Passed | `All checks passed!` |
| Backend strict typing (`mypy`) | Passed | `Success: no issues found in 54 source files` |
| Migration/model parity (`alembic check`) | Passed | `No new upgrade operations detected.` |
| Backend test suite (`pytest -v` against real `mindvault_test`) | Passed | `45 passed` (0 warnings) |
| Two-user cross-tenant isolation (DB + API + UI) | Passed | DB composite FK: `test_collection_documents_composite_fk_enforces_same_owner` (`IntegrityError` on cross-owner link); Document routes (`GET`/`PATCH`/`DELETE`/`download` → `404`): `test_cursor_pagination_and_cross_user_404_isolation`; Collection & membership routes (`GET`/`PATCH`/`DELETE`/`POST`/`GET /documents` → `404`): `test_collection_crud_membership_pagination_and_404_isolation`; UI two-user isolated contexts + cross-tab user switch: Playwright E2E `full two-user flow` & `switching users in one tab` |
| Frontend lint (`npm run lint`) | Passed | `eslint` exited `0` |
| Frontend type check (`npm run typecheck`) | Passed | `tsc --noEmit` exited `0` |
| Frontend production build (`npm run build`) | Passed | `next build` exited `0`; all 5 routes (`/`, `/login`, `/register`, `/documents`, `/collections`) compiled as static shells (`cacheComponents: true`) |
| GitHub Actions CI on real PR (`phase-1/1.6-ci` → `main`) | Passed | [PR #1](https://github.com/Nayan-yed/MindVault/pull/1) — [CI run 47487901510](https://github.com/Nayan-yed/MindVault/actions/runs/47487901510): `Backend` (`36s`), `Frontend` (`27s`), `E2E` (`1m40s`) all passed |
| Fresh-clone README walkthrough (separate Compose project) | Passed | Fresh clone of `origin/phase-1/1.6-ci` (`-p mindvault-fresh-16`, `.env` created from `.env.example` + generated `MINDVAULT_JWT_SECRET`): `postgres`, `api`, `web` healthy; `migrate` exited `0`; `/api/v1/health/live` & `/ready` returned `200` on `:8000` & `:3000`; `POST /api/v1/auth/register` → `201` and `POST /api/v1/documents` → `201` (`sha256_match: true`, `status: uploaded`) via `:3000` |

## 2. Earlier Milestone Evidence (Historical Runs with Date & Commit)

| Milestone | Requirement | Date | Commit | Recorded Evidence |
|---|---|---|---|---|
| 1.1 Scaffold | Health routes direct & via `:3000` proxy, `/ready` `503` when Postgres stopped, JSON logs with `request_id` | 2026-12-04 | `d7a2f88` | Direct & proxied `/live` & `/ready` returned `200`; stopping `postgres` returned `503` on `/ready` while `/live` stayed `200`; fresh-clone `-p mindvault-verify` had `postgres`, `api`, `web` healthy and `migrate` exited `0` |
| 1.2 Schema | `pgvector` extension, `upgrade` → `downgrade` → `upgrade`, `updated_at` triggers, composite owner FKs, `_test` guard | 2026-12-04 | `72715b6` | `alembic upgrade head` → `downgrade base` → `upgrade head` → `alembic check` passed; Compose `migrate` exited `0`; `test_schema.py` (9 tests) passed |
| 1.3 Auth | User-row `FOR UPDATE` lock mutation test, 20x concurrency stress run, `:3000` auth flow, blank `.env.example` secret check | 2026-12-04 | `e93d50b` | Removing `.with_for_update()` failed `test_concurrent_old_token_replay_vs_current_token_refresh`; restoring passed `20/20` runs; `docker compose --env-file .env.example config` failed with exit `1`; `:3000` `register -> me -> refresh -> logout` succeeded with `HttpOnly; SameSite=lax` cookies |
| 1.4 Documents | Delete/add-to-collection row lock mutation test, `:3000` 20 MB / >25 MB / >30 MB uploads, container restart persistence | 2026-12-04 | `f604699` | Removing `.with_for_update()` failed `test_concurrent_delete_and_add_to_collection_cannot_link_deleted_doc`; 20 MB upload failed (`500`, 10 MB default) before `proxyClientMaxBodySize: "30mb"` and succeeded (`201`, exact SHA-256 match before & after `docker compose restart api`) after; >25 MB returned `413`; >30 MB aborted by proxy with 0 truncated/oversized files stored |
| 1.5 Minimal UI | Two-tab refresh Web Lock mutation test, 6 Playwright E2E tests, 1920px & 375px long-title overflow checks | 2026-12-05 | `eac6e7f` | Disabling `navigator.locks` failed `two tabs refreshing` (`Expected: 1, Received: 2`); restoring passed all 6 Playwright E2E tests (`26.2s`) against separate `mindvault-e2e` Compose project |

## 3. Licence & Phase 2 Readiness

- **Repository licence:** Apache License 2.0 ([LICENSE](../LICENSE)).
- **PDF extraction for Phase 2:** PyMuPDF (`fitz`, AGPL-3.0 / commercial) is **excluded**. Phase 2 will benchmark permissively licensed PDF extractors (`pypdfium2`, `pypdf`, `pdfplumber`/`pdfminer.six`) on sample files before selecting one.
