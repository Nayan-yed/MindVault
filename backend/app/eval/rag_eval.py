"""Resumable, consent-gated, quota-aware RAG evaluation runner (Phase 4.4).

Usage inside the API container (external eval folder mounted; no credentials on CLI):
    docker compose run --rm --no-deps -v C:\\mindvault-samples\\eval:/eval api \\
        python -m app.eval.rag_eval \\
            --questions /eval/questions.all.jsonl \\
            --results /eval/rag_results.gemini-3-flash.jsonl \\
            --ids q01,q02,q05,q06,q07,q09,q11,q13,q15,q16,q18,q21,q24,q28,q36,q37,q38,q39,q40,q41 \\
            --max-calls 15

Design invariants:
* Refuses to start (unless ``--report-only``) when neither ``--ids``/``--ids-file``
  nor ``--max-calls`` is specified, preventing accidental multi-day quota burn.
* Defaults to the ``q``-set (sample/synthetic docs) only. Personal ``r``-set questions
  require ``--include-personal-r-set`` explicitly.
* Checks ``users.settings["llm_cloud_consent"]`` before sending any question to a cloud
  provider (``--dry-run`` with ``FakeLLMProvider`` is exempt).
* DB write discipline: user lookup, title validation, and passage retrieval execute
  under ``SET TRANSACTION READ ONLY``. The ONLY permitted DB write is ``llm_daily_usage``
  via ``reserve_daily_llm_call`` / ``record_daily_llm_tokens`` / ``release_daily_llm_call``
  so per-user daily caps stay truthful; no conversations or messages are ever written.
* Resumable across days: appends one privacy-safe JSONL row per processed question to
  ``--results`` (never stores question text, chunk text, or answer text), skips already
  answered IDs on re-run, and refuses to mix different models/thinking configs in one file.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.adapters.llm import (
    FakeLLMProvider,
    LLMDailyQuotaExhaustedError,
    LLMMessage,
    LLMOutputTruncatedError,
    LLMProvider,
    LLMRequest,
    LLMUserDailyLimitError,
    RateLimitPacer,
    create_llm_provider,
    record_daily_llm_tokens,
    release_daily_llm_call,
    require_llm_consent,
    reserve_daily_llm_call,
)
from app.adapters.vector_store import PgVectorStore
from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.db.session import create_engine, create_session_factory
from app.eval.search_eval import (
    EvalQuestion,
    ExpectedTarget,
    _percentile,
    load_questions,
    validate_expected_titles,
)
from app.models.document import Document
from app.models.user import User
from app.services.rag_service import (
    RAG_MAX_OUTPUT_TOKENS,
    RetrievedPassage,
    build_rag_prompt,
    resolve_grounded_reply,
    retrieve_passages,
)

_WILSON_Z_95 = 1.959963984540054


@dataclass(frozen=True)
class RateMetric:
    k: int
    n: int
    rate: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class RagEvalRecord:
    """One privacy-safe JSONL row in ``--results`` (zero question/answer/chunk text)."""

    id: str
    prefix: str
    answerable: bool
    model_id: str
    thinking_level: str | None
    thinking_budget: int | None
    date_utc: str
    outcome: str  # "complete" | "refused" | "zero_context" | "truncated" | "malformed"
    verdict: str | None  # "answerable" | "unanswerable" | "malformed" | None
    retrieved_count: int
    raw_citation_count: int
    valid_citation_count: int
    all_citations_valid: bool | None
    citation_correct: bool | None
    citations: tuple[dict[str, object], ...]
    prompt_tokens: int
    completion_tokens: int
    thinking_tokens: int
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prefix": self.prefix,
            "answerable": self.answerable,
            "model_id": self.model_id,
            "thinking_level": self.thinking_level,
            "thinking_budget": self.thinking_budget,
            "date_utc": self.date_utc,
            "outcome": self.outcome,
            "verdict": self.verdict,
            "retrieved_count": self.retrieved_count,
            "raw_citation_count": self.raw_citation_count,
            "valid_citation_count": self.valid_citation_count,
            "all_citations_valid": self.all_citations_valid,
            "citation_correct": self.citation_correct,
            "citations": list(self.citations),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "thinking_tokens": self.thinking_tokens,
            "latency_ms": self.latency_ms,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RagEvalRecord:
        return cls(
            id=str(raw["id"]),
            prefix=str(raw["prefix"]),
            answerable=bool(raw["answerable"]),
            model_id=str(raw["model_id"]),
            thinking_level=(
                str(raw["thinking_level"]) if raw.get("thinking_level") is not None else None
            ),
            thinking_budget=(
                int(raw["thinking_budget"]) if raw.get("thinking_budget") is not None else None
            ),
            date_utc=str(raw["date_utc"]),
            outcome=str(raw["outcome"]),
            verdict=str(raw["verdict"]) if raw.get("verdict") is not None else None,
            retrieved_count=int(raw.get("retrieved_count", 0)),
            raw_citation_count=int(raw.get("raw_citation_count", 0)),
            valid_citation_count=int(raw.get("valid_citation_count", 0)),
            all_citations_valid=(
                bool(raw["all_citations_valid"])
                if raw.get("all_citations_valid") is not None
                else None
            ),
            citation_correct=(
                bool(raw["citation_correct"]) if raw.get("citation_correct") is not None else None
            ),
            citations=tuple(raw.get("citations") or ()),
            prompt_tokens=int(raw.get("prompt_tokens", 0)),
            completion_tokens=int(raw.get("completion_tokens", 0)),
            thinking_tokens=int(raw.get("thinking_tokens", 0)),
            latency_ms=float(raw.get("latency_ms", 0.0)),
        )


def wilson_interval(k: int, n: int, *, z: float = _WILSON_Z_95) -> RateMetric:
    """Compute proportion and 95% Wilson score confidence interval."""
    if n <= 0:
        return RateMetric(k=0, n=0, rate=0.0, ci_low=0.0, ci_high=0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)
    return RateMetric(
        k=k,
        n=n,
        rate=round(p, 4),
        ci_low=round(low, 4),
        ci_high=round(high, 4),
    )


def parse_ids_spec(ids_arg: str | None, ids_file: Path | None) -> list[str] | None:
    """Parse ``--ids`` and/or ``--ids-file`` into an ordered, deduplicated list of IDs."""
    raw_ids: list[str] = []
    if ids_arg:
        for tok in ids_arg.replace("\n", ",").split(","):
            cleaned = tok.strip()
            if cleaned:
                raw_ids.append(cleaned)
    if ids_file is not None:
        if not ids_file.is_file():
            raise FileNotFoundError(f"IDs file not found: {ids_file}")
        for line in ids_file.read_text(encoding="utf-8").splitlines():
            stripped = line.split("#", 1)[0].strip()
            if not stripped:
                continue
            for tok in stripped.split(","):
                cleaned = tok.strip()
                if cleaned:
                    raw_ids.append(cleaned)
    if not raw_ids:
        return None
    seen: set[str] = set()
    ordered: list[str] = []
    for qid in raw_ids:
        if qid not in seen:
            seen.add(qid)
            ordered.append(qid)
    return ordered


def select_questions(
    all_questions: Sequence[EvalQuestion],
    *,
    requested_ids: Sequence[str] | None,
    include_personal_r_set: bool,
) -> list[EvalQuestion]:
    """Filter questions by ``--ids``/``--ids-file`` and the ``r``-set privacy guard."""
    by_id = {q.id: q for q in all_questions}
    if requested_ids is not None:
        missing = [qid for qid in requested_ids if qid not in by_id]
        if missing:
            raise ValueError(
                f"Requested question ID(s) not found in questions file: {', '.join(missing)}"
            )
        selected = [by_id[qid] for qid in requested_ids]
        personal = [q.id for q in selected if q.prefix == "r"]
        if personal and not include_personal_r_set:
            raise ValueError(
                "Personal r-set question ID(s) requested without --include-personal-r-set: "
                + ", ".join(personal)
            )
        return selected

    if include_personal_r_set:
        return list(all_questions)
    return [q for q in all_questions if q.prefix != "r"]


def load_existing_results(results_path: Path) -> list[RagEvalRecord]:
    """Load previously recorded JSONL rows from ``--results`` (returns [] if absent)."""
    if not results_path.exists():
        return []
    records: list[RagEvalRecord] = []
    for line_no, raw_line in enumerate(
        results_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{results_path}:{line_no}: invalid JSON: {exc}") from exc
        records.append(RagEvalRecord.from_dict(obj))
    return records


def assert_single_model_results(
    records: Sequence[RagEvalRecord],
    *,
    expected_model_id: str | None = None,
    expected_thinking_level: str | None = None,
    expected_thinking_budget: int | None = None,
) -> tuple[str, str | None, int | None] | None:
    """Refuse to mix multiple models or thinking configs in one results file/table."""
    configs = {(r.model_id, r.thinking_level, r.thinking_budget) for r in records}
    if len(configs) > 1:
        raise ValueError(
            "Results file contains mixed models/thinking configs; never mix models in one table: "
            + str(sorted(configs, key=lambda c: (c[0], str(c[1]), str(c[2]))))
        )
    if not configs:
        return None
    existing = next(iter(configs))
    if expected_model_id is not None:
        wanted = (expected_model_id, expected_thinking_level, expected_thinking_budget)
        if existing != wanted:
            raise ValueError(
                f"Results file model/thinking config {existing} does not match current run "
                f"{wanted}. Use a separate --results file per model/config."
            )
    return existing


def _citation_matches_expected(
    citations: Sequence[dict[str, object]],
    expected: Sequence[ExpectedTarget],
) -> bool:
    """Return True iff any validated citation matches an expected doc & overlapping page."""
    for cit in citations:
        title = cit.get("document_title_snapshot")
        p_start = cit.get("page_start")
        p_end = cit.get("page_end")
        if not isinstance(title, str) or not isinstance(p_start, int):
            continue
        end_val = p_end if isinstance(p_end, int) else p_start
        for exp in expected:
            if title != exp.document:
                continue
            if any(p_start <= p <= end_val for p in exp.pages):
                return True
    return False


def _sanitize_citations_for_results(
    citations: Sequence[dict[str, object]],
) -> tuple[dict[str, object], ...]:
    """Keep only IDs, page numbers, and markers (never store titles or text in results JSONL)."""
    out: list[dict[str, object]] = []
    for c in citations:
        out.append(
            {
                "document_id": c.get("document_id"),
                "page_start": c.get("page_start"),
                "page_end": c.get("page_end"),
                "marker": c.get("marker"),
            }
        )
    return tuple(out)


def _append_result(results_path: Path, record: RagEvalRecord) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


async def _load_user_and_active_titles(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    user_email: str | None,
) -> tuple[User, set[str]]:
    """Read user + active document titles inside a strict READ ONLY transaction."""
    async with session_factory() as session:
        await session.execute(text("SET TRANSACTION READ ONLY"))
        if user_email:
            user = (
                await session.execute(select(User).where(User.email == user_email.strip().lower()))
            ).scalar_one_or_none()
            if user is None:
                raise ValueError(f"User not found for --user-email={user_email!r}")
        else:
            users = (
                (await session.execute(select(User).order_by(User.created_at.asc())))
                .scalars()
                .all()
            )
            if not users:
                raise ValueError("No users found in database.")
            if len(users) > 1:
                raise ValueError(
                    f"Found {len(users)} users in database; specify --user-email explicitly."
                )
            user = users[0]

        titles = set(
            (
                await session.execute(
                    select(Document.title).where(
                        Document.user_id == user.id,
                        Document.deleted_at.is_(None),
                        Document.active_version.is_not(None),
                    )
                )
            )
            .scalars()
            .all()
        )
        return user, titles


async def run_rag_eval(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    settings: Settings,
    questions: Sequence[EvalQuestion],
    results_path: Path,
    provider: LLMProvider,
    user_email: str | None = None,
    max_calls: int | None = None,
    thinking_level: str | None = None,
    thinking_budget: int | None = None,
) -> tuple[list[RagEvalRecord], str | None]:
    """Execute resumable RAG eval, writing ONLY to ``llm_daily_usage`` in PostgreSQL."""
    existing = load_existing_results(results_path)
    assert_single_model_results(
        existing,
        expected_model_id=provider.model_name,
        expected_thinking_level=thinking_level,
        expected_thinking_budget=thinking_budget,
    )
    done_ids = {r.id for r in existing}

    user, active_titles = await _load_user_and_active_titles(
        session_factory,
        user_email=user_email,
    )
    require_llm_consent(
        user.settings,
        provider_name=provider.provider_name,
        bypass_for_dry_run=(provider.provider_name == "fake"),
    )
    validate_expected_titles(questions, active_titles)

    vector_store = PgVectorStore()
    embed_semaphore = asyncio.Semaphore(settings.query_embedding_max_concurrency)

    records = list(existing)
    calls_made = 0
    stop_reason: str | None = None

    for q in questions:
        if q.id in done_ids:
            continue
        if max_calls is not None and calls_made >= max_calls:
            stop_reason = f"Reached --max-calls={max_calls}"
            break

        # 1. Read-only retrieval (same path as production rag_service).
        passages: list[RetrievedPassage] = await retrieve_passages(
            session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=embed_semaphore,
            user_id=user.id,
            query=q.question,
            filters=None,
        )

        now_date = datetime.now(UTC).strftime("%Y-%m-%d")
        if not passages:
            rec = RagEvalRecord(
                id=q.id,
                prefix=q.prefix,
                answerable=q.answerable,
                model_id=provider.model_name,
                thinking_level=thinking_level,
                thinking_budget=thinking_budget,
                date_utc=now_date,
                outcome="zero_context",
                verdict="unanswerable",
                retrieved_count=0,
                raw_citation_count=0,
                valid_citation_count=0,
                all_citations_valid=None,
                citation_correct=None,
                citations=(),
                prompt_tokens=0,
                completion_tokens=0,
                thinking_tokens=0,
                latency_ms=0.0,
            )
            _append_result(results_path, rec)
            records.append(rec)
            done_ids.add(q.id)
            continue

        # 2. Reserve per-user daily slot in llm_daily_usage (ONLY permitted DB write).
        try:
            async with session_factory() as session:
                usage_day = await reserve_daily_llm_call(
                    session,
                    user_id=user.id,
                    model=provider.model_name,
                    daily_limit=settings.llm_user_daily_limit,
                    tz_name=settings.llm_quota_timezone,
                )
                await session.commit()
        except LLMUserDailyLimitError:
            stop_reason = (
                f"Reached per-user daily limit ({settings.llm_user_daily_limit}/day). "
                "Resume after Pacific midnight."
            )
            break

        # 3. Single LLM call with NO open DB transaction.
        sys_instruction, user_prompt = build_rag_prompt(q.question, passages)
        est_in = sum(p.token_count for p in passages) + 400
        llm_req = LLMRequest(
            messages=(LLMMessage(role="user", content=user_prompt),),
            system_instruction=sys_instruction,
            max_output_tokens=RAG_MAX_OUTPUT_TOKENS,
            temperature=0.0,
            estimated_input_tokens=est_in,
        )

        try:
            llm_resp = await provider.generate(llm_req)
        except LLMOutputTruncatedError:
            # Truncated call consumed provider quota -> keep daily slot, record truncated.
            calls_made += 1
            rec = RagEvalRecord(
                id=q.id,
                prefix=q.prefix,
                answerable=q.answerable,
                model_id=provider.model_name,
                thinking_level=thinking_level,
                thinking_budget=thinking_budget,
                date_utc=now_date,
                outcome="truncated",
                verdict=None,
                retrieved_count=len(passages),
                raw_citation_count=0,
                valid_citation_count=0,
                all_citations_valid=None,
                citation_correct=None,
                citations=(),
                prompt_tokens=0,
                completion_tokens=0,
                thinking_tokens=0,
                latency_ms=0.0,
            )
            _append_result(results_path, rec)
            records.append(rec)
            done_ids.add(q.id)
            continue
        except LLMDailyQuotaExhaustedError:
            async with session_factory() as session:
                await release_daily_llm_call(
                    session,
                    user_id=user.id,
                    usage_day=usage_day,
                    model=provider.model_name,
                )
                await session.commit()
            stop_reason = (
                "Upstream provider daily quota exhausted (429 llm_daily_quota_exhausted). "
                "Resume after quota reset."
            )
            break
        except AppError as exc:
            # Transient 503/429/network error -> release slot, do NOT record so next run retries.
            async with session_factory() as session:
                await release_daily_llm_call(
                    session,
                    user_id=user.id,
                    usage_day=usage_day,
                    model=provider.model_name,
                )
                await session.commit()
            stop_reason = f"Stopped on provider error ({exc.code}, HTTP {exc.status_code})."
            break

        # 4. Record actual tokens in llm_daily_usage (ONLY permitted DB write).
        calls_made += 1
        async with session_factory() as session:
            await record_daily_llm_tokens(
                session,
                user_id=user.id,
                usage_day=usage_day,
                model=provider.model_name,
                tokens=llm_resp.total_tokens,
            )
            await session.commit()

        # 5. Apply exact same verdict & citation rules as production rag_service.
        resolved = resolve_grounded_reply(llm_resp.text, passages)
        if resolved.verdict == "malformed":
            outcome = "malformed"
        elif resolved.status == "complete":
            outcome = "complete"
        else:
            outcome = "refused"

        raw_cit_count = len(resolved.cited_markers_raw)
        valid_cit_count = len(resolved.citations)
        all_valid = (resolved.dropped_citation_count == 0) if raw_cit_count > 0 else None
        cit_correct = (
            _citation_matches_expected(resolved.citations, q.expected)
            if outcome == "complete" and q.answerable
            else None
        )

        rec = RagEvalRecord(
            id=q.id,
            prefix=q.prefix,
            answerable=q.answerable,
            model_id=llm_resp.model,
            thinking_level=thinking_level,
            thinking_budget=thinking_budget,
            date_utc=now_date,
            outcome=outcome,
            verdict=resolved.verdict,
            retrieved_count=len(passages),
            raw_citation_count=raw_cit_count,
            valid_citation_count=valid_cit_count,
            all_citations_valid=all_valid,
            citation_correct=cit_correct,
            citations=_sanitize_citations_for_results(resolved.citations),
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            thinking_tokens=llm_resp.thinking_tokens,
            latency_ms=llm_resp.latency_ms,
        )
        _append_result(results_path, rec)
        records.append(rec)
        done_ids.add(q.id)

    return records, stop_reason


def compute_rag_report(
    records: Sequence[RagEvalRecord],
    *,
    total_selected: int,
    model_id: str,
    thinking_level: str | None,
    thinking_budget: int | None,
) -> dict[str, Any]:
    """Compute aggregate RAG evaluation metrics with Wilson 95% CIs and miss ID lists."""
    assert_single_model_results(records)
    n_answered = len(records)
    n_remaining = max(0, total_selected - n_answered)
    dates = sorted({r.date_utc for r in records})

    ans_rows = [r for r in records if r.answerable]
    unans_rows = [r for r in records if not r.answerable]

    false_refusal_ids = [
        r.id
        for r in ans_rows
        if r.outcome in ("refused", "zero_context") and r.verdict == "unanswerable"
    ]
    unusable_ids = [r.id for r in ans_rows if r.outcome in ("malformed", "truncated")]
    no_usable_ids = [r.id for r in ans_rows if r.id in set(false_refusal_ids) | set(unusable_ids)]

    answered_ans_rows = [r for r in ans_rows if r.outcome == "complete"]
    wrong_citation_ids = [r.id for r in answered_ans_rows if r.citation_correct is False]
    correct_citation_count = sum(1 for r in answered_ans_rows if r.citation_correct is True)

    false_answer_ids = [r.id for r in unans_rows if r.outcome == "complete"]

    total_raw_cits = sum(r.raw_citation_count for r in records)
    total_valid_cits = sum(r.valid_citation_count for r in records)
    rows_with_raw_cits = [r for r in records if r.raw_citation_count > 0]
    all_valid_answers = sum(1 for r in rows_with_raw_cits if r.all_citations_valid is True)

    truncated_count = sum(1 for r in records if r.outcome == "truncated")
    malformed_count = sum(1 for r in records if r.outcome == "malformed")

    called_rows = [r for r in records if r.outcome != "zero_context" and r.latency_ms > 0]
    latencies = [r.latency_ms for r in called_rows]
    p_toks = [float(r.prompt_tokens) for r in called_rows]
    c_toks = [float(r.completion_tokens) for r in called_rows]
    th_toks = [float(r.thinking_tokens) for r in called_rows]

    def _fmt_rate(m: RateMetric) -> dict[str, Any]:
        return {
            "k": m.k,
            "n": m.n,
            "rate": m.rate,
            "wilson_95_ci": [m.ci_low, m.ci_high],
        }

    return {
        "model_id": model_id,
        "thinking_level": thinking_level,
        "thinking_budget": thinking_budget,
        "dates_utc": dates or [datetime.now(UTC).strftime("%Y-%m-%d")],
        "n_answered": n_answered,
        "n_total": total_selected,
        "n_remaining": n_remaining,
        "answerable": {
            "n": len(ans_rows),
            "false_refusal": _fmt_rate(wilson_interval(len(false_refusal_ids), len(ans_rows))),
            "unusable_answer": _fmt_rate(wilson_interval(len(unusable_ids), len(ans_rows))),
            "no_usable_answer": _fmt_rate(wilson_interval(len(no_usable_ids), len(ans_rows))),
            "citation_correctness": _fmt_rate(
                wilson_interval(correct_citation_count, len(answered_ans_rows))
            ),
        },
        "unanswerable": {
            "n": len(unans_rows),
            "false_answer": _fmt_rate(wilson_interval(len(false_answer_ids), len(unans_rows))),
            "note": "Small n; interpret Wilson CI cautiously." if len(unans_rows) < 20 else "",
        },
        "citations": {
            "marker_validity": _fmt_rate(wilson_interval(total_valid_cits, total_raw_cits)),
            "all_valid_per_answer": _fmt_rate(
                wilson_interval(all_valid_answers, len(rows_with_raw_cits))
            ),
        },
        "counts": {
            "truncated": truncated_count,
            "malformed": malformed_count,
        },
        "tokens_and_latency": {
            "n_calls": len(called_rows),
            "prompt_tokens_p50": round(statistics.median(p_toks), 1) if p_toks else 0.0,
            "completion_tokens_p50": round(statistics.median(c_toks), 1) if c_toks else 0.0,
            "thinking_tokens_p50": round(statistics.median(th_toks), 1) if th_toks else 0.0,
            "latency_p50_ms": _percentile(latencies, 50.0),
            "latency_p95_ms": _percentile(latencies, 95.0),
        },
        "misses": {
            "false_refusal": false_refusal_ids,
            "false_answer": false_answer_ids,
            "wrong_citation": wrong_citation_ids,
            "unusable": unusable_ids,
        },
    }


def format_report_text(report: dict[str, Any], *, stop_reason: str | None = None) -> str:
    """Render a privacy-safe human-readable summary (aggregate numbers + miss IDs only)."""
    lines: list[str] = []
    thinking_desc = (
        f"level={report['thinking_level']}"
        if report["thinking_level"] is not None
        else (
            f"budget={report['thinking_budget']}"
            if report["thinking_budget"] is not None
            else "off"
        )
    )
    lines.append("=" * 72)
    lines.append(
        f"RAG Eval Report | model={report['model_id']} | thinking={thinking_desc} "
        f"| date={','.join(report['dates_utc'])}"
    )
    lines.append(
        f"Progress: answered={report['n_answered']} / {report['n_total']} "
        f"(remaining={report['n_remaining']})"
    )
    if stop_reason:
        lines.append(f"Status: {stop_reason}")
    lines.append("-" * 72)

    def _line(label: str, block: dict[str, Any]) -> str:
        lo, hi = block["wilson_95_ci"]
        return (
            f"  {label:<32} {block['k']:>3}/{block['n']:<3} "
            f"= {block['rate'] * 100:5.1f}%  (Wilson 95% CI: [{lo * 100:5.1f}%, {hi * 100:5.1f}%])"
        )

    ans = report["answerable"]
    unans = report["unanswerable"]
    cits = report["citations"]
    cnts = report["counts"]
    tl = report["tokens_and_latency"]
    misses = report["misses"]

    lines.append(f"Answerable (n={ans['n']}):")
    lines.append(_line("False refusal (PRIMARY)", ans["false_refusal"]))
    lines.append(_line("Unusable (malformed+truncated)", ans["unusable_answer"]))
    lines.append(_line("Combined no usable answer", ans["no_usable_answer"]))
    lines.append(_line("Citation correctness (answered)", ans["citation_correctness"]))

    lines.append(f"Unanswerable (n={unans['n']}):")
    lines.append(_line("False answer rate", unans["false_answer"]))
    if unans["note"]:
        lines.append(f"    Note: {unans['note']}")

    lines.append("Citations & Integrity:")
    lines.append(_line("Citation marker validity", cits["marker_validity"]))
    lines.append(_line("Answers with all citations valid", cits["all_valid_per_answer"]))
    lines.append(f"  Truncated count: {cnts['truncated']} | Malformed count: {cnts['malformed']}")

    lines.append(
        f"Tokens & Latency (n_calls={tl['n_calls']}): "
        f"prompt_p50={tl['prompt_tokens_p50']} | completion_p50={tl['completion_tokens_p50']} | "
        f"thinking_p50={tl['thinking_tokens_p50']} | "
        f"latency_p50={tl['latency_p50_ms']}ms | latency_p95={tl['latency_p95_ms']}ms"
    )
    lines.append("-" * 72)
    lines.append("Miss IDs (no question or answer text):")
    lines.append(f"  false_refusal : {', '.join(misses['false_refusal']) or '(none)'}")
    lines.append(f"  false_answer  : {', '.join(misses['false_answer']) or '(none)'}")
    lines.append(f"  wrong_citation: {', '.join(misses['wrong_citation']) or '(none)'}")
    lines.append(f"  unusable      : {', '.join(misses['unusable']) or '(none)'}")
    lines.append("=" * 72)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.eval.rag_eval",
        description="Resumable, consent-gated, quota-aware RAG evaluation runner.",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        required=True,
        help="Path to external JSONL questions file (outside the repo).",
    )
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Path to local JSONL results file outside the repo (resumable across days).",
    )
    parser.add_argument(
        "--ids",
        type=str,
        default=None,
        help="Comma-separated list of question IDs to evaluate.",
    )
    parser.add_argument(
        "--ids-file",
        type=Path,
        default=None,
        help="File containing question IDs (newline or comma separated; # comments ignored).",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help="Maximum LLM calls to execute in this invocation before stopping cleanly.",
    )
    parser.add_argument(
        "--include-personal-r-set",
        action="store_true",
        default=False,
        help="Explicit opt-in to include personal r-set questions (skipped by default).",
    )
    parser.add_argument(
        "--user-email",
        type=str,
        default=None,
        help="Account email to scope retrieval/consent/daily usage (auto-detected if single user).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Use deterministic FakeLLMProvider (zero Gemini calls; consent exempt).",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        default=False,
        help="Print report from existing --results JSONL without making DB or LLM calls.",
    )
    return parser


def validate_cli_guard(args: argparse.Namespace) -> list[str] | None:
    """Enforce that a live/dry run specifies --ids/--ids-file or --max-calls."""
    if args.max_calls is not None and args.max_calls < 1:
        raise ValueError("--max-calls must be >= 1")
    requested_ids = parse_ids_spec(args.ids, args.ids_file)
    if not args.report_only and requested_ids is None and args.max_calls is None:
        raise ValueError(
            "Refusing to start: specify --ids / --ids-file or --max-calls so a run cannot "
            "accidentally burn multiple days of quota."
        )
    return requested_ids


async def _async_main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    requested_ids = validate_cli_guard(args)

    all_questions = load_questions(args.questions)
    selected = select_questions(
        all_questions,
        requested_ids=requested_ids,
        include_personal_r_set=args.include_personal_r_set,
    )
    if not selected:
        raise ValueError("No questions selected after filtering.")

    if args.report_only:
        records = load_existing_results(args.results)
        selected_ids = {q.id for q in selected}
        scoped = [r for r in records if r.id in selected_ids]
        cfg = assert_single_model_results(scoped)
        model_id = cfg[0] if cfg else "unknown"
        t_level = cfg[1] if cfg else None
        t_budget = cfg[2] if cfg else None
        report = compute_rag_report(
            scoped,
            total_selected=len(selected),
            model_id=model_id,
            thinking_level=t_level,
            thinking_budget=t_budget,
        )
        print(format_report_text(report))
        return 0

    settings: Settings = get_settings()
    if args.dry_run:
        provider: LLMProvider = FakeLLMProvider(model_name="fake-llm-v1")
        t_level = None
        t_budget = None
    else:
        pacer = RateLimitPacer(
            rpm_limit=settings.llm_rpm_limit,
            tpm_limit=settings.llm_tpm_limit,
        )
        provider = create_llm_provider(settings, pacer=pacer)
        t_level = settings.llm_thinking_level
        t_budget = settings.llm_thinking_budget

    engine = create_engine(settings)
    session_factory = create_session_factory(engine)
    try:
        records, stop_reason = await run_rag_eval(
            session_factory,
            settings=settings,
            questions=selected,
            results_path=args.results,
            provider=provider,
            user_email=args.user_email,
            max_calls=args.max_calls,
            thinking_level=t_level,
            thinking_budget=t_budget,
        )
    finally:
        await engine.dispose()

    selected_ids = {q.id for q in selected}
    scoped = [r for r in records if r.id in selected_ids]
    report = compute_rag_report(
        scoped,
        total_selected=len(selected),
        model_id=provider.model_name,
        thinking_level=t_level,
        thinking_budget=t_budget,
    )
    print(format_report_text(report, stop_reason=stop_reason))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return asyncio.run(_async_main(argv))
    except (ValueError, FileNotFoundError, AppError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
