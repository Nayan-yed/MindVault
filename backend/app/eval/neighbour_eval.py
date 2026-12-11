"""Offline 4-arm retrieval evaluation for Phase 5 neighbour-chunk context (no LLM).

Evaluates four arms under the exact same 2,500-token context cap against the
answerable questions in an external JSONL file (``SET TRANSACTION READ ONLY``):

* **Arm A (plain_top5):** plain top-5 vector hits (current baseline).
* **Arm B (top5_neighbours):** top-5 vector hits + +/-1 neighbours within 2,500 tokens.
* **Arm C (top3_neighbours):** top-3 vector hits + +/-1 neighbours within 2,500 tokens.
* **Arm D (plain_token_matched):** plain top-k vector hits (no neighbours) with k in
  1..10 chosen from the data so mean token usage matches Arm C as closely as possible.

Pre-registered adoption rule:
Adopt a neighbour arm (B or C) ONLY IF:
1. Its context-hit rate beats Arm A AND the paired 95% bootstrap CI for (Arm - Arm A)
   excludes zero (``ci_low > 0``), AND
2. It is not worse than Arm D at equal tokens (``context_hit(Arm) >= context_hit(D)``), AND
3. Its end-to-end p95 latency stays within +25% of Arm A p95 (``p95(Arm) <= 1.25 * p95(A)``).

Usage inside the API container (idle worker, external questions mounted read-only):
    docker compose run --rm --no-deps -v C:\\mindvault-samples\\eval:/eval:ro api \\
        python -m app.eval.neighbour_eval --questions /eval/questions.all.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.adapters.vector_store import PgVectorStore
from app.core.config import Settings, get_settings
from app.db.session import create_engine, create_session_factory
from app.eval.search_eval import (
    EvalQuestion,
    ExpectedTarget,
    _percentile,
    bootstrap_mean_ci,
    bootstrap_paired_delta_ci,
    load_questions,
    validate_expected_titles,
)
from app.models.document import Document
from app.models.user import User
from app.services.rag_service import (
    RAG_MAX_CONTEXT_TOKENS,
    RetrievedPassage,
    retrieve_passages,
)

_MAX_LATENCY_OVERHEAD_RATIO = 1.25


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    name: str
    top_k: int
    include_neighbours: bool


@dataclass(frozen=True)
class ArmResult:
    spec: ArmSpec
    per_question_hit: list[float]
    per_question_tokens: list[int]
    per_question_passages: list[int]
    per_question_page_span: list[float]
    latencies_ms: list[float]
    q_hits: list[float]
    r_hits: list[float]


def _passage_matches_expected(
    passage: RetrievedPassage,
    expected: Sequence[ExpectedTarget],
) -> bool:
    if passage.page_start is None:
        return False
    p_end = passage.page_end if passage.page_end is not None else passage.page_start
    for exp in expected:
        if passage.document_title != exp.document:
            continue
        if any(passage.page_start <= p <= p_end for p in exp.pages):
            return True
    return False


def _mean_page_span(passages: Sequence[RetrievedPassage]) -> float:
    spans: list[int] = []
    for p in passages:
        if p.page_start is None:
            continue
        end = p.page_end if p.page_end is not None else p.page_start
        spans.append(max(1, end - p.page_start + 1))
    return (sum(spans) / len(spans)) if spans else 0.0


async def _resolve_user_and_titles(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    user_email: str | None,
) -> tuple[User, set[str]]:
    async with session_factory() as session:
        await session.execute(text("SET TRANSACTION READ ONLY"))
        if user_email:
            user = (
                await session.execute(select(User).where(User.email == user_email.strip().lower()))
            ).scalar_one_or_none()
            if user is None:
                raise ValueError(f"User not found: {user_email!r}")
        else:
            users = (
                (await session.execute(select(User).order_by(User.created_at.asc())))
                .scalars()
                .all()
            )
            if not users:
                raise ValueError("No users found in database.")
            if len(users) > 1:
                raise ValueError(f"Found {len(users)} users; pass --user-email explicitly.")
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


async def _evaluate_arm(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    settings: Settings,
    vector_store: PgVectorStore,
    embed_semaphore: asyncio.Semaphore,
    user_id: Any,
    questions: Sequence[EvalQuestion],
    spec: ArmSpec,
    repeats: int,
    warmup: int,
) -> ArmResult:
    # Warm up embedder + Postgres caches (discarded).
    for q in questions[:warmup]:
        await retrieve_passages(
            session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=embed_semaphore,
            user_id=user_id,
            query=q.question,
            top_k=spec.top_k,
            include_neighbours=spec.include_neighbours,
            max_context_tokens=RAG_MAX_CONTEXT_TOKENS,
        )

    per_q_hit: list[float] = []
    per_q_tokens: list[int] = []
    per_q_passages: list[int] = []
    per_q_span: list[float] = []
    latencies: list[float] = []
    q_hits: list[float] = []
    r_hits: list[float] = []

    for q in questions:
        passages: list[RetrievedPassage] = []
        for rep in range(repeats):
            t0 = time.perf_counter()
            res = await retrieve_passages(
                session_factory,
                settings=settings,
                vector_store=vector_store,
                embed_semaphore=embed_semaphore,
                user_id=user_id,
                query=q.question,
                top_k=spec.top_k,
                include_neighbours=spec.include_neighbours,
                max_context_tokens=RAG_MAX_CONTEXT_TOKENS,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)
            if rep == 0:
                passages = res

        hit = 1.0 if any(_passage_matches_expected(p, q.expected) for p in passages) else 0.0
        per_q_hit.append(hit)
        per_q_tokens.append(sum(p.token_count for p in passages))
        per_q_passages.append(len(passages))
        per_q_span.append(_mean_page_span(passages))
        if q.prefix == "q":
            q_hits.append(hit)
        elif q.prefix == "r":
            r_hits.append(hit)

    return ArmResult(
        spec=spec,
        per_question_hit=per_q_hit,
        per_question_tokens=per_q_tokens,
        per_question_passages=per_q_passages,
        per_question_page_span=per_q_span,
        latencies_ms=latencies,
        q_hits=q_hits,
        r_hits=r_hits,
    )


async def _pick_token_matched_k(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    settings: Settings,
    vector_store: PgVectorStore,
    embed_semaphore: asyncio.Semaphore,
    user_id: Any,
    questions: Sequence[EvalQuestion],
    target_mean_tokens: float,
) -> tuple[int, dict[int, float]]:
    """Select plain top-k (1..10) whose mean token usage under the 2,500 cap is closest to C."""
    means: dict[int, float] = {}
    for k in range(1, 11):
        toks: list[int] = []
        for q in questions:
            res = await retrieve_passages(
                session_factory,
                settings=settings,
                vector_store=vector_store,
                embed_semaphore=embed_semaphore,
                user_id=user_id,
                query=q.question,
                top_k=k,
                include_neighbours=False,
                max_context_tokens=RAG_MAX_CONTEXT_TOKENS,
            )
            toks.append(sum(p.token_count for p in res))
        means[k] = round(statistics.mean(toks), 1) if toks else 0.0

    best_k = min(means, key=lambda k: (abs(means[k] - target_mean_tokens), k))
    return best_k, means


def evaluate_adoption_verdict(
    arm_a: ArmResult,
    arm_b: ArmResult,
    arm_c: ArmResult,
    arm_d: ArmResult,
) -> dict[str, Any]:
    """Apply the pre-registered 3-part adoption rule honestly without tuning."""
    p95_a = _percentile(arm_a.latencies_ms, 95.0)
    max_allowed_p95 = round(p95_a * _MAX_LATENCY_OVERHEAD_RATIO, 2)

    checks: dict[str, dict[str, Any]] = {}
    adopted_arms: list[str] = []

    for label, arm in (("B", arm_b), ("C", arm_c)):
        res_a = bootstrap_paired_delta_ci(arm.per_question_hit, arm_a.per_question_hit)
        res_d = bootstrap_paired_delta_ci(arm.per_question_hit, arm_d.per_question_hit)
        diff_a = float(res_a["mean_delta"])  # type: ignore[arg-type]
        ci_a_lo = float(res_a["ci95_low"])  # type: ignore[arg-type]
        ci_a_hi = float(res_a["ci95_high"])  # type: ignore[arg-type]
        diff_d = float(res_d["mean_delta"])  # type: ignore[arg-type]
        ci_d_lo = float(res_d["ci95_low"])  # type: ignore[arg-type]
        ci_d_hi = float(res_d["ci95_high"])  # type: ignore[arg-type]
        p95_arm = _percentile(arm.latencies_ms, 95.0)
        beats_a = diff_a > 0.0 and ci_a_lo > 0.0
        not_worse_than_d = diff_d >= 0.0
        latency_ok = p95_arm <= max_allowed_p95
        passed = beats_a and not_worse_than_d and latency_ok
        if passed:
            adopted_arms.append(label)

        checks[label] = {
            "name": arm.spec.name,
            "diff_vs_A": round(diff_a, 4),
            "ci95_vs_A": [round(ci_a_lo, 4), round(ci_a_hi, 4)],
            "beats_A_ci_excludes_zero": beats_a,
            "diff_vs_D": round(diff_d, 4),
            "ci95_vs_D": [round(ci_d_lo, 4), round(ci_d_hi, 4)],
            "not_worse_than_D": not_worse_than_d,
            "p95_ms": p95_arm,
            "max_allowed_p95_ms": max_allowed_p95,
            "latency_within_25pct": latency_ok,
            "adopted": passed,
        }

    return {
        "verdict": f"ADOPTED ({', '.join(adopted_arms)})" if adopted_arms else "NOT ADOPTED",
        "adopted_arms": adopted_arms,
        "baseline_p95_ms": p95_a,
        "max_allowed_p95_ms": max_allowed_p95,
        "checks": checks,
    }


def _summarize_arm(arm: ArmResult) -> dict[str, Any]:
    mean_h, ci_lo, ci_hi = bootstrap_mean_ci(arm.per_question_hit)
    q_mean, q_lo, q_hi = bootstrap_mean_ci(arm.q_hits)
    r_mean, r_lo, r_hi = bootstrap_mean_ci(arm.r_hits)
    return {
        "arm_id": arm.spec.arm_id,
        "name": arm.spec.name,
        "top_k": arm.spec.top_k,
        "include_neighbours": arm.spec.include_neighbours,
        "n_answerable": len(arm.per_question_hit),
        "context_hit": round(mean_h, 4),
        "context_hit_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "q_context_hit": round(q_mean, 4),
        "q_ci95": [round(q_lo, 4), round(q_hi, 4)],
        "q_n": len(arm.q_hits),
        "r_context_hit": round(r_mean, 4),
        "r_ci95": [round(r_lo, 4), round(r_hi, 4)],
        "r_n": len(arm.r_hits),
        "mean_tokens": round(statistics.mean(arm.per_question_tokens), 1)
        if arm.per_question_tokens
        else 0.0,
        "p50_tokens": round(statistics.median(arm.per_question_tokens), 1)
        if arm.per_question_tokens
        else 0.0,
        "mean_passages": round(statistics.mean(arm.per_question_passages), 2)
        if arm.per_question_passages
        else 0.0,
        "mean_citation_page_span": round(statistics.mean(arm.per_question_page_span), 2)
        if arm.per_question_page_span
        else 0.0,
        "latency_p50_ms": _percentile(arm.latencies_ms, 50.0),
        "latency_p95_ms": _percentile(arm.latencies_ms, 95.0),
        "n_latency_samples": len(arm.latencies_ms),
    }


async def _async_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.eval.neighbour_eval",
        description="Offline 4-arm Phase 5 neighbour-chunk context evaluation (no LLM).",
    )
    parser.add_argument("--questions", type=Path, nargs="+", required=True)
    parser.add_argument("--user-email", type=str, default=None)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    all_questions: list[EvalQuestion] = []
    seen_qids: set[str] = set()
    for q_path in args.questions:
        for q in load_questions(q_path):
            if q.id in seen_qids:
                raise ValueError(f"Duplicate question ID {q.id!r} across --questions files")
            seen_qids.add(q.id)
            all_questions.append(q)
    answerable = [q for q in all_questions if q.answerable]
    if not answerable:
        raise ValueError("No answerable questions found.")

    settings: Settings = get_settings()
    engine = create_engine(settings)
    session_factory = create_session_factory(engine)
    vector_store = PgVectorStore()
    embed_semaphore = asyncio.Semaphore(settings.query_embedding_max_concurrency)

    try:
        user, active_titles = await _resolve_user_and_titles(
            session_factory,
            user_email=args.user_email,
        )
        validate_expected_titles(answerable, active_titles)

        spec_a = ArmSpec("A", "plain_top5", top_k=5, include_neighbours=False)
        spec_b = ArmSpec("B", "top5_neighbours", top_k=5, include_neighbours=True)
        spec_c = ArmSpec("C", "top3_neighbours", top_k=3, include_neighbours=True)

        arm_a = await _evaluate_arm(
            session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=embed_semaphore,
            user_id=user.id,
            questions=answerable,
            spec=spec_a,
            repeats=args.repeats,
            warmup=args.warmup,
        )
        arm_b = await _evaluate_arm(
            session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=embed_semaphore,
            user_id=user.id,
            questions=answerable,
            spec=spec_b,
            repeats=args.repeats,
            warmup=args.warmup,
        )
        arm_c = await _evaluate_arm(
            session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=embed_semaphore,
            user_id=user.id,
            questions=answerable,
            spec=spec_c,
            repeats=args.repeats,
            warmup=args.warmup,
        )

        target_tokens_c = statistics.mean(arm_c.per_question_tokens)
        best_k_d, k_sweep = await _pick_token_matched_k(
            session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=embed_semaphore,
            user_id=user.id,
            questions=answerable,
            target_mean_tokens=target_tokens_c,
        )
        spec_d = ArmSpec(
            "D", f"plain_top{best_k_d}_token_matched", top_k=best_k_d, include_neighbours=False
        )
        arm_d = await _evaluate_arm(
            session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=embed_semaphore,
            user_id=user.id,
            questions=answerable,
            spec=spec_d,
            repeats=args.repeats,
            warmup=args.warmup,
        )
    finally:
        await engine.dispose()

    adoption = evaluate_adoption_verdict(arm_a, arm_b, arm_c, arm_d)
    payload = {
        "n_total_questions": len(all_questions),
        "n_answerable": len(answerable),
        "max_context_tokens": RAG_MAX_CONTEXT_TOKENS,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "arm_d_k_selected": best_k_d,
        "arm_d_token_sweep": k_sweep,
        "arms": {
            "A": _summarize_arm(arm_a),
            "B": _summarize_arm(arm_b),
            "C": _summarize_arm(arm_c),
            "D": _summarize_arm(arm_d),
        },
        "adoption": adoption,
    }

    text_out = json.dumps(payload, indent=2)
    print(text_out)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text_out + "\n", encoding="utf-8")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return asyncio.run(_async_main(argv))
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
