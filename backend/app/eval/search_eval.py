"""Search quality and latency evaluation runner (Phase 3.4).

Usage inside the API container (no credentials on CLI, external questions mounted read-only):
    docker compose run --rm --no-deps -v C:\\mindvault-samples\\eval:/eval:ro api \\
        python -m app.eval.search_eval --questions /eval/questions.all.jsonl

Design invariants:
* Opens every DB transaction with ``SET TRANSACTION READ ONLY``.
* Calls ``app.services.search_service.execute_search`` directly for vector and
  keyword_and modes (no duplicated SQL); only ``keyword_or`` is an eval-only query.
* Validates every ``expected[].document`` title against the user's active
  documents (exact Unicode match) and fails loudly on unknown titles.
* Summary output contains aggregate numbers ONLY (never question text, document
  titles, or chunk text). Per-question misses go only to ``--misses-out``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import statistics
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Text, cast, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.adapters.vector_store import PgVectorStore
from app.core.config import Settings, get_settings
from app.db.session import create_engine, create_session_factory
from app.ingestion.embeddings import Embedder, get_query_embedder
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.user import User
from app.schemas.search import SearchRequest, SearchResponse, SearchResultItem
from app.services.search_service import build_plain_snippet, execute_search

_PREFIX_RE = re.compile(r"^([A-Za-z]+)")
_BOOTSTRAP_SAMPLES = 2_000
_BOOTSTRAP_SEED = 42
_BASELINE_MODE_NAME = "vector_prefix_auto"
_CONFIRMATORY_HYBRID_MODE_NAME = "hybrid_rrf_k60_d50"
_ADOPTION_MAX_P95_MS = 250.0
_SENSITIVITY_KS: tuple[int, ...] = (20, 60)
_SENSITIVITY_DEPTHS: tuple[int, ...] = (20, 50, 100)


@dataclass(frozen=True)
class ExpectedTarget:
    document: str
    pages: tuple[int, ...]


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    expected: tuple[ExpectedTarget, ...]
    answerable: bool

    @property
    def prefix(self) -> str:
        match = _PREFIX_RE.match(self.id)
        return match.group(1).lower() if match else "other"


@dataclass(frozen=True)
class EvalModeSpec:
    name: str
    kind: str  # "vector" | "keyword_and" | "keyword_or" | "hybrid_rrf"
    use_query_prefix: bool = True
    strategy: str = "auto"
    rrf_k: int = 60
    candidate_depth: int = 50


DEFAULT_MODES: tuple[EvalModeSpec, ...] = (
    EvalModeSpec("vector_prefix_auto", "vector", use_query_prefix=True, strategy="auto"),
    EvalModeSpec("vector_noprefix_auto", "vector", use_query_prefix=False, strategy="auto"),
    EvalModeSpec("vector_prefix_exact", "vector", use_query_prefix=True, strategy="exact"),
    EvalModeSpec("keyword_and", "keyword_and"),
    EvalModeSpec("keyword_or", "keyword_or"),
    EvalModeSpec(
        _CONFIRMATORY_HYBRID_MODE_NAME,
        "hybrid_rrf",
        use_query_prefix=True,
        strategy="auto",
        rrf_k=60,
        candidate_depth=50,
    ),
)


def load_questions(path: Path) -> list[EvalQuestion]:
    """Parse and strictly validate a JSONL evaluation question file."""
    if not path.is_file():
        raise FileNotFoundError(f"Questions file not found: {path}")

    questions: list[EvalQuestion] = []
    seen_ids: set[str] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        stripped = raw.lstrip("\ufeff").strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_no}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Line {line_no}: expected JSON object")

        qid = obj.get("id")
        qtext = obj.get("question")
        answerable = obj.get("answerable")
        raw_expected = obj.get("expected")

        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"Line {line_no}: 'id' must be a non-empty string")
        qid = qid.strip()
        if qid in seen_ids:
            raise ValueError(f"Line {line_no}: duplicate question id {qid!r}")
        seen_ids.add(qid)

        if not isinstance(qtext, str) or not qtext.strip():
            raise ValueError(f"Line {line_no}: 'question' must be a non-empty string")
        if not isinstance(answerable, bool):
            raise ValueError(f"Line {line_no}: 'answerable' must be a boolean")
        if not isinstance(raw_expected, list):
            raise ValueError(f"Line {line_no}: 'expected' must be a list")

        targets: list[ExpectedTarget] = []
        for idx, entry in enumerate(raw_expected):
            if not isinstance(entry, dict):
                raise ValueError(f"Line {line_no}: expected[{idx}] must be an object")
            doc_title = entry.get("document")
            pages = entry.get("pages")
            if not isinstance(doc_title, str) or not doc_title:
                raise ValueError(f"Line {line_no}: expected[{idx}].document must be non-empty str")
            if (
                not isinstance(pages, list)
                or not pages
                or not all(isinstance(p, int) and not isinstance(p, bool) and p >= 1 for p in pages)
            ):
                raise ValueError(
                    f"Line {line_no}: expected[{idx}].pages must be a non-empty list of ints >= 1"
                )
            targets.append(ExpectedTarget(document=doc_title, pages=tuple(pages)))

        if answerable and not targets:
            raise ValueError(f"Line {line_no} ({qid}): answerable=true requires non-empty expected")
        if not answerable and targets:
            raise ValueError(f"Line {line_no} ({qid}): answerable=false requires expected=[]")

        questions.append(
            EvalQuestion(
                id=qid,
                question=qtext.strip(),
                expected=tuple(targets),
                answerable=answerable,
            )
        )

    if not questions:
        raise ValueError(f"Questions file is empty: {path}")
    return questions


def validate_expected_titles(
    questions: Sequence[EvalQuestion],
    available_titles: set[str],
) -> None:
    """Assert every expected document title exists in the user's active documents (exact match)."""
    unknown: set[str] = set()
    for q in questions:
        for exp in q.expected:
            if exp.document not in available_titles:
                unknown.add(exp.document)
    if unknown:
        unknown_list = ", ".join(repr(t) for t in sorted(unknown))
        avail_list = ", ".join(repr(t) for t in sorted(available_titles))
        raise ValueError(
            f"Unknown expected document title(s) not found in user's active documents: "
            f"[{unknown_list}]. Available titles: [{avail_list}]"
        )


def is_page_hit(item: SearchResultItem, expected: Sequence[ExpectedTarget]) -> bool:
    """Return True iff item matches an expected document and its page range overlaps expected."""
    if item.page_start is None or item.page_end is None:
        return False
    for exp in expected:
        if item.document_title != exp.document:
            continue
        if any(item.page_start <= p <= item.page_end for p in exp.pages):
            return True
    return False


def is_doc_hit(item: SearchResultItem, expected: Sequence[ExpectedTarget]) -> bool:
    """Return True iff item is from an expected document (any page)."""
    return any(item.document_title == exp.document for exp in expected)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(float(ordered[idx]), 2)


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_resamples: int = _BOOTSTRAP_SAMPLES,
    seed: int = _BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Return (mean, ci_low_95, ci_high_95) using deterministic percentile bootstrap."""
    if not values:
        return 0.0, 0.0, 0.0
    n = len(values)
    mean_val = sum(values) / n
    if n == 1:
        r = round(mean_val, 4)
        return r, r, r
    rng = random.Random(seed)  # noqa: S311
    means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    low = means[int(0.025 * n_resamples)]
    high = means[min(n_resamples - 1, int(0.975 * n_resamples))]
    return round(mean_val, 4), round(low, 4), round(high, 4)


def bootstrap_paired_delta_ci(
    candidate_values: Sequence[float],
    baseline_values: Sequence[float],
    *,
    n_resamples: int = _BOOTSTRAP_SAMPLES,
    seed: int = _BOOTSTRAP_SEED,
) -> dict[str, object]:
    """Return paired bootstrap 95% CI on per-question differences (candidate - baseline)."""
    if len(candidate_values) != len(baseline_values):
        raise ValueError(
            f"Paired sequences must have equal length: "
            f"{len(candidate_values)} != {len(baseline_values)}"
        )
    deltas = [c - b for c, b in zip(candidate_values, baseline_values, strict=True)]
    mean_d, lo, hi = bootstrap_mean_ci(deltas, n_resamples=n_resamples, seed=seed)
    return {
        "n": len(deltas),
        "mean_delta": mean_d,
        "ci95_low": lo,
        "ci95_high": hi,
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def fuse_reciprocal_rank(
    vector_items: Sequence[SearchResultItem],
    lexical_items: Sequence[SearchResultItem],
    *,
    k: int = 60,
    top_k: int = 10,
) -> list[SearchResultItem]:
    """Reciprocal Rank Fusion (RRF) of vector and lexical candidate lists.

    Note: RRF scores are rank-derived fusion scores in ``(0, 2/(k+1)]``, NOT
    calibrated relevance probabilities. Tie-breaking is deterministic:
    ``(-rrf_score, best_vector_rank_or_inf, str(chunk_id))``.
    """
    scores: dict[uuid.UUID, float] = {}
    vec_rank: dict[uuid.UUID, int] = {}
    items_by_id: dict[uuid.UUID, SearchResultItem] = {}

    for rank_idx, item in enumerate(vector_items, start=1):
        cid = item.chunk_id
        if cid not in vec_rank:
            vec_rank[cid] = rank_idx
            items_by_id[cid] = item
            scores[cid] = scores.get(cid, 0.0) + (1.0 / (k + rank_idx))

    seen_lex: set[uuid.UUID] = set()
    for rank_idx, item in enumerate(lexical_items, start=1):
        cid = item.chunk_id
        if cid not in seen_lex:
            seen_lex.add(cid)
            items_by_id.setdefault(cid, item)
            scores[cid] = scores.get(cid, 0.0) + (1.0 / (k + rank_idx))

    ordered_ids = sorted(
        scores.keys(),
        key=lambda cid: (-scores[cid], float(vec_rank.get(cid, 10**9)), str(cid)),
    )
    return [
        items_by_id[cid].model_copy(update={"score": scores[cid]}) for cid in ordered_ids[:top_k]
    ]


def _extract_per_question_metrics(
    records: Sequence[dict[str, object]],
) -> dict[str, list[float]]:
    r1: list[float] = []
    r5: list[float] = []
    r10: list[float] = []
    mrr: list[float] = []
    for rec in records:
        page_rank = rec["first_page_hit_rank"]
        assert page_rank is None or isinstance(page_rank, int)  # noqa: S101
        r1.append(1.0 if page_rank is not None and page_rank <= 1 else 0.0)
        r5.append(1.0 if page_rank is not None and page_rank <= 5 else 0.0)
        r10.append(1.0 if page_rank is not None and page_rank <= 10 else 0.0)
        mrr.append((1.0 / page_rank) if page_rank is not None and page_rank <= 10 else 0.0)
    return {
        "recall_at_1": r1,
        "recall_at_5": r5,
        "recall_at_10": r10,
        "mrr_at_10": mrr,
    }


def compute_paired_comparison(
    candidate_records: Sequence[dict[str, object]],
    baseline_records: Sequence[dict[str, object]],
    *,
    comparison_type: str,
) -> dict[str, object]:
    """Compute paired bootstrap 95% CIs for candidate minus baseline (overall + by prefix)."""
    base_by_id = {str(r["id"]): r for r in baseline_records}
    aligned_cand: list[dict[str, object]] = []
    aligned_base: list[dict[str, object]] = []
    for rec in candidate_records:
        qid = str(rec["id"])
        if qid in base_by_id:
            aligned_cand.append(rec)
            aligned_base.append(base_by_id[qid])

    cand_m = _extract_per_question_metrics(aligned_cand)
    base_m = _extract_per_question_metrics(aligned_base)
    overall = {
        metric: bootstrap_paired_delta_ci(cand_m[metric], base_m[metric])
        for metric in ("recall_at_1", "recall_at_5", "recall_at_10", "mrr_at_10")
    }

    by_prefix_cand: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_prefix_base: dict[str, list[dict[str, object]]] = defaultdict(list)
    for c_rec, b_rec in zip(aligned_cand, aligned_base, strict=True):
        pref = str(c_rec["prefix"])
        by_prefix_cand[pref].append(c_rec)
        by_prefix_base[pref].append(b_rec)

    by_prefix: dict[str, object] = {}
    for pref in sorted(by_prefix_cand.keys()):
        cm = _extract_per_question_metrics(by_prefix_cand[pref])
        bm = _extract_per_question_metrics(by_prefix_base[pref])
        by_prefix[pref] = {
            metric: bootstrap_paired_delta_ci(cm[metric], bm[metric])
            for metric in ("recall_at_1", "recall_at_5", "recall_at_10", "mrr_at_10")
        }

    return {
        "comparison_type": comparison_type,
        "baseline_mode": _BASELINE_MODE_NAME,
        "overall": overall,
        "by_prefix": by_prefix,
    }


def evaluate_adoption_verdict(
    paired_overall: dict[str, object],
    *,
    p95_latency_ms: float,
    max_p95_ms: float = _ADOPTION_MAX_P95_MS,
) -> dict[str, object]:
    """Apply the pre-registered 3.4b adoption rule strictly (no tuning to fit)."""
    mrr_ci = paired_overall["mrr_at_10"]
    assert isinstance(mrr_ci, dict)  # noqa: S101
    mrr_ci_low = float(mrr_ci["ci95_low"])
    mrr_strictly_positive = mrr_ci_low > 0.0
    latency_ok = p95_latency_ms < max_p95_ms
    adopted = mrr_strictly_positive and latency_ok
    return {
        "verdict": "adopted" if adopted else "not_adopted",
        "mrr_at_10_ci95_low": mrr_ci_low,
        "mrr_at_10_ci_excludes_zero_positive": mrr_strictly_positive,
        "p95_latency_ms": p95_latency_ms,
        "p95_under_250ms": latency_ok,
        "rule": (
            "Adopt only if paired 95% CI for MRR@10 strictly excludes 0 "
            "(ci95_low > 0) AND p95 < 250 ms."
        ),
    }


@dataclass(frozen=True)
class ChunkPosition:
    chunk_id: uuid.UUID
    document_title: str
    chunk_index: int
    page_start: int | None
    page_end: int | None


def categorise_misses_counts(
    miss_entries: Sequence[tuple[EvalQuestion, int | None, Sequence[SearchResultItem]]],
    chunk_positions: Sequence[ChunkPosition],
) -> dict[str, object]:
    """Categorise vector misses into counts ONLY (no titles, no text).

    Inspects rank 1 for rank-1 misses, top 5 for top-5 misses, and ALL 10 results
    for top-10 misses. Uses exact ``chunk_index +/- 1`` adjacency from Postgres.
    """
    by_id: dict[uuid.UUID, ChunkPosition] = {cp.chunk_id: cp for cp in chunk_positions}
    by_doc: dict[str, list[ChunkPosition]] = defaultdict(list)
    for cp in chunk_positions:
        by_doc[cp.document_title].append(cp)

    def _slice_counts(
        subset: Sequence[tuple[EvalQuestion, int | None, Sequence[SearchResultItem]]],
        inspect_k: int,
    ) -> dict[str, object]:
        def _empty_bucket() -> dict[str, int]:
            return {
                "total_misses": 0,
                "wrong_doc": 0,
                "right_doc_wrong_page": 0,
                "adjacent_chunk_idx_pm1": 0,
                "adjacent_page_pm1_non_adj_chunk": 0,
                "non_adjacent": 0,
            }

        overall = _empty_bucket()
        by_prefix: dict[str, dict[str, int]] = defaultdict(_empty_bucket)

        for q, _first_hit, items in subset:
            overall["total_misses"] += 1
            pb = by_prefix[q.prefix]
            pb["total_misses"] += 1

            exp_map = {e.document: set(e.pages) for e in q.expected}
            inspected = list(items[:inspect_k])
            same_doc_items = [it for it in inspected if it.document_title in exp_map]
            if not same_doc_items:
                overall["wrong_doc"] += 1
                pb["wrong_doc"] += 1
                continue

            overall["right_doc_wrong_page"] += 1
            pb["right_doc_wrong_page"] += 1

            is_chunk_adj = False
            is_page_adj = False
            for it in same_doc_items:
                doc_title = it.document_title
                exp_pages = exp_map[doc_title]
                doc_cps = by_doc.get(doc_title, [])
                exp_idxs = {
                    cp.chunk_index
                    for cp in doc_cps
                    if cp.page_start is not None
                    and cp.page_end is not None
                    and any(cp.page_start <= p <= cp.page_end for p in exp_pages)
                }
                ret_cp = by_id.get(it.chunk_id)
                if ret_cp is not None and any(abs(ret_cp.chunk_index - ei) == 1 for ei in exp_idxs):
                    is_chunk_adj = True
                    break
                if (
                    it.page_start is not None
                    and it.page_end is not None
                    and any(
                        abs(it.page_start - p) <= 1 or abs(it.page_end - p) <= 1 for p in exp_pages
                    )
                ):
                    is_page_adj = True

            if is_chunk_adj:
                overall["adjacent_chunk_idx_pm1"] += 1
                pb["adjacent_chunk_idx_pm1"] += 1
            elif is_page_adj:
                overall["adjacent_page_pm1_non_adj_chunk"] += 1
                pb["adjacent_page_pm1_non_adj_chunk"] += 1
            else:
                overall["non_adjacent"] += 1
                pb["non_adjacent"] += 1

        return {
            "inspected_top_k": inspect_k,
            "overall": overall,
            "by_prefix": dict(sorted(by_prefix.items())),
        }

    rank1 = [m for m in miss_entries if m[1] is None or m[1] > 1]
    top5 = [m for m in miss_entries if m[1] is None or m[1] > 5]
    top10 = [m for m in miss_entries if m[1] is None]
    return {
        "rank_1_misses": _slice_counts(rank1, 1),
        "top_5_misses": _slice_counts(top5, 5),
        "top_10_misses": _slice_counts(top10, 10),
    }


def compute_threshold_separation(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
) -> dict[str, object]:
    """Evaluate single-threshold separability between positive and unanswerable top-1 scores."""
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        return {
            "n_positive": n_pos,
            "n_negative": n_neg,
            "auroc": None,
            "best_threshold": None,
            "best_f1": None,
            "tpr_at_best": None,
            "fpr_at_best": None,
            "note": "n is too small to recommend a threshold",
        }

    # Exact Mann-Whitney U AUROC.
    wins = 0.0
    for p in pos_scores:
        for ng in neg_scores:
            if p > ng:
                wins += 1.0
            elif p == ng:
                wins += 0.5
    auroc = round(wins / (n_pos * n_neg), 4)

    unique_scores = sorted(set(pos_scores) | set(neg_scores))
    candidates: list[float] = [unique_scores[0] - 1e-6]
    for i in range(len(unique_scores) - 1):
        candidates.append((unique_scores[i] + unique_scores[i + 1]) / 2.0)
    candidates.append(unique_scores[-1] + 1e-6)

    best_f1 = -1.0
    best_tau = candidates[0]
    best_tpr = 0.0
    best_fpr = 0.0
    for tau in candidates:
        tp = sum(1 for p in pos_scores if p >= tau)
        fp = sum(1 for ng in neg_scores if ng >= tau)
        fn = n_pos - tp
        denom = (2 * tp) + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_tau = tau
            best_tpr = tp / n_pos
            best_fpr = fp / n_neg

    return {
        "n_positive": n_pos,
        "n_negative": n_neg,
        "auroc": auroc,
        "best_threshold": round(best_tau, 4),
        "best_f1": round(best_f1, 4),
        "tpr_at_best": round(best_tpr, 4),
        "fpr_at_best": round(best_fpr, 4),
        "note": "n is too small to recommend a threshold",
    }


def _summarize_answerable_group(
    records: Sequence[dict[str, object]],
) -> dict[str, object]:
    r1_vals: list[float] = []
    r5_vals: list[float] = []
    r10_vals: list[float] = []
    d1_vals: list[float] = []
    d5_vals: list[float] = []
    d10_vals: list[float] = []
    mrr_vals: list[float] = []

    for rec in records:
        page_rank = rec["first_page_hit_rank"]
        doc_rank = rec["first_doc_hit_rank"]
        assert page_rank is None or isinstance(page_rank, int)  # noqa: S101
        assert doc_rank is None or isinstance(doc_rank, int)  # noqa: S101

        r1_vals.append(1.0 if page_rank is not None and page_rank <= 1 else 0.0)
        r5_vals.append(1.0 if page_rank is not None and page_rank <= 5 else 0.0)
        r10_vals.append(1.0 if page_rank is not None and page_rank <= 10 else 0.0)
        d1_vals.append(1.0 if doc_rank is not None and doc_rank <= 1 else 0.0)
        d5_vals.append(1.0 if doc_rank is not None and doc_rank <= 5 else 0.0)
        d10_vals.append(1.0 if doc_rank is not None and doc_rank <= 10 else 0.0)
        mrr_vals.append((1.0 / page_rank) if page_rank is not None and page_rank <= 10 else 0.0)

    def _ci_dict(vals: Sequence[float]) -> dict[str, float]:
        mean_v, lo, hi = bootstrap_mean_ci(vals)
        return {"mean": mean_v, "ci95_low": lo, "ci95_high": hi}

    return {
        "n_answerable": len(records),
        "recall_at_1": _ci_dict(r1_vals),
        "recall_at_5": _ci_dict(r5_vals),
        "recall_at_10": _ci_dict(r10_vals),
        "doc_recall_at_1": _ci_dict(d1_vals),
        "doc_recall_at_5": _ci_dict(d5_vals),
        "doc_recall_at_10": _ci_dict(d10_vals),
        "mrr_at_10": _ci_dict(mrr_vals),
    }


def build_keyword_or_tsquery_text(plain_tsquery_str: str) -> str | None:
    """Convert PostgreSQL ``plainto_tsquery`` text (``'a' & 'b'``) to OR (``'a' | 'b'``)."""
    cleaned = plain_tsquery_str.strip()
    if not cleaned:
        return None
    return cleaned.replace(" & ", " | ")


async def _eval_keyword_or_search(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    query: str,
    top_k: int,
) -> SearchResponse:
    """Eval-only keyword_or variant (OR of English lexemes ranked by ts_rank_cd)."""
    raw_plain = (
        await session.execute(select(cast(func.plainto_tsquery("english", query), Text)))
    ).scalar_one_or_none()
    or_query_text = build_keyword_or_tsquery_text(raw_plain or "")
    if not or_query_text:
        return SearchResponse(mode="keyword", total_returned=0, items=[])

    ts_query = func.to_tsquery("english", or_query_text)
    rank_expr = func.ts_rank_cd(Chunk.tsv, ts_query)
    stmt = (
        select(
            Chunk.id.label("chunk_id"),
            Chunk.document_id.label("document_id"),
            Document.title.label("document_title"),
            Chunk.content.label("content"),
            Chunk.page_start.label("page_start"),
            Chunk.page_end.label("page_end"),
            Chunk.char_start.label("char_start"),
            Chunk.char_end.label("char_end"),
            rank_expr.label("score"),
        )
        .join(
            Document,
            (Document.id == Chunk.document_id) & (Document.user_id == Chunk.user_id),
        )
        .where(
            Chunk.user_id == user_id,
            Document.user_id == user_id,
            Document.deleted_at.is_(None),
            Chunk.version == Document.active_version,
            Chunk.tsv.op("@@")(ts_query),
        )
        .order_by(rank_expr.desc(), Chunk.id.asc())
        .limit(top_k)
    )
    rows = (await session.execute(stmt)).all()
    items = [
        SearchResultItem(
            chunk_id=row.chunk_id,
            document_id=row.document_id,
            document_title=row.document_title,
            page_start=row.page_start,
            page_end=row.page_end,
            char_start=row.char_start,
            char_end=row.char_end,
            score=float(row.score),
            snippet=build_plain_snippet(row.content, query),
        )
        for row in rows
    ]
    return SearchResponse(mode="keyword", total_returned=len(items), items=items)


def _embedder_for_mode(settings: Settings, spec: EvalModeSpec) -> Embedder | None:
    if spec.kind not in ("vector", "hybrid_rrf"):
        return None
    if spec.use_query_prefix:
        return get_query_embedder(settings)
    no_prefix_settings = settings.model_copy(update={"embedding_query_prefix": ""})
    return get_query_embedder(no_prefix_settings)


async def _run_single_query(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    settings: Settings,
    vector_store: PgVectorStore,
    embed_semaphore: asyncio.Semaphore,
    user_id: uuid.UUID,
    spec: EvalModeSpec,
    query_text: str,
    top_k: int,
    embedder: Embedder | None,
) -> SearchResponse:
    async with session_factory() as session:
        await session.execute(text("SET TRANSACTION READ ONLY"))
        if spec.kind == "keyword_or":
            return await _eval_keyword_or_search(
                session,
                user_id=user_id,
                query=query_text,
                top_k=top_k,
            )
        mode_settings = settings.model_copy(
            update={
                "vector_search_strategy": spec.strategy,
                "embedding_query_prefix": (
                    settings.embedding_query_prefix if spec.use_query_prefix else ""
                ),
            }
        )
        if spec.kind == "hybrid_rrf":
            vec_payload = SearchRequest(
                query=query_text,
                mode="vector",
                top_k=spec.candidate_depth,
            )
            vec_resp = await execute_search(
                session,
                settings=mode_settings,
                vector_store=vector_store,
                embed_semaphore=embed_semaphore,
                user_id=user_id,
                payload=vec_payload,
                embedder=embedder,
            )
            lex_resp = await _eval_keyword_or_search(
                session,
                user_id=user_id,
                query=query_text,
                top_k=spec.candidate_depth,
            )
            fused = fuse_reciprocal_rank(
                vec_resp.items,
                lex_resp.items,
                k=spec.rrf_k,
                top_k=top_k,
            )
            return SearchResponse(mode="vector", total_returned=len(fused), items=fused)

        api_mode = "vector" if spec.kind == "vector" else "keyword"
        payload = SearchRequest(query=query_text, mode=api_mode, top_k=top_k)
        return await execute_search(
            session,
            settings=mode_settings,
            vector_store=vector_store,
            embed_semaphore=embed_semaphore,
            user_id=user_id,
            payload=payload,
            embedder=embedder,
        )


async def _load_chunk_positions(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    user_id: uuid.UUID,
) -> list[ChunkPosition]:
    """Load active chunk positions (read-only) for exact chunk_index +/- 1 miss analysis."""
    async with session_factory() as session:
        await session.execute(text("SET TRANSACTION READ ONLY"))
        rows = (
            await session.execute(
                select(
                    Chunk.id,
                    Document.title,
                    Chunk.chunk_index,
                    Chunk.page_start,
                    Chunk.page_end,
                )
                .join(
                    Document,
                    (Document.id == Chunk.document_id) & (Document.user_id == Chunk.user_id),
                )
                .where(
                    Chunk.user_id == user_id,
                    Document.user_id == user_id,
                    Document.deleted_at.is_(None),
                    Chunk.version == Document.active_version,
                )
            )
        ).all()
        return [
            ChunkPosition(
                chunk_id=r.id,
                document_title=r.title,
                chunk_index=int(r.chunk_index),
                page_start=r.page_start,
                page_end=r.page_end,
            )
            for r in rows
        ]


async def _run_exploratory_sensitivity(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    settings: Settings,
    vector_store: PgVectorStore,
    embed_semaphore: asyncio.Semaphore,
    user_id: uuid.UUID,
    questions: Sequence[EvalQuestion],
    baseline_records: Sequence[dict[str, object]],
    top_k: int,
) -> dict[str, object]:
    """Run exploratory RRF sensitivity grid (k in 20/60, depth in 20/50/100).

    Clearly labelled exploratory and NEVER used to select the production config.
    """
    max_depth = max(_SENSITIVITY_DEPTHS)
    embedder = get_query_embedder(settings)
    answerable_qs = [q for q in questions if q.answerable]

    vec_candidates: dict[str, list[SearchResultItem]] = {}
    lex_candidates: dict[str, list[SearchResultItem]] = {}

    for q in answerable_qs:
        async with embed_semaphore:
            query_vec = await asyncio.to_thread(embedder.embed_query, q.question)
        async with session_factory() as session:
            await session.execute(text("SET TRANSACTION READ ONLY"))
            vec_hits = await vector_store.search(
                session,
                user_id=user_id,
                query_vector=query_vec,
                model=embedder.model_name,
                top_k=max_depth,
                ef_search=settings.hnsw_ef_search,
                iterative_scan=settings.hnsw_iterative_scan,
                max_scan_tuples=settings.hnsw_max_scan_tuples,
                strategy=settings.vector_search_strategy,
            )
            vec_candidates[q.id] = [
                SearchResultItem(
                    chunk_id=h.chunk_id,
                    document_id=h.document_id,
                    document_title=h.document_title,
                    page_start=h.page_start,
                    page_end=h.page_end,
                    char_start=h.char_start,
                    char_end=h.char_end,
                    score=h.score,
                    snippet=build_plain_snippet(h.content, q.question),
                )
                for h in vec_hits
            ]
            lex_resp = await _eval_keyword_or_search(
                session,
                user_id=user_id,
                query=q.question,
                top_k=max_depth,
            )
            lex_candidates[q.id] = list(lex_resp.items)

    grid: dict[str, object] = {}
    for k_val in _SENSITIVITY_KS:
        for depth in _SENSITIVITY_DEPTHS:
            label = f"hybrid_rrf_k{k_val}_d{depth}"
            recs: list[dict[str, object]] = []
            for q in answerable_qs:
                fused = fuse_reciprocal_rank(
                    vec_candidates[q.id][:depth],
                    lex_candidates[q.id][:depth],
                    k=k_val,
                    top_k=top_k,
                )
                first_page_rank: int | None = None
                first_doc_rank: int | None = None
                for rank_idx, item in enumerate(fused, start=1):
                    if first_doc_rank is None and is_doc_hit(item, q.expected):
                        first_doc_rank = rank_idx
                    if first_page_rank is None and is_page_hit(item, q.expected):
                        first_page_rank = rank_idx
                        break
                recs.append(
                    {
                        "id": q.id,
                        "prefix": q.prefix,
                        "first_page_hit_rank": first_page_rank,
                        "first_doc_hit_rank": first_doc_rank,
                    }
                )
            paired = compute_paired_comparison(
                recs,
                baseline_records,
                comparison_type="exploratory",
            )
            grid[label] = {
                "rrf_k": k_val,
                "candidate_depth": depth,
                "comparison_type": "exploratory",
                "overall": _summarize_answerable_group(recs),
                "paired_vs_vector_prefix_auto": paired,
            }

    return {
        "comparison_type": "exploratory",
        "note": "Exploratory sensitivity grid only; never used to choose production config.",
        "grid": grid,
    }


async def _resolve_user_and_titles(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    user_email: str | None,
    user_id: uuid.UUID | None,
) -> tuple[uuid.UUID, set[str]]:
    async with session_factory() as session:
        await session.execute(text("SET TRANSACTION READ ONLY"))
        if user_id is not None:
            uid = (
                await session.execute(select(User.id).where(User.id == user_id))
            ).scalar_one_or_none()
            if uid is None:
                raise ValueError(f"User not found for user_id={user_id}")
        elif user_email is not None:
            uid = (
                await session.execute(
                    select(User.id).where(func.lower(User.email) == user_email.strip().lower())
                )
            ).scalar_one_or_none()
            if uid is None:
                raise ValueError(f"User not found for user_email={user_email!r}")
        else:
            all_ids = list((await session.execute(select(User.id))).scalars().all())
            if len(all_ids) != 1:
                raise ValueError(
                    f"Expected exactly 1 user when --user-email/--user-id omitted; "
                    f"found {len(all_ids)}. Pass --user-email or --user-id."
                )
            uid = all_ids[0]

        titles = set(
            (
                await session.execute(
                    select(Document.title).where(
                        Document.user_id == uid,
                        Document.deleted_at.is_(None),
                    )
                )
            )
            .scalars()
            .all()
        )
        return uid, titles


async def run_evaluation(
    *,
    settings: Settings,
    questions: Sequence[EvalQuestion],
    user_email: str | None = None,
    user_id: uuid.UUID | None = None,
    top_k: int = 10,
    repeats: int = 3,
    modes: Sequence[EvalModeSpec] = DEFAULT_MODES,
    misses_out: Path | None = None,
    include_sensitivity: bool = False,
) -> dict[str, object]:
    """Run read-only evaluation across all configured modes and return aggregate-only summary."""
    engine = create_engine(settings)
    try:
        session_factory = create_session_factory(engine)
        resolved_uid, available_titles = await _resolve_user_and_titles(
            session_factory,
            user_email=user_email,
            user_id=user_id,
        )
        validate_expected_titles(questions, available_titles)
        chunk_positions = await _load_chunk_positions(session_factory, user_id=resolved_uid)

        vector_store = PgVectorStore()
        embed_semaphore = asyncio.Semaphore(settings.query_embedding_max_concurrency)
        warmup_qs = list(questions[: min(3, len(questions))])

        mode_summaries: dict[str, dict[str, object]] = {}
        mode_records: dict[str, list[dict[str, object]]] = {}
        baseline_miss_entries: list[
            tuple[EvalQuestion, int | None, Sequence[SearchResultItem]]
        ] = []
        miss_rows: list[dict[str, object]] = []

        for spec in modes:
            embedder = _embedder_for_mode(settings, spec)

            # Warmup pass (discarded from latency measurements).
            for wq in warmup_qs:
                await _run_single_query(
                    session_factory,
                    settings=settings,
                    vector_store=vector_store,
                    embed_semaphore=embed_semaphore,
                    user_id=resolved_uid,
                    spec=spec,
                    query_text=wq.question,
                    top_k=top_k,
                    embedder=embedder,
                )

            answerable_records: list[dict[str, object]] = []
            by_prefix: dict[str, list[dict[str, object]]] = defaultdict(list)
            all_answerable_top1_scores: list[float] = []
            correct_top1_scores: list[float] = []
            unanswerable_top1_scores: list[float] = []
            unanswerable_nonzero_scores: list[float] = []
            unanswerable_zero_results = 0
            latencies_ms: list[float] = []
            default_floor = -1.0 if spec.kind == "vector" else 0.0

            for q in questions:
                last_resp: SearchResponse | None = None
                for _ in range(max(1, repeats)):
                    t0 = time.perf_counter()
                    last_resp = await _run_single_query(
                        session_factory,
                        settings=settings,
                        vector_store=vector_store,
                        embed_semaphore=embed_semaphore,
                        user_id=resolved_uid,
                        spec=spec,
                        query_text=q.question,
                        top_k=top_k,
                        embedder=embedder,
                    )
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                assert last_resp is not None  # noqa: S101
                items = last_resp.items
                top1_score = items[0].score if items else default_floor

                if q.answerable:
                    first_page_rank: int | None = None
                    first_doc_rank: int | None = None
                    for rank_idx, item in enumerate(items, start=1):
                        if first_doc_rank is None and is_doc_hit(item, q.expected):
                            first_doc_rank = rank_idx
                        if first_page_rank is None and is_page_hit(item, q.expected):
                            first_page_rank = rank_idx
                            break

                    rec: dict[str, object] = {
                        "id": q.id,
                        "prefix": q.prefix,
                        "first_page_hit_rank": first_page_rank,
                        "first_doc_hit_rank": first_doc_rank,
                    }
                    answerable_records.append(rec)
                    by_prefix[q.prefix].append(rec)
                    all_answerable_top1_scores.append(top1_score)
                    if first_page_rank == 1:
                        correct_top1_scores.append(top1_score)

                    if spec.name == _BASELINE_MODE_NAME:
                        baseline_miss_entries.append((q, first_page_rank, items))

                    if first_page_rank is None or first_page_rank > 1:
                        miss_rows.append(
                            {
                                "mode": spec.name,
                                "id": q.id,
                                "prefix": q.prefix,
                                "first_page_hit_rank": first_page_rank,
                                "first_doc_hit_rank": first_doc_rank,
                                "expected": [
                                    {"document": e.document, "pages": list(e.pages)}
                                    for e in q.expected
                                ],
                                "returned_top10": [
                                    {
                                        "chunk_id": str(it.chunk_id),
                                        "document": it.document_title,
                                        "page_start": it.page_start,
                                        "page_end": it.page_end,
                                        "score": round(it.score, 6),
                                    }
                                    for it in items[:10]
                                ],
                            }
                        )
                else:
                    unanswerable_top1_scores.append(top1_score)
                    if items:
                        unanswerable_nonzero_scores.append(items[0].score)
                    else:
                        unanswerable_zero_results += 1

            unans_stats: dict[str, object] = {
                "n_unanswerable": len(unanswerable_top1_scores),
                "zero_result_count": unanswerable_zero_results,
                "top1_score_min": (
                    round(min(unanswerable_nonzero_scores), 6)
                    if unanswerable_nonzero_scores
                    else None
                ),
                "top1_score_median": (
                    round(statistics.median(unanswerable_nonzero_scores), 6)
                    if unanswerable_nonzero_scores
                    else None
                ),
                "top1_score_max": (
                    round(max(unanswerable_nonzero_scores), 6)
                    if unanswerable_nonzero_scores
                    else None
                ),
                "threshold_vs_all_answerable": compute_threshold_separation(
                    all_answerable_top1_scores, unanswerable_top1_scores
                ),
                "threshold_vs_correct_top1_only": compute_threshold_separation(
                    correct_top1_scores, unanswerable_top1_scores
                ),
            }

            grouped_metrics = {
                prefix: _summarize_answerable_group(recs)
                for prefix, recs in sorted(by_prefix.items())
            }

            mode_records[spec.name] = answerable_records
            mode_summaries[spec.name] = {
                "overall": _summarize_answerable_group(answerable_records),
                "by_prefix": grouped_metrics,
                "unanswerable": unans_stats,
                "latency_ms": {
                    "n_runs": len(latencies_ms),
                    "repeats_per_query": max(1, repeats),
                    "p50": _percentile(latencies_ms, 50.0),
                    "p95": _percentile(latencies_ms, 95.0),
                },
            }

        # Paired bootstrap CIs vs vector_prefix_auto (only hybrid_rrf_k60_d50 is confirmatory).
        confirmatory_verdict: dict[str, object] | None = None
        if _BASELINE_MODE_NAME in mode_records:
            base_recs = mode_records[_BASELINE_MODE_NAME]
            for mode_name, recs in mode_records.items():
                if mode_name == _BASELINE_MODE_NAME:
                    continue
                comp_type = (
                    "confirmatory" if mode_name == _CONFIRMATORY_HYBRID_MODE_NAME else "exploratory"
                )
                paired = compute_paired_comparison(
                    recs,
                    base_recs,
                    comparison_type=comp_type,
                )
                mode_summaries[mode_name]["paired_vs_vector_prefix_auto"] = paired
                if mode_name == _CONFIRMATORY_HYBRID_MODE_NAME:
                    lat_block = mode_summaries[mode_name]["latency_ms"]
                    assert isinstance(lat_block, dict)  # noqa: S101
                    paired_overall = paired["overall"]
                    assert isinstance(paired_overall, dict)  # noqa: S101
                    confirmatory_verdict = evaluate_adoption_verdict(
                        paired_overall,
                        p95_latency_ms=float(lat_block["p95"]),
                    )
                    mode_summaries[mode_name]["adoption_verdict"] = confirmatory_verdict

        miss_categories: dict[str, object] | None = None
        if baseline_miss_entries:
            miss_categories = categorise_misses_counts(baseline_miss_entries, chunk_positions)

        exploratory_sensitivity: dict[str, object] | None = None
        if include_sensitivity and _BASELINE_MODE_NAME in mode_records:
            exploratory_sensitivity = await _run_exploratory_sensitivity(
                session_factory,
                settings=settings,
                vector_store=vector_store,
                embed_semaphore=embed_semaphore,
                user_id=resolved_uid,
                questions=questions,
                baseline_records=mode_records[_BASELINE_MODE_NAME],
                top_k=top_k,
            )

        if misses_out is not None:
            misses_out.parent.mkdir(parents=True, exist_ok=True)
            with misses_out.open("w", encoding="utf-8") as fh:
                for row in miss_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        prefix_counts: dict[str, dict[str, int]] = defaultdict(
            lambda: {"answerable": 0, "unanswerable": 0}
        )
        for q in questions:
            key = "answerable" if q.answerable else "unanswerable"
            prefix_counts[q.prefix][key] += 1

        report: dict[str, object] = {
            "total_questions": len(questions),
            "answerable_questions": sum(1 for q in questions if q.answerable),
            "unanswerable_questions": sum(1 for q in questions if not q.answerable),
            "counts_by_prefix": dict(sorted(prefix_counts.items())),
            "top_k": top_k,
            "repeats": max(1, repeats),
            "warmup_queries_discarded": len(warmup_qs),
            "modes": mode_summaries,
        }
        if confirmatory_verdict is not None:
            report["confirmatory_adoption_verdict"] = confirmatory_verdict
        if miss_categories is not None:
            report["vector_prefix_auto_miss_categories"] = miss_categories
        if exploratory_sensitivity is not None:
            report["exploratory_sensitivity"] = exploratory_sensitivity
        return report
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only search quality and latency evaluation runner (Phase 3.4 / 3.4b)."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        required=True,
        help="Path to external JSONL question file (never committed).",
    )
    parser.add_argument("--user-email", type=str, default=None, help="Target user email.")
    parser.add_argument("--user-id", type=str, default=None, help="Target user UUID.")
    parser.add_argument("--top-k", type=int, default=10, help="Top-K results per query (1..50).")
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timed repetitions per query after warmup (default: 3).",
    )
    parser.add_argument(
        "--misses-out",
        type=Path,
        default=None,
        help="Optional local/git-ignored JSONL path for per-question misses.",
    )
    parser.add_argument(
        "--include-sensitivity",
        action="store_true",
        help="Include exploratory RRF sensitivity table (k=20/60, depth=20/50/100).",
    )
    args = parser.parse_args(argv)

    questions = load_questions(args.questions)
    settings = get_settings()
    uid = uuid.UUID(args.user_id) if args.user_id else None

    coro = run_evaluation(
        settings=settings,
        questions=questions,
        user_email=args.user_email,
        user_id=uid,
        top_k=args.top_k,
        repeats=args.repeats,
        misses_out=args.misses_out,
        include_sensitivity=args.include_sensitivity,
    )
    if sys.platform == "win32":
        report = asyncio.run(coro, loop_factory=asyncio.SelectorEventLoop)
    else:
        report = asyncio.run(coro)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
