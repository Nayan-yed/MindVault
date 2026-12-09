"""Unit and DB integration tests for Phase 3.4 search evaluation runner."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.eval.search_eval import (
    DEFAULT_MODES,
    ChunkPosition,
    EvalQuestion,
    ExpectedTarget,
    bootstrap_mean_ci,
    bootstrap_paired_delta_ci,
    build_keyword_or_tsquery_text,
    categorise_misses_counts,
    compute_threshold_separation,
    evaluate_adoption_verdict,
    fuse_reciprocal_rank,
    is_doc_hit,
    is_page_hit,
    load_questions,
    run_evaluation,
    validate_expected_titles,
)
from app.ingestion.embeddings import DeterministicFakeEmbedder, compute_content_hash
from app.models.chunk import Chunk
from app.models.chunk_embedding import ChunkEmbedding
from app.models.document import Document
from app.models.user import User
from app.schemas.search import SearchResultItem
from tests.conftest import make_settings


def _item(
    title: str,
    page_start: int | None,
    page_end: int | None,
    score: float = 0.8,
) -> SearchResultItem:
    return SearchResultItem(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_title=title,
        page_start=page_start,
        page_end=page_end,
        char_start=0,
        char_end=100,
        score=score,
        snippet="snippet",
    )


def test_load_questions_valid_and_prefixes(tmp_path: Path) -> None:
    p = tmp_path / "qs.jsonl"
    rows = [
        {
            "id": "q01",
            "question": "What is attention?",
            "expected": [{"document": "Notes \u2013 Part 1", "pages": [2, 3]}],
            "answerable": True,
        },
        {
            "id": "r01",
            "question": "Who won the race?",
            "expected": [],
            "answerable": False,
        },
    ]
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    qs = load_questions(p)
    assert len(qs) == 2
    assert qs[0].prefix == "q"
    assert qs[0].expected[0].document == "Notes \u2013 Part 1"
    assert qs[0].expected[0].pages == (2, 3)
    assert qs[1].prefix == "r"
    assert qs[1].answerable is False
    assert qs[1].expected == ()


@pytest.mark.parametrize(
    "bad_line,match",
    [
        ("{not-json", "invalid JSON"),
        ('{"id":"q1","question":"hi","expected":[],"answerable":true}', "requires non-empty"),
        (
            '{"id":"q1","question":"hi","expected":[{"document":"A","pages":[1]}],"answerable":false}',
            "requires expected=\\[\\]",
        ),
        (
            '{"id":"q1","question":"hi","expected":[{"document":"A","pages":[0]}],"answerable":true}',
            "ints >= 1",
        ),
        (
            '{"id":"q1","question":"hi","expected":[{"document":"A","pages":[true]}],"answerable":true}',
            "ints >= 1",
        ),
    ],
)
def test_load_questions_rejects_invalid_entries(tmp_path: Path, bad_line: str, match: str) -> None:
    p = tmp_path / "bad.jsonl"
    p.write_text(bad_line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_questions(p)


def test_load_questions_rejects_duplicate_ids(tmp_path: Path) -> None:
    p = tmp_path / "dup.jsonl"
    line = json.dumps(
        {
            "id": "q01",
            "question": "Duplicate?",
            "expected": [{"document": "Doc", "pages": [1]}],
            "answerable": True,
        }
    )
    p.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate question id"):
        load_questions(p)


def test_validate_expected_titles_exact_unicode_match() -> None:
    qs = [
        EvalQuestion(
            id="r01",
            question="Test?",
            expected=(ExpectedTarget(document="Novel \u2013 Y3V1", pages=(10,)),),
            answerable=True,
        )
    ]
    # Exact en-dash matches.
    validate_expected_titles(qs, {"Novel \u2013 Y3V1", "Other"})

    # ASCII hyphen instead of en-dash must fail loudly listing the unknown title.
    with pytest.raises(ValueError, match="Novel \u2013 Y3V1"):
        validate_expected_titles(qs, {"Novel - Y3V1"})


def test_page_hit_and_doc_hit() -> None:
    expected = (ExpectedTarget(document="Doc A", pages=(5, 6)),)
    assert is_page_hit(_item("Doc A", 4, 5), expected) is True
    assert is_page_hit(_item("Doc A", 6, 8), expected) is True
    assert is_page_hit(_item("Doc A", 1, 4), expected) is False
    assert is_page_hit(_item("Doc A", None, None), expected) is False
    assert is_page_hit(_item("Doc B", 5, 5), expected) is False

    assert is_doc_hit(_item("Doc A", 1, 2), expected) is True
    assert is_doc_hit(_item("Doc B", 5, 5), expected) is False


def test_bootstrap_mean_ci_bounds() -> None:
    assert bootstrap_mean_ci([]) == (0.0, 0.0, 0.0)
    assert bootstrap_mean_ci([1.0]) == (1.0, 1.0, 1.0)
    mean_v, lo, hi = bootstrap_mean_ci([1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    assert lo <= mean_v <= hi
    assert mean_v == pytest.approx(0.625, abs=1e-4)


def test_compute_threshold_separation() -> None:
    perfect = compute_threshold_separation([0.85, 0.90, 0.80], [0.30, 0.40])
    assert perfect["n_positive"] == 3
    assert perfect["n_negative"] == 2
    assert perfect["auroc"] == 1.0
    assert perfect["best_f1"] == 1.0
    assert perfect["tpr_at_best"] == 1.0
    assert perfect["fpr_at_best"] == 0.0
    assert perfect["note"] == "n is too small to recommend a threshold"

    empty = compute_threshold_separation([], [0.40])
    assert empty["auroc"] is None
    assert empty["note"] == "n is too small to recommend a threshold"


def test_build_keyword_or_tsquery_text() -> None:
    assert build_keyword_or_tsquery_text("'alpha' & 'beta' & 'gamma'") == (
        "'alpha' | 'beta' | 'gamma'"
    )
    assert build_keyword_or_tsquery_text("'single'") == "'single'"
    assert build_keyword_or_tsquery_text("   ") is None


def test_fuse_reciprocal_rank_scoring_and_tiebreak() -> None:
    c1 = _item("Doc A", 1, 1, score=0.9)
    c2 = _item("Doc A", 2, 2, score=0.8)
    c3 = _item("Doc B", 3, 3, score=0.7)

    # c2 appears in both (vec rank 2, lex rank 1); c1 only vec rank 1; c3 only lex rank 2.
    fused = fuse_reciprocal_rank([c1, c2], [c2, c3], k=60, top_k=2)
    assert len(fused) == 2
    assert fused[0].chunk_id == c2.chunk_id
    assert fused[0].score == pytest.approx((1.0 / 62.0) + (1.0 / 61.0), abs=1e-9)
    # Tie-break: c1 (vec rank 1, score 1/61) beats c3 (lex rank 2, score 1/62).
    assert fused[1].chunk_id == c1.chunk_id
    assert fused[1].score == pytest.approx(1.0 / 61.0, abs=1e-9)

    # Exact score tie: vec rank 1 vs lex rank 1 -> vector rank wins deterministically.
    tie_fused = fuse_reciprocal_rank([c1], [c3], k=60, top_k=2)
    assert [x.chunk_id for x in tie_fused] == [c1.chunk_id, c3.chunk_id]


def test_bootstrap_paired_delta_ci_and_adoption_verdict() -> None:
    # Strictly positive improvement across all items -> CI excludes zero.
    pos: dict[str, Any] = bootstrap_paired_delta_ci(
        [1.0, 1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5, 0.5]
    )
    assert pos["mean_delta"] == pytest.approx(0.5, abs=1e-4)
    assert pos["excludes_zero"] is True
    assert float(pos["ci95_low"]) > 0.0

    # Adopted when MRR CI > 0 AND p95 < 250ms; not adopted if p95 >= 250ms.
    v_ok = evaluate_adoption_verdict({"mrr_at_10": pos}, p95_latency_ms=140.0)
    assert v_ok["verdict"] == "adopted"
    v_slow = evaluate_adoption_verdict({"mrr_at_10": pos}, p95_latency_ms=250.0)
    assert v_slow["verdict"] == "not_adopted"

    # Positive mean but CI includes zero -> strictly not_adopted regardless of mean!
    noisy: dict[str, Any] = bootstrap_paired_delta_ci(
        [1.0, 0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]
    )
    assert float(noisy["mean_delta"]) > 0.0
    assert float(noisy["ci95_low"]) <= 0.0
    v_noisy = evaluate_adoption_verdict({"mrr_at_10": noisy}, p95_latency_ms=80.0)
    assert v_noisy["verdict"] == "not_adopted"


def test_categorise_misses_inspects_all_10_and_exact_chunk_index() -> None:
    # Build a document with 3 sequential chunks: idx 0 (p.1), idx 1 (p.2), idx 2 (p.5).
    c0 = _item("Doc A", 1, 1)
    c1 = _item("Doc A", 2, 2)
    c2 = _item("Doc A", 5, 5)
    other_items = [_item("Doc B", i, i) for i in range(1, 9)]
    positions = [
        ChunkPosition(c0.chunk_id, "Doc A", 0, 1, 1),
        ChunkPosition(c1.chunk_id, "Doc A", 1, 2, 2),
        ChunkPosition(c2.chunk_id, "Doc A", 2, 5, 5),
    ]

    # q01 expects Doc A page 2 (chunk idx 1). Returned list has 7 wrong-doc items,
    # then c0 (chunk idx 0) at rank 8:
    # - top-5 miss inspection sees ranks 1..5 -> wrong_doc
    # - top-10 miss inspection sees ALL 10 -> right_doc_wrong_page + adjacent_chunk_idx_pm1
    q01 = EvalQuestion(
        id="q01",
        question="Q?",
        expected=(ExpectedTarget("Doc A", (2,)),),
        answerable=True,
    )
    items_q01 = [*other_items[:7], c0, other_items[7], c2]
    cats: dict[str, Any] = categorise_misses_counts([(q01, None, items_q01)], positions)

    assert cats["top_5_misses"]["inspected_top_k"] == 5
    assert cats["top_5_misses"]["overall"]["wrong_doc"] == 1
    assert cats["top_5_misses"]["overall"]["right_doc_wrong_page"] == 0

    assert cats["top_10_misses"]["inspected_top_k"] == 10
    assert cats["top_10_misses"]["overall"]["wrong_doc"] == 0
    assert cats["top_10_misses"]["overall"]["right_doc_wrong_page"] == 1
    assert cats["top_10_misses"]["overall"]["adjacent_chunk_idx_pm1"] == 1
    assert cats["top_10_misses"]["overall"]["non_adjacent"] == 0


@pytest.mark.asyncio
async def test_run_evaluation_end_to_end_and_privacy(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    user = User(
        email="eval-user@example.com",
        password_hash="not-a-real-hash",
    )
    db_session.add(user)
    await db_session.flush()

    doc_title_1 = "Study Guide \u2013 Alpha"
    doc_title_2 = "Study Guide Beta"
    doc1 = Document(
        user_id=user.id,
        title=doc_title_1,
        original_filename="alpha.pdf",
        mime_type="application/pdf",
        size_bytes=100,
        sha256="a" * 64,
        storage_key=f"{user.id}/alpha.pdf",
        status="ready",
        active_version=1,
    )
    doc2 = Document(
        user_id=user.id,
        title=doc_title_2,
        original_filename="beta.pdf",
        mime_type="application/pdf",
        size_bytes=100,
        sha256="b" * 64,
        storage_key=f"{user.id}/beta.pdf",
        status="ready",
        active_version=1,
    )
    db_session.add_all([doc1, doc2])
    await db_session.flush()

    embedder = DeterministicFakeEmbedder()
    chunks_spec = [
        (
            doc1,
            0,
            2,
            2,
            "Quantum entanglement allows correlated particle measurements across distance.",
        ),
        (
            doc2,
            0,
            7,
            8,
            "Photosynthesis converts solar photons into chemical energy inside chloroplasts.",
        ),
    ]
    for doc, idx, p_start, p_end, content in chunks_spec:
        chunk = Chunk(
            document_id=doc.id,
            user_id=user.id,
            version=1,
            chunk_index=idx,
            content=content,
            content_hash=compute_content_hash(content),
            token_count=len(content.split()),
            page_start=p_start,
            page_end=p_end,
            char_start=0,
            char_end=len(content),
        )
        db_session.add(chunk)
        await db_session.flush()
        vec = embedder.embed_passages([content])[0]
        db_session.add(
            ChunkEmbedding(
                chunk_id=chunk.id,
                user_id=user.id,
                model=embedder.model_name,
                content_hash=chunk.content_hash,
                embedding=vec,
            )
        )
    await db_session.commit()

    questions = [
        EvalQuestion(
            id="q01",
            question="quantum entanglement nonexistenttermxyz",
            expected=(ExpectedTarget(document=doc_title_1, pages=(2,)),),
            answerable=True,
        ),
        EvalQuestion(
            id="r01",
            question="photosynthesis chloroplasts solar",
            expected=(ExpectedTarget(document=doc_title_2, pages=(7,)),),
            answerable=True,
        ),
        EvalQuestion(
            id="r02",
            question="medieval catapult trebuchet siege",
            expected=(),
            answerable=False,
        ),
    ]

    misses_path = tmp_path / "misses.jsonl"
    settings = make_settings(embedding_backend="fake")
    summary: dict[str, Any] = await run_evaluation(
        settings=settings,
        questions=questions,
        user_email="eval-user@example.com",
        top_k=5,
        repeats=3,
        modes=DEFAULT_MODES,
        misses_out=misses_path,
        include_sensitivity=True,
    )

    assert summary["total_questions"] == 3
    assert summary["answerable_questions"] == 2
    assert summary["unanswerable_questions"] == 1
    assert summary["repeats"] == 3

    modes = summary["modes"]
    assert isinstance(modes, dict)
    for mode_name in (
        "vector_prefix_auto",
        "vector_noprefix_auto",
        "vector_prefix_exact",
        "keyword_and",
        "keyword_or",
        "hybrid_rrf_k60_d50",
    ):
        m = modes[mode_name]
        assert m["latency_ms"]["n_runs"] == 9  # 3 questions * 3 repeats
        assert set(m["by_prefix"].keys()) == {"q", "r"}
        assert "doc_recall_at_1" in m["overall"]
        assert "recall_at_1" in m["overall"]
        assert "mrr_at_10" in m["overall"]
        assert (
            m["unanswerable"]["threshold_vs_all_answerable"]["note"]
            == "n is too small to recommend a threshold"
        )
        assert (
            m["unanswerable"]["threshold_vs_correct_top1_only"]["note"]
            == "n is too small to recommend a threshold"
        )

    # Confirmatory vs exploratory paired CI labels.
    assert (
        modes["hybrid_rrf_k60_d50"]["paired_vs_vector_prefix_auto"]["comparison_type"]
        == "confirmatory"
    )
    assert "adoption_verdict" in modes["hybrid_rrf_k60_d50"]
    assert "confirmatory_adoption_verdict" in summary
    assert modes["keyword_or"]["paired_vs_vector_prefix_auto"]["comparison_type"] == "exploratory"
    assert "vector_prefix_auto_miss_categories" in summary
    assert summary["vector_prefix_auto_miss_categories"]["top_10_misses"]["inspected_top_k"] == 10

    # Exploratory sensitivity table has all 6 (k, depth) combinations labelled exploratory.
    sens = summary["exploratory_sensitivity"]
    assert sens["comparison_type"] == "exploratory"
    assert len(sens["grid"]) == 6
    assert all(entry["comparison_type"] == "exploratory" for entry in sens["grid"].values())

    # keyword_and misses q01 (contains nonexistenttermxyz), keyword_or hits both q01 and r01!
    assert modes["keyword_and"]["overall"]["recall_at_1"]["mean"] == 0.5
    assert modes["keyword_or"]["overall"]["recall_at_1"]["mean"] == 1.0

    # Privacy guarantee: aggregate summary must NEVER leak question text or document titles.
    serialized = json.dumps(summary, ensure_ascii=False)
    assert doc_title_1 not in serialized
    assert doc_title_2 not in serialized
    assert "nonexistenttermxyz" not in serialized
    assert "trebuchet" not in serialized

    # Misses file was written for non-rank-1 misses (e.g. keyword_and missed q01).
    assert misses_path.is_file()
    miss_lines = [json.loads(line) for line in misses_path.read_text(encoding="utf-8").splitlines()]
    assert any(
        row["mode"] == "keyword_and" and row["id"] == "q01" and "returned_top10" in row
        for row in miss_lines
    )
