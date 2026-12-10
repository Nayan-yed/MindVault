"""Milestone 4.4 tests: resumable, consent-gated, quota-aware RAG evaluation (FakeLLMProvider)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.adapters.llm import (
    FakeLLMProvider,
    LLMConsentRequiredError,
    LLMOutputTruncatedError,
    LLMRequest,
    LLMResponse,
    LLMUnavailableError,
)
from app.db.session import create_session_factory
from app.eval.rag_eval import (
    RagEvalRecord,
    _async_main,
    assert_single_model_results,
    build_arg_parser,
    compute_rag_report,
    format_report_text,
    load_existing_results,
    parse_ids_spec,
    run_rag_eval,
    select_questions,
    validate_cli_guard,
    wilson_interval,
)
from app.eval.search_eval import EvalQuestion, ExpectedTarget, load_questions
from app.ingestion.embeddings import DeterministicFakeEmbedder, compute_content_hash
from app.models.chunk import Chunk
from app.models.chunk_embedding import ChunkEmbedding
from app.models.conversation import Conversation
from app.models.document import Document
from app.models.llm_daily_usage import LlmDailyUsage
from app.models.message import Message
from app.models.user import User
from tests.conftest import make_settings


class _ScriptedSequenceProvider(FakeLLMProvider):
    """FakeLLMProvider returning scripted replies or raising scripted exceptions in order."""

    def __init__(
        self,
        responses: list[str | Exception],
        *,
        model_name: str = "fake-llm-v1",
        provider_name: str = "fake",
    ) -> None:
        super().__init__(model_name=model_name)
        self._responses = list(responses)
        self._custom_provider_name = provider_name
        self.calls: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return self._custom_provider_name

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        nxt = self._responses.pop(0) if self._responses else "VERDICT: UNANSWERABLE\nNo info."
        if isinstance(nxt, Exception):
            raise nxt
        return LLMResponse(
            text=nxt,
            model=self._model_name,
            provider=self.provider_name,
            prompt_tokens=150,
            completion_tokens=20,
            thinking_tokens=30,
            total_tokens=200,
            latency_ms=45.0,
            finish_reason="STOP",
        )


async def _seed_user_and_doc(
    session: AsyncSession,
    *,
    email: str = "eval@example.com",
    consent: bool = False,
    title: str = "Sample Architecture Guide",
    chunks: list[tuple[str, int, int]] | None = None,
) -> tuple[User, Document]:
    user = User(
        email=email,
        password_hash="$argon2id$v=19$m=65536,t=3,p=4$dummy$dummy",
        settings={"llm_cloud_consent": consent} if consent else {},
    )
    session.add(user)
    await session.flush()

    fake = DeterministicFakeEmbedder()
    doc = Document(
        user_id=user.id,
        title=title,
        original_filename="sample.pdf",
        mime_type="application/pdf",
        size_bytes=256,
        sha256=("a" * 64),
        storage_key=f"u/{uuid.uuid4()}.pdf",
        status="ready",
        active_version=1,
    )
    session.add(doc)
    await session.flush()

    spec = chunks or [("PostgreSQL uses MVCC for snapshot isolation.", 2, 2)]
    created: list[Chunk] = []
    offset = 0
    for idx, (body, p_start, p_end) in enumerate(spec):
        ch = Chunk(
            document_id=doc.id,
            user_id=user.id,
            version=1,
            chunk_index=idx,
            content=body,
            content_hash=compute_content_hash(body),
            token_count=max(2, len(body.split()) + 2),
            char_start=offset,
            char_end=offset + len(body),
            page_start=p_start,
            page_end=p_end,
            section_path=[],
            chunk_metadata={},
        )
        offset += len(body) + 1
        session.add(ch)
        created.append(ch)
    await session.flush()

    vecs = fake.embed_passages([c.content for c in created])
    for ch, vec in zip(created, vecs, strict=True):
        session.add(
            ChunkEmbedding(
                chunk_id=ch.id,
                user_id=user.id,
                model=fake.model_name,
                content_hash=ch.content_hash,
                embedding=vec,
            )
        )
    await session.commit()
    return user, doc


def _write_questions_file(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_cli_guard_refuses_without_ids_or_max_calls(tmp_path: Path) -> None:
    parser = build_arg_parser()
    q_path = tmp_path / "q.jsonl"
    r_path = tmp_path / "r.jsonl"

    args_unsafe = parser.parse_args(["--questions", str(q_path), "--results", str(r_path)])
    with pytest.raises(ValueError, match="Refusing to start"):
        validate_cli_guard(args_unsafe)

    # --ids is allowed.
    args_ids = parser.parse_args(
        ["--questions", str(q_path), "--results", str(r_path), "--ids", "q01,q02"]
    )
    assert validate_cli_guard(args_ids) == ["q01", "q02"]

    # --max-calls is allowed.
    args_max = parser.parse_args(
        ["--questions", str(q_path), "--results", str(r_path), "--max-calls", "5"]
    )
    assert validate_cli_guard(args_max) is None

    # --report-only is allowed without --ids or --max-calls.
    args_rep = parser.parse_args(
        ["--questions", str(q_path), "--results", str(r_path), "--report-only"]
    )
    assert validate_cli_guard(args_rep) is None


def test_ids_file_parsing_missing_id_and_r_set_guard(tmp_path: Path) -> None:
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("# Phase 4 subset\nq01, q02\nq01\n", encoding="utf-8")
    assert parse_ids_spec(None, ids_file) == ["q01", "q02"]

    qs = [
        EvalQuestion(
            id="q01",
            question="Q1?",
            expected=(ExpectedTarget(document="Doc A", pages=(1,)),),
            answerable=True,
        ),
        EvalQuestion(
            id="r01",
            question="Personal R1?",
            expected=(ExpectedTarget(document="Personal Doc", pages=(1,)),),
            answerable=True,
        ),
    ]

    # Default excludes r-set.
    default_sel = select_questions(qs, requested_ids=None, include_personal_r_set=False)
    assert [q.id for q in default_sel] == ["q01"]

    # Explicit --include-personal-r-set includes r-set.
    all_sel = select_questions(qs, requested_ids=None, include_personal_r_set=True)
    assert [q.id for q in all_sel] == ["q01", "r01"]

    # Missing requested ID fails loudly.
    with pytest.raises(ValueError, match="q99"):
        select_questions(qs, requested_ids=["q01", "q99"], include_personal_r_set=False)

    # Personal r-set ID in --ids without --include-personal-r-set fails loudly.
    with pytest.raises(ValueError, match="include-personal-r-set"):
        select_questions(qs, requested_ids=["r01"], include_personal_r_set=False)


@pytest.mark.asyncio
async def test_rag_eval_consent_required_for_cloud_provider(
    tmp_path: Path, db_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    await _seed_user_and_doc(db_session, email="no-consent@example.com", consent=False)
    qs = [
        EvalQuestion(
            id="q01",
            question="How does PostgreSQL isolate snapshots?",
            expected=(ExpectedTarget(document="Sample Architecture Guide", pages=(2,)),),
            answerable=True,
        )
    ]
    cloud_fake = _ScriptedSequenceProvider(
        ["VERDICT: ANSWERABLE\nMVCC [c1]."],
        provider_name="gemini",
        model_name="gemini-3-flash-preview",
    )
    sf: async_sessionmaker[AsyncSession] = create_session_factory(db_engine)
    with pytest.raises(LLMConsentRequiredError):
        await run_rag_eval(
            sf,
            settings=make_settings(upload_dir=tmp_path / "uploads"),
            questions=qs,
            results_path=tmp_path / "results.jsonl",
            provider=cloud_fake,
            user_email="no-consent@example.com",
            max_calls=5,
        )
    assert len(cloud_fake.calls) == 0


@pytest.mark.asyncio
async def test_rag_eval_resumable_writes_only_daily_usage_and_no_private_text(
    tmp_path: Path, db_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    q_secret = "SECRET_QUESTION_PHRASE_XYZ"
    c_secret = "SECRET_CHUNK_PHRASE_ABC"
    a_secret = "SECRET_ANSWER_PHRASE_DEF"
    await _seed_user_and_doc(
        db_session,
        email="resume@example.com",
        consent=True,
        title="Sample Architecture Guide",
        chunks=[(f"Fact: {c_secret} uses MVCC.", 2, 2)],
    )
    qs = [
        EvalQuestion(
            id="q01",
            question=f"First {q_secret}?",
            expected=(ExpectedTarget(document="Sample Architecture Guide", pages=(2,)),),
            answerable=True,
        ),
        EvalQuestion(
            id="q02",
            question=f"Second {q_secret}?",
            expected=(ExpectedTarget(document="Sample Architecture Guide", pages=(2,)),),
            answerable=True,
        ),
        EvalQuestion(
            id="q36",
            question=f"Unanswerable {q_secret}?",
            expected=(),
            answerable=False,
        ),
    ]
    results_path = tmp_path / "rag_results.jsonl"
    sf = create_session_factory(db_engine)
    settings = make_settings(upload_dir=tmp_path / "uploads", llm_user_daily_limit=15)

    # Day 1 run: max_calls=2 -> processes q01, q02 and stops cleanly.
    prov1 = _ScriptedSequenceProvider(
        [
            f"VERDICT: ANSWERABLE\n{a_secret} [c1].",
            f"VERDICT: ANSWERABLE\n{a_secret} [c1].",
        ]
    )
    recs1, stop1 = await run_rag_eval(
        sf,
        settings=settings,
        questions=qs,
        results_path=results_path,
        provider=prov1,
        user_email="resume@example.com",
        max_calls=2,
    )
    assert len(recs1) == 2
    assert [r.id for r in recs1] == ["q01", "q02"]
    assert stop1 == "Reached --max-calls=2"

    # Day 2 resume: skips q01 & q02, answers q36 only.
    prov2 = _ScriptedSequenceProvider([f"VERDICT: UNANSWERABLE\nNo info on {a_secret}."])
    recs2, stop2 = await run_rag_eval(
        sf,
        settings=settings,
        questions=qs,
        results_path=results_path,
        provider=prov2,
        user_email="resume@example.com",
        max_calls=2,
    )
    assert len(prov2.calls) == 1
    assert len(recs2) == 3
    assert [r.id for r in recs2] == ["q01", "q02", "q36"]
    assert stop2 is None

    # DB write discipline: llm_daily_usage recorded 3 calls; 0 conversations/messages written.
    conv_cnt = (
        await db_session.execute(select(func.count()).select_from(Conversation))
    ).scalar_one()
    msg_cnt = (await db_session.execute(select(func.count()).select_from(Message))).scalar_one()
    usage_rows = (await db_session.execute(select(LlmDailyUsage))).scalars().all()
    assert conv_cnt == 0
    assert msg_cnt == 0
    assert len(usage_rows) == 1
    assert usage_rows[0].calls == 3
    assert usage_rows[0].tokens == 600

    # Privacy: zero question, chunk, or answer text in results JSONL or formatted report.
    raw_jsonl = results_path.read_text(encoding="utf-8")
    report = compute_rag_report(
        recs2,
        total_selected=len(qs),
        model_id="fake-llm-v1",
        thinking_level=None,
        thinking_budget=None,
    )
    rendered = format_report_text(report)
    for sentinel in (q_secret, c_secret, a_secret, "Sample Architecture Guide"):
        assert sentinel not in raw_jsonl
        assert sentinel not in rendered


@pytest.mark.asyncio
async def test_read_only_transaction_blocks_accidental_writes(db_session: AsyncSession) -> None:
    """Confirm PostgreSQL rejects writes under SET TRANSACTION READ ONLY (used by eval reads)."""
    await db_session.execute(text("SET TRANSACTION READ ONLY"))
    with pytest.raises(DBAPIError, match="read-only transaction"):
        await db_session.execute(
            text(
                "INSERT INTO conversations (id, user_id, title) "
                "VALUES (gen_random_uuid(), gen_random_uuid(), 'blocked')"
            )
        )
    await db_session.rollback()


@pytest.mark.asyncio
async def test_rag_eval_releases_daily_slot_on_503_and_retries_next_run(
    tmp_path: Path, db_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    await _seed_user_and_doc(db_session, email="retry503@example.com", consent=True)
    qs = [
        EvalQuestion(
            id="q01",
            question="How does MVCC work?",
            expected=(ExpectedTarget(document="Sample Architecture Guide", pages=(2,)),),
            answerable=True,
        )
    ]
    results_path = tmp_path / "retry.jsonl"
    sf = create_session_factory(db_engine)
    settings = make_settings(upload_dir=tmp_path / "uploads", llm_user_daily_limit=1)

    recs1, stop1 = await run_rag_eval(
        sf,
        settings=settings,
        questions=qs,
        results_path=results_path,
        provider=_ScriptedSequenceProvider([LLMUnavailableError()]),
        user_email="retry503@example.com",
        max_calls=1,
    )
    assert recs1 == []
    assert stop1 is not None and "llm_unavailable" in stop1
    assert load_existing_results(results_path) == []

    # Daily slot was released -> retry succeeds within the same daily_limit=1.
    recs2, stop2 = await run_rag_eval(
        sf,
        settings=settings,
        questions=qs,
        results_path=results_path,
        provider=_ScriptedSequenceProvider(["VERDICT: ANSWERABLE\nMVCC isolates snapshots [c1]."]),
        user_email="retry503@example.com",
        max_calls=1,
    )
    assert len(recs2) == 1
    assert recs2[0].outcome == "complete"
    assert stop2 is None


def test_rag_eval_refuses_mixed_models_in_results_file() -> None:
    r1 = RagEvalRecord(
        id="q01",
        prefix="q",
        answerable=True,
        model_id="gemini-3-flash-preview",
        thinking_level="LOW",
        thinking_budget=None,
        date_utc="2026-12-10",
        outcome="complete",
        verdict="answerable",
        retrieved_count=5,
        raw_citation_count=1,
        valid_citation_count=1,
        all_citations_valid=True,
        citation_correct=True,
        citations=(),
        prompt_tokens=100,
        completion_tokens=20,
        thinking_tokens=150,
        latency_ms=500.0,
    )
    with pytest.raises(ValueError, match="does not match current run"):
        assert_single_model_results(
            [r1],
            expected_model_id="gemma-4-31b-it",
            expected_thinking_level=None,
            expected_thinking_budget=None,
        )


def test_rag_eval_metrics_wilson_ci_and_miss_id_lists() -> None:
    def _rec(
        qid: str,
        *,
        answerable: bool,
        outcome: str,
        verdict: str | None,
        raw_cits: int = 1,
        valid_cits: int = 1,
        cit_correct: bool | None = None,
    ) -> RagEvalRecord:
        return RagEvalRecord(
            id=qid,
            prefix="q",
            answerable=answerable,
            model_id="gemini-3-flash-preview",
            thinking_level="LOW",
            thinking_budget=None,
            date_utc="2026-12-10",
            outcome=outcome,
            verdict=verdict,
            retrieved_count=5,
            raw_citation_count=raw_cits,
            valid_citation_count=valid_cits,
            all_citations_valid=(raw_cits == valid_cits) if raw_cits > 0 else None,
            citation_correct=cit_correct,
            citations=(),
            prompt_tokens=100,
            completion_tokens=25,
            thinking_tokens=200,
            latency_ms=400.0,
        )

    rows = [
        _rec("q01", answerable=True, outcome="complete", verdict="answerable", cit_correct=True),
        _rec("q02", answerable=True, outcome="complete", verdict="answerable", cit_correct=False),
        _rec(
            "q05",
            answerable=True,
            outcome="refused",
            verdict="unanswerable",
            raw_cits=0,
            valid_cits=0,
        ),
        _rec(
            "q06",
            answerable=True,
            outcome="malformed",
            verdict="malformed",
            raw_cits=1,
            valid_cits=0,
        ),
        _rec("q07", answerable=True, outcome="truncated", verdict=None, raw_cits=0, valid_cits=0),
        _rec(
            "q36",
            answerable=False,
            outcome="refused",
            verdict="unanswerable",
            raw_cits=0,
            valid_cits=0,
        ),
        _rec("q37", answerable=False, outcome="complete", verdict="answerable", cit_correct=None),
    ]
    report = compute_rag_report(
        rows,
        total_selected=10,
        model_id="gemini-3-flash-preview",
        thinking_level="LOW",
        thinking_budget=None,
    )
    assert report["n_answered"] == 7
    assert report["n_remaining"] == 3
    assert report["answerable"]["false_refusal"]["k"] == 1
    assert report["answerable"]["false_refusal"]["n"] == 5
    assert report["answerable"]["unusable_answer"]["k"] == 2
    assert report["answerable"]["no_usable_answer"]["k"] == 3
    assert report["answerable"]["citation_correctness"]["k"] == 1
    assert report["answerable"]["citation_correctness"]["n"] == 2
    assert report["unanswerable"]["false_answer"]["k"] == 1
    assert report["unanswerable"]["false_answer"]["n"] == 2
    assert report["counts"] == {"truncated": 1, "malformed": 1}
    assert report["misses"] == {
        "false_refusal": ["q05"],
        "false_answer": ["q37"],
        "wrong_citation": ["q02"],
        "unusable": ["q06", "q07"],
    }

    # Wilson sanity check.
    w = wilson_interval(1, 5)
    assert 0.0 < w.ci_low < w.rate < w.ci_high < 1.0


@pytest.mark.asyncio
async def test_rag_eval_cli_dry_run_and_report_only_end_to_end(
    tmp_path: Path,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    await _seed_user_and_doc(
        db_session,
        email="dryrun@example.com",
        consent=False,  # FakeLLMProvider in --dry-run is consent-exempt.
        title="Sample Architecture Guide",
    )
    q_path = _write_questions_file(
        tmp_path / "questions.jsonl",
        [
            {
                "id": "q01",
                "question": "What isolation does PostgreSQL use?",
                "expected": [{"document": "Sample Architecture Guide", "pages": [2]}],
                "answerable": True,
            },
            {
                "id": "q36",
                "question": "What is the price of Mars real estate?",
                "expected": [],
                "answerable": False,
            },
        ],
    )
    assert len(load_questions(q_path)) == 2
    r_path = tmp_path / "dry_results.jsonl"

    settings = make_settings(upload_dir=tmp_path / "uploads", llm_provider="fake")
    monkeypatch.setattr("app.eval.rag_eval.get_settings", lambda: settings)

    rc = await _async_main(
        [
            "--questions",
            str(q_path),
            "--results",
            str(r_path),
            "--ids",
            "q01,q36",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "model=fake-llm-v1" in out
    assert "answered=2 / 2 (remaining=0)" in out

    # --report-only reads results without touching DB or LLM.
    rc2 = await _async_main(
        [
            "--questions",
            str(q_path),
            "--results",
            str(r_path),
            "--ids",
            "q01,q36",
            "--report-only",
        ]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "False refusal (PRIMARY)" in out2
    assert "Miss IDs" in out2


@pytest.mark.asyncio
async def test_rag_eval_truncated_outcome_keeps_daily_slot_and_records_unusable(
    tmp_path: Path, db_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    await _seed_user_and_doc(db_session, email="trunc@example.com", consent=True)
    qs = [
        EvalQuestion(
            id="q01",
            question="Explain MVCC?",
            expected=(ExpectedTarget(document="Sample Architecture Guide", pages=(2,)),),
            answerable=True,
        ),
        EvalQuestion(
            id="q02",
            question="Second question?",
            expected=(ExpectedTarget(document="Sample Architecture Guide", pages=(2,)),),
            answerable=True,
        ),
    ]
    results_path = tmp_path / "trunc.jsonl"
    sf = create_session_factory(db_engine)
    settings = make_settings(upload_dir=tmp_path / "uploads", llm_user_daily_limit=1)

    recs, stop = await run_rag_eval(
        sf,
        settings=settings,
        questions=qs,
        results_path=results_path,
        provider=_ScriptedSequenceProvider([LLMOutputTruncatedError()]),
        user_email="trunc@example.com",
        max_calls=2,
    )
    assert len(recs) == 1
    assert recs[0].outcome == "truncated"
    assert stop is not None and "daily limit" in stop
