"""Phase 6.1 reduced-scope LangGraph agent tests (FakeLLMProvider only — zero real Gemini calls).

Covers:
* Deterministic router outcomes (no_documents, question_too_long, needs_retrieval).
* Hard retry limit of 1 (max 2 LLM calls) enforced in graph state, never by prompt.
* Verify failure & recovery paths (malformed, fabricated citations, truncated,
  untuned weak-retrieval heuristic on refusal, no-op rewrite skip).
* Consent and daily quota parity (including 1-slot-remaining retry boundary).
* Cross-user ownership isolation (404 on other user's conversation; zero cross-user chunks).
* Real InMemorySaver checkpoint capture and resume without re-running completed nodes.
* Bounded InMemorySaver cleanup (zero accumulation across many conversations + LRU cap).
* Privacy: zero question, chunk, or answer text in logs or metrics.
* rag_smoke.ps1 -Mode parameter contract.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.runnables import RunnableConfig
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.adapters.llm import (
    FakeLLMProvider,
    LLMOutputTruncatedError,
    LLMProvider,
    LLMRequest,
    LLMResponse,
    LLMStreamEvent,
)
from app.adapters.vector_store import PgVectorStore
from app.agent.graph import (
    AgentRuntimeDeps,
    BoundedInMemorySaver,
    build_agent_graph,
    deterministic_rewrite_query,
    run_agent_graph,
)
from app.agent.metrics import AgentMetrics
from app.core.config import Settings
from app.core.security import hash_password
from app.db.session import create_session_factory
from app.ingestion.embeddings import DeterministicFakeEmbedder
from app.main import create_app
from app.models.chunk import Chunk
from app.models.chunk_embedding import ChunkEmbedding
from app.models.document import Document
from app.models.llm_daily_usage import LlmDailyUsage
from app.models.user import User

_ORIGIN = {"Origin": "http://localhost:3000"}
_SMOKE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rag_smoke.ps1"


class _ScriptedFakeLLMProvider(LLMProvider):
    """Deterministic test provider returning scripted responses or raising scripted errors."""

    provider_name = "fake"
    model_name = "fake-agent-model"

    def __init__(self, script: Sequence[str | Exception]) -> None:
        self._script = list(script)
        self.calls: int = 0

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        idx = min(self.calls - 1, len(self._script) - 1)
        item = self._script[idx]
        if isinstance(item, Exception):
            raise item
        return LLMResponse(
            text=item,
            model=self.model_name,
            provider=self.provider_name,
            prompt_tokens=40,
            completion_tokens=20,
            total_tokens=60,
            thinking_tokens=0,
            latency_ms=5,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamEvent]:
        resp = await self.generate(request)
        yield LLMStreamEvent(kind="done", text=resp.text, response=resp)


def _agent_settings(test_database_url: str, *, daily_limit: int = 15) -> Settings:
    return Settings(
        environment="test",
        database_url=test_database_url,
        jwt_secret="test-only-jwt-secret-value-at-least-32-characters-long",
        cookie_secure=False,
        embedding_backend="fake",
        llm_provider="fake",
        llm_user_daily_limit=daily_limit,
    )


async def _seed_user_with_doc(
    session: AsyncSession,
    *,
    email: str,
    consent: bool = True,
    doc_title: str | None = "Agent Test Doc",
    chunks: Sequence[tuple[str, int, int]] = (),
    sha_char: str = "a",
) -> tuple[User, Document | None]:
    user = User(
        email=email,
        password_hash=await hash_password("ValidPass123!"),
        settings={"llm_cloud_consent": consent},
    )
    session.add(user)
    await session.flush()

    if doc_title is None:
        await session.commit()
        return user, None

    doc = Document(
        user_id=user.id,
        title=doc_title,
        original_filename=f"{doc_title}.txt",
        mime_type="text/plain",
        size_bytes=128,
        sha256=sha_char * 64,
        storage_key=f"uploads/{user.id}/{uuid.uuid4()}.txt",
        status="ready",
        active_version=1,
    )
    session.add(doc)
    await session.flush()

    embedder = DeterministicFakeEmbedder()
    vectors = embedder.embed_passages([text for text, _, _ in chunks]) if chunks else []
    for idx, ((content, p_start, p_end), vec) in enumerate(zip(chunks, vectors, strict=True)):
        c_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        chunk = Chunk(
            document_id=doc.id,
            user_id=user.id,
            version=1,
            chunk_index=idx,
            content=content,
            content_hash=c_hash,
            char_start=idx * 100,
            char_end=idx * 100 + len(content),
            page_start=p_start,
            page_end=p_end,
            token_count=max(1, len(content.split())),
        )
        session.add(chunk)
        await session.flush()
        session.add(
            ChunkEmbedding(
                chunk_id=chunk.id,
                user_id=user.id,
                model=embedder.model_name,
                content_hash=c_hash,
                embedding=vec,
            )
        )

    await session.commit()
    return user, doc


@pytest.mark.asyncio
async def test_agent_deterministic_router_outcomes_and_metrics(
    db_session: AsyncSession,
    db_engine: AsyncEngine,
    test_database_url: str,
) -> None:
    """Router handles no_documents, question_too_long, and needs_retrieval deterministically."""
    session_factory = create_session_factory(db_engine)
    settings = _agent_settings(test_database_url)
    metrics = AgentMetrics()
    vector_store = PgVectorStore()
    sem = asyncio.Semaphore(2)

    # 1) User with zero documents -> route=no_documents, 0 LLM calls.
    empty_user, _ = await _seed_user_with_doc(
        db_session, email="agent-empty@example.com", doc_title=None
    )
    provider = _ScriptedFakeLLMProvider(["VERDICT: ANSWERABLE\nShould not run [c1]."])
    deps_empty = AgentRuntimeDeps(
        session_factory=session_factory,
        settings=settings,
        vector_store=vector_store,
        embed_semaphore=sem,
        provider=provider,
        user_id=empty_user.id,
        filters=None,
        metrics=metrics,
    )
    res_empty = await run_agent_graph(deps_empty, question="What is inside?", thread_id="t-empty")
    assert res_empty.route == "no_documents"
    assert res_empty.status == "refused"
    assert res_empty.llm_calls == 0
    assert provider.calls == 0
    assert res_empty.nodes_visited == ("router", "finalize")

    # 2) Question too long -> route=question_too_long, 0 LLM calls.
    res_long = await run_agent_graph(deps_empty, question="x" * 2001, thread_id="t-long")
    assert res_long.route == "question_too_long"
    assert res_long.status == "failed"
    assert res_long.llm_calls == 0
    assert provider.calls == 0

    # 3) User with indexed doc -> route=needs_retrieval, 1 LLM call, complete.
    doc_user, _ = await _seed_user_with_doc(
        db_session,
        email="agent-doc@example.com",
        doc_title="Architecture Notes",
        chunks=[("MindVault uses pgvector HNSW for vector search.", 1, 1)],
        sha_char="1",
    )
    ok_provider = _ScriptedFakeLLMProvider(
        ["VERDICT: ANSWERABLE\nMindVault uses pgvector HNSW [c1]."]
    )
    deps_doc = AgentRuntimeDeps(
        session_factory=session_factory,
        settings=settings,
        vector_store=vector_store,
        embed_semaphore=sem,
        provider=ok_provider,
        user_id=doc_user.id,
        filters=None,
        metrics=metrics,
    )
    res_ok = await run_agent_graph(
        deps_doc, question="What vector index does MindVault use?", thread_id="t-ok"
    )
    assert res_ok.route == "needs_retrieval"
    assert res_ok.status == "complete"
    assert res_ok.verdict == "answerable"
    assert res_ok.llm_calls == 1
    assert ok_provider.calls == 1
    assert len(res_ok.citations) == 1
    assert res_ok.nodes_visited == ("router", "retrieve", "answer", "verify", "finalize")

    snap = metrics.snapshot()
    assert snap["runs_total"] == 3
    assert snap["llm_calls_total"] == 1
    assert snap["max_llm_calls_per_run"] == 1
    assert snap["route_counts"] == {
        "no_documents": 1,
        "question_too_long": 1,
        "needs_retrieval": 1,
    }


@pytest.mark.asyncio
async def test_agent_hard_retry_limit_and_verify_recovery_paths(
    db_session: AsyncSession,
    db_engine: AsyncEngine,
    test_database_url: str,
) -> None:
    """Hard retry cap of 1 (max 2 LLM calls) holds; verify failures and weak refusal retry."""
    session_factory = create_session_factory(db_engine)
    settings = _agent_settings(test_database_url, daily_limit=50)
    user, _ = await _seed_user_with_doc(
        db_session,
        email="agent-retry@example.com",
        doc_title="Retry Handbook",
        chunks=[("The release freeze starts every Friday at 17:00 UTC.", 2, 2)],
        sha_char="2",
    )
    vector_store = PgVectorStore()
    sem = asyncio.Semaphore(2)

    # A) Perpetual malformed output -> stops strictly at 1 retry (2 LLM calls).
    metrics_cap = AgentMetrics()
    bad_provider = _ScriptedFakeLLMProvider(["no verdict header at all"])
    res_cap = await run_agent_graph(
        AgentRuntimeDeps(
            session_factory=session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=sem,
            provider=bad_provider,
            user_id=user.id,
            filters=None,
            metrics=metrics_cap,
        ),
        question="When does the release freeze start?",
        thread_id="t-cap",
    )
    assert res_cap.retry_count == 1
    assert res_cap.llm_calls == 2
    assert bad_provider.calls == 2
    assert res_cap.verdict == "malformed"
    assert metrics_cap.max_llm_calls_per_run == 2

    # B) Pass 1 fabricated citation [c99] -> verify fails -> Pass 2 valid [c1] recovers.
    metrics_rec = AgentMetrics()
    recover_provider = _ScriptedFakeLLMProvider(
        [
            "VERDICT: ANSWERABLE\nFreeze is Friday [c99].",
            "VERDICT: ANSWERABLE\nFreeze starts Friday at 17:00 UTC [c1].",
        ]
    )
    res_rec = await run_agent_graph(
        AgentRuntimeDeps(
            session_factory=session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=sem,
            provider=recover_provider,
            user_id=user.id,
            filters=None,
            metrics=metrics_rec,
        ),
        question="Please explain when the release freeze starts?",
        thread_id="t-rec",
    )
    assert res_rec.status == "complete"
    assert res_rec.retry_count == 1
    assert res_rec.llm_calls == 2
    assert len(res_rec.citations) == 1
    assert metrics_rec.retry_recovered == 1

    # C) Pass 1 truncated -> verify fails -> Pass 2 valid [c1] recovers.
    trunc_provider = _ScriptedFakeLLMProvider(
        [
            LLMOutputTruncatedError(),
            "VERDICT: ANSWERABLE\nFriday at 17:00 UTC [c1].",
        ]
    )
    res_trunc = await run_agent_graph(
        AgentRuntimeDeps(
            session_factory=session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=sem,
            provider=trunc_provider,
            user_id=user.id,
            filters=None,
            metrics=AgentMetrics(),
        ),
        question="What time is the release freeze?",
        thread_id="t-trunc",
    )
    assert res_trunc.status == "complete"
    assert res_trunc.retry_count == 1
    assert res_trunc.llm_calls == 2

    # D) Weak-retrieval refusal heuristic (only 1 passage < 2) fires & recovers on retry.
    metrics_weak = AgentMetrics()
    weak_provider = _ScriptedFakeLLMProvider(
        [
            "VERDICT: UNANSWERABLE\nNot enough information.",
            "VERDICT: ANSWERABLE\nRelease freeze is Friday at 17:00 UTC [c1].",
        ]
    )
    res_weak = await run_agent_graph(
        AgentRuntimeDeps(
            session_factory=session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=sem,
            provider=weak_provider,
            user_id=user.id,
            filters=None,
            metrics=metrics_weak,
        ),
        question="Can you tell me about the release freeze schedule?",
        thread_id="t-weak",
    )
    assert res_weak.status == "complete"
    assert res_weak.weak_retrieval_fired is True
    assert res_weak.retry_reason == "weak_retrieval_refusal"
    assert metrics_weak.weak_retrieval_heuristic_fired == 1
    assert metrics_weak.weak_retrieval_retry_recovered == 1

    # E) No-op rewrite on weak refusal skips wasted 2nd LLM call.
    noop_provider = _ScriptedFakeLLMProvider(["VERDICT: UNANSWERABLE\nNot found."])
    res_noop = await run_agent_graph(
        AgentRuntimeDeps(
            session_factory=session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=sem,
            provider=noop_provider,
            user_id=user.id,
            filters=None,
            metrics=AgentMetrics(),
        ),
        question="release freeze",
        thread_id="t-noop",
    )
    assert deterministic_rewrite_query("release freeze") == "release freeze"
    assert res_noop.status == "refused"
    assert res_noop.llm_calls == 1
    assert noop_provider.calls == 1


@pytest.mark.asyncio
async def test_agent_checkpoint_resume_and_bounded_memory(
    db_session: AsyncSession,
    db_engine: AsyncEngine,
    test_database_url: str,
) -> None:
    """InMemorySaver supports checkpoint resume without duplicating LLM calls and stays bounded."""
    session_factory = create_session_factory(db_engine)
    settings = _agent_settings(test_database_url, daily_limit=100)
    user, _ = await _seed_user_with_doc(
        db_session,
        email="agent-ckpt@example.com",
        doc_title="Checkpoint Guide",
        chunks=[("Checkpoints capture graph state between nodes.", 1, 1)],
        sha_char="3",
    )
    vector_store = PgVectorStore()
    sem = asyncio.Semaphore(2)

    # 1) Interrupt before verify -> inspect saved checkpoint -> resume without a 2nd LLM call.
    saver = BoundedInMemorySaver(max_threads=5)
    provider = _ScriptedFakeLLMProvider(
        ["VERDICT: ANSWERABLE\nCheckpoints capture graph state [c1]."]
    )
    deps = AgentRuntimeDeps(
        session_factory=session_factory,
        settings=settings,
        vector_store=vector_store,
        embed_semaphore=sem,
        provider=provider,
        user_id=user.id,
        filters=None,
        metrics=AgentMetrics(),
    )
    compiled = build_agent_graph(deps, checkpointer=saver, interrupt_before=["verify"])
    config: RunnableConfig = {"configurable": {"thread_id": "resume-thread-1"}}

    paused_state = await compiled.ainvoke(
        {
            "question": "What do checkpoints capture?",
            "nodes_visited": [],
            "retry_count": 0,
            "llm_calls": 0,
        },
        config=config,
    )
    assert paused_state["llm_calls"] == 1
    assert provider.calls == 1
    snap = await compiled.aget_state(config)
    assert snap.next == ("verify",)
    assert saver.active_thread_count() == 1

    resumed_state = await compiled.ainvoke(None, config=config)
    assert resumed_state["status"] == "complete"
    assert resumed_state["llm_calls"] == 1
    assert provider.calls == 1  # answer node was NOT re-executed on resume
    assert resumed_state["nodes_visited"] == ["router", "retrieve", "answer", "verify", "finalize"]

    # 2) Normal runs with clear_checkpoint_on_finish=True leave zero threads in memory.
    clean_saver = BoundedInMemorySaver(max_threads=8)
    for i in range(30):
        await run_agent_graph(
            AgentRuntimeDeps(
                session_factory=session_factory,
                settings=settings,
                vector_store=vector_store,
                embed_semaphore=sem,
                provider=FakeLLMProvider(),
                user_id=user.id,
                filters=None,
                metrics=AgentMetrics(),
            ),
            question=f"What do checkpoints capture run {i}?",
            thread_id=f"conv-clean-{i}",
            checkpointer=clean_saver,
            clear_checkpoint_on_finish=True,
        )
    assert clean_saver.active_thread_count() == 0
    assert len(clean_saver.writes) == 0
    assert len(clean_saver.blobs) == 0

    # 3) Even without post-run deletion (e.g. interrupted runs), LRU cap bounds threads.
    capped_saver = BoundedInMemorySaver(max_threads=4)
    for i in range(12):
        await run_agent_graph(
            AgentRuntimeDeps(
                session_factory=session_factory,
                settings=settings,
                vector_store=vector_store,
                embed_semaphore=sem,
                provider=FakeLLMProvider(),
                user_id=user.id,
                filters=None,
                metrics=AgentMetrics(),
            ),
            question=f"Checkpoints run {i}?",
            thread_id=f"conv-cap-{i}",
            checkpointer=capped_saver,
            clear_checkpoint_on_finish=False,
        )
    assert capped_saver.active_thread_count() <= 4


@pytest.mark.asyncio
async def test_agent_http_consent_quota_ownership_and_privacy_logs(
    db_session: AsyncSession,
    test_database_url: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """POST /conversations/{id}/messages mode=agent enforces consent, quota, ownership, privacy."""
    settings = _agent_settings(test_database_url, daily_limit=1)
    user_a, _ = await _seed_user_with_doc(
        db_session,
        email="agent-a@example.com",
        consent=False,
        doc_title="Secret Alpha Doc",
        chunks=[("SECRET_ALPHA_SENTINEL_CHUNK belongs exclusively to user A.", 1, 1)],
        sha_char="4",
    )
    _, _ = await _seed_user_with_doc(
        db_session,
        email="agent-b@example.com",
        consent=True,
        doc_title=None,
    )

    app = create_app(settings)
    scripted = _ScriptedFakeLLMProvider(
        [
            "malformed first pass",
            "VERDICT: ANSWERABLE\nSECRET_ALPHA_SENTINEL_ANSWER [c1].",
        ]
    )
    app.state.llm_provider = scripted

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client_a,
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client_b,
    ):
        r_login_a = await client_a.post(
            "/api/v1/auth/login",
            json={"email": "agent-a@example.com", "password": "ValidPass123!"},
            headers=_ORIGIN,
        )
        assert r_login_a.status_code == 200
        r_login_b = await client_b.post(
            "/api/v1/auth/login",
            json={"email": "agent-b@example.com", "password": "ValidPass123!"},
            headers=_ORIGIN,
        )
        assert r_login_b.status_code == 200

        conv_a = (await client_a.post("/api/v1/conversations", json={}, headers=_ORIGIN)).json()[
            "id"
        ]

        # 1) Consent required even with FakeLLMProvider.
        r_no_consent = await client_a.post(
            f"/api/v1/conversations/{conv_a}/messages",
            json={"content": "What is in alpha?", "mode": "agent"},
            headers=_ORIGIN,
        )
        assert r_no_consent.status_code == 403
        assert r_no_consent.json()["error"]["code"] == "llm_consent_required"
        assert scripted.calls == 0

        # 2) Ownership isolation: user B gets 404 on user A's conversation.
        r_cross = await client_b.post(
            f"/api/v1/conversations/{conv_a}/messages",
            json={"content": "Steal alpha?", "mode": "agent"},
            headers=_ORIGIN,
        )
        assert r_cross.status_code == 404

        # User B's own conversation sees zero of user A's documents.
        conv_b = (await client_b.post("/api/v1/conversations", json={}, headers=_ORIGIN)).json()[
            "id"
        ]
        r_b_own = await client_b.post(
            f"/api/v1/conversations/{conv_b}/messages",
            json={"content": "SECRET_ALPHA_SENTINEL_CHUNK?", "mode": "agent"},
            headers=_ORIGIN,
        )
        assert r_b_own.status_code == 201
        assert r_b_own.json()["assistant_message"]["status"] == "refused"
        assert scripted.calls == 0

        # 3) Enable consent for user A; daily_limit=1 -> pass 1 consumes the 1 slot,
        #    retry cannot exceed the daily cap (stops at 1 call), and a second request
        #    returns 429 llm_user_daily_limit_reached.
        r_patch = await client_a.patch(
            "/api/v1/users/me",
            json={"llm_cloud_consent": True},
            headers=_ORIGIN,
        )
        assert r_patch.status_code == 200

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.agent.graph"):
            r_first = await client_a.post(
                f"/api/v1/conversations/{conv_a}/messages",
                json={"content": "SECRET_ALPHA_SENTINEL_QUESTION?", "mode": "agent"},
                headers=_ORIGIN,
            )
        assert r_first.status_code == 201
        assert scripted.calls == 1
        assert app.state.agent_checkpointer.active_thread_count() == 0

        # Daily usage in DB is strictly 1 (never exceeded).
        usage_rows = (
            (
                await db_session.execute(
                    select(LlmDailyUsage).where(LlmDailyUsage.user_id == user_a.id)
                )
            )
            .scalars()
            .all()
        )
        assert sum(row.calls for row in usage_rows) == 1

        # Next agent request hits 429 llm_user_daily_limit_reached.
        r_second = await client_a.post(
            f"/api/v1/conversations/{conv_a}/messages",
            json={"content": "Another question?", "mode": "agent"},
            headers=_ORIGIN,
        )
        assert r_second.status_code == 429
        assert r_second.json()["error"]["code"] == "llm_user_daily_limit_reached"

        # 4) Privacy check: no question/chunk/answer text in logs or metrics.
        log_blob = "\n".join(f"{rec.getMessage()} {rec.__dict__}" for rec in caplog.records)
        metrics_blob = str(app.state.agent_metrics.snapshot())
        for sentinel in (
            "SECRET_ALPHA_SENTINEL_QUESTION",
            "SECRET_ALPHA_SENTINEL_CHUNK",
            "SECRET_ALPHA_SENTINEL_ANSWER",
        ):
            assert sentinel not in log_blob
            assert sentinel not in metrics_blob


def test_rag_smoke_script_supports_mode_and_preserves_consent_confirmation() -> None:
    """rag_smoke.ps1 exposes -Mode rag|agent (default rag) and keeps explicit consent prompt."""
    content = _SMOKE_SCRIPT.read_text(encoding="utf-8")
    assert '[ValidateSet("rag", "agent")]' in content
    assert '[string]$Mode = "rag"' in content
    assert "mode = $Mode" in content
    assert "Type 'yes' to enable llm_cloud_consent" in content
