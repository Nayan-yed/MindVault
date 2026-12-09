"""Milestone 3.3 tests: VectorStore (PgVectorStore) and POST /api/v1/search."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session, sessionmaker

from app.adapters.vector_store import PgVectorStore, VectorRecord, VectorSearchFilters
from app.core.config import Settings
from app.ingestion.embeddings import (
    DeterministicFakeEmbedder,
    ModelUnavailableError,
    clear_embedder_cache,
    compute_content_hash,
    get_query_embedder,
)
from app.main import create_app
from app.models.chunk import Chunk
from app.models.chunk_embedding import ChunkEmbedding
from app.models.collection import Collection
from app.models.collection_document import CollectionDocument
from app.models.document import Document
from app.models.user import User
from tests.conftest import TEST_ORIGIN, _client_for, make_settings


def _sync_factory(database_url: str) -> tuple[object, sessionmaker[Session]]:
    engine = create_engine(database_url, pool_pre_ping=True)
    return engine, sessionmaker(engine, expire_on_commit=False)


def _seed_doc_with_chunks(
    session: Session,
    *,
    user_id: uuid.UUID,
    title: str,
    sha_char: str,
    chunks_spec: list[tuple[str, int | None, int | None]],
    active_version: int | None = 1,
    version: int = 1,
    deleted_at: datetime | None = None,
    embedder: DeterministicFakeEmbedder | None = None,
) -> tuple[Document, list[Chunk]]:
    fake = embedder or DeterministicFakeEmbedder()
    doc = Document(
        user_id=user_id,
        title=title,
        original_filename=f"{title.lower().replace(' ', '_')}.txt",
        mime_type="text/plain",
        size_bytes=256,
        sha256=(sha_char * 64)[:64],
        storage_key=f"u/{uuid.uuid4()}.txt",
        status="ready" if active_version is not None else "uploaded",
        active_version=active_version,
        deleted_at=deleted_at,
    )
    session.add(doc)
    session.flush()

    created_chunks: list[Chunk] = []
    offset = 0
    for idx, (body, p_start, p_end) in enumerate(chunks_spec):
        ch = Chunk(
            document_id=doc.id,
            user_id=user_id,
            version=version,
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
        created_chunks.append(ch)
    session.flush()

    vectors = fake.embed_passages([c.content for c in created_chunks])
    records = [
        VectorRecord(
            chunk_id=ch.id,
            model=fake.model_name,
            user_id=user_id,
            content_hash=ch.content_hash,
            embedding=vec,
        )
        for ch, vec in zip(created_chunks, vectors, strict=True)
    ]
    PgVectorStore().upsert(session, records=records, now=datetime.now(UTC))
    return doc, created_chunks


async def test_pg_vector_store_upsert_search_and_delete_by_document(
    db_session: AsyncSession,
    test_database_url: str,
) -> None:
    """Direct unit test of PgVectorStore.upsert, search, and delete_by_document."""
    fake = DeterministicFakeEmbedder()
    engine, factory = _sync_factory(test_database_url)
    try:
        with factory() as sync_session:
            user = User(email="vs-unit@example.com", password_hash="not-a-hash")
            sync_session.add(user)
            sync_session.flush()
            doc, chunks = _seed_doc_with_chunks(
                sync_session,
                user_id=user.id,
                title="VectorStore Unit Doc",
                sha_char="1",
                chunks_spec=[
                    ("Quantum cryptography protects private communication.", 1, 1),
                    ("PostgreSQL HNSW indexes accelerate cosine similarity.", 2, 2),
                ],
                embedder=fake,
            )
            user_id = user.id
            doc_id = doc.id
            sync_session.commit()

        store = PgVectorStore()
        qvec = fake.embed_query("PostgreSQL HNSW indexes")
        hits = await store.search(
            db_session,
            user_id=user_id,
            model=fake.model_name,
            query_vector=qvec,
            top_k=5,
            filters=VectorSearchFilters(document_ids=(doc_id,)),
        )
        assert len(hits) == 2
        assert hits[0].score >= hits[1].score
        assert {h.chunk_id for h in hits} == {c.id for c in chunks}

        # delete_by_document removes all embeddings for the document.
        with factory() as sync_session:
            deleted = store.delete_by_document(sync_session, document_id=doc_id)
            sync_session.commit()
            assert deleted == 2
            remaining = sync_session.execute(
                select(func.count(ChunkEmbedding.chunk_id))
            ).scalar_one()
            assert remaining == 0
    finally:
        engine.dispose()  # type: ignore[attr-defined]


async def test_search_cross_user_isolation_and_deleted_or_staged_exclusion(
    settings: Settings,
    clean_db: None,
) -> None:
    """Cross-user isolation, soft-deleted exclusion, and staged-version exclusion in both modes."""
    app = create_app(settings)
    fake = DeterministicFakeEmbedder()

    async for client_a in _client_for(app):
        reg_a = await client_a.post(
            "/api/v1/auth/register",
            json={"email": "search-user-a@example.com", "password": "StrongPassword123!"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert reg_a.status_code == 201
        user_a_id = uuid.UUID(reg_a.json()["id"])

        async for client_b in _client_for(app):
            reg_b = await client_b.post(
                "/api/v1/auth/register",
                json={"email": "search-user-b@example.com", "password": "StrongPassword123!"},
                headers={"Origin": TEST_ORIGIN},
            )
            assert reg_b.status_code == 201
            user_b_id = uuid.UUID(reg_b.json()["id"])

            engine, factory = _sync_factory(str(settings.database_url))
            try:
                with factory() as sync_session:
                    # User A: active doc + soft-deleted doc + staged v2 chunk on active doc.
                    doc_a, _ = _seed_doc_with_chunks(
                        sync_session,
                        user_id=user_a_id,
                        title="User A Active Doc",
                        sha_char="a",
                        chunks_spec=[("Alpha photonics active version one content.", 1, 1)],
                        active_version=1,
                        version=1,
                        embedder=fake,
                    )
                    # Add a staged v2 chunk & embedding (must NOT appear while active_version=1).
                    staged_body = "Alpha photonics staged unreleased version two content."
                    staged_chunk = Chunk(
                        document_id=doc_a.id,
                        user_id=user_a_id,
                        version=2,
                        chunk_index=0,
                        content=staged_body,
                        content_hash=compute_content_hash(staged_body),
                        token_count=10,
                        char_start=0,
                        char_end=len(staged_body),
                        page_start=1,
                        page_end=1,
                        section_path=[],
                        chunk_metadata={},
                    )
                    sync_session.add(staged_chunk)
                    sync_session.flush()
                    PgVectorStore().upsert(
                        sync_session,
                        records=[
                            VectorRecord(
                                chunk_id=staged_chunk.id,
                                model=fake.model_name,
                                user_id=user_a_id,
                                content_hash=staged_chunk.content_hash,
                                embedding=fake.embed_passages([staged_body])[0],
                            )
                        ],
                        now=datetime.now(UTC),
                    )

                    # Soft-deleted doc for User A (must NOT appear).
                    _seed_doc_with_chunks(
                        sync_session,
                        user_id=user_a_id,
                        title="User A Deleted Doc",
                        sha_char="b",
                        chunks_spec=[("Alpha photonics deleted ghost content.", 1, 1)],
                        active_version=1,
                        version=1,
                        deleted_at=datetime.now(UTC),
                        embedder=fake,
                    )

                    col_a = Collection(user_id=user_a_id, name="User A Private Collection")
                    sync_session.add(col_a)
                    sync_session.flush()
                    sync_session.add(
                        CollectionDocument(
                            collection_id=col_a.id,
                            document_id=doc_a.id,
                            user_id=user_a_id,
                        )
                    )

                    # User B: own active doc.
                    doc_b, _ = _seed_doc_with_chunks(
                        sync_session,
                        user_id=user_b_id,
                        title="User B Active Doc",
                        sha_char="c",
                        chunks_spec=[("Beta astronomy active content for user B.", 1, 1)],
                        active_version=1,
                        version=1,
                        embedder=fake,
                    )
                    doc_a_id, col_a_id, doc_b_id = doc_a.id, col_a.id, doc_b.id
                    sync_session.commit()
            finally:
                engine.dispose()  # type: ignore[attr-defined]

            # User A sees ONLY active v1 chunk (no staged v2, no deleted, no User B).
            for mode in ("vector", "keyword"):
                resp_a = await client_a.post(
                    "/api/v1/search",
                    json={"query": "Alpha photonics", "mode": mode, "top_k": 10},
                    headers={"Origin": TEST_ORIGIN},
                )
                assert resp_a.status_code == 200, resp_a.text
                data_a = resp_a.json()
                assert data_a["mode"] == mode
                assert data_a["total_returned"] == 1
                assert data_a["items"][0]["document_id"] == str(doc_a_id)
                assert "staged unreleased" not in data_a["items"][0]["snippet"]
                assert "deleted ghost" not in data_a["items"][0]["snippet"]

            # User B searching for User A's text or IDs gets 0 User A results.
            for mode in ("vector", "keyword"):
                resp_b_doc = await client_b.post(
                    "/api/v1/search",
                    json={
                        "query": "Alpha photonics",
                        "mode": mode,
                        "filters": {"document_ids": [str(doc_a_id)]},
                    },
                    headers={"Origin": TEST_ORIGIN},
                )
                assert resp_b_doc.status_code == 200
                assert resp_b_doc.json()["total_returned"] == 0

                resp_b_col = await client_b.post(
                    "/api/v1/search",
                    json={
                        "query": "Alpha photonics",
                        "mode": mode,
                        "filters": {"collection_id": str(col_a_id)},
                    },
                    headers={"Origin": TEST_ORIGIN},
                )
                assert resp_b_col.status_code == 200
                assert resp_b_col.json()["total_returned"] == 0

                # User B's unfiltered search returns only User B's doc.
                resp_b_own = await client_b.post(
                    "/api/v1/search",
                    json={"query": "Beta astronomy", "mode": mode},
                    headers={"Origin": TEST_ORIGIN},
                )
                assert resp_b_own.status_code == 200
                assert all(
                    item["document_id"] == str(doc_b_id) for item in resp_b_own.json()["items"]
                )


async def test_search_filters_document_collection_and_page_range(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    """Filters (document_ids, collection_id, page range) work in vector and keyword modes."""
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": "search-filters@example.com", "password": "StrongPassword123!"},
        headers={"Origin": TEST_ORIGIN},
    )
    assert reg.status_code == 201
    user_id = uuid.UUID(reg.json()["id"])

    engine, factory = _sync_factory(str(settings.database_url))
    try:
        with factory() as sync_session:
            doc1, _ = _seed_doc_with_chunks(
                sync_session,
                user_id=user_id,
                title="Manual One",
                sha_char="d",
                chunks_spec=[
                    ("Hydraulic turbine calibration on page one.", 1, 2),
                    ("Hydraulic turbine inspection on page five.", 5, 6),
                    ("Hydraulic turbine unpaged appendix note.", None, None),
                ],
            )
            doc2, _ = _seed_doc_with_chunks(
                sync_session,
                user_id=user_id,
                title="Manual Two",
                sha_char="e",
                chunks_spec=[
                    ("Hydraulic turbine overview in second manual.", 1, 1),
                ],
            )
            col = Collection(user_id=user_id, name="Turbine Manuals")
            sync_session.add(col)
            sync_session.flush()
            sync_session.add(
                CollectionDocument(collection_id=col.id, document_id=doc1.id, user_id=user_id)
            )
            doc1_id, doc2_id, col_id = doc1.id, doc2.id, col.id
            sync_session.commit()
    finally:
        engine.dispose()  # type: ignore[attr-defined]

    for mode in ("vector", "keyword"):
        # Filter by collection_id -> only doc1's 3 chunks.
        r_col = await client.post(
            "/api/v1/search",
            json={
                "query": "Hydraulic turbine",
                "mode": mode,
                "filters": {"collection_id": str(col_id)},
            },
            headers={"Origin": TEST_ORIGIN},
        )
        assert r_col.status_code == 200
        assert r_col.json()["total_returned"] == 3
        assert all(it["document_id"] == str(doc1_id) for it in r_col.json()["items"])

        # Filter by page range 4..6 -> overlaps only chunk on pages 5..6 (excludes NULL pages).
        r_page = await client.post(
            "/api/v1/search",
            json={
                "query": "Hydraulic turbine",
                "mode": mode,
                "filters": {"document_ids": [str(doc1_id)], "page_start": 4, "page_end": 6},
            },
            headers={"Origin": TEST_ORIGIN},
        )
        assert r_page.status_code == 200
        items = r_page.json()["items"]
        assert len(items) == 1
        assert items[0]["page_start"] == 5
        assert items[0]["page_end"] == 6
        assert items[0]["document_title"] == "Manual One"

        # Combined filters: collection_id + document_ids + page range together.
        r_combined = await client.post(
            "/api/v1/search",
            json={
                "query": "Hydraulic turbine",
                "mode": mode,
                "filters": {
                    "collection_id": str(col_id),
                    "document_ids": [str(doc1_id)],
                    "page_start": 1,
                    "page_end": 2,
                },
            },
            headers={"Origin": TEST_ORIGIN},
        )
        assert r_combined.status_code == 200
        assert r_combined.json()["total_returned"] == 1
        assert r_combined.json()["items"][0]["page_start"] == 1
        assert r_combined.json()["items"][0]["page_end"] == 2

        # Filter by doc2 + top_k=1.
        r_doc2 = await client.post(
            "/api/v1/search",
            json={
                "query": "Hydraulic turbine",
                "mode": mode,
                "top_k": 1,
                "filters": {"document_ids": [str(doc2_id)]},
            },
            headers={"Origin": TEST_ORIGIN},
        )
        assert r_doc2.status_code == 200
        assert r_doc2.json()["total_returned"] == 1
        assert r_doc2.json()["items"][0]["document_id"] == str(doc2_id)


async def test_search_validation_auth_csrf_model_unavailable_and_privacy_logging(
    test_database_url: str,
    tmp_path: Path,
    clean_db: None,
) -> None:
    """Auth, CSRF Origin, validation, >512 token cap, 503 model_unavailable, and privacy logs."""
    settings = make_settings(
        database_url=test_database_url,
        upload_dir=tmp_path / "uploads",
        embedding_backend="fake",
    )
    app = create_app(settings)

    async for client in _client_for(app):
        # Missing Origin -> 403.
        r_no_origin = await client.post("/api/v1/search", json={"query": "hello"})
        assert r_no_origin.status_code == 403

        # Valid Origin, unauthenticated -> 401.
        r_unauth = await client.post(
            "/api/v1/search",
            json={"query": "hello"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert r_unauth.status_code == 401

        # Authenticate.
        reg = await client.post(
            "/api/v1/auth/register",
            json={"email": "search-val@example.com", "password": "StrongPassword123!"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert reg.status_code == 201

        # Blank query -> 422.
        assert (
            await client.post(
                "/api/v1/search",
                json={"query": "   "},
                headers={"Origin": TEST_ORIGIN},
            )
        ).status_code == 422

        # Invalid page range -> 422.
        assert (
            await client.post(
                "/api/v1/search",
                json={"query": "ok", "filters": {"page_start": 5, "page_end": 2}},
                headers={"Origin": TEST_ORIGIN},
            )
        ).status_code == 422

        # top_k out of bounds -> 422.
        assert (
            await client.post(
                "/api/v1/search",
                json={"query": "ok", "top_k": 51},
                headers={"Origin": TEST_ORIGIN},
            )
        ).status_code == 422

        # >512 tokens in vector mode -> 422 query_too_long (never truncated silently).
        too_long = "word " * 399  # 1995 chars (<2000), ~400 words... make >512 subword tokens:
        too_long = "supercalifragilistic " * 95  # ~1995 chars, >600 WordPiece tokens
        r_long = await client.post(
            "/api/v1/search",
            json={"query": too_long.strip(), "mode": "vector"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert r_long.status_code == 422
        assert r_long.json()["error"]["code"] == "query_too_long"

        # Privacy logging: query text must NEVER appear in INFO logs.
        secret_query = "TOP_SECRET_SEARCH_PHRASE_XYZ"

        class _ListHandler(logging.Handler):
            def __init__(self) -> None:
                super().__init__(level=logging.INFO)
                self.records: list[logging.LogRecord] = []

            def emit(self, record: logging.LogRecord) -> None:
                self.records.append(record)

        search_logger = logging.getLogger("app.services.search_service")
        handler = _ListHandler()
        search_logger.addHandler(handler)
        try:
            r_ok = await client.post(
                "/api/v1/search",
                json={"query": secret_query, "mode": "vector"},
                headers={"Origin": TEST_ORIGIN},
            )
        finally:
            search_logger.removeHandler(handler)
        assert r_ok.status_code == 200
        search_logs = [r for r in handler.records if r.getMessage() == "Search completed"]
        assert len(search_logs) == 1
        rec = search_logs[0]
        assert getattr(rec, "mode", None) == "vector"
        assert getattr(rec, "query_length", None) == len(secret_query)
        assert getattr(rec, "result_count", None) == 0
        assert hasattr(rec, "latency_ms")
        assert secret_query not in f"{rec.getMessage()} {rec.__dict__}"

    # Missing ONNX weights -> 503 model_unavailable in vector mode, 200 in keyword mode,
    # and failure is NOT cached forever.
    clear_embedder_cache()
    bad_settings = make_settings(
        database_url=test_database_url,
        upload_dir=tmp_path / "uploads2",
        embedding_backend="onnx",
        embedding_model_dir=tmp_path / "does-not-exist",
    )
    with pytest.raises(ModelUnavailableError):
        get_query_embedder(bad_settings)
    # Second call also raises (proving failure was not cached as a broken object).
    with pytest.raises(ModelUnavailableError):
        get_query_embedder(bad_settings)

    bad_app = create_app(bad_settings)
    async for bad_client in _client_for(bad_app):
        reg2 = await bad_client.post(
            "/api/v1/auth/register",
            json={"email": "search-503@example.com", "password": "StrongPassword123!"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert reg2.status_code == 201
        r_vec_503 = await bad_client.post(
            "/api/v1/search",
            json={"query": "anything", "mode": "vector"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert r_vec_503.status_code == 503
        assert r_vec_503.json()["error"]["code"] == "model_unavailable"

        # Keyword search still succeeds even when ONNX weights are absent.
        r_kw_200 = await bad_client.post(
            "/api/v1/search",
            json={"query": "anything", "mode": "keyword"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert r_kw_200.status_code == 200


async def test_query_embedder_concurrency_bounded_by_semaphore(
    test_database_url: str,
    tmp_path: Path,
    clean_db: None,
) -> None:
    """Concurrent vector searches are bounded by query_embedding_max_concurrency=2."""
    settings = make_settings(
        database_url=test_database_url,
        upload_dir=tmp_path / "uploads",
        embedding_backend="fake",
        query_embedding_max_concurrency=2,
    )
    app = create_app(settings)

    inner = DeterministicFakeEmbedder()
    lock = threading.Lock()
    active_calls = 0
    max_observed = 0

    class TrackingSlowEmbedder:
        model_name = inner.model_name
        dimensions = inner.dimensions

        def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
            return inner.embed_passages(texts)

        def embed_query(self, text_val: str) -> list[float]:
            nonlocal active_calls, max_observed
            with lock:
                active_calls += 1
                max_observed = max(max_observed, active_calls)
            try:
                time.sleep(0.15)
                return inner.embed_query(text_val)
            finally:
                with lock:
                    active_calls -= 1

    app.state.query_embedder = TrackingSlowEmbedder()

    async for client in _client_for(app):
        reg = await client.post(
            "/api/v1/auth/register",
            json={"email": "search-sem@example.com", "password": "StrongPassword123!"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert reg.status_code == 201

        responses = await asyncio.gather(
            *[
                client.post(
                    "/api/v1/search",
                    json={"query": f"concurrent query {i}", "mode": "vector"},
                    headers={"Origin": TEST_ORIGIN},
                )
                for i in range(4)
            ]
        )
        assert all(r.status_code == 200 for r in responses)
        assert max_observed <= 2
        assert max_observed >= 1


async def test_vector_search_strategy_exact_forces_exact_scan(
    test_database_url: str,
    tmp_path: Path,
    clean_db: None,
) -> None:
    """MINDVAULT_VECTOR_SEARCH_STRATEGY=exact forces exact scan (enable_indexscan=off)."""
    settings = make_settings(
        database_url=test_database_url,
        upload_dir=tmp_path / "uploads",
        embedding_backend="fake",
        vector_search_strategy="exact",
    )
    app = create_app(settings)

    async for client in _client_for(app):
        reg = await client.post(
            "/api/v1/auth/register",
            json={"email": "search-exact@example.com", "password": "StrongPassword123!"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert reg.status_code == 201
        user_id = uuid.UUID(reg.json()["id"])

        engine, factory = _sync_factory(test_database_url)
        try:
            with factory() as sync_session:
                doc, _ = _seed_doc_with_chunks(
                    sync_session,
                    user_id=user_id,
                    title="Exact Strategy Doc",
                    sha_char="f",
                    chunks_spec=[("Exact scan fallback guarantees recall.", 1, 1)],
                )
                doc_id = doc.id
                sync_session.commit()
        finally:
            engine.dispose()  # type: ignore[attr-defined]

        resp = await client.post(
            "/api/v1/search",
            json={"query": "Exact scan fallback", "mode": "vector", "top_k": 5},
            headers={"Origin": TEST_ORIGIN},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_returned"] == 1
        assert body["items"][0]["document_id"] == str(doc_id)

        # Verify transaction-local planner flags were actually set in exact strategy.
        async with app.state.session_factory() as session:
            store = PgVectorStore()
            qvec = DeterministicFakeEmbedder().embed_query("Exact scan fallback")
            hits = await store.search(
                session,
                user_id=user_id,
                model=settings.embedding_model_name,
                query_vector=qvec,
                top_k=5,
                strategy="exact",
            )
            assert len(hits) == 1
            from sqlalchemy import text as sa_text

            idx_flag = (await session.execute(sa_text("SHOW enable_indexscan"))).scalar_one()
            bmp_flag = (await session.execute(sa_text("SHOW enable_bitmapscan"))).scalar_one()
            assert idx_flag == "off"
            assert bmp_flag == "off"


def test_fake_embedding_backend_rejected_in_production() -> None:
    """MINDVAULT_EMBEDDING_BACKEND=fake must only be permitted in development or test."""
    from pydantic import ValidationError

    assert (
        make_settings(environment="development", embedding_backend="fake").embedding_backend
        == "fake"
    )
    assert make_settings(environment="test", embedding_backend="fake").embedding_backend == "fake"
    assert (
        make_settings(environment="production", embedding_backend="onnx").embedding_backend
        == "onnx"
    )

    with pytest.raises(ValidationError, match="MINDVAULT_EMBEDDING_BACKEND=fake"):
        make_settings(environment="production", embedding_backend="fake")
