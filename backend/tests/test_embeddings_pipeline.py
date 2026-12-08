"""Milestone 3.2 tests: embedding stage, lease heartbeats, resume, backfill, and reaper cleanup."""

from __future__ import annotations

import hashlib
import logging
import math
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine, delete, func, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.ingestion.embeddings import (
    EMBEDDING_DIMENSIONS,
    DeterministicFakeEmbedder,
    EmbeddingFailedError,
    EmbeddingInvalidOutputError,
    ModelUnavailableError,
    compute_content_hash,
    validate_embeddings,
)
from app.models.chunk import Chunk
from app.models.chunk_embedding import ChunkEmbedding
from app.models.document import Document
from app.models.ingestion_job import IngestionJob
from app.models.user import User
from app.services.backfill_service import backfill_missing_embeddings
from app.services.ingestion_service import (
    claim_job,
    execute_ingestion_job,
    reap_stale_jobs,
    stage_chunks_for_embedding,
)
from tests.conftest import TEST_ORIGIN, assert_test_database, make_settings


@pytest.fixture
def sync_clean_db(test_database_url: str) -> object:
    """Truncate test tables synchronously for sync worker tests (Windows-safe)."""
    assert_test_database(test_database_url)
    engine = create_engine(test_database_url, pool_pre_ping=True)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "TRUNCATE TABLE chunk_embeddings, chunks, ingestion_jobs, "
                    "collection_documents, documents, collections, refresh_tokens, users "
                    "RESTART IDENTITY CASCADE"
                )
            )
        yield
        with engine.begin() as conn:
            conn.execute(
                text(
                    "TRUNCATE TABLE chunk_embeddings, chunks, ingestion_jobs, "
                    "collection_documents, documents, collections, refresh_tokens, users "
                    "RESTART IDENTITY CASCADE"
                )
            )
    finally:
        engine.dispose()


def _sync_session_factory(database_url: str) -> tuple[object, sessionmaker[Session]]:
    engine = create_engine(database_url, pool_pre_ping=True)
    return engine, sessionmaker(engine, expire_on_commit=False)


def _seed_user_doc_and_job(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
    *,
    text_body: str,
    max_attempts: int = 3,
    version: int = 1,
    active_version: int | None = None,
    doc_status: str = "uploaded",
    user_id: uuid.UUID | None = None,
) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    payload = text_body.encode("utf-8")
    sha = hashlib.sha256(payload).hexdigest()
    upload_dir.mkdir(parents=True, exist_ok=True)
    storage_key = f"u/{uuid.uuid4()}.txt"
    target = upload_dir / storage_key
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)

    with session_factory() as session:
        if user_id is None:
            user = User(
                email=f"emb-{uuid.uuid4().hex[:8]}@example.com",
                password_hash="not-a-real-hash",
            )
            session.add(user)
            session.flush()
            uid = user.id
        else:
            uid = user_id

        doc = Document(
            user_id=uid,
            title="Test Embedding Doc",
            original_filename="test.txt",
            mime_type="text/plain",
            size_bytes=len(payload),
            sha256=sha,
            storage_key=storage_key,
            status=doc_status,
            active_version=active_version,
        )
        session.add(doc)
        session.flush()

        job = IngestionJob(
            document_id=doc.id,
            user_id=uid,
            version=version,
            status="queued",
            stage="queued",
            attempt_count=0,
            max_attempts=max_attempts,
            dispatch_count=1,
            last_dispatched_at=datetime.now(UTC),
        )
        session.add(job)
        session.commit()
        return uid, doc.id, job.id


def _make_multichunk_text(paragraphs: int = 12) -> str:
    # Each paragraph is ~50 tokens so with chunk_target_tokens=80 we get ~6+ chunks.
    parts = []
    for idx in range(paragraphs):
        parts.append(
            f"Paragraph {idx}: MindVault indexes private technical documents locally using "
            f"deterministic token chunking and normalized dense vector embeddings for fast "
            f"semantic retrieval across section number {idx} and topic alpha-{idx} beta-{idx}."
        )
    return "\n\n".join(parts)


def test_validate_embeddings_and_512_token_hard_cap() -> None:
    fake = DeterministicFakeEmbedder()
    passage = "Local semantic retrieval with normalized BGE embeddings."
    p_vec = fake.embed_passages([passage])[0]
    q_vec = fake.embed_query(passage)

    # Query prefix is applied ONLY to queries, never to passages.
    assert len(p_vec) == EMBEDDING_DIMENSIONS
    assert len(q_vec) == EMBEDDING_DIMENSIONS
    assert p_vec != q_vec
    assert abs(math.sqrt(sum(v * v for v in p_vec)) - 1.0) < 1e-6

    # Non-unit-norm vector rejected.
    bad_norm = [v * 2.0 for v in p_vec]
    with pytest.raises(EmbeddingInvalidOutputError, match="norm"):
        validate_embeddings([bad_norm], expected_count=1)

    # NaN / Inf rejected.
    nan_vec = [float("nan"), *p_vec[1:]]
    with pytest.raises(EmbeddingInvalidOutputError, match="non-finite"):
        validate_embeddings([nan_vec], expected_count=1)

    # Wrong dimension rejected.
    with pytest.raises(EmbeddingInvalidOutputError, match="dimensions"):
        validate_embeddings([p_vec[:10]], expected_count=1)

    # Input > 512 tokens must raise, never silently truncate.
    oversized = "word " * 600
    with pytest.raises(EmbeddingInvalidOutputError, match="512"):
        fake.embed_passages([oversized])


def test_slow_embedder_heartbeats_lease_without_holding_row_lock_and_prevents_requeue(
    test_database_url: str,
    tmp_path: Path,
    sync_clean_db: None,
) -> None:
    """Slow embedder + short lease: heartbeat renews lease, no row lock during inference."""
    engine, session_factory = _sync_session_factory(test_database_url)
    try:
        settings = make_settings(
            database_url=test_database_url,
            upload_dir=tmp_path / "uploads",
            chunk_target_tokens=80,
            chunk_max_tokens=120,
            chunk_overlap_tokens=16,
            embedding_batch_size=2,
            ingestion_lease_seconds=2,
            max_embedding_seconds=60,
        )
        _, doc_id, job_id = _seed_user_doc_and_job(
            session_factory,
            settings.upload_dir,
            text_body=_make_multichunk_text(12),
        )

        inner = DeterministicFakeEmbedder()
        observed_leases: list[datetime] = []
        row_lock_free_during_inference: list[bool] = []
        reaper_requeued_total = 0

        class SlowObservingEmbedder:
            model_name = inner.model_name
            dimensions = inner.dimensions

            def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
                nonlocal reaper_requeued_total
                # Prove no FOR UPDATE lock is held on ingestion_jobs while inference runs.
                with session_factory() as probe_session:
                    row = probe_session.execute(
                        select(IngestionJob)
                        .where(IngestionJob.id == job_id)
                        .with_for_update(nowait=True)
                    ).scalar_one()
                    assert row.lease_expires_at is not None
                    observed_leases.append(row.lease_expires_at)
                    row_lock_free_during_inference.append(True)
                    probe_session.rollback()

                # Sleep ~0.8s per batch (across >=3 batches -> >2.4s total, exceeding 2s lease).
                time.sleep(0.8)

                # Run reaper mid-embedding: lease heartbeat must prevent requeue.
                rep = reap_stale_jobs(session_factory, settings, dispatch_fn=lambda _j, _c: None)
                reaper_requeued_total += rep.requeued_expired
                return inner.embed_passages(texts)

            def embed_query(self, text: str) -> list[float]:
                return inner.embed_query(text)

        result = execute_ingestion_job(
            session_factory,
            settings,
            job_id=job_id,
            worker_id="slow-worker:1",
            dispatch_fn=lambda _j, _c: None,
            embedder=SlowObservingEmbedder(),
        )
        assert result == "succeeded"
        assert len(observed_leases) >= 3
        assert all(row_lock_free_during_inference)
        assert reaper_requeued_total == 0
        # Heartbeat strictly moved lease_expires_at forward between batches.
        assert observed_leases[-1] > observed_leases[0]

        with session_factory() as session:
            doc = session.get(Document, doc_id)
            assert doc is not None
            assert doc.status == "ready"
            assert doc.active_version == 1
            chunk_count = session.execute(
                select(func.count(Chunk.id)).where(Chunk.document_id == doc_id, Chunk.version == 1)
            ).scalar_one()
            emb_count = session.execute(
                select(func.count(ChunkEmbedding.chunk_id))
                .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                .where(Chunk.document_id == doc_id, Chunk.version == 1)
            ).scalar_one()
            assert chunk_count >= 5
            assert emb_count == chunk_count
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_crash_mid_embedding_resumes_without_duplicates_and_reembeds_on_hash_change(
    test_database_url: str,
    tmp_path: Path,
    sync_clean_db: None,
) -> None:
    """Crash mid-embedding -> retry resumes from committed batch with zero duplicates."""
    engine, session_factory = _sync_session_factory(test_database_url)
    try:
        settings = make_settings(
            database_url=test_database_url,
            upload_dir=tmp_path / "uploads",
            chunk_target_tokens=80,
            chunk_max_tokens=120,
            chunk_overlap_tokens=16,
            embedding_batch_size=2,
            ingestion_retry_base_delay_seconds=0,
        )
        _, doc_id, job_id = _seed_user_doc_and_job(
            session_factory,
            settings.upload_dir,
            text_body=_make_multichunk_text(12),
        )

        inner = DeterministicFakeEmbedder()
        attempt1_batches = 0

        class CrashOnSecondBatchEmbedder:
            model_name = inner.model_name
            dimensions = inner.dimensions

            def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
                nonlocal attempt1_batches
                attempt1_batches += 1
                if attempt1_batches == 2:
                    raise EmbeddingFailedError("Simulated mid-embedding worker failure")
                return inner.embed_passages(texts)

            def embed_query(self, text: str) -> list[float]:
                return inner.embed_query(text)

        res1 = execute_ingestion_job(
            session_factory,
            settings,
            job_id=job_id,
            worker_id="worker-crash:1",
            dispatch_fn=lambda _j, _c: "retry-task-1",
            embedder=CrashOnSecondBatchEmbedder(),
        )
        assert res1 == "requeued"

        with session_factory() as session:
            doc = session.get(Document, doc_id)
            assert doc is not None
            assert doc.active_version is None
            assert doc.status == "uploaded"

            total_staged = session.execute(
                select(func.count(Chunk.id)).where(Chunk.document_id == doc_id, Chunk.version == 1)
            ).scalar_one()
            committed_before_resume = session.execute(
                select(func.count(ChunkEmbedding.chunk_id))
                .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                .where(Chunk.document_id == doc_id, Chunk.version == 1)
            ).scalar_one()
            assert total_staged >= 5
            assert committed_before_resume == 2

            # Tamper with one committed embedding's content_hash to prove hash-mismatch re-embeds,
            # and insert an extra stale tail chunk beyond total_staged to prove tail pruning.
            first_emb = session.execute(
                select(ChunkEmbedding)
                .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                .where(Chunk.document_id == doc_id, Chunk.version == 1)
                .limit(1)
            ).scalar_one()
            first_emb.content_hash = "0" * 64

            extra_content = "Stale tail chunk from an older attempt"
            session.add(
                Chunk(
                    document_id=doc_id,
                    user_id=doc.user_id,
                    version=1,
                    chunk_index=total_staged + 5,
                    content=extra_content,
                    content_hash=compute_content_hash(extra_content),
                    token_count=8,
                    char_start=0,
                    char_end=len(extra_content),
                )
            )
            session.commit()

        # Attempt 2: must resume (skip the 1 valid committed chunk, re-embed the 1 tampered
        # chunk + the remaining unembedded chunks) and prune the stale tail chunk.
        attempt2_embedded_texts: list[str] = []

        class CountingEmbedder:
            model_name = inner.model_name
            dimensions = inner.dimensions

            def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
                attempt2_embedded_texts.extend(texts)
                return inner.embed_passages(texts)

            def embed_query(self, text: str) -> list[float]:
                return inner.embed_query(text)

        res2 = execute_ingestion_job(
            session_factory,
            settings,
            job_id=job_id,
            worker_id="worker-resume:2",
            dispatch_fn=lambda _j, _c: None,
            embedder=CountingEmbedder(),
        )
        assert res2 == "succeeded"
        # Exactly 1 chunk had a matching hash and was skipped; all others (including the tampered
        # one) were embedded.
        assert len(attempt2_embedded_texts) == total_staged - 1

        with session_factory() as session:
            doc = session.get(Document, doc_id)
            assert doc is not None
            assert doc.status == "ready"
            assert doc.active_version == 1
            final_chunks = (
                session.execute(
                    select(Chunk).where(Chunk.document_id == doc_id, Chunk.version == 1)
                )
                .scalars()
                .all()
            )
            assert len(final_chunks) == total_staged
            final_embs = (
                session.execute(
                    select(ChunkEmbedding)
                    .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                    .where(Chunk.document_id == doc_id, Chunk.version == 1)
                )
                .scalars()
                .all()
            )
            assert len(final_embs) == total_staged
            chunk_hashes = {c.id: c.content_hash for c in final_chunks}
            assert all(e.content_hash == chunk_hashes[e.chunk_id] for e in final_embs)
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_failed_reprocess_and_embedding_timeout_keep_old_version_and_embeddings(
    test_database_url: str,
    tmp_path: Path,
    sync_clean_db: None,
) -> None:
    """Failed reprocess (MODEL_UNAVAILABLE / EMBEDDING_TIMEOUT) keeps v1 chunks & embeddings."""
    engine, session_factory = _sync_session_factory(test_database_url)
    try:
        settings = make_settings(
            database_url=test_database_url,
            upload_dir=tmp_path / "uploads",
            chunk_target_tokens=80,
            chunk_max_tokens=120,
            chunk_overlap_tokens=16,
            embedding_batch_size=2,
            max_embedding_seconds=30,
            max_embedding_total_seconds=1,
        )
        user_id, doc_id, job_v1_id = _seed_user_doc_and_job(
            session_factory,
            settings.upload_dir,
            text_body=_make_multichunk_text(10),
        )
        fake = DeterministicFakeEmbedder()
        assert (
            execute_ingestion_job(
                session_factory,
                settings,
                job_id=job_v1_id,
                worker_id="w1",
                dispatch_fn=lambda _j, _c: None,
                embedder=fake,
            )
            == "succeeded"
        )

        with session_factory() as session:
            v1_emb_count = session.execute(
                select(func.count(ChunkEmbedding.chunk_id))
                .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                .where(Chunk.document_id == doc_id, Chunk.version == 1)
            ).scalar_one()
            assert v1_emb_count >= 4

            # Queue reprocess job v2.
            job_v2 = IngestionJob(
                document_id=doc_id,
                user_id=user_id,
                version=2,
                status="queued",
                stage="queued",
                attempt_count=0,
                max_attempts=3,
                dispatch_count=1,
                last_dispatched_at=datetime.now(UTC),
            )
            session.add(job_v2)
            session.commit()
            job_v2_id = job_v2.id

        # v2 commits batch 1, then hits MODEL_UNAVAILABLE on batch 2.
        calls = 0

        class FailPermanentSecondBatch:
            model_name = fake.model_name
            dimensions = fake.dimensions

            def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise ModelUnavailableError("ONNX model file missing")
                return fake.embed_passages(texts)

            def embed_query(self, text: str) -> list[float]:
                return fake.embed_query(text)

        res_v2 = execute_ingestion_job(
            session_factory,
            settings,
            job_id=job_v2_id,
            worker_id="w2",
            dispatch_fn=lambda _j, _c: None,
            embedder=FailPermanentSecondBatch(),
        )
        assert res_v2 == "failed"

        with session_factory() as session:
            doc = session.get(Document, doc_id)
            assert doc is not None
            assert doc.status == "ready"
            assert doc.active_version == 1
            job2 = session.get(IngestionJob, job_v2_id)
            assert job2 is not None
            assert job2.error_code == "MODEL_UNAVAILABLE"

            # v1 embeddings untouched, v2 staged chunks & embeddings cleaned up.
            assert (
                session.execute(
                    select(func.count(ChunkEmbedding.chunk_id))
                    .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                    .where(Chunk.document_id == doc_id, Chunk.version == 1)
                ).scalar_one()
                == v1_emb_count
            )
            assert (
                session.execute(
                    select(func.count(Chunk.id)).where(
                        Chunk.document_id == doc_id, Chunk.version == 2
                    )
                ).scalar_one()
                == 0
            )

            # Queue v3 to test EMBEDDING_TIMEOUT permanent failure.
            job_v3 = IngestionJob(
                document_id=doc_id,
                user_id=user_id,
                version=3,
                status="queued",
                stage="queued",
                attempt_count=0,
                max_attempts=3,
                dispatch_count=1,
                last_dispatched_at=datetime.now(UTC),
            )
            session.add(job_v3)
            session.commit()
            job_v3_id = job_v3.id

        class TimeoutEmbedder:
            model_name = fake.model_name
            dimensions = fake.dimensions

            def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
                time.sleep(1.15)
                return fake.embed_passages(texts)

            def embed_query(self, text: str) -> list[float]:
                return fake.embed_query(text)

        res_v3 = execute_ingestion_job(
            session_factory,
            settings,
            job_id=job_v3_id,
            worker_id="w3",
            dispatch_fn=lambda _j, _c: None,
            embedder=TimeoutEmbedder(),
        )
        assert res_v3 == "failed"

        with session_factory() as session:
            job3 = session.get(IngestionJob, job_v3_id)
            assert job3 is not None
            assert job3.error_code == "EMBEDDING_TIMEOUT"
            doc = session.get(Document, doc_id)
            assert doc is not None
            assert doc.active_version == 1
            assert doc.status == "ready"
            assert (
                session.execute(
                    select(func.count(Chunk.id)).where(
                        Chunk.document_id == doc_id, Chunk.version == 3
                    )
                ).scalar_one()
                == 0
            )
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_reaper_terminal_failures_delete_staged_chunks_and_embeddings(
    test_database_url: str,
    tmp_path: Path,
    sync_clean_db: None,
) -> None:
    """Reaper WORKER_CRASH_LIMIT and DISPATCH_TIMEOUT delete failed version's staged data."""
    from app.ingestion.chunker import DraftChunk

    engine, session_factory = _sync_session_factory(test_database_url)
    try:
        settings = make_settings(
            database_url=test_database_url,
            upload_dir=tmp_path / "uploads",
            ingestion_max_attempts=1,
            ingestion_max_dispatches=2,
            ingestion_stale_queued_seconds=10,
        )
        fake = DeterministicFakeEmbedder()

        # Case 1: WORKER_CRASH_LIMIT deletes staged chunks & embeddings for version 1.
        uid1, doc1_id, job1_id = _seed_user_doc_and_job(
            session_factory,
            settings.upload_dir,
            text_body="Crash limit test document.",
            max_attempts=1,
        )
        with session_factory() as session:
            claimed = claim_job(session, job_id=job1_id, worker_id="dead-worker", lease_seconds=5)
            assert claimed is not None
            staging = stage_chunks_for_embedding(
                session,
                job_id=claimed.id,
                lease_token=claimed.lease_token,
                chunks=[
                    DraftChunk(
                        chunk_index=0,
                        content="Staged chunk that will be orphaned on crash limit",
                        token_count=10,
                        char_start=0,
                        char_end=49,
                        page_start=1,
                        page_end=1,
                        section_path=(),
                    )
                ],
                model_name=fake.model_name,
                lease_seconds=5,
            )
            assert staging.status == "staged"
            staged = staging.pending
            session.add(
                ChunkEmbedding(
                    chunk_id=staged[0].id,
                    model=fake.model_name,
                    user_id=uid1,
                    content_hash=staged[0].content_hash,
                    embedding=fake.embed_passages([staged[0].content])[0],
                )
            )
            session.commit()

        # Case 2: DISPATCH_TIMEOUT deletes staged chunks & embeddings for version 1.
        uid2, doc2_id, job2_id = _seed_user_doc_and_job(
            session_factory,
            settings.upload_dir,
            text_body="Dispatch timeout test document.",
            max_attempts=3,
        )
        with session_factory() as session:
            c2_text = "Staged chunk before dispatch timeout"
            c2 = Chunk(
                document_id=doc2_id,
                user_id=uid2,
                version=1,
                chunk_index=0,
                content=c2_text,
                content_hash=compute_content_hash(c2_text),
                token_count=8,
                char_start=0,
                char_end=len(c2_text),
            )
            session.add(c2)
            session.flush()
            session.add(
                ChunkEmbedding(
                    chunk_id=c2.id,
                    model=fake.model_name,
                    user_id=uid2,
                    content_hash=c2.content_hash,
                    embedding=fake.embed_passages([c2.content])[0],
                )
            )
            j2 = session.get(IngestionJob, job2_id)
            assert j2 is not None
            j2.dispatch_count = settings.ingestion_max_dispatches
            j2.last_dispatched_at = datetime.now(UTC) - timedelta(seconds=60)
            session.commit()

        future = datetime.now(UTC) + timedelta(seconds=120)
        report = reap_stale_jobs(
            session_factory,
            settings,
            dispatch_fn=lambda _j, _c: None,
            now=future,
        )
        assert report.failed_crash_limit == 1
        assert report.failed_dispatch_timeout == 1

        with session_factory() as session:
            j1 = session.get(IngestionJob, job1_id)
            j2 = session.get(IngestionJob, job2_id)
            assert j1 is not None and j1.error_code == "WORKER_CRASH_LIMIT"
            assert j2 is not None and j2.error_code == "DISPATCH_TIMEOUT"
            assert (
                session.execute(
                    select(func.count(Chunk.id)).where(Chunk.document_id.in_([doc1_id, doc2_id]))
                ).scalar_one()
                == 0
            )
            assert session.execute(select(func.count(ChunkEmbedding.chunk_id))).scalar_one() == 0
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_backfill_idempotent_skips_active_job_and_handles_swap_race(
    test_database_url: str,
    tmp_path: Path,
    sync_clean_db: None,
) -> None:
    """Backfill embeds missing active-version chunks, is idempotent, and survives swap races."""
    engine, session_factory = _sync_session_factory(test_database_url)
    try:
        settings = make_settings(
            database_url=test_database_url,
            upload_dir=tmp_path / "uploads",
            embedding_batch_size=2,
        )
        fake = DeterministicFakeEmbedder()

        # Seed two ready documents with active_version=1 chunks and NO embeddings.
        with session_factory() as session:
            user = User(
                email=f"backfill-{uuid.uuid4().hex[:8]}@example.com",
                password_hash="not-a-real-hash",
            )
            session.add(user)
            session.flush()

            doc_ok = Document(
                user_id=user.id,
                title="Ready Unindexed Doc",
                original_filename="ready.txt",
                mime_type="text/plain",
                size_bytes=100,
                sha256="a" * 64,
                storage_key=f"u/{uuid.uuid4()}.txt",
                status="ready",
                active_version=1,
            )
            doc_race = Document(
                user_id=user.id,
                title="Swap Race Doc",
                original_filename="race.txt",
                mime_type="text/plain",
                size_bytes=100,
                sha256="b" * 64,
                storage_key=f"u/{uuid.uuid4()}.txt",
                status="ready",
                active_version=1,
            )
            doc_active_job = Document(
                user_id=user.id,
                title="Active Job Doc",
                original_filename="active.txt",
                mime_type="text/plain",
                size_bytes=100,
                sha256="c" * 64,
                storage_key=f"u/{uuid.uuid4()}.txt",
                status="ready",
                active_version=1,
            )
            session.add_all([doc_ok, doc_race, doc_active_job])
            session.flush()

            for doc in (doc_ok, doc_race, doc_active_job):
                for idx in range(3):
                    txt = f"{doc.title} chunk {idx}"
                    session.add(
                        Chunk(
                            document_id=doc.id,
                            user_id=user.id,
                            version=1,
                            chunk_index=idx,
                            content=txt,
                            content_hash=compute_content_hash(txt),
                            token_count=6,
                            char_start=0,
                            char_end=len(txt),
                        )
                    )

            # Give doc_active_job a queued ingestion job so backfill skips it.
            session.add(
                IngestionJob(
                    document_id=doc_active_job.id,
                    user_id=user.id,
                    version=2,
                    status="queued",
                    stage="queued",
                    attempt_count=0,
                    max_attempts=3,
                    dispatch_count=1,
                )
            )
            session.commit()
            doc_ok_id, doc_race_id, doc_active_id = doc_ok.id, doc_race.id, doc_active_job.id

        # Simulate a version swap on doc_race right between inference and the FOR SHARE commit!
        def _swap_doc_race(target_doc_id: uuid.UUID, _ver: int) -> None:
            if target_doc_id != doc_race_id:
                return
            with session_factory() as swap_session:
                d = swap_session.execute(
                    select(Document).where(Document.id == doc_race_id).with_for_update()
                ).scalar_one()
                d.active_version = 2
                swap_session.execute(
                    delete(Chunk).where(Chunk.document_id == doc_race_id, Chunk.version == 1)
                )
                swap_session.commit()

        # Dry-run scans missing chunks without writing any embeddings.
        dry_report = backfill_missing_embeddings(
            session_factory,
            settings,
            dry_run=True,
        )
        assert dry_report.dry_run is True
        assert dry_report.scanned_documents == 3
        assert dry_report.missing_chunks == 6
        assert dry_report.embedded_chunks == 0
        assert dry_report.skipped_active_job == 1

        report1 = backfill_missing_embeddings(
            session_factory,
            settings,
            embedder=fake,
            pre_commit_hook=_swap_doc_race,
        )
        assert report1.scanned_documents == 3
        assert report1.embedded_chunks == 3
        assert report1.skipped_active_job == 1
        assert report1.skipped_version_changed == 1

        # Second run on doc_ok is a complete no-op (idempotent).
        report2 = backfill_missing_embeddings(
            session_factory,
            settings,
            embedder=fake,
            document_ids=[doc_ok_id],
        )
        assert report2.scanned_documents == 0
        assert report2.embedded_chunks == 0

        with session_factory() as session:
            ok_embs = session.execute(
                select(func.count(ChunkEmbedding.chunk_id))
                .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                .where(Chunk.document_id == doc_ok_id)
            ).scalar_one()
            assert ok_embs == 3
            active_embs = session.execute(
                select(func.count(ChunkEmbedding.chunk_id))
                .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                .where(Chunk.document_id == doc_active_id)
            ).scalar_one()
            assert active_embs == 0
    finally:
        engine.dispose()  # type: ignore[attr-defined]


async def test_document_api_exposes_indexing_counts_and_is_indexed(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    """GET /documents and /documents/{id} return chunk_count, indexed_chunk_count, is_indexed."""
    # Register & login user.
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": "idx-api@example.com", "password": "StrongPassword123!"},
        headers={"Origin": TEST_ORIGIN},
    )
    assert reg.status_code == 201

    upload = await client.post(
        "/api/v1/documents",
        files={"file": ("notes.txt", b"MindVault indexing status API check.", "text/plain")},
        headers={"Origin": TEST_ORIGIN},
    )
    assert upload.status_code == 201
    doc_payload = upload.json()
    doc_id = uuid.UUID(doc_payload["id"])
    assert doc_payload["chunk_count"] == 0
    assert doc_payload["indexed_chunk_count"] == 0
    assert doc_payload["is_indexed"] is False

    # Run ingestion job (which embeds all chunks with the fake embedder).
    jobs_resp = await client.get(f"/api/v1/documents/{doc_id}/jobs")
    assert jobs_resp.status_code == 200
    job_id = uuid.UUID(jobs_resp.json()["items"][0]["id"])

    engine, session_factory = _sync_session_factory(str(settings.database_url))
    try:
        res = execute_ingestion_job(
            session_factory,
            settings,
            job_id=job_id,
            worker_id="api-test-worker",
            dispatch_fn=lambda _j, _c: None,
        )
        assert res == "succeeded"
    finally:
        engine.dispose()  # type: ignore[attr-defined]

    detail = await client.get(f"/api/v1/documents/{doc_id}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["status"] == "ready"
    assert body["chunk_count"] >= 1
    assert body["indexed_chunk_count"] == body["chunk_count"]
    assert body["is_indexed"] is True

    listing = await client.get("/api/v1/documents")
    assert listing.status_code == 200
    item = listing.json()["items"][0]
    assert item["id"] == str(doc_id)
    assert item["chunk_count"] == body["chunk_count"]
    assert item["indexed_chunk_count"] == body["indexed_chunk_count"]
    assert item["is_indexed"] is True

    # /jobs exposes embedded_chunks, total_chunks, and continuation_count.
    jobs_after = await client.get(f"/api/v1/documents/{doc_id}/jobs")
    assert jobs_after.status_code == 200
    job_item = jobs_after.json()["items"][0]
    assert job_item["status"] == "succeeded"
    assert job_item["total_chunks"] == body["chunk_count"]
    assert job_item["embedded_chunks"] == body["chunk_count"]
    assert job_item["continuation_count"] == 0


def test_resumable_continuation_preserves_attempts_progress_and_avoids_reaper_interference(
    test_database_url: str,
    tmp_path: Path,
    sync_clean_db: None,
) -> None:
    """Per-task budget releases lease for continuation: resumes, attempts unchanged, reaper safe."""
    engine, session_factory = _sync_session_factory(test_database_url)
    try:
        settings = make_settings(
            database_url=test_database_url,
            upload_dir=tmp_path / "uploads",
            chunk_target_tokens=80,
            chunk_max_tokens=120,
            chunk_overlap_tokens=16,
            embedding_batch_size=2,
            max_embedding_seconds=1,
            max_embedding_total_seconds=60,
            max_embedding_continuations=10,
            ingestion_stale_queued_seconds=180,
        )
        _, doc_id, job_id = _seed_user_doc_and_job(
            session_factory,
            settings.upload_dir,
            text_body=_make_multichunk_text(14),
        )

        inner = DeterministicFakeEmbedder()
        embedded_texts_all_slices: list[str] = []

        class SlowContinuationEmbedder:
            model_name = inner.model_name
            dimensions = inner.dimensions

            def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
                time.sleep(0.55)
                embedded_texts_all_slices.extend(texts)
                return inner.embed_passages(texts)

            def embed_query(self, text: str) -> list[float]:
                return inner.embed_query(text)

        dispatched_ids: list[uuid.UUID] = []

        def _dispatch(jid: uuid.UUID, _countdown: int) -> str:
            dispatched_ids.append(jid)
            return f"cont-task-{len(dispatched_ids)}"

        # Slice 1: hits max_embedding_seconds=1 after 2 batches -> releases for continuation.
        res1 = execute_ingestion_job(
            session_factory,
            settings,
            job_id=job_id,
            worker_id="cont-worker:1",
            dispatch_fn=_dispatch,
            embedder=SlowContinuationEmbedder(),
        )
        assert res1 == "continued"
        assert dispatched_ids == [job_id]

        with session_factory() as session:
            job = session.get(IngestionJob, job_id)
            assert job is not None
            assert job.status == "queued"
            assert job.continuation_count == 1
            # attempt_count was decremented back to 0 so the next claim lands at 1.
            assert job.attempt_count == 0
            assert job.total_chunks is not None and job.total_chunks >= 6
            assert 0 < job.embedded_chunks < job.total_chunks
            total_expected = job.total_chunks

        # Reaper running between continuation slices must NOT interfere.
        reap_rep = reap_stale_jobs(session_factory, settings, dispatch_fn=_dispatch)
        assert reap_rep.requeued_expired == 0
        assert reap_rep.redispatched_stale_queued == 0
        assert reap_rep.failed_crash_limit == 0
        assert reap_rep.failed_dispatch_timeout == 0

        # Run remaining continuation slices until succeeded.
        status_final = res1
        slices = 1
        while status_final == "continued":
            slices += 1
            assert slices <= 10
            status_final = execute_ingestion_job(
                session_factory,
                settings,
                job_id=job_id,
                worker_id=f"cont-worker:{slices}",
                dispatch_fn=_dispatch,
                embedder=SlowContinuationEmbedder(),
            )
        assert status_final == "succeeded"

        # Every chunk was embedded exactly ONCE across all continuations (no duplicates).
        assert len(embedded_texts_all_slices) == total_expected

        with session_factory() as session:
            job = session.get(IngestionJob, job_id)
            doc = session.get(Document, doc_id)
            assert job is not None and doc is not None
            assert job.status == "succeeded"
            # Attempts unchanged (still 1 despite multiple continuations).
            assert job.attempt_count == 1
            assert job.continuation_count >= 1
            assert job.embedded_chunks == total_expected
            assert job.total_chunks == total_expected
            assert doc.status == "ready"
            assert doc.active_version == 1
            emb_count = session.execute(
                select(func.count(ChunkEmbedding.chunk_id))
                .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                .where(Chunk.document_id == doc_id, Chunk.version == 1)
            ).scalar_one()
            assert emb_count == total_expected
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_continuation_cap_fails_permanently_keeping_old_version_intact(
    test_database_url: str,
    tmp_path: Path,
    sync_clean_db: None,
) -> None:
    """Exceeding max_embedding_continuations fails permanently and keeps old version intact."""
    engine, session_factory = _sync_session_factory(test_database_url)
    try:
        settings = make_settings(
            database_url=test_database_url,
            upload_dir=tmp_path / "uploads",
            chunk_target_tokens=80,
            chunk_max_tokens=120,
            chunk_overlap_tokens=16,
            embedding_batch_size=2,
            max_embedding_seconds=1,
            max_embedding_total_seconds=60,
            max_embedding_continuations=0,
        )
        fake = DeterministicFakeEmbedder()
        user_id, doc_id, job_v1_id = _seed_user_doc_and_job(
            session_factory,
            settings.upload_dir,
            text_body=_make_multichunk_text(12),
        )
        # v1 succeeds quickly with fake embedder.
        assert (
            execute_ingestion_job(
                session_factory,
                settings,
                job_id=job_v1_id,
                worker_id="w1",
                dispatch_fn=lambda _j, _c: None,
                embedder=fake,
            )
            == "succeeded"
        )

        with session_factory() as session:
            v1_embs = session.execute(
                select(func.count(ChunkEmbedding.chunk_id))
                .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                .where(Chunk.document_id == doc_id, Chunk.version == 1)
            ).scalar_one()
            assert v1_embs >= 5
            job_v2 = IngestionJob(
                document_id=doc_id,
                user_id=user_id,
                version=2,
                status="queued",
                stage="queued",
                attempt_count=0,
                max_attempts=3,
                dispatch_count=1,
                last_dispatched_at=datetime.now(UTC),
            )
            session.add(job_v2)
            session.commit()
            job_v2_id = job_v2.id

        class SlowEmbedder:
            model_name = fake.model_name
            dimensions = fake.dimensions

            def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
                time.sleep(0.6)
                return fake.embed_passages(texts)

            def embed_query(self, text: str) -> list[float]:
                return fake.embed_query(text)

        res_v2 = execute_ingestion_job(
            session_factory,
            settings,
            job_id=job_v2_id,
            worker_id="w2",
            dispatch_fn=lambda _j, _c: None,
            embedder=SlowEmbedder(),
        )
        assert res_v2 == "failed"

        with session_factory() as session:
            j2 = session.get(IngestionJob, job_v2_id)
            doc = session.get(Document, doc_id)
            assert j2 is not None and j2.error_code == "EMBEDDING_TIMEOUT"
            assert doc is not None and doc.active_version == 1 and doc.status == "ready"
            assert (
                session.execute(
                    select(func.count(ChunkEmbedding.chunk_id))
                    .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                    .where(Chunk.document_id == doc_id, Chunk.version == 1)
                ).scalar_one()
                == v1_embs
            )
            assert (
                session.execute(
                    select(func.count(Chunk.id)).where(
                        Chunk.document_id == doc_id, Chunk.version == 2
                    )
                ).scalar_one()
                == 0
            )
    finally:
        engine.dispose()  # type: ignore[attr-defined]


async def test_reprocess_stuck_uploaded_documents_with_no_job_or_old_succeeded_job(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    """Stuck 'uploaded' docs with no job or only an old succeeded job can be reprocessed."""
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": "stuck-reproc@example.com", "password": "StrongPassword123!"},
        headers={"Origin": TEST_ORIGIN},
    )
    assert reg.status_code == 201
    user_id = uuid.UUID(reg.json()["id"])

    engine, session_factory = _sync_session_factory(str(settings.database_url))
    try:
        with session_factory() as session:
            doc_no_job = Document(
                user_id=user_id,
                title="Legacy Uploaded Without Job",
                original_filename="legacy1.txt",
                mime_type="text/plain",
                size_bytes=42,
                sha256="1" * 64,
                storage_key=f"u/{uuid.uuid4()}.txt",
                status="uploaded",
                active_version=None,
            )
            doc_old_succeeded = Document(
                user_id=user_id,
                title="Legacy Uploaded With Old Succeeded Job",
                original_filename="legacy2.txt",
                mime_type="text/plain",
                size_bytes=42,
                sha256="2" * 64,
                storage_key=f"u/{uuid.uuid4()}.txt",
                status="uploaded",
                active_version=None,
            )
            session.add_all([doc_no_job, doc_old_succeeded])
            session.flush()

            session.add(
                IngestionJob(
                    document_id=doc_old_succeeded.id,
                    user_id=user_id,
                    version=1,
                    status="succeeded",
                    stage="completed",
                    attempt_count=1,
                    max_attempts=3,
                    dispatch_count=1,
                )
            )
            session.commit()
            doc_no_job_id = doc_no_job.id
            doc_old_succeeded_id = doc_old_succeeded.id
    finally:
        engine.dispose()  # type: ignore[attr-defined]

    # 1. Legacy doc with NO jobs -> 202 with version=1; second call -> 409.
    r1 = await client.post(
        f"/api/v1/documents/{doc_no_job_id}/reprocess",
        headers={"Origin": TEST_ORIGIN},
    )
    assert r1.status_code == 202
    assert r1.json()["version"] == 1
    assert r1.json()["status"] == "queued"

    r1_dup = await client.post(
        f"/api/v1/documents/{doc_no_job_id}/reprocess",
        headers={"Origin": TEST_ORIGIN},
    )
    assert r1_dup.status_code == 409

    # 2. Legacy doc with old succeeded v1 job -> 202 with version=2; second call -> 409.
    r2 = await client.post(
        f"/api/v1/documents/{doc_old_succeeded_id}/reprocess",
        headers={"Origin": TEST_ORIGIN},
    )
    assert r2.status_code == 202
    assert r2.json()["version"] == 2
    assert r2.json()["status"] == "queued"

    r2_dup = await client.post(
        f"/api/v1/documents/{doc_old_succeeded_id}/reprocess",
        headers={"Origin": TEST_ORIGIN},
    )
    assert r2_dup.status_code == 409


def test_reprocess_swap_leaves_only_active_version_chunk_embeddings(
    test_database_url: str,
    tmp_path: Path,
    sync_clean_db: None,
) -> None:
    """After a reprocess swap, chunk_embeddings for the doc equal its active-version chunk count."""
    engine, session_factory = _sync_session_factory(test_database_url)
    try:
        settings_v1 = make_settings(
            database_url=test_database_url,
            upload_dir=tmp_path / "uploads",
            chunk_target_tokens=80,
            chunk_max_tokens=120,
            chunk_overlap_tokens=16,
            embedding_batch_size=4,
        )
        fake = DeterministicFakeEmbedder()
        user_id, doc_id, job_v1_id = _seed_user_doc_and_job(
            session_factory,
            settings_v1.upload_dir,
            text_body=_make_multichunk_text(12),
        )
        assert (
            execute_ingestion_job(
                session_factory,
                settings_v1,
                job_id=job_v1_id,
                worker_id="w-swap-1",
                dispatch_fn=lambda _j, _c: None,
                embedder=fake,
            )
            == "succeeded"
        )

        with session_factory() as session:
            v1_chunks = session.execute(
                select(func.count(Chunk.id)).where(Chunk.document_id == doc_id, Chunk.version == 1)
            ).scalar_one()
            assert v1_chunks >= 5

            job_v2 = IngestionJob(
                document_id=doc_id,
                user_id=user_id,
                version=2,
                status="queued",
                stage="queued",
                attempt_count=0,
                max_attempts=3,
                dispatch_count=1,
                last_dispatched_at=datetime.now(UTC),
            )
            session.add(job_v2)
            session.commit()
            job_v2_id = job_v2.id

        # Reprocess with larger target chunk size so v2 has strictly fewer chunks than v1.
        settings_v2 = make_settings(
            database_url=test_database_url,
            upload_dir=tmp_path / "uploads",
            chunk_target_tokens=420,
            chunk_max_tokens=512,
            chunk_overlap_tokens=32,
            embedding_batch_size=4,
        )
        assert (
            execute_ingestion_job(
                session_factory,
                settings_v2,
                job_id=job_v2_id,
                worker_id="w-swap-2",
                dispatch_fn=lambda _j, _c: None,
                embedder=fake,
            )
            == "succeeded"
        )

        with session_factory() as session:
            doc = session.get(Document, doc_id)
            assert doc is not None and doc.active_version == 2 and doc.status == "ready"
            active_chunks = session.execute(
                select(func.count(Chunk.id)).where(Chunk.document_id == doc_id, Chunk.version == 2)
            ).scalar_one()
            assert 1 <= active_chunks < v1_chunks
            old_chunks = session.execute(
                select(func.count(Chunk.id)).where(Chunk.document_id == doc_id, Chunk.version != 2)
            ).scalar_one()
            assert old_chunks == 0
            total_doc_embeddings = session.execute(
                select(func.count(ChunkEmbedding.chunk_id))
                .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
                .where(Chunk.document_id == doc_id)
            ).scalar_one()
            assert total_doc_embeddings == active_chunks
    finally:
        engine.dispose()  # type: ignore[attr-defined]


def test_worker_logging_emits_progress_and_never_logs_filename_or_text(
    test_database_url: str,
    tmp_path: Path,
    sync_clean_db: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Worker INFO logs emit start, stages, progress, continuation, summary; never text/filename."""
    engine, session_factory = _sync_session_factory(test_database_url)
    try:
        settings = make_settings(
            database_url=test_database_url,
            upload_dir=tmp_path / "uploads",
            chunk_target_tokens=80,
            chunk_max_tokens=120,
            chunk_overlap_tokens=16,
            embedding_batch_size=2,
            max_embedding_seconds=1,
            max_embedding_total_seconds=60,
            max_embedding_continuations=10,
        )
        secret_text = "SUPER_SECRET_BODY_PHRASE_999 " + _make_multichunk_text(12)
        _, doc_id, job_id = _seed_user_doc_and_job(
            session_factory,
            settings.upload_dir,
            text_body=secret_text,
        )
        secret_filename = "secret-tax-return-2026.txt"
        with session_factory() as session:
            doc = session.get(Document, doc_id)
            assert doc is not None
            doc.original_filename = secret_filename
            doc.title = secret_filename
            session.commit()

        fake = DeterministicFakeEmbedder()

        class SlowFake:
            model_name = fake.model_name
            dimensions = fake.dimensions

            def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
                time.sleep(0.55)
                return fake.embed_passages(texts)

            def embed_query(self, text: str) -> list[float]:
                return fake.embed_query(text)

        with caplog.at_level(logging.INFO, logger="app.services.ingestion_service"):
            status_val = "continued"
            while status_val == "continued":
                status_val = execute_ingestion_job(
                    session_factory,
                    settings,
                    job_id=job_id,
                    worker_id="log-worker",
                    dispatch_fn=lambda _j, _c: "t-next",
                    embedder=SlowFake(),
                )
        assert status_val == "succeeded"

        messages = [r.getMessage() for r in caplog.records]
        assert "Ingestion job started" in messages
        assert "Ingestion stage transition" in messages
        assert "Embedding progress" in messages
        assert "Ingestion job continuing in next slice" in messages
        assert "Ingestion job finished" in messages

        # Verify required structured fields and strict absence of filename/text.
        for rec in caplog.records:
            assert getattr(rec, "job_id", None) == str(job_id)
            assert getattr(rec, "document_id", None) == str(doc_id)
            rendered = f"{rec.getMessage()} {rec.__dict__}"
            assert secret_filename not in rendered
            assert "SUPER_SECRET_BODY_PHRASE_999" not in rendered

        progress_recs = [r for r in caplog.records if r.getMessage() == "Embedding progress"]
        assert progress_recs
        assert hasattr(progress_recs[0], "embedded_chunks")
        assert hasattr(progress_recs[0], "total_chunks")
        assert hasattr(progress_recs[0], "chunks_per_second")

        finish_recs = [r for r in caplog.records if r.getMessage() == "Ingestion job finished"]
        assert finish_recs
        assert hasattr(finish_recs[-1], "elapsed_seconds")
    finally:
        engine.dispose()  # type: ignore[attr-defined]
