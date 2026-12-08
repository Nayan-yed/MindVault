"""Ingestion job lifecycle: enqueueing, atomic lease claiming, retries, and reaping.

Design invariants:
* Postgres (``ingestion_jobs``) is the single source of truth for job state.
* Workers claim a ``queued`` job atomically with a unique ``lease_token`` and
  increment ``attempt_count`` **on claim**, so poison files that crash the
  worker cannot be redelivered forever.
* Every state transition from ``running`` checks ``lease_token``; a worker that
  lost its lease cannot commit results or mutate ``documents``.
* Transient errors release the lease back to ``queued`` (under a ``lease_token``
  check) **before** scheduling a retry, so the retry can claim it.
* In Milestone 2.2, jobs never set ``documents.status = 'ready'`` (reserved for
  2.4 after chunks are atomically persisted).
* A failed reprocess preserves any previous ``documents.active_version`` and
  keeps ``documents.status = 'ready'`` so existing chunks stay readable.
"""

from __future__ import annotations

import hashlib
import logging
import random
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, Protocol

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.errors import AppError
from app.ingestion.embeddings import (
    Embedder,
    EmbeddingFailedError,
    EmbeddingInvalidOutputError,
    ModelUnavailableError,
    compute_content_hash,
    get_embedder,
    validate_embeddings,
)
from app.models.chunk import Chunk
from app.models.chunk_embedding import ChunkEmbedding
from app.models.document import Document
from app.models.ingestion_job import IngestionJob

logger = logging.getLogger(__name__)

_ACTIVE_JOB_CONSTRAINT = "uq_ingestion_jobs_document_active"
_VERIFY_CHUNK_SIZE = 65_536
_EMBEDDING_PROGRESS_LOG_EVERY_N_BATCHES = 5


class JobDispatcher(Protocol):
    """Abstraction over Celery task dispatch so tests can inject fakes or failure modes."""

    def dispatch_ingestion(self, job_id: uuid.UUID, *, countdown: int = 0) -> str: ...


class TransientIngestionError(Exception):
    """Retryable failure (e.g., temporary storage I/O or DB hiccup)."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message


class PermanentIngestionError(Exception):
    """Deterministic failure that must not be retried."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message


@dataclass(frozen=True)
class ClaimedJob:
    id: uuid.UUID
    document_id: uuid.UUID
    user_id: uuid.UUID
    version: int
    attempt_count: int
    max_attempts: int
    continuation_count: int
    embedding_started_at: datetime | None
    lease_token: uuid.UUID
    worker_id: str


@dataclass(frozen=True)
class ReaperReport:
    requeued_expired: int
    failed_crash_limit: int
    redispatched_stale_queued: int
    failed_dispatch_timeout: int


def _constraint_name(exc: IntegrityError) -> str | None:
    diag = getattr(exc.orig, "diag", None)
    name = getattr(diag, "constraint_name", None)
    return name if isinstance(name, str) else None


def compute_retry_backoff_seconds(
    attempt_count: int,
    *,
    base_delay_seconds: int,
    max_delay_seconds: int,
) -> int:
    """Compute bounded exponential backoff with small jitter."""
    if base_delay_seconds <= 0:
        return 0
    raw = float(min(max_delay_seconds, base_delay_seconds * (2 ** max(0, attempt_count - 1))))
    jitter = random.uniform(0.0, min(1.0, raw * 0.25))  # noqa: S311
    return round(min(float(max_delay_seconds), raw + jitter))


# ---------------------------------------------------------------------------
# Async API-side helpers
# ---------------------------------------------------------------------------


async def create_ingestion_job(
    session: AsyncSession,
    *,
    document_id: uuid.UUID,
    user_id: uuid.UUID,
    max_attempts: int,
) -> IngestionJob:
    """Create and commit a new ``queued`` ingestion job under a document row lock."""
    doc = (
        await session.execute(
            select(Document)
            .where(Document.id == document_id, Document.user_id == user_id)
            .with_for_update()
        )
    ).scalar_one_or_none()
    if doc is None or doc.deleted_at is not None:
        raise AppError("Document not found", code="not_found", status_code=404)

    max_job_version = (
        await session.execute(
            select(func.coalesce(func.max(IngestionJob.version), 0)).where(
                IngestionJob.document_id == doc.id
            )
        )
    ).scalar_one()
    max_chunk_version = (
        await session.execute(
            select(func.coalesce(func.max(Chunk.version), 0)).where(Chunk.document_id == doc.id)
        )
    ).scalar_one()
    next_version = (
        max(int(max_job_version), int(max_chunk_version), int(doc.active_version or 0)) + 1
    )

    job = IngestionJob(
        document_id=doc.id,
        user_id=user_id,
        version=next_version,
        status="queued",
        stage="queued",
        attempt_count=0,
        max_attempts=max_attempts,
        dispatch_count=0,
    )
    session.add(job)
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        if _constraint_name(exc) == _ACTIVE_JOB_CONSTRAINT:
            raise AppError(
                "An ingestion job is already active for this document",
                code="job_already_active",
                status_code=409,
            ) from exc
        raise

    await session.refresh(job)
    return job


async def record_job_dispatched(
    session: AsyncSession,
    *,
    job_id: uuid.UUID,
    celery_task_id: str,
) -> None:
    """Persist dispatch metadata after Celery accepts the task."""
    now = datetime.now(UTC)
    await session.execute(
        update(IngestionJob)
        .where(IngestionJob.id == job_id, IngestionJob.status == "queued")
        .values(
            celery_task_id=celery_task_id,
            dispatch_count=IngestionJob.dispatch_count + 1,
            last_dispatched_at=now,
        )
    )
    await session.commit()


async def list_document_jobs(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    document_id: uuid.UUID,
    limit: int = 20,
) -> list[IngestionJob]:
    """Return ingestion jobs for a user's active document, newest version first."""
    doc_exists = (
        await session.execute(
            select(Document.id).where(
                Document.id == document_id,
                Document.user_id == user_id,
                Document.deleted_at.is_(None),
            )
        )
    ).scalar_one_or_none()
    if doc_exists is None:
        raise AppError("Document not found", code="not_found", status_code=404)

    rows = (
        await session.execute(
            select(IngestionJob)
            .where(IngestionJob.document_id == document_id, IngestionJob.user_id == user_id)
            .order_by(IngestionJob.version.desc())
            .limit(limit)
        )
    ).scalars()
    return list(rows.all())


async def get_latest_jobs_for_documents(
    session: AsyncSession,
    *,
    document_ids: list[uuid.UUID],
) -> dict[uuid.UUID, IngestionJob]:
    """Fetch the highest-version ingestion job per document in a single query."""
    if not document_ids:
        return {}
    ranked = (
        select(
            IngestionJob.id.label("job_id"),
            func.row_number()
            .over(
                partition_by=IngestionJob.document_id,
                order_by=IngestionJob.version.desc(),
            )
            .label("rn"),
        )
        .where(IngestionJob.document_id.in_(document_ids))
        .subquery()
    )
    stmt = (
        select(IngestionJob)
        .join(ranked, IngestionJob.id == ranked.c.job_id)
        .where(ranked.c.rn == 1)
    )
    rows = (await session.execute(stmt)).scalars().all()
    return {row.document_id: row for row in rows}


async def get_indexing_counts_for_documents(
    session: AsyncSession,
    *,
    document_ids: Sequence[uuid.UUID],
    model_name: str,
) -> dict[uuid.UUID, tuple[int, int]]:
    """Return ``{document_id: (active_chunk_count, indexed_chunk_count)}`` in one grouped query.

    Counts only chunks belonging to each document's ``active_version`` and
    embeddings whose ``model`` and ``content_hash`` match the chunk.
    """
    if not document_ids:
        return {}
    stmt = (
        select(
            Document.id.label("document_id"),
            func.count(Chunk.id).label("chunk_count"),
            func.count(ChunkEmbedding.chunk_id).label("indexed_chunk_count"),
        )
        .join(
            Chunk,
            (Chunk.document_id == Document.id) & (Chunk.version == Document.active_version),
        )
        .outerjoin(
            ChunkEmbedding,
            (ChunkEmbedding.chunk_id == Chunk.id)
            & (ChunkEmbedding.model == model_name)
            & (ChunkEmbedding.content_hash == Chunk.content_hash),
        )
        .where(
            Document.id.in_(list(document_ids)),
            Document.active_version.is_not(None),
        )
        .group_by(Document.id)
    )
    rows = (await session.execute(stmt)).all()
    return {row.document_id: (int(row.chunk_count), int(row.indexed_chunk_count)) for row in rows}


async def list_document_chunks(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    document_id: uuid.UUID,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Chunk], int, int | None, IngestionJob | None]:
    """Return active-version chunks for a user's active document (404 for other users)."""
    doc = (
        await session.execute(
            select(Document).where(
                Document.id == document_id,
                Document.user_id == user_id,
                Document.deleted_at.is_(None),
            )
        )
    ).scalar_one_or_none()
    if doc is None:
        raise AppError("Document not found", code="not_found", status_code=404)

    if doc.active_version is None:
        return [], 0, None, None

    total = int(
        (
            await session.execute(
                select(func.count(Chunk.id)).where(
                    Chunk.user_id == user_id,
                    Chunk.document_id == doc.id,
                    Chunk.version == doc.active_version,
                )
            )
        ).scalar_one()
    )
    rows = list(
        (
            await session.execute(
                select(Chunk)
                .where(
                    Chunk.user_id == user_id,
                    Chunk.document_id == doc.id,
                    Chunk.version == doc.active_version,
                )
                .order_by(Chunk.chunk_index.asc())
                .limit(limit)
                .offset(offset)
            )
        )
        .scalars()
        .all()
    )
    job = (
        await session.execute(
            select(IngestionJob).where(
                IngestionJob.document_id == doc.id,
                IngestionJob.version == doc.active_version,
            )
        )
    ).scalar_one_or_none()
    return rows, total, doc.active_version, job


# ---------------------------------------------------------------------------
# Sync worker & reaper helpers
# ---------------------------------------------------------------------------


def claim_job(
    session: Session,
    *,
    job_id: uuid.UUID,
    worker_id: str,
    lease_seconds: int,
    now: datetime | None = None,
) -> ClaimedJob | None:
    """Atomically claim a queued job with a new lease and increment attempt_count."""
    ts = now or datetime.now(UTC)
    lease_token = uuid.uuid4()
    lease_expires_at = ts + timedelta(seconds=lease_seconds)

    stmt = (
        update(IngestionJob)
        .where(
            IngestionJob.id == job_id,
            IngestionJob.status == "queued",
            IngestionJob.attempt_count < IngestionJob.max_attempts,
        )
        .values(
            status="running",
            stage="verifying",
            attempt_count=IngestionJob.attempt_count + 1,
            worker_id=worker_id,
            lease_token=lease_token,
            lease_expires_at=lease_expires_at,
            started_at=func.coalesce(IngestionJob.started_at, ts),
        )
        .returning(
            IngestionJob.id,
            IngestionJob.document_id,
            IngestionJob.user_id,
            IngestionJob.version,
            IngestionJob.attempt_count,
            IngestionJob.max_attempts,
            IngestionJob.continuation_count,
            IngestionJob.embedding_started_at,
            IngestionJob.lease_token,
            IngestionJob.worker_id,
        )
    )
    row = session.execute(stmt).first()
    if row is None:
        session.rollback()
        return None

    session.commit()
    return ClaimedJob(
        id=row.id,
        document_id=row.document_id,
        user_id=row.user_id,
        version=row.version,
        attempt_count=row.attempt_count,
        max_attempts=row.max_attempts,
        continuation_count=row.continuation_count,
        embedding_started_at=row.embedding_started_at,
        lease_token=row.lease_token,
        worker_id=row.worker_id,
    )


def renew_lease(
    session: Session,
    *,
    job_id: uuid.UUID,
    lease_token: uuid.UUID,
    lease_seconds: int,
    now: datetime | None = None,
) -> bool:
    """Extend a running job's lease only if the caller still holds ``lease_token``."""
    ts = now or datetime.now(UTC)
    row = session.execute(
        update(IngestionJob)
        .where(
            IngestionJob.id == job_id,
            IngestionJob.status == "running",
            IngestionJob.lease_token == lease_token,
        )
        .values(lease_expires_at=ts + timedelta(seconds=lease_seconds))
        .returning(IngestionJob.id)
    ).first()
    session.commit()
    return row is not None


def release_lease_for_retry(
    session: Session,
    *,
    job_id: uuid.UUID,
    lease_token: uuid.UUID,
    error_code: str,
    error_message: str,
    now: datetime | None = None,
) -> bool:
    """Release lease and return job to ``queued`` under ``lease_token`` fencing.

    Must be called BEFORE scheduling the Celery retry so the retry can claim the job.
    """
    ts = now or datetime.now(UTC)
    row = session.execute(
        update(IngestionJob)
        .where(
            IngestionJob.id == job_id,
            IngestionJob.status == "running",
            IngestionJob.lease_token == lease_token,
        )
        .values(
            status="queued",
            stage="queued",
            worker_id=None,
            lease_token=None,
            lease_expires_at=None,
            error_code=error_code,
            error_message=error_message,
            last_dispatched_at=ts,
        )
        .returning(IngestionJob.id)
    ).first()
    session.commit()
    return row is not None


def release_lease_for_continuation(
    session: Session,
    *,
    job_id: uuid.UUID,
    lease_token: uuid.UUID,
    now: datetime | None = None,
) -> bool:
    """Release lease to ``queued`` for a resumable embedding continuation.

    Uses the same fenced release path as transient retry, but:
    * decrements ``attempt_count`` by 1 so the next claim leaves ``attempt_count``
      unchanged (continuations do not consume ingestion attempts),
    * increments ``continuation_count`` by 1, and
    * resets ``dispatch_count`` to 0 for the fresh continuation slice.
    """
    ts = now or datetime.now(UTC)
    row = session.execute(
        update(IngestionJob)
        .where(
            IngestionJob.id == job_id,
            IngestionJob.status == "running",
            IngestionJob.lease_token == lease_token,
        )
        .values(
            status="queued",
            stage="embedding",
            attempt_count=func.greatest(0, IngestionJob.attempt_count - 1),
            continuation_count=IngestionJob.continuation_count + 1,
            dispatch_count=0,
            worker_id=None,
            lease_token=None,
            lease_expires_at=None,
            error_code=None,
            error_message=None,
            last_dispatched_at=ts,
        )
        .returning(IngestionJob.id)
    ).first()
    session.commit()
    return row is not None


def _apply_document_failure_state(doc: Document, error_message: str) -> None:
    """Update document status on job failure while preserving any previous active version."""
    if doc.deleted_at is not None:
        return
    if doc.active_version is not None:
        # Previous version remains readable: never downgrade a ready document to failed.
        doc.status = "ready"
        return
    doc.status = "failed"
    doc.error_message = error_message


def _delete_staged_version_chunks(
    session: Session,
    *,
    document_id: uuid.UUID,
    version: int,
    active_version: int | None,
) -> None:
    """Delete staged chunks (and cascading embeddings) for a non-active failed/cancelled version."""
    if active_version is not None and active_version == version:
        return
    session.execute(delete(Chunk).where(Chunk.document_id == document_id, Chunk.version == version))


@dataclass(frozen=True)
class StagedChunkForEmbedding:
    id: uuid.UUID
    chunk_index: int
    content: str
    content_hash: str
    token_count: int


@dataclass(frozen=True)
class StagingResult:
    status: Literal["staged", "cancelled", "lease_lost"]
    pending: list[StagedChunkForEmbedding]
    total_chunks: int
    already_embedded: int
    embedding_started_at: datetime | None


def stage_chunks_for_embedding(
    session: Session,
    *,
    job_id: uuid.UUID,
    lease_token: uuid.UUID,
    chunks: Sequence[object],
    model_name: str,
    lease_seconds: int,
    now: datetime | None = None,
) -> StagingResult:
    """Idempotently stage version chunks, prune stale tail chunks, and return unembedded ones.

    * Uses ``ON CONFLICT (document_id, version, chunk_index) DO UPDATE`` so retries
      preserve ``chunks.id`` values and never duplicate rows.
    * Deletes any staged chunks of ``job.version`` with ``chunk_index >= len(chunks)``.
    * Skips chunks that already have a ``chunk_embeddings`` row for ``model_name``
      with a matching ``content_hash`` (safe resume without re-embedding).
    * Advances stage to ``embedding``, records ``total_chunks``/``embedded_chunks``
      and ``embedding_started_at``, and renews the lease in the same transaction.
    """
    from app.ingestion.chunker import DraftChunk

    ts = now or datetime.now(UTC)
    job = session.execute(
        select(IngestionJob)
        .where(
            IngestionJob.id == job_id,
            IngestionJob.status == "running",
            IngestionJob.lease_token == lease_token,
        )
        .with_for_update()
    ).scalar_one_or_none()
    if job is None:
        session.rollback()
        return StagingResult("lease_lost", [], 0, 0, None)

    doc = session.execute(
        select(Document).where(Document.id == job.document_id).with_for_update()
    ).scalar_one_or_none()
    if doc is None or doc.deleted_at is not None:
        job.status = "cancelled"
        job.worker_id = None
        job.lease_token = None
        job.lease_expires_at = None
        job.finished_at = ts
        _delete_staged_version_chunks(
            session,
            document_id=job.document_id,
            version=job.version,
            active_version=doc.active_version if doc is not None else None,
        )
        session.commit()
        return StagingResult("cancelled", [], 0, 0, None)

    upsert_values: list[dict[str, object]] = []
    for item in chunks:
        assert isinstance(item, DraftChunk)  # noqa: S101
        upsert_values.append(
            {
                "document_id": doc.id,
                "user_id": job.user_id,
                "version": job.version,
                "chunk_index": item.chunk_index,
                "content": item.content,
                "content_hash": compute_content_hash(item.content),
                "token_count": item.token_count,
                "char_start": item.char_start,
                "char_end": item.char_end,
                "page_start": item.page_start,
                "page_end": item.page_end,
                "section_path": list(item.section_path),
                "metadata": {},
            }
        )

    stmt = pg_insert(Chunk).values(upsert_values)
    upsert_stmt = stmt.on_conflict_do_update(
        constraint="uq_chunks_document_version_index",
        set_={
            "content": stmt.excluded.content,
            "content_hash": stmt.excluded.content_hash,
            "token_count": stmt.excluded.token_count,
            "char_start": stmt.excluded.char_start,
            "char_end": stmt.excluded.char_end,
            "page_start": stmt.excluded.page_start,
            "page_end": stmt.excluded.page_end,
            "section_path": stmt.excluded.section_path,
            "metadata": stmt.excluded.metadata,
        },
    ).returning(
        Chunk.id,
        Chunk.chunk_index,
        Chunk.content,
        Chunk.content_hash,
        Chunk.token_count,
    )
    staged_rows = list(session.execute(upsert_stmt).all())

    # Prune any leftover staged chunks from a prior attempt that had more chunks.
    session.execute(
        delete(Chunk).where(
            Chunk.document_id == doc.id,
            Chunk.version == job.version,
            Chunk.chunk_index >= len(upsert_values),
        )
    )

    chunk_ids = [row.id for row in staged_rows]
    existing_hashes: dict[uuid.UUID, str] = {}
    if chunk_ids:
        existing = session.execute(
            select(ChunkEmbedding.chunk_id, ChunkEmbedding.content_hash).where(
                ChunkEmbedding.chunk_id.in_(chunk_ids),
                ChunkEmbedding.model == model_name,
            )
        ).all()
        existing_hashes = {row.chunk_id: row.content_hash for row in existing}

    pending = [
        StagedChunkForEmbedding(
            id=row.id,
            chunk_index=row.chunk_index,
            content=row.content,
            content_hash=row.content_hash,
            token_count=row.token_count,
        )
        for row in staged_rows
        if existing_hashes.get(row.id) != row.content_hash
    ]

    total_chunks = len(staged_rows)
    already_embedded = total_chunks - len(pending)
    if job.embedding_started_at is None:
        job.embedding_started_at = ts
    embedding_started_at = job.embedding_started_at

    job.stage = "embedding"
    job.total_chunks = total_chunks
    job.embedded_chunks = already_embedded
    job.lease_expires_at = ts + timedelta(seconds=lease_seconds)
    session.commit()
    return StagingResult(
        status="staged",
        pending=pending,
        total_chunks=total_chunks,
        already_embedded=already_embedded,
        embedding_started_at=embedding_started_at,
    )


def commit_embedding_batch(
    session: Session,
    *,
    job_id: uuid.UUID,
    lease_token: uuid.UUID,
    user_id: uuid.UUID,
    model_name: str,
    batch_items: Sequence[tuple[StagedChunkForEmbedding, list[float]]],
    lease_seconds: int,
    embedded_chunks: int,
    total_chunks: int,
    now: datetime | None = None,
) -> Literal["committed", "lease_lost"]:
    """Upsert one batch of embeddings, update progress, and renew lease under fencing.

    Called AFTER ONNX inference completes so no DB row lock is held during inference.
    """
    ts = now or datetime.now(UTC)
    job = session.execute(
        select(IngestionJob)
        .where(
            IngestionJob.id == job_id,
            IngestionJob.status == "running",
            IngestionJob.lease_token == lease_token,
        )
        .with_for_update()
    ).scalar_one_or_none()
    if job is None:
        session.rollback()
        return "lease_lost"

    if batch_items:
        values = [
            {
                "chunk_id": chunk.id,
                "model": model_name,
                "user_id": user_id,
                "content_hash": chunk.content_hash,
                "embedding": vector,
                "created_at": ts,
            }
            for chunk, vector in batch_items
        ]
        stmt = pg_insert(ChunkEmbedding).values(values)
        stmt = stmt.on_conflict_do_update(
            index_elements=[ChunkEmbedding.chunk_id, ChunkEmbedding.model],
            set_={
                "content_hash": stmt.excluded.content_hash,
                "embedding": stmt.excluded.embedding,
                "created_at": stmt.excluded.created_at,
            },
        )
        session.execute(stmt)

    job.embedded_chunks = embedded_chunks
    job.total_chunks = total_chunks
    job.lease_expires_at = ts + timedelta(seconds=lease_seconds)
    session.commit()
    return "committed"


def finalize_staged_version_swap(
    session: Session,
    *,
    job_id: uuid.UUID,
    lease_token: uuid.UUID,
    extractor_name: str,
    extractor_version: str,
    cleaner_version: str,
    embedding_model: str,
    now: datetime | None = None,
) -> Literal["succeeded", "cancelled", "lease_lost"]:
    """Atomically swap ``documents.active_version`` after all staged chunks are embedded."""
    ts = now or datetime.now(UTC)
    job = session.execute(
        select(IngestionJob)
        .where(
            IngestionJob.id == job_id,
            IngestionJob.status == "running",
            IngestionJob.lease_token == lease_token,
        )
        .with_for_update()
    ).scalar_one_or_none()
    if job is None:
        session.rollback()
        return "lease_lost"

    doc = session.execute(
        select(Document).where(Document.id == job.document_id).with_for_update()
    ).scalar_one_or_none()
    if doc is None or doc.deleted_at is not None:
        job.status = "cancelled"
        job.worker_id = None
        job.lease_token = None
        job.lease_expires_at = None
        job.finished_at = ts
        _delete_staged_version_chunks(
            session,
            document_id=job.document_id,
            version=job.version,
            active_version=doc.active_version if doc is not None else None,
        )
        session.commit()
        return "cancelled"

    doc.active_version = job.version
    doc.status = "ready"
    doc.error_message = None

    job.status = "succeeded"
    job.stage = "completed"
    job.extractor_name = extractor_name
    job.extractor_version = extractor_version
    job.cleaner_version = cleaner_version
    job.embedding_model = embedding_model
    job.worker_id = None
    job.lease_token = None
    job.lease_expires_at = None
    job.error_code = None
    job.error_message = None
    job.finished_at = ts

    # Delete superseded old-version chunks (cascades to old chunk_embeddings).
    session.execute(delete(Chunk).where(Chunk.document_id == doc.id, Chunk.version != job.version))
    session.commit()
    return "succeeded"


def complete_job(
    session: Session,
    *,
    job_id: uuid.UUID,
    lease_token: uuid.UUID,
    now: datetime | None = None,
) -> Literal["succeeded", "cancelled", "lease_lost"]:
    """Finalize a job in Milestone 2.2 under document lock + lease_token fencing.

    Never sets ``documents.status = 'ready'`` (deferred to Milestone 2.4).
    """
    ts = now or datetime.now(UTC)
    job = session.execute(
        select(IngestionJob)
        .where(
            IngestionJob.id == job_id,
            IngestionJob.status == "running",
            IngestionJob.lease_token == lease_token,
        )
        .with_for_update()
    ).scalar_one_or_none()
    if job is None:
        session.rollback()
        return "lease_lost"

    doc = session.execute(
        select(Document).where(Document.id == job.document_id).with_for_update()
    ).scalar_one_or_none()
    if doc is None or doc.deleted_at is not None:
        job.status = "cancelled"
        job.worker_id = None
        job.lease_token = None
        job.lease_expires_at = None
        job.finished_at = ts
        session.commit()
        return "cancelled"

    job.status = "succeeded"
    job.stage = "completed"
    job.worker_id = None
    job.lease_token = None
    job.lease_expires_at = None
    job.error_code = None
    job.error_message = None
    job.finished_at = ts
    session.commit()
    return "succeeded"


def complete_job_with_chunks(
    session: Session,
    *,
    job_id: uuid.UUID,
    lease_token: uuid.UUID,
    chunks: list[object],
    extractor_name: str,
    extractor_version: str,
    cleaner_version: str,
    now: datetime | None = None,
) -> Literal["succeeded", "cancelled", "lease_lost"]:
    """Atomically persist chunks, swap ``documents.active_version``, and mark ``ready``.

    Runs inside a single transaction under both the ``ingestion_jobs`` lease lock
    and the ``documents`` row lock. If the caller lost its lease, nothing is
    written or updated.
    """
    from app.ingestion.chunker import DraftChunk

    ts = now or datetime.now(UTC)
    job = session.execute(
        select(IngestionJob)
        .where(
            IngestionJob.id == job_id,
            IngestionJob.status == "running",
            IngestionJob.lease_token == lease_token,
        )
        .with_for_update()
    ).scalar_one_or_none()
    if job is None:
        session.rollback()
        return "lease_lost"

    doc = session.execute(
        select(Document).where(Document.id == job.document_id).with_for_update()
    ).scalar_one_or_none()
    if doc is None or doc.deleted_at is not None:
        job.status = "cancelled"
        job.worker_id = None
        job.lease_token = None
        job.lease_expires_at = None
        job.finished_at = ts
        session.commit()
        return "cancelled"

    chunk_models: list[Chunk] = []
    for item in chunks:
        assert isinstance(item, DraftChunk)  # noqa: S101
        chunk_models.append(
            Chunk(
                document_id=doc.id,
                user_id=job.user_id,
                version=job.version,
                chunk_index=item.chunk_index,
                content=item.content,
                content_hash=compute_content_hash(item.content),
                token_count=item.token_count,
                char_start=item.char_start,
                char_end=item.char_end,
                page_start=item.page_start,
                page_end=item.page_end,
                section_path=list(item.section_path),
                chunk_metadata={},
            )
        )
    session.add_all(chunk_models)

    doc.active_version = job.version
    doc.status = "ready"
    doc.error_message = None

    job.status = "succeeded"
    job.stage = "completed"
    job.extractor_name = extractor_name
    job.extractor_version = extractor_version
    job.cleaner_version = cleaner_version
    job.worker_id = None
    job.lease_token = None
    job.lease_expires_at = None
    job.error_code = None
    job.error_message = None
    job.finished_at = ts

    # Remove superseded old-version chunks atomically in the same transaction.
    session.execute(delete(Chunk).where(Chunk.document_id == doc.id, Chunk.version != job.version))
    session.commit()
    return "succeeded"


def fail_job_permanently(
    session: Session,
    *,
    job_id: uuid.UUID,
    lease_token: uuid.UUID,
    error_code: str,
    error_message: str,
    now: datetime | None = None,
) -> Literal["failed", "lease_lost"]:
    """Mark a running job failed under ``lease_token`` fencing."""
    ts = now or datetime.now(UTC)
    job = session.execute(
        select(IngestionJob)
        .where(
            IngestionJob.id == job_id,
            IngestionJob.status == "running",
            IngestionJob.lease_token == lease_token,
        )
        .with_for_update()
    ).scalar_one_or_none()
    if job is None:
        session.rollback()
        return "lease_lost"

    doc = session.execute(
        select(Document).where(Document.id == job.document_id).with_for_update()
    ).scalar_one_or_none()

    job.status = "failed"
    job.worker_id = None
    job.lease_token = None
    job.lease_expires_at = None
    job.error_code = error_code
    job.error_message = error_message
    job.finished_at = ts
    if doc is not None:
        _apply_document_failure_state(doc, error_message)
    _delete_staged_version_chunks(
        session,
        document_id=job.document_id,
        version=job.version,
        active_version=doc.active_version if doc is not None else None,
    )

    session.commit()
    return "failed"


def advance_job_stage(
    session: Session,
    *,
    job_id: uuid.UUID,
    lease_token: uuid.UUID,
    stage: str,
) -> bool:
    """Advance ``ingestion_jobs.stage`` only if the caller still holds ``lease_token``."""
    row = session.execute(
        update(IngestionJob)
        .where(
            IngestionJob.id == job_id,
            IngestionJob.status == "running",
            IngestionJob.lease_token == lease_token,
        )
        .values(stage=stage)
        .returning(IngestionJob.id)
    ).first()
    session.commit()
    return row is not None


def verify_stored_document(upload_dir: Path, storage_key: str, expected_sha256: str) -> Path:
    """Verify the uploaded file exists on disk and matches its recorded SHA-256."""
    base = upload_dir.resolve()
    target = (base / storage_key).resolve()
    if base not in target.parents:
        raise PermanentIngestionError("INVALID_STORAGE_KEY", "Document storage key is invalid")

    if not target.is_file():
        raise PermanentIngestionError("FILE_MISSING", "Uploaded file is missing from storage")

    hasher = hashlib.sha256()
    try:
        with target.open("rb") as fh:
            while True:
                chunk = fh.read(_VERIFY_CHUNK_SIZE)
                if not chunk:
                    break
                hasher.update(chunk)
    except FileNotFoundError as exc:
        raise PermanentIngestionError(
            "FILE_MISSING", "Uploaded file is missing from storage"
        ) from exc
    except OSError as exc:
        raise TransientIngestionError(
            "STORAGE_IO_ERROR", f"Transient storage error: {exc}"
        ) from exc

    if hasher.hexdigest() != expected_sha256:
        raise PermanentIngestionError(
            "CHECKSUM_MISMATCH",
            "Stored file checksum does not match document metadata",
        )
    return target


ProcessFn = Callable[[Document, ClaimedJob], None]


def execute_ingestion_job(
    session_factory: sessionmaker[Session],
    settings: Settings,
    *,
    job_id: uuid.UUID,
    worker_id: str,
    dispatch_fn: Callable[[uuid.UUID, int], str | None],
    process_fn: ProcessFn | None = None,
    embedder: Embedder | None = None,
) -> str:
    """Run one worker execution of ``job_id`` with atomic claim, retries, and lease fencing."""
    with session_factory() as session:
        claimed = claim_job(
            session,
            job_id=job_id,
            worker_id=worker_id,
            lease_seconds=settings.ingestion_lease_seconds,
        )
    if claimed is None:
        logger.info(
            "Skipping ingestion job (already claimed or finished)", extra={"job_id": str(job_id)}
        )
        return "skipped"

    job_started_mono = time.monotonic()
    log_ctx = {"job_id": str(claimed.id), "document_id": str(claimed.document_id)}
    total_chunks_logged: int | None = None
    embedded_so_far_logged = 0

    def _finish(outcome: str, *, error_code: str | None = None) -> str:
        extra: dict[str, object] = {
            **log_ctx,
            "outcome": outcome,
            "elapsed_seconds": round(time.monotonic() - job_started_mono, 2),
            "embedded_chunks": embedded_so_far_logged,
            "total_chunks": total_chunks_logged,
        }
        if error_code is not None:
            extra["error_code"] = error_code
        logger.info("Ingestion job finished", extra=extra)
        return outcome

    logger.info(
        "Ingestion job started",
        extra={
            **log_ctx,
            "version": claimed.version,
            "attempt_count": claimed.attempt_count,
            "continuation_count": claimed.continuation_count,
        },
    )

    with session_factory() as session:
        doc = session.execute(
            select(Document).where(Document.id == claimed.document_id)
        ).scalar_one_or_none()

    if doc is None or doc.deleted_at is not None:
        with session_factory() as session:
            return _finish(
                complete_job(session, job_id=claimed.id, lease_token=claimed.lease_token)
            )

    try:
        if process_fn is not None:
            process_fn(doc, claimed)
            with session_factory() as session:
                return _finish(
                    complete_job(session, job_id=claimed.id, lease_token=claimed.lease_token)
                )

        from app.ingestion.chunker import chunk_document
        from app.ingestion.cleaner import clean_extracted_document
        from app.ingestion.extractors.registry import extract_document

        file_path = verify_stored_document(settings.upload_dir, doc.storage_key, doc.sha256)

        with session_factory() as session:
            if not advance_job_stage(
                session,
                job_id=claimed.id,
                lease_token=claimed.lease_token,
                stage="extracting",
            ):
                return _finish("lease_lost")
        logger.info("Ingestion stage transition", extra={**log_ctx, "stage": "extracting"})
        extracted = extract_document(file_path, doc.mime_type, settings)

        with session_factory() as session:
            if not advance_job_stage(
                session,
                job_id=claimed.id,
                lease_token=claimed.lease_token,
                stage="cleaning",
            ):
                return _finish("lease_lost")
        logger.info("Ingestion stage transition", extra={**log_ctx, "stage": "cleaning"})
        cleaned = clean_extracted_document(extracted)
        if not cleaned.canonical_text.strip():
            raise PermanentIngestionError(
                "NO_EXTRACTABLE_TEXT",
                "No extractable text found (scanned or image-only PDFs are not OCR'd in Phase 2)",
            )

        with session_factory() as session:
            if not advance_job_stage(
                session,
                job_id=claimed.id,
                lease_token=claimed.lease_token,
                stage="chunking",
            ):
                return _finish("lease_lost")
        logger.info("Ingestion stage transition", extra={**log_ctx, "stage": "chunking"})
        draft_chunks = chunk_document(cleaned, settings)
        if not draft_chunks:
            raise PermanentIngestionError(
                "NO_EXTRACTABLE_TEXT",
                "Document produced zero chunks after cleaning",
            )

        try:
            active_embedder = embedder if embedder is not None else get_embedder(settings)
        except ModelUnavailableError as exc:
            raise PermanentIngestionError("MODEL_UNAVAILABLE", str(exc)) from exc

        with session_factory() as session:
            staging = stage_chunks_for_embedding(
                session,
                job_id=claimed.id,
                lease_token=claimed.lease_token,
                chunks=draft_chunks,
                model_name=active_embedder.model_name,
                lease_seconds=settings.ingestion_lease_seconds,
            )
        if staging.status != "staged":
            return _finish(staging.status)

        pending_chunks = staging.pending
        total_chunks = staging.total_chunks
        embedded_so_far = staging.already_embedded
        total_chunks_logged = total_chunks
        embedded_so_far_logged = embedded_so_far
        embedding_started_at = staging.embedding_started_at or datetime.now(UTC)
        logger.info(
            "Ingestion stage transition",
            extra={
                **log_ctx,
                "stage": "embedding",
                "embedded_chunks": embedded_so_far,
                "total_chunks": total_chunks,
                "pending_chunks": len(pending_chunks),
            },
        )

        # Sort ascending by token_count to minimize padding inside each batch.
        pending_chunks.sort(key=lambda c: (c.token_count, c.chunk_index))
        batch_size = settings.embedding_batch_size
        task_embed_started = time.monotonic()
        chunks_in_slice = 0

        for batches_in_slice, start in enumerate(
            range(0, len(pending_chunks), batch_size), start=1
        ):
            total_elapsed = (datetime.now(UTC) - embedding_started_at).total_seconds()
            if total_elapsed >= settings.max_embedding_total_seconds:
                raise PermanentIngestionError(
                    "EMBEDDING_TIMEOUT",
                    f"Embedding exceeded max_embedding_total_seconds "
                    f"({settings.max_embedding_total_seconds}s)",
                )

            batch = pending_chunks[start : start + batch_size]
            # Run inference OUTSIDE any DB transaction or row lock.
            try:
                vectors = active_embedder.embed_passages([c.content for c in batch])
                validate_embeddings(
                    vectors,
                    expected_count=len(batch),
                    expected_dims=active_embedder.dimensions,
                )
            except ModelUnavailableError as exc:
                raise PermanentIngestionError("MODEL_UNAVAILABLE", str(exc)) from exc
            except EmbeddingInvalidOutputError as exc:
                raise PermanentIngestionError("EMBEDDING_INVALID_OUTPUT", str(exc)) from exc
            except EmbeddingFailedError as exc:
                raise TransientIngestionError("EMBEDDING_FAILED", str(exc)) from exc

            embedded_so_far += len(batch)
            embedded_so_far_logged = embedded_so_far
            chunks_in_slice += len(batch)
            try:
                with session_factory() as session:
                    batch_status = commit_embedding_batch(
                        session,
                        job_id=claimed.id,
                        lease_token=claimed.lease_token,
                        user_id=claimed.user_id,
                        model_name=active_embedder.model_name,
                        batch_items=list(zip(batch, vectors, strict=True)),
                        lease_seconds=settings.ingestion_lease_seconds,
                        embedded_chunks=embedded_so_far,
                        total_chunks=total_chunks,
                    )
            except SQLAlchemyError as exc:
                raise TransientIngestionError(
                    "EMBEDDING_FAILED",
                    f"Database error committing embedding batch: {type(exc).__name__}",
                ) from exc

            if batch_status != "committed":
                return _finish(batch_status)

            has_more_batches = (start + batch_size) < len(pending_chunks)
            if (
                batches_in_slice % _EMBEDDING_PROGRESS_LOG_EVERY_N_BATCHES == 0
                or not has_more_batches
            ):
                slice_elapsed = max(1e-6, time.monotonic() - task_embed_started)
                logger.info(
                    "Embedding progress",
                    extra={
                        **log_ctx,
                        "embedded_chunks": embedded_so_far,
                        "total_chunks": total_chunks,
                        "chunks_per_second": round(chunks_in_slice / slice_elapsed, 2),
                    },
                )

            if has_more_batches:
                total_elapsed = (datetime.now(UTC) - embedding_started_at).total_seconds()
                if total_elapsed >= settings.max_embedding_total_seconds:
                    raise PermanentIngestionError(
                        "EMBEDDING_TIMEOUT",
                        f"Embedding exceeded max_embedding_total_seconds "
                        f"({settings.max_embedding_total_seconds}s)",
                    )
                if (time.monotonic() - task_embed_started) >= settings.max_embedding_seconds:
                    if claimed.continuation_count >= settings.max_embedding_continuations:
                        raise PermanentIngestionError(
                            "EMBEDDING_TIMEOUT",
                            f"Embedding exceeded max_embedding_continuations "
                            f"({settings.max_embedding_continuations})",
                        )
                    with session_factory() as session:
                        released = release_lease_for_continuation(
                            session,
                            job_id=claimed.id,
                            lease_token=claimed.lease_token,
                        )
                    if not released:
                        return _finish("lease_lost")
                    logger.info(
                        "Ingestion job continuing in next slice",
                        extra={
                            **log_ctx,
                            "continuation_count": claimed.continuation_count + 1,
                            "embedded_chunks": embedded_so_far,
                            "total_chunks": total_chunks,
                            "elapsed_seconds": round(time.monotonic() - job_started_mono, 2),
                        },
                    )
                    task_id = dispatch_fn(claimed.id, 0)
                    if task_id is not None:
                        with session_factory() as session:
                            session.execute(
                                update(IngestionJob)
                                .where(
                                    IngestionJob.id == claimed.id,
                                    IngestionJob.status == "queued",
                                )
                                .values(
                                    celery_task_id=task_id,
                                    dispatch_count=IngestionJob.dispatch_count + 1,
                                    last_dispatched_at=datetime.now(UTC),
                                )
                            )
                            session.commit()
                    return _finish("continued")

        with session_factory() as session:
            return _finish(
                finalize_staged_version_swap(
                    session,
                    job_id=claimed.id,
                    lease_token=claimed.lease_token,
                    extractor_name=cleaned.extractor_name,
                    extractor_version=cleaned.extractor_version,
                    cleaner_version=cleaned.cleaner_version,
                    embedding_model=active_embedder.model_name,
                )
            )
    except TransientIngestionError as exc:
        if claimed.attempt_count < claimed.max_attempts:
            with session_factory() as session:
                released = release_lease_for_retry(
                    session,
                    job_id=claimed.id,
                    lease_token=claimed.lease_token,
                    error_code=exc.error_code,
                    error_message=exc.message,
                )
            if not released:
                logger.warning(
                    "Lost lease before releasing transient retry",
                    extra=log_ctx,
                )
                return _finish("lease_lost")
            countdown = compute_retry_backoff_seconds(
                claimed.attempt_count,
                base_delay_seconds=settings.ingestion_retry_base_delay_seconds,
                max_delay_seconds=settings.ingestion_retry_max_delay_seconds,
            )
            task_id = dispatch_fn(claimed.id, countdown)
            if task_id is not None:
                with session_factory() as session:
                    session.execute(
                        update(IngestionJob)
                        .where(IngestionJob.id == claimed.id, IngestionJob.status == "queued")
                        .values(
                            celery_task_id=task_id,
                            dispatch_count=IngestionJob.dispatch_count + 1,
                            last_dispatched_at=datetime.now(UTC),
                        )
                    )
                    session.commit()
            return _finish("requeued", error_code=exc.error_code)

        with session_factory() as session:
            return _finish(
                fail_job_permanently(
                    session,
                    job_id=claimed.id,
                    lease_token=claimed.lease_token,
                    error_code="MAX_RETRIES_EXCEEDED",
                    error_message=f"{exc.message} (exhausted {claimed.max_attempts} attempts)",
                ),
                error_code="MAX_RETRIES_EXCEEDED",
            )
    except PermanentIngestionError as exc:
        with session_factory() as session:
            return _finish(
                fail_job_permanently(
                    session,
                    job_id=claimed.id,
                    lease_token=claimed.lease_token,
                    error_code=exc.error_code,
                    error_message=exc.message,
                ),
                error_code=exc.error_code,
            )
    except Exception as exc:
        logger.exception("Unexpected error during ingestion job", extra=log_ctx)
        with session_factory() as session:
            return _finish(
                fail_job_permanently(
                    session,
                    job_id=claimed.id,
                    lease_token=claimed.lease_token,
                    error_code="INTERNAL_ERROR",
                    error_message=f"Unexpected ingestion failure: {type(exc).__name__}",
                ),
                error_code="INTERNAL_ERROR",
            )


def reap_stale_jobs(
    session_factory: sessionmaker[Session],
    settings: Settings,
    *,
    dispatch_fn: Callable[[uuid.UUID, int], str | None],
    now: datetime | None = None,
) -> ReaperReport:
    """Recover expired-lease running jobs and stale queued jobs."""
    ts = now or datetime.now(UTC)
    requeued_expired = 0
    failed_crash_limit = 0
    redispatched_stale_queued = 0
    failed_dispatch_timeout = 0

    to_dispatch: list[uuid.UUID] = []

    # 1. Reclaim running jobs whose lease expired (e.g., worker crashed / OOM / SIGKILL).
    with session_factory() as session:
        expired_jobs = list(
            session.execute(
                select(IngestionJob)
                .where(
                    IngestionJob.status == "running",
                    IngestionJob.lease_expires_at.is_not(None),
                    IngestionJob.lease_expires_at < ts,
                )
                .with_for_update(skip_locked=True)
            )
            .scalars()
            .all()
        )
        for job in expired_jobs:
            if job.attempt_count < job.max_attempts:
                job.status = "queued"
                job.stage = "queued"
                job.worker_id = None
                job.lease_token = None
                job.lease_expires_at = None
                job.dispatch_count += 1
                job.last_dispatched_at = ts
                to_dispatch.append(job.id)
                requeued_expired += 1
            else:
                doc = session.execute(
                    select(Document).where(Document.id == job.document_id).with_for_update()
                ).scalar_one_or_none()
                err_msg = (
                    f"Ingestion failed after {job.attempt_count} attempts "
                    "due to expired worker lease"
                )
                job.status = "failed"
                job.worker_id = None
                job.lease_token = None
                job.lease_expires_at = None
                job.error_code = "WORKER_CRASH_LIMIT"
                job.error_message = err_msg
                job.finished_at = ts
                if doc is not None:
                    _apply_document_failure_state(doc, err_msg)
                _delete_staged_version_chunks(
                    session,
                    document_id=job.document_id,
                    version=job.version,
                    active_version=doc.active_version if doc is not None else None,
                )
                failed_crash_limit += 1
        session.commit()

    # 2. Recover stale queued jobs (missed send_task or broker message loss).
    #    Jobs waiting within ingestion_stale_queued_seconds behind a busy worker are untouched.
    stale_cutoff = ts - timedelta(seconds=settings.ingestion_stale_queued_seconds)
    with session_factory() as session:
        stale_queued = list(
            session.execute(
                select(IngestionJob)
                .where(
                    IngestionJob.status == "queued",
                    func.coalesce(IngestionJob.last_dispatched_at, IngestionJob.created_at)
                    < stale_cutoff,
                )
                .with_for_update(skip_locked=True)
            )
            .scalars()
            .all()
        )
        for job in stale_queued:
            if job.dispatch_count < settings.ingestion_max_dispatches:
                job.dispatch_count += 1
                job.last_dispatched_at = ts
                to_dispatch.append(job.id)
                redispatched_stale_queued += 1
            else:
                doc = session.execute(
                    select(Document).where(Document.id == job.document_id).with_for_update()
                ).scalar_one_or_none()
                err_msg = (
                    f"Job remained queued past {settings.ingestion_max_dispatches} "
                    "dispatch attempts"
                )
                job.status = "failed"
                job.error_code = "DISPATCH_TIMEOUT"
                job.error_message = err_msg
                job.finished_at = ts
                if doc is not None:
                    _apply_document_failure_state(doc, err_msg)
                _delete_staged_version_chunks(
                    session,
                    document_id=job.document_id,
                    version=job.version,
                    active_version=doc.active_version if doc is not None else None,
                )
                failed_dispatch_timeout += 1
        session.commit()

    # Dispatch after DB commits so workers always see the updated queued state.
    for job_id in to_dispatch:
        try:
            task_id = dispatch_fn(job_id, 0)
            if task_id is not None:
                with session_factory() as session:
                    session.execute(
                        update(IngestionJob)
                        .where(IngestionJob.id == job_id, IngestionJob.status == "queued")
                        .values(celery_task_id=task_id)
                    )
                    session.commit()
        except Exception as exc:
            logger.warning(
                "Reaper failed to dispatch job; will retry on next sweep",
                extra={"job_id": str(job_id), "error": repr(exc)},
            )

    return ReaperReport(
        requeued_expired=requeued_expired,
        failed_crash_limit=failed_crash_limit,
        redispatched_stale_queued=redispatched_stale_queued,
        failed_dispatch_timeout=failed_dispatch_timeout,
    )
