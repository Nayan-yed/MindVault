"""Idempotent backfill for active-version chunks missing embeddings.

Safety & concurrency design:
* Embeddings are computed OUTSIDE any database transaction.
* Each batch commits inside a short transaction that acquires
  ``SELECT ... FROM documents WHERE id = :doc_id FOR SHARE`` (which serialises
  against ``finalize_staged_version_swap``'s ``FOR UPDATE`` on ``documents``),
  re-verifies ``active_version`` and ``deleted_at IS NULL``, and inserts via
  ``INSERT ... SELECT FROM chunks WHERE id = ANY(:ids) AND version = :active_version``
  so any vanished or modified chunks are skipped safely.
* A non-blocking advisory lock and an active-job check act purely as
  optimisations to avoid redundant work; ``FOR SHARE`` + ``INSERT ... SELECT``
  is the correctness mechanism.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import and_, bindparam, exists, func, select, text
from sqlalchemy.dialects.postgresql import ARRAY, TEXT, UUID
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.ingestion.embeddings import (
    Embedder,
    get_embedder,
    validate_embeddings,
)
from app.models.chunk import Chunk
from app.models.chunk_embedding import ChunkEmbedding
from app.models.document import Document
from app.models.ingestion_job import IngestionJob

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BackfillReport:
    scanned_documents: int
    embedded_chunks: int
    skipped_active_job: int
    skipped_version_changed: int
    skipped_lock_busy: int
    missing_chunks: int = 0
    dry_run: bool = False


@dataclass(frozen=True)
class _CandidateDoc:
    document_id: uuid.UUID
    user_id: uuid.UUID
    active_version: int


@dataclass(frozen=True)
class _ChunkToEmbed:
    id: uuid.UUID
    chunk_index: int
    content: str
    content_hash: str
    token_count: int


_INSERT_FROM_CHUNKS_SQL = text(
    """
    INSERT INTO chunk_embeddings (chunk_id, model, user_id, content_hash, embedding, created_at)
    SELECT
        c.id,
        :model,
        c.user_id,
        c.content_hash,
        v.embedding::vector(384),
        :created_at
    FROM chunks AS c
    JOIN unnest(
        CAST(:ids AS uuid[]),
        CAST(:hashes AS text[]),
        CAST(:embeddings AS text[])
    ) AS v(chunk_id, content_hash, embedding)
        ON c.id = v.chunk_id
    WHERE c.id = ANY(CAST(:ids AS uuid[]))
      AND c.document_id = :document_id
      AND c.version = :active_version
      AND c.content_hash = v.content_hash
    ON CONFLICT (chunk_id, model) DO UPDATE
    SET content_hash = EXCLUDED.content_hash,
        embedding = EXCLUDED.embedding,
        created_at = EXCLUDED.created_at
    """
).bindparams(
    bindparam("ids", type_=ARRAY(UUID(as_uuid=True))),
    bindparam("hashes", type_=ARRAY(TEXT)),
    bindparam("embeddings", type_=ARRAY(TEXT)),
)


def _format_vector_literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(f"{val:.9g}" for val in vector) + "]"


def _find_candidate_documents(
    session: Session,
    *,
    model_name: str,
    document_ids: Sequence[uuid.UUID] | None = None,
) -> list[_CandidateDoc]:
    missing_embedding = ~exists(
        select(ChunkEmbedding.chunk_id).where(
            ChunkEmbedding.chunk_id == Chunk.id,
            ChunkEmbedding.model == model_name,
            ChunkEmbedding.content_hash == Chunk.content_hash,
        )
    )
    stmt = (
        select(Document.id, Document.user_id, Document.active_version)
        .join(
            Chunk,
            and_(
                Chunk.document_id == Document.id,
                Chunk.version == Document.active_version,
            ),
        )
        .where(
            Document.deleted_at.is_(None),
            Document.status == "ready",
            Document.active_version.is_not(None),
            missing_embedding,
        )
        .distinct()
    )
    if document_ids is not None:
        if not document_ids:
            return []
        stmt = stmt.where(Document.id.in_(list(document_ids)))

    rows = session.execute(stmt).all()
    return [
        _CandidateDoc(
            document_id=row.id,
            user_id=row.user_id,
            active_version=int(row.active_version),
        )
        for row in rows
    ]


def _load_missing_chunks(
    session: Session,
    *,
    document_id: uuid.UUID,
    version: int,
    model_name: str,
) -> list[_ChunkToEmbed]:
    missing_embedding = ~exists(
        select(ChunkEmbedding.chunk_id).where(
            ChunkEmbedding.chunk_id == Chunk.id,
            ChunkEmbedding.model == model_name,
            ChunkEmbedding.content_hash == Chunk.content_hash,
        )
    )
    rows = session.execute(
        select(
            Chunk.id,
            Chunk.chunk_index,
            Chunk.content,
            Chunk.content_hash,
            Chunk.token_count,
        )
        .where(
            Chunk.document_id == document_id,
            Chunk.version == version,
            missing_embedding,
        )
        .order_by(Chunk.token_count.asc(), Chunk.chunk_index.asc())
    ).all()
    return [
        _ChunkToEmbed(
            id=row.id,
            chunk_index=row.chunk_index,
            content=row.content,
            content_hash=row.content_hash,
            token_count=row.token_count,
        )
        for row in rows
    ]


def _has_active_ingestion_job(session: Session, *, document_id: uuid.UUID) -> bool:
    return bool(
        session.execute(
            select(
                exists().where(
                    IngestionJob.document_id == document_id,
                    IngestionJob.status.in_(("queued", "running")),
                )
            )
        ).scalar_one()
    )


def backfill_missing_embeddings(
    session_factory: sessionmaker[Session],
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    document_ids: Sequence[uuid.UUID] | None = None,
    batch_size: int | None = None,
    dry_run: bool = False,
    pre_commit_hook: Callable[[uuid.UUID, int], None] | None = None,
) -> BackfillReport:
    """Embed active-version chunks lacking embeddings without re-extracting."""
    model_name = embedder.model_name if embedder is not None else settings.embedding_model_name
    active_embedder: Embedder | None = None
    if not dry_run:
        active_embedder = embedder if embedder is not None else get_embedder(settings)
        model_name = active_embedder.model_name
    effective_batch = batch_size or settings.embedding_batch_size

    with session_factory() as session:
        candidates = _find_candidate_documents(
            session,
            model_name=model_name,
            document_ids=document_ids,
        )

    embedded_chunks = 0
    missing_chunks = 0
    skipped_active_job = 0
    skipped_version_changed = 0
    skipped_lock_busy = 0

    for cand in candidates:
        # Optimisation only: skip if an active ingestion/reprocess job is already running.
        with session_factory() as session:
            if _has_active_ingestion_job(session, document_id=cand.document_id):
                skipped_active_job += 1
                continue
            chunks = _load_missing_chunks(
                session,
                document_id=cand.document_id,
                version=cand.active_version,
                model_name=model_name,
            )

        if not chunks:
            continue

        missing_chunks += len(chunks)
        if dry_run:
            continue

        assert active_embedder is not None  # noqa: S101
        for start in range(0, len(chunks), effective_batch):
            batch = chunks[start : start + effective_batch]

            # 1. Compute embeddings OUTSIDE any database transaction.
            vectors = active_embedder.embed_passages([c.content for c in batch])
            validate_embeddings(
                vectors,
                expected_count=len(batch),
                expected_dims=active_embedder.dimensions,
            )

            if pre_commit_hook is not None:
                pre_commit_hook(cand.document_id, cand.active_version)

            # 2. Short write transaction: FOR SHARE serialises against swap's FOR UPDATE.
            with session_factory() as session:
                # Non-blocking advisory lock optimisation to avoid duplicate concurrent backfill.
                lock_acquired = bool(
                    session.execute(
                        select(func.pg_try_advisory_xact_lock(func.hashtext(str(cand.document_id))))
                    ).scalar_one()
                )
                if not lock_acquired:
                    session.rollback()
                    skipped_lock_busy += 1
                    break

                doc = session.execute(
                    select(Document)
                    .where(Document.id == cand.document_id)
                    .with_for_update(read=True)
                ).scalar_one_or_none()
                if (
                    doc is None
                    or doc.deleted_at is not None
                    or doc.active_version != cand.active_version
                ):
                    session.rollback()
                    skipped_version_changed += 1
                    break

                result = session.execute(
                    _INSERT_FROM_CHUNKS_SQL,
                    {
                        "model": model_name,
                        "created_at": datetime.now(UTC),
                        "ids": [c.id for c in batch],
                        "hashes": [c.content_hash for c in batch],
                        "embeddings": [_format_vector_literal(v) for v in vectors],
                        "document_id": cand.document_id,
                        "active_version": cand.active_version,
                    },
                )
                session.commit()
                rowcount = getattr(result, "rowcount", 0)
                embedded_chunks += max(0, int(rowcount or 0))

    return BackfillReport(
        scanned_documents=len(candidates),
        embedded_chunks=embedded_chunks,
        skipped_active_job=skipped_active_job,
        skipped_version_changed=skipped_version_changed,
        skipped_lock_busy=skipped_lock_busy,
        missing_chunks=missing_chunks,
        dry_run=dry_run,
    )
