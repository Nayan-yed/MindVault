"""VectorStore protocol and PostgreSQL/pgvector implementation (PgVectorStore).

Design invariants:
* Every search query is strictly user-scoped and joins
  ``chunks.version = documents.active_version`` and ``documents.deleted_at IS NULL``,
  so staged or soft-deleted chunks can never appear.
* Transaction-local pgvector tuning uses ``set_config(..., ..., true)`` rather
  than ``SET LOCAL`` (which does not accept bind parameters).
* Every method on ``PgVectorStore`` is wired into production callers:
  - ``upsert`` -> ingestion embedding batch commits
  - ``upsert_for_active_version`` -> backfill service (swap-safe ``INSERT ... SELECT``)
  - ``delete_by_document`` -> cleanup purge and staged-version cleanup
  - ``search`` -> ``POST /api/v1/search`` (vector mode)
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from sqlalchemy import bindparam, delete, select, text
from sqlalchemy.dialects.postgresql import ARRAY, TEXT, UUID
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.models.chunk import Chunk
from app.models.chunk_embedding import ChunkEmbedding
from app.models.collection_document import CollectionDocument
from app.models.document import Document

_ALLOWED_ITERATIVE_SCAN_MODES = frozenset({"relaxed_order", "strict_order", "off"})
_ALLOWED_SEARCH_STRATEGIES = frozenset({"auto", "exact"})


@dataclass(frozen=True)
class VectorRecord:
    chunk_id: uuid.UUID
    model: str
    user_id: uuid.UUID
    content_hash: str
    embedding: Sequence[float]


@dataclass(frozen=True)
class VectorSearchFilters:
    document_ids: tuple[uuid.UUID, ...] | None = None
    collection_id: uuid.UUID | None = None
    page_start: int | None = None
    page_end: int | None = None


@dataclass(frozen=True)
class VectorSearchHit:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    content: str
    page_start: int | None
    page_end: int | None
    char_start: int
    char_end: int
    score: float


class VectorStore(Protocol):
    def upsert(
        self,
        session: Session,
        *,
        records: Sequence[VectorRecord],
        now: datetime,
    ) -> int: ...

    def upsert_for_active_version(
        self,
        session: Session,
        *,
        document_id: uuid.UUID,
        active_version: int,
        model: str,
        records: Sequence[VectorRecord],
        now: datetime,
    ) -> int: ...

    def delete_by_document(
        self,
        session: Session,
        *,
        document_id: uuid.UUID,
        version: int | None = None,
    ) -> int: ...

    async def search(
        self,
        session: AsyncSession,
        *,
        user_id: uuid.UUID,
        model: str,
        query_vector: Sequence[float],
        top_k: int,
        filters: VectorSearchFilters | None = None,
        ef_search: int = 64,
        iterative_scan: str = "relaxed_order",
        max_scan_tuples: int = 20_000,
        strategy: str = "auto",
    ) -> list[VectorSearchHit]: ...


def _format_vector_literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(f"{val:.9g}" for val in vector) + "]"


_INSERT_FOR_ACTIVE_VERSION_SQL = text(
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


class PgVectorStore:
    """PostgreSQL + pgvector implementation of ``VectorStore``."""

    def upsert(
        self,
        session: Session,
        *,
        records: Sequence[VectorRecord],
        now: datetime,
    ) -> int:
        if not records:
            return 0
        values = [
            {
                "chunk_id": rec.chunk_id,
                "model": rec.model,
                "user_id": rec.user_id,
                "content_hash": rec.content_hash,
                "embedding": list(rec.embedding),
                "created_at": now,
            }
            for rec in records
        ]
        stmt = pg_insert(ChunkEmbedding).values(values)
        upsert_stmt = stmt.on_conflict_do_update(
            index_elements=[ChunkEmbedding.chunk_id, ChunkEmbedding.model],
            set_={
                "content_hash": stmt.excluded.content_hash,
                "embedding": stmt.excluded.embedding,
                "created_at": stmt.excluded.created_at,
            },
        )
        result = session.execute(upsert_stmt)
        return max(0, int(getattr(result, "rowcount", 0) or 0))

    def upsert_for_active_version(
        self,
        session: Session,
        *,
        document_id: uuid.UUID,
        active_version: int,
        model: str,
        records: Sequence[VectorRecord],
        now: datetime,
    ) -> int:
        if not records:
            return 0
        result = session.execute(
            _INSERT_FOR_ACTIVE_VERSION_SQL,
            {
                "model": model,
                "created_at": now,
                "ids": [rec.chunk_id for rec in records],
                "hashes": [rec.content_hash for rec in records],
                "embeddings": [_format_vector_literal(rec.embedding) for rec in records],
                "document_id": document_id,
                "active_version": active_version,
            },
        )
        return max(0, int(getattr(result, "rowcount", 0) or 0))

    def delete_by_document(
        self,
        session: Session,
        *,
        document_id: uuid.UUID,
        version: int | None = None,
    ) -> int:
        chunk_subq = select(Chunk.id).where(Chunk.document_id == document_id)
        if version is not None:
            chunk_subq = chunk_subq.where(Chunk.version == version)
        result = session.execute(
            delete(ChunkEmbedding).where(ChunkEmbedding.chunk_id.in_(chunk_subq))
        )
        return max(0, int(getattr(result, "rowcount", 0) or 0))

    async def search(
        self,
        session: AsyncSession,
        *,
        user_id: uuid.UUID,
        model: str,
        query_vector: Sequence[float],
        top_k: int,
        filters: VectorSearchFilters | None = None,
        ef_search: int = 64,
        iterative_scan: str = "relaxed_order",
        max_scan_tuples: int = 20_000,
        strategy: str = "auto",
    ) -> list[VectorSearchHit]:
        if strategy not in _ALLOWED_SEARCH_STRATEGIES:
            raise ValueError(f"Unsupported vector search strategy: {strategy!r}")
        if iterative_scan not in _ALLOWED_ITERATIVE_SCAN_MODES:
            raise ValueError(f"Unsupported hnsw.iterative_scan mode: {iterative_scan!r}")
        effective_ef = max(int(ef_search), int(top_k) * 2)
        effective_max_tuples = max(1_000, int(max_scan_tuples))

        # Transaction-local planner/pgvector settings via set_config (bind-param safe).
        if strategy == "exact":
            await session.execute(text("SELECT set_config('enable_indexscan', 'off', true)"))
            await session.execute(text("SELECT set_config('enable_bitmapscan', 'off', true)"))
        else:
            await session.execute(
                text("SELECT set_config('hnsw.iterative_scan', :scan_mode, true)"),
                {"scan_mode": iterative_scan},
            )
            await session.execute(
                text("SELECT set_config('hnsw.ef_search', :ef_search, true)"),
                {"ef_search": str(effective_ef)},
            )
            await session.execute(
                text("SELECT set_config('hnsw.max_scan_tuples', :max_tuples, true)"),
                {"max_tuples": str(effective_max_tuples)},
            )

        f = filters or VectorSearchFilters()
        if f.document_ids is not None and len(f.document_ids) == 0:
            return []

        distance_expr = ChunkEmbedding.embedding.cosine_distance(list(query_vector))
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
                distance_expr.label("distance"),
            )
            .join(
                Chunk,
                (Chunk.id == ChunkEmbedding.chunk_id) & (Chunk.user_id == ChunkEmbedding.user_id),
            )
            .join(
                Document,
                (Document.id == Chunk.document_id) & (Document.user_id == Chunk.user_id),
            )
            .where(
                ChunkEmbedding.user_id == user_id,
                ChunkEmbedding.model == model,
                ChunkEmbedding.content_hash == Chunk.content_hash,
                Chunk.user_id == user_id,
                Document.user_id == user_id,
                Document.deleted_at.is_(None),
                Chunk.version == Document.active_version,
            )
        )

        if f.document_ids is not None:
            stmt = stmt.where(Chunk.document_id.in_(list(f.document_ids)))

        if f.collection_id is not None:
            stmt = stmt.join(
                CollectionDocument,
                (CollectionDocument.document_id == Document.id)
                & (CollectionDocument.user_id == Document.user_id),
            ).where(CollectionDocument.collection_id == f.collection_id)

        if f.page_start is not None:
            stmt = stmt.where(
                Chunk.page_start.is_not(None),
                Chunk.page_end.is_not(None),
                Chunk.page_end >= f.page_start,
            )
        if f.page_end is not None:
            stmt = stmt.where(
                Chunk.page_start.is_not(None),
                Chunk.page_end.is_not(None),
                Chunk.page_start <= f.page_end,
            )

        stmt = stmt.order_by(distance_expr.asc(), Chunk.id.asc()).limit(top_k)
        rows = (await session.execute(stmt)).all()

        # Re-sort in Python by exact cosine distance when relaxed_order is active
        # so returned scores are strictly non-increasing.
        hits = [
            VectorSearchHit(
                chunk_id=row.chunk_id,
                document_id=row.document_id,
                document_title=row.document_title,
                content=row.content,
                page_start=row.page_start,
                page_end=row.page_end,
                char_start=row.char_start,
                char_end=row.char_end,
                score=float(1.0 - float(row.distance)),
            )
            for row in rows
        ]
        hits.sort(key=lambda h: (-h.score, str(h.chunk_id)))
        return hits
