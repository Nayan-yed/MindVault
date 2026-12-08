"""Search service implementing user-scoped vector and keyword search.

Design invariants:
* Every query is strictly scoped to ``user_id`` and joins
  ``chunks.version = documents.active_version`` and ``documents.deleted_at IS NULL``.
* Query text is NEVER logged (logs carry only ``mode``, ``query_length``,
  ``result_count``, and ``latency_ms``).
* Vector mode applies the BGE query prefix, bounds concurrent ONNX query
  embeddings with an ``asyncio.Semaphore``, and delegates similarity search to
  ``VectorStore`` (``PgVectorStore``).
* Keyword mode uses ``websearch_to_tsquery('english', :query)`` + ``ts_rank_cd``
  against ``chunks.tsv`` (GIN-indexed; English stemming limitation documented).
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.vector_store import VectorSearchFilters, VectorStore
from app.core.config import Settings
from app.core.errors import AppError
from app.ingestion.embeddings import (
    Embedder,
    EmbeddingFailedError,
    EmbeddingInvalidOutputError,
    ModelUnavailableError,
    get_query_embedder,
)
from app.models.chunk import Chunk
from app.models.collection_document import CollectionDocument
from app.models.document import Document
from app.schemas.search import SearchRequest, SearchResponse, SearchResultItem

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w{3,}", re.UNICODE)
_SNIPPET_MAX_CHARS = 320


def build_plain_snippet(content: str, query: str, *, max_chars: int = _SNIPPET_MAX_CHARS) -> str:
    """Return a plain-text excerpt centered around a query term when possible (no HTML)."""
    normalized = _WHITESPACE_RE.sub(" ", content).strip()
    if len(normalized) <= max_chars:
        return normalized

    lowered = normalized.lower()
    terms = [m.group(0).lower() for m in _WORD_RE.finditer(query)]
    match_pos = -1
    for term in terms:
        pos = lowered.find(term)
        if pos != -1:
            match_pos = pos
            break

    if match_pos == -1 or match_pos < max_chars // 2:
        return normalized[:max_chars].rstrip() + "…"

    start = max(0, match_pos - max_chars // 3)
    end = min(len(normalized), start + max_chars)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(normalized) else ""
    return f"{prefix}{normalized[start:end].strip()}{suffix}"


def _embed_query_sync(
    settings: Settings,
    query: str,
    embedder: Embedder | None,
) -> tuple[str, list[float]]:
    try:
        active = embedder if embedder is not None else get_query_embedder(settings)
    except ModelUnavailableError as exc:
        raise AppError(
            "Embedding model is unavailable for vector search",
            code="model_unavailable",
            status_code=503,
        ) from exc

    try:
        vec = active.embed_query(query)
    except EmbeddingInvalidOutputError as exc:
        raise AppError(
            "Query exceeds the maximum embedding token limit of 512 tokens",
            code="query_too_long",
            status_code=422,
        ) from exc
    except EmbeddingFailedError as exc:
        raise AppError(
            "Failed to embed search query",
            code="embedding_failed",
            status_code=503,
        ) from exc
    return active.model_name, vec


async def _keyword_search(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    query: str,
    top_k: int,
    filters: VectorSearchFilters,
) -> list[SearchResultItem]:
    if filters.document_ids is not None and len(filters.document_ids) == 0:
        return []

    ts_query = func.websearch_to_tsquery("english", query)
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
    )

    if filters.document_ids is not None:
        stmt = stmt.where(Chunk.document_id.in_(list(filters.document_ids)))

    if filters.collection_id is not None:
        stmt = stmt.join(
            CollectionDocument,
            (CollectionDocument.document_id == Document.id)
            & (CollectionDocument.user_id == Document.user_id),
        ).where(CollectionDocument.collection_id == filters.collection_id)

    if filters.page_start is not None:
        stmt = stmt.where(
            Chunk.page_start.is_not(None),
            Chunk.page_end.is_not(None),
            Chunk.page_end >= filters.page_start,
        )
    if filters.page_end is not None:
        stmt = stmt.where(
            Chunk.page_start.is_not(None),
            Chunk.page_end.is_not(None),
            Chunk.page_start <= filters.page_end,
        )

    stmt = stmt.order_by(rank_expr.desc(), Chunk.id.asc()).limit(top_k)
    rows = (await session.execute(stmt)).all()
    return [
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


async def execute_search(
    session: AsyncSession,
    *,
    settings: Settings,
    vector_store: VectorStore,
    embed_semaphore: asyncio.Semaphore,
    user_id: uuid.UUID,
    payload: SearchRequest,
    embedder: Embedder | None = None,
) -> SearchResponse:
    """Execute a user-scoped vector or keyword search without logging query text."""
    t0 = time.perf_counter()
    raw_filters = payload.filters
    filters = VectorSearchFilters(
        document_ids=(
            tuple(raw_filters.document_ids)
            if raw_filters is not None and raw_filters.document_ids is not None
            else None
        ),
        collection_id=raw_filters.collection_id if raw_filters is not None else None,
        page_start=raw_filters.page_start if raw_filters is not None else None,
        page_end=raw_filters.page_end if raw_filters is not None else None,
    )

    if payload.mode == "vector":
        async with embed_semaphore:
            model_name, qvec = await asyncio.to_thread(
                _embed_query_sync,
                settings,
                payload.query,
                embedder,
            )
        hits = await vector_store.search(
            session,
            user_id=user_id,
            model=model_name,
            query_vector=qvec,
            top_k=payload.top_k,
            filters=filters,
            ef_search=settings.hnsw_ef_search,
            iterative_scan=settings.hnsw_iterative_scan,
            max_scan_tuples=settings.hnsw_max_scan_tuples,
            strategy=settings.vector_search_strategy,
        )
        items = [
            SearchResultItem(
                chunk_id=h.chunk_id,
                document_id=h.document_id,
                document_title=h.document_title,
                page_start=h.page_start,
                page_end=h.page_end,
                char_start=h.char_start,
                char_end=h.char_end,
                score=h.score,
                snippet=build_plain_snippet(h.content, payload.query),
            )
            for h in hits
        ]
    else:
        items = await _keyword_search(
            session,
            user_id=user_id,
            query=payload.query,
            top_k=payload.top_k,
            filters=filters,
        )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    # Never log query text or document snippets.
    logger.info(
        "Search completed",
        extra={
            "mode": payload.mode,
            "query_length": len(payload.query),
            "result_count": len(items),
            "latency_ms": latency_ms,
        },
    )
    return SearchResponse(
        mode=payload.mode,
        total_returned=len(items),
        items=items,
    )
