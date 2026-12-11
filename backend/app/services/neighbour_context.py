"""Neighbour-chunk context expansion with exact offset overlap merging (Phase 5.1).

Design invariants:
* Neighbours are strictly scoped to the same ``user_id``, ``document_id``, and
  ``Document.active_version`` with ``Document.deleted_at IS NULL``.
* Overlapping text between adjacent chunks is merged using canonical
  ``char_start`` / ``char_end`` offsets so the 64-token overlap is never duplicated.
* Budget policy under the 2,500-token cap: core top-k hits are reserved first in rank
  order; remaining token budget is then allocated to rank-ordered ``+/-1`` neighbours.
* Adjacent top-k hits are tracked in ``claimed_chunks`` so the same chunk is never
  duplicated across two passages in the prompt.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chunk import Chunk
from app.models.document import Document

ChunkKey = tuple[uuid.UUID, int, int]  # (document_id, version, chunk_index)


@dataclass(frozen=True)
class ChunkSlice:
    id: uuid.UUID
    document_id: uuid.UUID
    version: int
    chunk_index: int
    content: str
    token_count: int
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None


@dataclass(frozen=True)
class ExpandedChunkSpan:
    hit: ChunkSlice
    merged_content: str
    token_count: int
    page_start: int | None
    page_end: int | None
    attached_indices: tuple[int, ...]


def merge_chunk_slices(
    slices: Sequence[ChunkSlice],
) -> tuple[str, int, int | None, int | None]:
    """Merge sorted adjacent ``ChunkSlice`` rows without duplicating char-offset overlap.

    Returns ``(merged_text, estimated_tokens, page_start, page_end)``.
    """
    if not slices:
        return "", 0, None, None

    ordered = sorted(slices, key=lambda s: (s.chunk_index, s.char_start))
    first = ordered[0]
    pieces: list[str] = [first.content]
    total_tokens = max(1, first.token_count)
    prev_end = first.char_end

    page_starts = [s.page_start for s in ordered if s.page_start is not None]
    page_ends = [s.page_end for s in ordered if s.page_end is not None]
    min_page = min(page_starts) if page_starts else None
    max_page = max(page_ends) if page_ends else min_page

    for curr in ordered[1:]:
        if curr.char_start < prev_end:
            overlap = prev_end - curr.char_start
            if overlap >= len(curr.content):
                # Fully contained within the previous span -> nothing new to append.
                prev_end = max(prev_end, curr.char_end)
                continue
            non_overlap_text = curr.content[overlap:]
            pieces.append(non_overlap_text)
            if len(curr.content) > 0:
                frac = len(non_overlap_text) / len(curr.content)
                total_tokens += max(1, round(curr.token_count * frac))
            prev_end = max(prev_end, curr.char_end)
        else:
            pieces.append("\n" + curr.content)
            total_tokens += max(1, curr.token_count)
            prev_end = curr.char_end

    return "".join(pieces), total_tokens, min_page, max_page


async def fetch_neighbour_chunks(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    hit_keys: Sequence[ChunkKey],
) -> dict[ChunkKey, ChunkSlice]:
    """Batch-fetch ``chunk_index - 1`` and ``chunk_index + 1`` for active, owned documents."""
    wanted_by_doc_ver: dict[tuple[uuid.UUID, int], set[int]] = {}
    for doc_id, version, idx in hit_keys:
        bucket = wanted_by_doc_ver.setdefault((doc_id, version), set())
        if idx > 0:
            bucket.add(idx - 1)
        bucket.add(idx + 1)

    if not wanted_by_doc_ver:
        return {}

    predicates = [
        and_(
            Chunk.document_id == doc_id,
            Chunk.version == version,
            Chunk.chunk_index.in_(sorted(indices)),
        )
        for (doc_id, version), indices in wanted_by_doc_ver.items()
    ]

    rows = (
        await session.execute(
            select(
                Chunk.id,
                Chunk.document_id,
                Chunk.version,
                Chunk.chunk_index,
                Chunk.content,
                Chunk.token_count,
                Chunk.char_start,
                Chunk.char_end,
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
                or_(*predicates),
            )
        )
    ).all()

    out: dict[ChunkKey, ChunkSlice] = {}
    for (
        cid,
        doc_id,
        ver,
        cidx,
        body,
        tok,
        cstart,
        cend,
        pstart,
        pend,
    ) in rows:
        out[(doc_id, int(ver), int(cidx))] = ChunkSlice(
            id=cid,
            document_id=doc_id,
            version=int(ver),
            chunk_index=int(cidx),
            content=body,
            token_count=int(tok),
            char_start=int(cstart),
            char_end=int(cend),
            page_start=pstart,
            page_end=pend,
        )
    return out


def expand_hits_within_budget(
    hits: Sequence[ChunkSlice],
    neighbours: Mapping[ChunkKey, ChunkSlice],
    *,
    max_context_tokens: int,
    include_neighbours: bool,
) -> list[ExpandedChunkSpan]:
    """Reserve core hits first (rank order), then attach ``+/-1`` neighbours within budget."""
    # Pass 1: select core hits in rank order under max_context_tokens.
    selected_hits: list[ChunkSlice] = []
    used_tokens = 0
    for hit in hits:
        if selected_hits and (used_tokens + hit.token_count > max_context_tokens):
            break
        selected_hits.append(hit)
        used_tokens += hit.token_count

    if not include_neighbours:
        return [
            ExpandedChunkSpan(
                hit=h,
                merged_content=h.content,
                token_count=h.token_count,
                page_start=h.page_start,
                page_end=h.page_end,
                attached_indices=(h.chunk_index,),
            )
            for h in selected_hits
        ]

    # Pass 2: claim all selected core hits so adjacent hits never duplicate each other,
    # then expand hits in rank order using remaining budget (prev first, then next).
    claimed: set[ChunkKey] = {(h.document_id, h.version, h.chunk_index) for h in selected_hits}
    groups: list[list[ChunkSlice]] = [[h] for h in selected_hits]
    group_tokens: list[int] = [h.token_count for h in selected_hits]

    for i, hit in enumerate(selected_hits):
        for delta in (-1, 1):
            n_idx = hit.chunk_index + delta
            if n_idx < 0:
                continue
            n_key: ChunkKey = (hit.document_id, hit.version, n_idx)
            if n_key in claimed:
                continue
            neighbour = neighbours.get(n_key)
            if neighbour is None:
                continue

            candidate = [*groups[i], neighbour]
            _, merged_toks, _, _ = merge_chunk_slices(candidate)
            delta_toks = max(0, merged_toks - group_tokens[i])
            if used_tokens + delta_toks > max_context_tokens:
                continue

            groups[i] = candidate
            used_tokens += delta_toks
            group_tokens[i] = merged_toks
            claimed.add(n_key)

    expanded: list[ExpandedChunkSpan] = []
    for hit, group in zip(selected_hits, groups, strict=True):
        merged_text, merged_toks, p_start, p_end = merge_chunk_slices(group)
        indices = tuple(sorted(s.chunk_index for s in group))
        expanded.append(
            ExpandedChunkSpan(
                hit=hit,
                merged_content=merged_text,
                token_count=merged_toks,
                page_start=p_start,
                page_end=p_end,
                attached_indices=indices,
            )
        )
    return expanded
