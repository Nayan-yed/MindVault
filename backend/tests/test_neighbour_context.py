"""Phase 5.1 tests: neighbour-chunk context expansion, overlap merging, isolation, and token cap."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.adapters.vector_store import PgVectorStore
from app.core.config import Settings
from app.db.session import create_session_factory
from app.ingestion.embeddings import DeterministicFakeEmbedder, compute_content_hash
from app.models.chunk import Chunk
from app.models.chunk_embedding import ChunkEmbedding
from app.models.document import Document
from app.models.user import User
from app.services.neighbour_context import (
    ChunkSlice,
    expand_hits_within_budget,
    fetch_neighbour_chunks,
    merge_chunk_slices,
)
from app.services.rag_service import retrieve_passages
from tests.conftest import make_settings


def _make_slice(
    *,
    doc_id: uuid.UUID,
    idx: int,
    content: str,
    char_start: int,
    char_end: int,
    token_count: int = 100,
    page_start: int | None = 1,
    page_end: int | None = 1,
    version: int = 1,
) -> ChunkSlice:
    return ChunkSlice(
        id=uuid.uuid4(),
        document_id=doc_id,
        version=version,
        chunk_index=idx,
        content=content,
        token_count=token_count,
        char_start=char_start,
        char_end=char_end,
        page_start=page_start,
        page_end=page_end,
    )


def test_neighbour_chunks_setting_defaults_false() -> None:
    assert Settings.model_fields["rag_neighbour_chunks"].default is False
    assert Settings.model_fields["rag_top_k"].default == 5


def test_merge_chunk_slices_deduplicates_exact_char_overlap_and_widens_pages() -> None:
    doc_id = uuid.uuid4()
    # Canonical text: "Alpha beta gamma delta epsilon zeta"
    # c0 = "Alpha beta gamma delta" [0..22]
    # c1 = "gamma delta epsilon zeta" [11..35] -> 11-char overlap ("gamma delta")
    c0 = _make_slice(
        doc_id=doc_id,
        idx=0,
        content="Alpha beta gamma delta",
        char_start=0,
        char_end=22,
        token_count=100,
        page_start=3,
        page_end=3,
    )
    c1 = _make_slice(
        doc_id=doc_id,
        idx=1,
        content="gamma delta epsilon zeta",
        char_start=11,
        char_end=35,
        token_count=100,
        page_start=3,
        page_end=4,
    )
    # Pass out of order to verify sorting by chunk_index.
    merged, tokens, p_start, p_end = merge_chunk_slices([c1, c0])
    assert merged == "Alpha beta gamma delta epsilon zeta"
    assert merged.count("gamma delta") == 1
    assert 100 < tokens < 200
    assert p_start == 3
    assert p_end == 4


def test_merge_chunk_slices_joins_non_overlapping_gap_with_newline() -> None:
    doc_id = uuid.uuid4()
    c0 = _make_slice(doc_id=doc_id, idx=0, content="First part.", char_start=0, char_end=11)
    c1 = _make_slice(doc_id=doc_id, idx=1, content="Second part.", char_start=20, char_end=32)
    merged, tokens, _, _ = merge_chunk_slices([c0, c1])
    assert merged == "First part.\nSecond part."
    assert tokens == 200


def test_expand_hits_within_budget_reserves_core_hits_first_and_deduplicates_adjacent_hits() -> (
    None
):
    doc_id = uuid.uuid4()
    # 5 core hits of 420 tokens each = 2,100 tokens -> 400 tokens remaining under 2,500 cap.
    hits = [
        _make_slice(
            doc_id=doc_id,
            idx=i * 3,
            content=f"Hit {i} body.",
            char_start=i * 100,
            char_end=i * 100 + 11,
            token_count=420,
            page_start=i + 1,
            page_end=i + 1,
        )
        for i in range(5)
    ]
    # Rank-1 neighbour (idx=1, 350 tok) fits remaining 400-tok budget; second (350 tok) does not.
    n1 = _make_slice(
        doc_id=doc_id,
        idx=1,
        content="Neighbour after hit 0.",
        char_start=50,
        char_end=72,
        token_count=350,
        page_start=1,
        page_end=2,
    )
    n2 = _make_slice(
        doc_id=doc_id,
        idx=2,
        content="Neighbour before hit 1.",
        char_start=80,
        char_end=103,
        token_count=350,
        page_start=2,
        page_end=2,
    )
    expanded = expand_hits_within_budget(
        hits,
        {(doc_id, 1, 1): n1, (doc_id, 1, 2): n2},
        max_context_tokens=2_500,
        include_neighbours=True,
    )
    assert len(expanded) == 5
    total_toks = sum(s.token_count for s in expanded)
    assert total_toks <= 2_500
    assert expanded[0].attached_indices == (0, 1)
    assert expanded[0].page_start == 1
    assert expanded[0].page_end == 2
    assert expanded[1].attached_indices == (3,)  # dropped neighbour because budget full

    # Adjacent top-k hits (idx=0 and idx=1 both in hits) must never duplicate each other.
    adj_h0 = _make_slice(
        doc_id=doc_id, idx=0, content="Chunk 0", char_start=0, char_end=7, token_count=100
    )
    adj_h1 = _make_slice(
        doc_id=doc_id, idx=1, content="Chunk 1", char_start=10, char_end=17, token_count=100
    )
    adj_exp = expand_hits_within_budget(
        [adj_h0, adj_h1],
        {(doc_id, 1, 0): adj_h0, (doc_id, 1, 1): adj_h1},
        max_context_tokens=2_500,
        include_neighbours=True,
    )
    assert adj_exp[0].attached_indices == (0,)
    assert adj_exp[1].attached_indices == (1,)


@pytest.mark.asyncio
async def test_fetch_neighbour_chunks_enforces_owner_soft_delete_and_active_version(
    db_session: AsyncSession,
) -> None:
    user_a = User(email="nb-a@example.com", password_hash="x")
    user_b = User(email="nb-b@example.com", password_hash="x")
    db_session.add_all([user_a, user_b])
    await db_session.flush()

    # Active doc v2 for user A (has v1 superseded chunks AND v2 active chunks).
    doc_a = Document(
        user_id=user_a.id,
        title="Versioned Doc",
        original_filename="v.pdf",
        mime_type="application/pdf",
        size_bytes=100,
        sha256="a" * 64,
        storage_key=f"u/{uuid.uuid4()}.pdf",
        status="ready",
        active_version=2,
    )
    # Soft-deleted doc for user A.
    doc_deleted = Document(
        user_id=user_a.id,
        title="Deleted Doc",
        original_filename="d.pdf",
        mime_type="application/pdf",
        size_bytes=100,
        sha256="b" * 64,
        storage_key=f"u/{uuid.uuid4()}.pdf",
        status="ready",
        active_version=1,
        deleted_at=datetime.now(UTC),
    )
    # User B doc.
    doc_b = Document(
        user_id=user_b.id,
        title="User B Doc",
        original_filename="b.pdf",
        mime_type="application/pdf",
        size_bytes=100,
        sha256="c" * 64,
        storage_key=f"u/{uuid.uuid4()}.pdf",
        status="ready",
        active_version=1,
    )
    db_session.add_all([doc_a, doc_deleted, doc_b])
    await db_session.flush()

    def _add_chunk(doc: Document, ver: int, idx: int, text_body: str, page: int) -> None:
        db_session.add(
            Chunk(
                document_id=doc.id,
                user_id=doc.user_id,
                version=ver,
                chunk_index=idx,
                content=text_body,
                content_hash=compute_content_hash(text_body),
                token_count=10,
                char_start=idx * 50,
                char_end=idx * 50 + len(text_body),
                page_start=page,
                page_end=page,
                section_path=[],
                chunk_metadata={},
            )
        )

    # Old v1 chunks (must never be returned when active_version=2).
    _add_chunk(doc_a, 1, 0, "OLD v1 chunk 0", 1)
    _add_chunk(doc_a, 1, 1, "OLD v1 chunk 1", 1)
    _add_chunk(doc_a, 1, 2, "OLD v1 chunk 2", 2)
    # Active v2 chunks.
    _add_chunk(doc_a, 2, 0, "ACTIVE v2 chunk 0", 1)
    _add_chunk(doc_a, 2, 1, "ACTIVE v2 chunk 1", 2)
    _add_chunk(doc_a, 2, 2, "ACTIVE v2 chunk 2", 3)
    # Deleted & other-user chunks.
    _add_chunk(doc_deleted, 1, 0, "DELETED chunk 0", 1)
    _add_chunk(doc_deleted, 1, 1, "DELETED chunk 1", 1)
    _add_chunk(doc_b, 1, 0, "USER_B chunk 0", 1)
    _add_chunk(doc_b, 1, 1, "USER_B chunk 1", 1)
    await db_session.commit()

    got = await fetch_neighbour_chunks(
        db_session,
        user_id=user_a.id,
        hit_keys=[
            (doc_a.id, 2, 1),  # should return (doc_a, 2, 0) and (doc_a, 2, 2)
            (doc_a.id, 1, 1),  # superseded v1 -> must NOT return anything
            (doc_deleted.id, 1, 1),  # soft-deleted -> must NOT return anything
            (doc_b.id, 1, 1),  # other user -> must NOT return anything
        ],
    )
    assert set(got.keys()) == {(doc_a.id, 2, 0), (doc_a.id, 2, 2)}
    assert got[(doc_a.id, 2, 0)].content == "ACTIVE v2 chunk 0"
    assert got[(doc_a.id, 2, 2)].content == "ACTIVE v2 chunk 2"


@pytest.mark.asyncio
async def test_retrieve_passages_attaches_neighbours_only_when_enabled(
    tmp_path: Path, db_engine: AsyncEngine, db_session: AsyncSession
) -> None:
    user = User(email="rag-nb@example.com", password_hash="x")
    db_session.add(user)
    await db_session.flush()

    doc = Document(
        user_id=user.id,
        title="Overlap Guide",
        original_filename="overlap.pdf",
        mime_type="application/pdf",
        size_bytes=200,
        sha256="d" * 64,
        storage_key=f"u/{uuid.uuid4()}.pdf",
        status="ready",
        active_version=1,
    )
    db_session.add(doc)
    await db_session.flush()

    fake = DeterministicFakeEmbedder()
    specs = [
        ("Intro context before boundary.", 0, 30, 1, 1),
        ("boundary. Core answer about Raft elections.", 21, 64, 1, 2),
        ("Raft elections. Follow-up detail on page 3.", 49, 92, 2, 3),
    ]
    created: list[Chunk] = []
    for idx, (body, cs, ce, ps, pe) in enumerate(specs):
        ch = Chunk(
            document_id=doc.id,
            user_id=user.id,
            version=1,
            chunk_index=idx,
            content=body,
            content_hash=compute_content_hash(body),
            token_count=20,
            char_start=cs,
            char_end=ce,
            page_start=ps,
            page_end=pe,
            section_path=[],
            chunk_metadata={},
        )
        db_session.add(ch)
        created.append(ch)
    await db_session.flush()

    query_text = "Core answer about Raft elections."
    vecs = fake.embed_passages([c.content for c in created])
    # Give middle chunk (idx=1) the exact query vector so it deterministically ranks #1 under fake.
    vecs[1] = fake.embed_query(query_text)
    for ch, vec in zip(created, vecs, strict=True):
        db_session.add(
            ChunkEmbedding(
                chunk_id=ch.id,
                user_id=user.id,
                model=fake.model_name,
                content_hash=ch.content_hash,
                embedding=vec,
            )
        )
    await db_session.commit()

    sf = create_session_factory(db_engine)
    settings = make_settings(upload_dir=tmp_path / "uploads")
    sem = asyncio.Semaphore(2)
    store = PgVectorStore()

    plain = await retrieve_passages(
        sf,
        settings=settings,
        vector_store=store,
        embed_semaphore=sem,
        user_id=user.id,
        query=query_text,
        top_k=1,
        include_neighbours=False,
    )
    assert len(plain) == 1
    assert plain[0].page_start == 1
    assert plain[0].page_end == 2

    with_nb = await retrieve_passages(
        sf,
        settings=settings,
        vector_store=store,
        embed_semaphore=sem,
        user_id=user.id,
        query=query_text,
        top_k=1,
        include_neighbours=True,
    )
    assert len(with_nb) == 1
    expected_merged = (
        "Intro context before boundary. Core answer about Raft elections. "
        "Follow-up detail on page 3."
    )
    assert with_nb[0].content == expected_merged
    assert with_nb[0].page_start == 1
    assert with_nb[0].page_end == 3
