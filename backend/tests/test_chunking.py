"""Tests for Milestone 2.4 chunking, bge tokenizer, DB isolation, and atomic version swap."""

from __future__ import annotations

import uuid
from pathlib import Path

import docx
import httpx
import pytest
from sqlalchemy import create_engine as create_sync_engine
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.ingestion.chunker import (
    HARD_MAX_TOKENS,
    TOKENIZER_ASSET_PATH,
    DraftChunk,
    chunk_document,
    count_tokens,
)
from app.ingestion.cleaner import CLEANER_VERSION
from app.ingestion.extractors.registry import extract_and_clean
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.user import User
from app.services.ingestion_service import (
    ClaimedJob,
    PermanentIngestionError,
    claim_job,
    complete_job_with_chunks,
    create_ingestion_job,
    execute_ingestion_job,
)
from tests.conftest import TEST_ORIGIN, make_settings
from tests.test_extractors import _build_minimal_pdf


def test_bundled_bge_tokenizer_and_mit_license_present_offline() -> None:
    assert TOKENIZER_ASSET_PATH.is_file()
    license_path = TOKENIZER_ASSET_PATH.parent / "LICENSE"
    assert license_path.is_file()
    assert "MIT License" in license_path.read_text(encoding="utf-8")

    # "hello world" -> [CLS], hello, world, [SEP] = 4 tokens
    assert count_tokens("hello world") == 4


def test_exact_canonical_offsets_and_512_cap_across_all_five_formats(tmp_path: Path) -> None:
    settings = make_settings(
        upload_dir=tmp_path / "uploads",
        chunk_target_tokens=120,
        chunk_max_tokens=512,
        chunk_overlap_tokens=32,
    )
    long_sentence = (
        "MindVault preserves exact Unicode codepoint offsets across pages and sections. "
    )
    long_para = long_sentence * 35  # > 512 tokens

    # 1. PDF (2 pages)
    pdf_path = tmp_path / "multi.pdf"
    pdf_path.write_bytes(_build_minimal_pdf([long_para, "Page two conclusion. " * 25]))

    # 2. DOCX
    docx_path = tmp_path / "doc.docx"
    d = docx.Document()
    d.add_heading("Overview", level=1)
    d.add_paragraph(long_para)
    d.add_heading("Details", level=2)
    d.add_paragraph("Detailed section text. " * 30)
    d.save(str(docx_path))

    # 3. Markdown
    md_path = tmp_path / "guide.md"
    md_path.write_text(
        f"# Intro\n\n{long_para}\n\n## Usage\n\n" + ("Step detail. " * 40), encoding="utf-8"
    )

    # 4. HTML
    html_path = tmp_path / "page.html"
    html_path.write_text(
        f"<html><body><h1>Spec</h1><p>{long_para}</p><h2>Notes</h2><p>"
        + ("Extra note. " * 40)
        + "</p></body></html>",
        encoding="utf-8",
    )

    # 5. TXT with multi-byte Unicode (emoji, accented Latin, CJK)
    txt_path = tmp_path / "unicode.txt"
    txt_path.write_text(
        ("Café \U0001f680 日本語 testing offsets. " * 40) + "\n\n" + ("Second block. " * 40),
        encoding="utf-8",
    )

    cases = [
        (pdf_path, "application/pdf"),
        (docx_path, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        (md_path, "text/markdown"),
        (html_path, "text/html"),
        (txt_path, "text/plain"),
    ]

    for path, mime in cases:
        cleaned = extract_and_clean(path, mime, settings)
        chunks = chunk_document(cleaned, settings)
        assert len(chunks) >= 2, f"Expected multiple chunks for {mime}"
        for expected_idx, c in enumerate(chunks):
            assert c.chunk_index == expected_idx
            assert cleaned.canonical_text[c.char_start : c.char_end] == c.content
            assert 1 <= c.token_count <= HARD_MAX_TOKENS
            assert count_tokens(c.content) == c.token_count
        if mime == "application/pdf":
            assert chunks[0].page_start == 1
            assert chunks[-1].page_end == 2
        elif mime != "text/plain":
            assert any(len(c.section_path) > 0 for c in chunks)


def test_giant_unbroken_token_still_respects_512_token_cap(tmp_path: Path) -> None:
    settings = make_settings(upload_dir=tmp_path / "uploads")
    txt_path = tmp_path / "unbroken.txt"
    # Zero whitespace, > 1,200 real WordPiece tokens (WordPiece splits on hyphens).
    txt_path.write_text("alpha-beta-gamma-" * 250, encoding="utf-8")

    cleaned = extract_and_clean(txt_path, "text/plain", settings)
    chunks = chunk_document(cleaned, settings)
    assert len(chunks) >= 3
    for c in chunks:
        assert 1 <= c.token_count <= HARD_MAX_TOKENS
        assert count_tokens(c.content) == c.token_count
        assert cleaned.canonical_text[c.char_start : c.char_end] == c.content


async def test_db_check_constraint_and_composite_fk_user_isolation(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
) -> None:
    reg_a = await client.post(
        "/api/v1/auth/register",
        json={"email": "chunk-owner-a@example.com", "password": "StrongPassword123!"},
        headers={"Origin": TEST_ORIGIN},
    )
    assert reg_a.status_code == 201
    user_a_id = uuid.UUID(reg_a.json()["id"])

    up = await client.post(
        "/api/v1/documents",
        files={"file": ("a.txt", b"Owner A text content.\n", "text/plain")},
        headers={"Origin": TEST_ORIGIN},
    )
    assert up.status_code == 201
    doc_a_id = uuid.UUID(up.json()["id"])

    # 1. DB CHECK constraint rejects token_count > 512.
    bad_tok = Chunk(
        document_id=doc_a_id,
        user_id=user_a_id,
        version=1,
        chunk_index=0,
        content="Too many tokens",
        content_hash="a" * 64,
        token_count=513,
        char_start=0,
        char_end=15,
    )
    db_session.add(bad_tok)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

    # 2. Composite FK rejects linking User B's chunk to User A's document.
    user_b = User(email="chunk-owner-b@example.com", password_hash="x" * 32)
    db_session.add(user_b)
    await db_session.commit()

    cross_user_chunk = Chunk(
        document_id=doc_a_id,
        user_id=user_b.id,
        version=1,
        chunk_index=0,
        content="Cross-tenant chunk attempt",
        content_hash="b" * 64,
        token_count=5,
        char_start=0,
        char_end=26,
    )
    db_session.add(cross_user_chunk)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()


async def test_atomic_version_swap_failed_reprocess_lost_lease_and_chunks_api(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    settings: Settings,
) -> None:
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": "swap-owner@example.com", "password": "StrongPassword123!"},
        headers={"Origin": TEST_ORIGIN},
    )
    assert reg.status_code == 201
    user_id = uuid.UUID(reg.json()["id"])

    text_body = ("MindVault chunking sentence for atomic swap test. " * 25).encode("utf-8")
    up = await client.post(
        "/api/v1/documents",
        files={"file": ("swap.txt", text_body, "text/plain")},
        headers={"Origin": TEST_ORIGIN},
    )
    assert up.status_code == 201
    doc_id = uuid.UUID(up.json()["id"])
    job1_id = uuid.UUID(
        (await client.get(f"/api/v1/documents/{doc_id}/jobs")).json()["items"][0]["id"]
    )

    sync_engine = create_sync_engine(str(settings.database_url), pool_pre_ping=True)
    sync_sf: sessionmaker[Session] = sessionmaker(sync_engine, expire_on_commit=False)
    try:
        # 1. Execute v1 -> document becomes "ready", active_version=1, chunks readable via API.
        assert (
            execute_ingestion_job(
                sync_sf,
                settings,
                job_id=job1_id,
                worker_id="w1",
                dispatch_fn=lambda jid, c: "t",
            )
            == "succeeded"
        )

        chunks_v1_resp = await client.get(f"/api/v1/documents/{doc_id}/chunks")
        assert chunks_v1_resp.status_code == 200
        v1_payload = chunks_v1_resp.json()
        assert v1_payload["active_version"] == 1
        assert v1_payload["total"] >= 1
        assert v1_payload["extractor_name"] == "utf8-text"
        assert v1_payload["cleaner_version"] == CLEANER_VERSION
        v1_chunk_ids = [item["id"] for item in v1_payload["items"]]

        # 2. Failed v2 reprocess MUST keep v1 active and readable.
        job2 = await create_ingestion_job(
            db_session,
            document_id=doc_id,
            user_id=user_id,
            max_attempts=3,
        )
        assert job2.version == 2

        def _fail_reprocess(doc: Document, claimed: ClaimedJob) -> None:
            raise PermanentIngestionError("REPROCESS_FAIL", "Simulated reprocess failure")

        assert (
            execute_ingestion_job(
                sync_sf,
                settings,
                job_id=job2.id,
                worker_id="w2",
                dispatch_fn=lambda jid, c: "t",
                process_fn=_fail_reprocess,
            )
            == "failed"
        )
        doc_after_v2 = (await client.get(f"/api/v1/documents/{doc_id}")).json()
        assert doc_after_v2["status"] == "ready"
        assert doc_after_v2["active_version"] == 1
        still_v1 = (await client.get(f"/api/v1/documents/{doc_id}/chunks")).json()
        assert [item["id"] for item in still_v1["items"]] == v1_chunk_ids

        # 3. Stale lease cannot commit v3 chunks; valid lease atomically swaps v3 & deletes v1.
        job3 = await create_ingestion_job(
            db_session,
            document_id=doc_id,
            user_id=user_id,
            max_attempts=3,
        )
        assert job3.version == 3
        with sync_sf() as s:
            claimed3 = claim_job(s, job_id=job3.id, worker_id="w3", lease_seconds=60)
            assert claimed3 is not None

        draft_v3 = [
            DraftChunk(
                chunk_index=0,
                content="Version 3 replacement chunk.",
                token_count=count_tokens("Version 3 replacement chunk."),
                char_start=0,
                char_end=28,
                page_start=None,
                page_end=None,
                section_path=(),
            )
        ]
        # Wrong lease token -> lease_lost, no chunks written, active_version stays 1.
        with sync_sf() as s:
            assert (
                complete_job_with_chunks(
                    s,
                    job_id=job3.id,
                    lease_token=uuid.uuid4(),
                    chunks=list(draft_v3),
                    extractor_name="utf8-text",
                    extractor_version="1.0.0",
                    cleaner_version=CLEANER_VERSION,
                )
                == "lease_lost"
            )
            v3_count = len(
                s.execute(select(Chunk).where(Chunk.document_id == doc_id, Chunk.version == 3))
                .scalars()
                .all()
            )
            assert v3_count == 0

        # Valid lease token -> atomic swap to v3, v1 chunks purged.
        with sync_sf() as s:
            assert (
                complete_job_with_chunks(
                    s,
                    job_id=job3.id,
                    lease_token=claimed3.lease_token,
                    chunks=list(draft_v3),
                    extractor_name="utf8-text",
                    extractor_version="1.0.0",
                    cleaner_version=CLEANER_VERSION,
                )
                == "succeeded"
            )
            remaining = s.execute(select(Chunk).where(Chunk.document_id == doc_id)).scalars().all()
            assert len(remaining) == 1
            assert remaining[0].version == 3

        v3_resp = (await client.get(f"/api/v1/documents/{doc_id}/chunks")).json()
        assert v3_resp["active_version"] == 3
        assert v3_resp["total"] == 1
        assert v3_resp["items"][0]["content"] == "Version 3 replacement chunk."

        # 4. Cross-user 404 isolation on /chunks.
        await client.post("/api/v1/auth/logout", headers={"Origin": TEST_ORIGIN})
        reg2 = await client.post(
            "/api/v1/auth/register",
            json={"email": "other-chunks@example.com", "password": "StrongPassword123!"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert reg2.status_code == 201
        other_resp = await client.get(f"/api/v1/documents/{doc_id}/chunks")
        assert other_resp.status_code == 404
    finally:
        sync_engine.dispose()
