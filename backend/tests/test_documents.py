"""Document upload, validation, deduplication, size-limit, download, and isolation tests."""

import asyncio
import hashlib
import io
import logging
import uuid
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine
from starlette.requests import Request

from app.adapters.storage import LocalFileStorage, StoragePathError
from app.api.v1.deps import ACCESS_COOKIE_NAME
from app.core.config import Settings
from app.core.file_validation import StreamingFileValidator, resolve_allowed_format
from app.db.session import create_session_factory
from app.main import create_app
from app.models.document import Document
from tests.conftest import TEST_ORIGIN, make_settings

ORIGIN_HEADERS = {"Origin": TEST_ORIGIN}
STRONG_PASSWORD = "Correct-Horse-Battery-Staple-2026!"


def _make_valid_docx_bytes(text_body: str = "Hello MindVault") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types></Types>")
        zf.writestr("word/document.xml", f"<document><p>{text_body}</p></document>")
    return buf.getvalue()


def _make_invalid_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("random.txt", "not a docx")
    return buf.getvalue()


def _all_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return [p for p in root.rglob("*") if p.is_file()]


async def _register_and_auth_headers(client: httpx.AsyncClient, email: str) -> dict[str, str]:
    resp = await client.post(
        "/api/v1/auth/register",
        headers=ORIGIN_HEADERS,
        json={"email": email, "password": STRONG_PASSWORD},
    )
    assert resp.status_code == 201, resp.text
    token = resp.cookies[ACCESS_COOKIE_NAME]
    client.cookies.clear()
    return {**ORIGIN_HEADERS, "Cookie": f"{ACCESS_COOKIE_NAME}={token}"}


def test_storage_rejects_path_traversal(tmp_path: Path) -> None:
    storage = LocalFileStorage(tmp_path / "uploads")
    for bad_key in ("../secret.txt", "/etc/passwd", "a/../../b", "a\\b.txt", "C:foo.txt", ""):
        with pytest.raises(StoragePathError):
            storage._resolve(bad_key)


def test_incremental_utf8_validation_accepts_split_multibyte_char(tmp_path: Path) -> None:
    fmt = resolve_allowed_format("notes.txt")
    validator = StreamingFileValidator(fmt)
    # 4-byte emoji UTF-8 sequence split right down the middle across two chunks.
    emoji_bytes = "🧠".encode()
    assert len(emoji_bytes) == 4
    chunk1 = b"prefix " + emoji_bytes[:2]
    chunk2 = emoji_bytes[2:] + b" suffix"

    validator.feed(chunk1)
    validator.feed(chunk2)
    dummy_path = tmp_path / "notes.txt"
    dummy_path.write_bytes(chunk1 + chunk2)
    validator.finalize(dummy_path)


async def test_unauthenticated_upload_rejected_before_multipart_parsing(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    with patch.object(Request, "form", new_callable=AsyncMock) as mock_form:
        resp = await client.post(
            "/api/v1/documents",
            headers=ORIGIN_HEADERS,
            files={"file": ("hello.txt", b"hello world", "text/plain")},
        )
    assert resp.status_code == 401
    mock_form.assert_not_awaited()
    assert _all_files(settings.upload_dir) == []


async def test_upload_all_five_formats_download_rename_and_security_headers(
    client: httpx.AsyncClient,
    settings: Settings,
    db_engine: AsyncEngine,
) -> None:
    headers = await _register_and_auth_headers(client, "formats@example.com")

    samples = [
        ("paper.pdf", b"%PDF-1.7\n%MindVault test\n", "application/pdf"),
        (
            "spec.docx",
            _make_valid_docx_bytes(),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
        ("note.txt", "Hello 🧠 UTF-8\n".encode(), "text/plain"),
        ("readme.md", b"# Heading\n\nBody text\n", "text/markdown"),
        ("page.html", b"<!doctype html><html><script>alert(1)</script></html>", "text/html"),
    ]

    html_doc_id = ""
    for filename, content, expected_mime in samples:
        resp = await client.post(
            "/api/v1/documents",
            headers=headers,
            files={"file": (f"../../{filename}", content, "application/octet-stream")},
        )
        assert resp.status_code == 201, resp.text
        data = resp.json()
        assert data["status"] == "uploaded"
        assert data["mime_type"] == expected_mime
        assert data["original_filename"] == filename
        assert data["size_bytes"] == len(content)
        assert data["sha256"] == hashlib.sha256(content).hexdigest()
        if filename == "page.html":
            html_doc_id = data["id"]

    # Verify server-generated storage keys do not contain client filenames.
    session_factory = create_session_factory(db_engine)
    async with session_factory() as session:
        docs = (await session.execute(select(Document))).scalars().all()
        assert len(docs) == 5
        for doc in docs:
            assert ".." not in doc.storage_key
            assert doc.original_filename not in doc.storage_key

    # Download HTML file -> must have attachment, nosniff, and sandbox CSP.
    dl = await client.get(f"/api/v1/documents/{html_doc_id}/download", headers=headers)
    assert dl.status_code == 200
    assert dl.headers["content-disposition"].startswith('attachment; filename="page.html"')
    assert dl.headers["x-content-type-options"] == "nosniff"
    assert dl.headers["content-security-policy"] == "sandbox"
    assert dl.content == b"<!doctype html><html><script>alert(1)</script></html>"

    # Rename document.
    renamed = await client.patch(
        f"/api/v1/documents/{html_doc_id}",
        headers=headers,
        json={"title": "Renamed Page"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Renamed Page"


async def test_rejects_disguised_and_invalid_files_with_zero_leftovers(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    headers = await _register_and_auth_headers(client, "badfiles@example.com")

    bad_samples = [
        ("fake.pdf", b"not actually a pdf"),
        ("fake.docx", _make_invalid_zip_bytes()),
        ("notazip.docx", b"plain text pretending to be docx"),
        ("binary.txt", b"hello\x00world"),
        ("badutf8.md", b"\xff\xfe\xfd"),
        ("malware.exe", b"MZ\x90\x00"),
    ]
    for filename, content in bad_samples:
        resp = await client.post(
            "/api/v1/documents",
            headers=headers,
            files={"file": (filename, content, "application/octet-stream")},
        )
        assert resp.status_code == 415, f"{filename}: {resp.status_code} {resp.text}"

    assert _all_files(settings.upload_dir) == []


async def test_oversized_upload_rejected_before_buffering(
    test_database_url: str,
    tmp_path: Path,
    clean_db: None,
) -> None:
    upload_dir = tmp_path / "uploads"
    small_settings = make_settings(
        database_url=test_database_url,
        upload_dir=upload_dir,
        max_upload_bytes=1024,
        multipart_overhead_bytes=1024,
    )
    app = create_app(small_settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            headers = await _register_and_auth_headers(client, "size@example.com")

            # 1. Content-Length fast-fail (> max_upload_bytes + overhead): Request.form NOT called.
            with patch.object(Request, "form", new_callable=AsyncMock) as mock_form:
                r1 = await client.post(
                    "/api/v1/documents",
                    headers=headers,
                    files={"file": ("big.txt", b"a" * 3000, "text/plain")},
                )
            assert r1.status_code == 413
            mock_form.assert_not_awaited()

            # 2. Chunked stream (no Content-Length) exceeding limit -> aborted mid-stream with 413.
            chunks_sent = 0

            async def _oversized_stream() -> Any:
                nonlocal chunks_sent
                yield (
                    b"--abc\r\n"
                    b'Content-Disposition: form-data; name="file"; filename="stream.txt"\r\n'
                    b"Content-Type: text/plain\r\n\r\n"
                )
                for _ in range(20):
                    chunks_sent += 1
                    yield b"x" * 500
                yield b"\r\n--abc--\r\n"

            r2 = await client.post(
                "/api/v1/documents",
                headers={**headers, "Content-Type": "multipart/form-data; boundary=abc"},
                content=_oversized_stream(),
            )
            assert r2.status_code == 413
            # Proves the stream was aborted early, long before all 20 chunks were buffered.
            assert chunks_sent < 10

            # 3. File slightly over max_upload_bytes (1025 B) but total body <= 2048 B -> 413.
            r3 = await client.post(
                "/api/v1/documents",
                headers=headers,
                files={"file": ("justover.txt", b"a" * 1025, "text/plain")},
            )
            assert r3.status_code == 413
            assert _all_files(upload_dir) == []


async def test_duplicate_sha256_sequential_concurrent_and_reupload_after_delete(
    settings: Settings,
    clean_db: None,
) -> None:
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://testserver") as c1,
            httpx.AsyncClient(transport=transport, base_url="http://testserver") as c2,
        ):
            headers = await _register_and_auth_headers(c1, "dedup@example.com")
            payload = b"unique content for deduplication test"

            # Concurrent identical uploads: one 201, one 409 with existing_document_id,
            # and only 1 file on disk (no orphan).
            r1, r2 = await asyncio.gather(
                c1.post(
                    "/api/v1/documents",
                    headers=headers,
                    files={"file": ("a.txt", payload, "text/plain")},
                ),
                c2.post(
                    "/api/v1/documents",
                    headers=headers,
                    files={"file": ("b.txt", payload, "text/plain")},
                ),
            )
            statuses = sorted([r1.status_code, r2.status_code])
            assert statuses == [201, 409]
            winner = r1 if r1.status_code == 201 else r2
            loser = r2 if r1.status_code == 201 else r1
            assert loser.json()["error"]["code"] == "duplicate_document"
            assert loser.json()["error"]["details"]["existing_document_id"] == winner.json()["id"]
            assert len(_all_files(settings.upload_dir)) == 1

            # Sequential duplicate also returns 409 with existing_document_id and leaves no orphan.
            seq_dup = await c1.post(
                "/api/v1/documents",
                headers=headers,
                files={"file": ("c.txt", payload, "text/plain")},
            )
            assert seq_dup.status_code == 409
            assert seq_dup.json()["error"]["details"]["existing_document_id"] == winner.json()["id"]
            assert len(_all_files(settings.upload_dir)) == 1

            # Delete document -> re-uploading the same content now succeeds.
            doc_id = winner.json()["id"]
            assert (
                await c1.delete(f"/api/v1/documents/{doc_id}", headers=headers)
            ).status_code == 204
            assert _all_files(settings.upload_dir) == []

            reup = await c1.post(
                "/api/v1/documents",
                headers=headers,
                files={"file": ("reup.txt", payload, "text/plain")},
            )
            assert reup.status_code == 201
            assert reup.json()["id"] != doc_id


async def test_upload_cleans_up_files_on_non_duplicate_db_error_and_cancellation(
    settings: Settings,
    clean_db: None,
) -> None:
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            headers = await _register_and_auth_headers(client, "cleanup@example.com")

            # 1. Non-duplicate DB error during commit -> 500 (NOT 409) and zero files left on disk.
            with patch(
                "sqlalchemy.ext.asyncio.AsyncSession.commit",
                new_callable=AsyncMock,
                side_effect=OperationalError("stmt", {}, Exception("db down")),
            ):
                resp = await client.post(
                    "/api/v1/documents",
                    headers=headers,
                    files={"file": ("fail.txt", b"should be cleaned up", "text/plain")},
                )
            assert resp.status_code == 500
            assert _all_files(settings.upload_dir) == []

            # 2. Cancellation during commit -> cleans up promoted file and propagates cancellation.
            with (
                patch(
                    "sqlalchemy.ext.asyncio.AsyncSession.commit",
                    new_callable=AsyncMock,
                    side_effect=asyncio.CancelledError,
                ),
                pytest.raises(asyncio.CancelledError),
            ):
                await client.post(
                    "/api/v1/documents",
                    headers=headers,
                    files={"file": ("cancel.txt", b"cancelled upload", "text/plain")},
                )
            assert _all_files(settings.upload_dir) == []


async def test_delete_partial_storage_failure_keeps_db_soft_deleted(
    client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    headers = await _register_and_auth_headers(client, "partialdel@example.com")
    up = await client.post(
        "/api/v1/documents",
        headers=headers,
        files={"file": ("keep.txt", b"delete partial failure test", "text/plain")},
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    with (
        caplog.at_level(logging.WARNING),
        patch.object(
            LocalFileStorage,
            "delete",
            new_callable=AsyncMock,
            side_effect=OSError("disk busy"),
        ),
    ):
        del_resp = await client.delete(f"/api/v1/documents/{doc_id}", headers=headers)

    assert del_resp.status_code == 204
    assert (await client.get(f"/api/v1/documents/{doc_id}", headers=headers)).status_code == 404
    assert any("Storage delete failed" in rec.message for rec in caplog.records)


async def test_cursor_pagination_and_cross_user_404_isolation(
    client: httpx.AsyncClient,
) -> None:
    headers_a = await _register_and_auth_headers(client, "user-a@example.com")
    headers_b = await _register_and_auth_headers(client, "user-b@example.com")

    created_ids: list[str] = []
    for i in range(5):
        resp = await client.post(
            "/api/v1/documents",
            headers=headers_a,
            files={"file": (f"doc{i}.txt", f"unique body {i}".encode(), "text/plain")},
        )
        assert resp.status_code == 201
        created_ids.append(resp.json()["id"])

    # Walk all pages with limit=2 -> must visit all 5 distinct documents in reverse order.
    seen: list[str] = []
    cursor: str | None = None
    while True:
        params: dict[str, Any] = {"limit": 2}
        if cursor:
            params["cursor"] = cursor
        page = await client.get("/api/v1/documents", headers=headers_a, params=params)
        assert page.status_code == 200
        body = page.json()
        seen.extend(item["id"] for item in body["items"])
        cursor = body["next_cursor"]
        if cursor is None:
            break
    assert len(seen) == 5
    assert set(seen) == set(created_ids)

    # Invalid cursor -> 422.
    bad_cursor = await client.get(
        "/api/v1/documents", headers=headers_a, params={"cursor": "not-valid"}
    )
    assert bad_cursor.status_code == 422

    # User B gets 404 on every route for User A's document.
    target_id = created_ids[0]
    assert (
        await client.get(f"/api/v1/documents/{target_id}", headers=headers_b)
    ).status_code == 404
    assert (
        await client.patch(
            f"/api/v1/documents/{target_id}", headers=headers_b, json={"title": "Hacked"}
        )
    ).status_code == 404
    assert (
        await client.delete(f"/api/v1/documents/{target_id}", headers=headers_b)
    ).status_code == 404
    assert (
        await client.get(f"/api/v1/documents/{target_id}/download", headers=headers_b)
    ).status_code == 404
    assert (
        await client.get(f"/api/v1/documents/{uuid.uuid4()}", headers=headers_a)
    ).status_code == 404
