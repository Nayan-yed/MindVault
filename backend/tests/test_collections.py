"""Collection CRUD, membership, cross-user 404 isolation, and delete/add concurrency tests."""

import asyncio
import contextlib
from typing import Any
from unittest.mock import patch

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine

from app.api.v1.deps import ACCESS_COOKIE_NAME
from app.core.config import Settings
from app.db.session import create_session_factory
from app.main import create_app
from app.models.collection_document import CollectionDocument
from app.services import collection_service
from tests.conftest import TEST_ORIGIN

ORIGIN_HEADERS = {"Origin": TEST_ORIGIN}
STRONG_PASSWORD = "Correct-Horse-Battery-Staple-2026!"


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


async def test_collection_crud_membership_pagination_and_404_isolation(
    client: httpx.AsyncClient,
) -> None:
    headers_a = await _register_and_auth_headers(client, "col-owner-a@example.com")
    headers_b = await _register_and_auth_headers(client, "col-owner-b@example.com")

    # Create collection.
    c1 = await client.post(
        "/api/v1/collections",
        headers=headers_a,
        json={"name": "Research", "description": "AI papers"},
    )
    assert c1.status_code == 201
    col_id = c1.json()["id"]

    # Duplicate case-insensitive name -> 409.
    dup = await client.post(
        "/api/v1/collections",
        headers=headers_a,
        json={"name": "research"},
    )
    assert dup.status_code == 409

    # Update collection.
    upd = await client.patch(
        f"/api/v1/collections/{col_id}",
        headers=headers_a,
        json={"name": "ML Research", "description": "Updated"},
    )
    assert upd.status_code == 200
    assert upd.json()["name"] == "ML Research"

    # Create 2 more collections and verify cursor pagination.
    for name in ("Notes", "Archive"):
        assert (
            await client.post("/api/v1/collections", headers=headers_a, json={"name": name})
        ).status_code == 201

    seen_cols: list[str] = []
    cursor: str | None = None
    while True:
        params: dict[str, Any] = {"limit": 2}
        if cursor:
            params["cursor"] = cursor
        page = await client.get("/api/v1/collections", headers=headers_a, params=params)
        assert page.status_code == 200
        seen_cols.extend(item["id"] for item in page.json()["items"])
        cursor = page.json()["next_cursor"]
        if cursor is None:
            break
    assert len(seen_cols) == 3

    # Upload documents for A and B.
    doc_a = (
        await client.post(
            "/api/v1/documents",
            headers=headers_a,
            files={"file": ("a.txt", b"doc a content", "text/plain")},
        )
    ).json()["id"]
    doc_b = (
        await client.post(
            "/api/v1/documents",
            headers=headers_b,
            files={"file": ("b.txt", b"doc b content", "text/plain")},
        )
    ).json()["id"]

    # Add A's doc to A's collection (idempotent).
    assert (
        await client.post(f"/api/v1/collections/{col_id}/documents/{doc_a}", headers=headers_a)
    ).status_code == 204
    assert (
        await client.post(f"/api/v1/collections/{col_id}/documents/{doc_a}", headers=headers_a)
    ).status_code == 204

    # List documents in collection.
    col_docs = await client.get(f"/api/v1/collections/{col_id}/documents", headers=headers_a)
    assert col_docs.status_code == 200
    assert [d["id"] for d in col_docs.json()["items"]] == [doc_a]

    # Cross-user 404 isolation on every collection & membership endpoint.
    assert (await client.get(f"/api/v1/collections/{col_id}", headers=headers_b)).status_code == 404
    assert (
        await client.patch(
            f"/api/v1/collections/{col_id}", headers=headers_b, json={"name": "Stolen"}
        )
    ).status_code == 404
    assert (
        await client.delete(f"/api/v1/collections/{col_id}", headers=headers_b)
    ).status_code == 404
    assert (
        await client.get(f"/api/v1/collections/{col_id}/documents", headers=headers_b)
    ).status_code == 404
    # User A cannot add User B's document to User A's collection.
    assert (
        await client.post(f"/api/v1/collections/{col_id}/documents/{doc_b}", headers=headers_a)
    ).status_code == 404
    # User B cannot add User B's document to User A's collection.
    assert (
        await client.post(f"/api/v1/collections/{col_id}/documents/{doc_b}", headers=headers_b)
    ).status_code == 404

    # Remove membership.
    assert (
        await client.delete(f"/api/v1/collections/{col_id}/documents/{doc_a}", headers=headers_a)
    ).status_code == 204
    assert (
        await client.delete(f"/api/v1/collections/{col_id}/documents/{doc_a}", headers=headers_a)
    ).status_code == 404

    # Delete collection -> document itself still exists.
    assert (
        await client.delete(f"/api/v1/collections/{col_id}", headers=headers_a)
    ).status_code == 204
    assert (await client.get(f"/api/v1/documents/{doc_a}", headers=headers_a)).status_code == 200


async def test_concurrent_delete_and_add_to_collection_cannot_link_deleted_doc(
    settings: Settings,
    db_engine: AsyncEngine,
    clean_db: None,
) -> None:
    """Forced-overlap test: add_document_to_collection vs delete_document over
    separate real DB connections.

    Without locking the ``documents`` row ``FOR UPDATE`` in both operations,
    ``delete_document`` commits soft-delete + membership cleanup during the
    window before ``_insert_membership``, and ``add_document_to_collection``
    then inserts a dangling ``collection_documents`` row for a soft-deleted doc.
    With the row lock, PostgreSQL serializes them so ZERO links remain after
    delete completes.
    """
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://testserver") as c1,
            httpx.AsyncClient(transport=transport, base_url="http://testserver") as c2,
        ):
            headers = await _register_and_auth_headers(c1, "race-doc@example.com")
            col_id = (
                await c1.post("/api/v1/collections", headers=headers, json={"name": "Race"})
            ).json()["id"]
            doc_id = (
                await c1.post(
                    "/api/v1/documents",
                    headers=headers,
                    files={"file": ("race.txt", b"concurrent delete vs add", "text/plain")},
                )
            ).json()["id"]

            real_insert = collection_service._insert_membership
            entered_insert = asyncio.Event()
            delete_finished = asyncio.Event()

            async def delayed_insert(*args: Any, **kwargs: Any) -> Any:
                entered_insert.set()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(delete_finished.wait(), timeout=0.3)
                return await real_insert(*args, **kwargs)

            async def delete_after_add_starts() -> httpx.Response:
                await entered_insert.wait()
                try:
                    return await c2.delete(f"/api/v1/documents/{doc_id}", headers=headers)
                finally:
                    delete_finished.set()

            with patch.object(collection_service, "_insert_membership", side_effect=delayed_insert):
                add_resp, del_resp = await asyncio.gather(
                    c1.post(f"/api/v1/collections/{col_id}/documents/{doc_id}", headers=headers),
                    delete_after_add_starts(),
                )

            assert del_resp.status_code == 204
            assert add_resp.status_code in (204, 404)

            # A soft-deleted document MUST have zero rows in collection_documents.
            session_factory = create_session_factory(db_engine)
            async with session_factory() as session:
                links = (await session.execute(select(CollectionDocument))).scalars().all()
                assert links == []
