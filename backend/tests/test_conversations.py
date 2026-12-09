"""Focused DB, CRUD, pagination, ordering, and cross-user 404 tests for Phase 4.2."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.main import create_app
from app.models.conversation import Conversation
from app.models.message import MAX_MESSAGE_CONTENT_LENGTH, Message
from app.models.user import User
from app.schemas.conversation import MessageCitation
from app.services.conversation_service import derive_conversation_title
from tests.conftest import TEST_ORIGIN, make_settings


async def _client_for(
    app: FastAPI, *, start_lifespan: bool = True
) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    if start_lifespan:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport, base_url="http://testserver") as client,
        ):
            yield client
    else:
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client


async def _register(client: httpx.AsyncClient, email: str) -> uuid.UUID:
    resp = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPassword123!"},
        headers={"Origin": TEST_ORIGIN},
    )
    assert resp.status_code == 201
    return uuid.UUID(resp.json()["id"])


def test_derive_conversation_title_truncation_no_llm() -> None:
    assert derive_conversation_title("   ") == "New conversation"
    assert derive_conversation_title("What is   pgvector?\n") == "What is pgvector?"
    long_q = "How does MindVault handle " + ("very long questions " * 10)
    derived = derive_conversation_title(long_q)
    assert len(derived) <= 80
    assert derived.endswith("…")


def test_message_citation_forbids_chunk_id() -> None:
    doc_id = uuid.uuid4()
    valid = MessageCitation(
        document_id=doc_id,
        document_title_snapshot="System Design Guide",
        document_version=1,
        page_start=4,
        page_end=5,
        marker="c1",
    )
    assert valid.document_id == doc_id

    with pytest.raises(ValidationError, match="chunk_id"):
        MessageCitation.model_validate(
            {
                "document_id": str(doc_id),
                "document_title_snapshot": "System Design Guide",
                "marker": "c1",
                "chunk_id": str(uuid.uuid4()),
            }
        )


@pytest.mark.asyncio
async def test_conversations_and_messages_indexes_exist(db_session: AsyncSession) -> None:
    idx_names = set(
        (
            await db_session.execute(
                text(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE tablename IN ('conversations', 'messages')"
                )
            )
        )
        .scalars()
        .all()
    )
    assert "ix_conversations_user_updated_id" in idx_names
    assert "ix_messages_conversation_seq" in idx_names


@pytest.mark.asyncio
async def test_messages_composite_owner_fk_rejects_cross_owner(db_session: AsyncSession) -> None:
    user_a = User(email="fk-a@example.com", password_hash="not-a-real-hash")
    user_b = User(email="fk-b@example.com", password_hash="not-a-real-hash")
    db_session.add_all([user_a, user_b])
    await db_session.flush()

    conv_a = Conversation(user_id=user_a.id, title="User A Thread")
    db_session.add(conv_a)
    await db_session.flush()

    async with db_session.begin_nested():
        db_session.add(
            Message(
                conversation_id=conv_a.id,
                user_id=user_b.id,
                role="user",
                content="Cross-owner attempt",
            )
        )
        with pytest.raises(IntegrityError):
            await db_session.flush()


@pytest.mark.asyncio
async def test_messages_check_constraints_reject_invalid_values(
    db_session: AsyncSession,
) -> None:
    user = User(email="ck-user@example.com", password_hash="not-a-real-hash")
    db_session.add(user)
    await db_session.flush()

    conv = Conversation(user_id=user.id, title="Check Constraints Thread")
    db_session.add(conv)
    await db_session.flush()

    for bad_kwargs in (
        {"role": "system", "content": "ok", "status": "complete"},
        {"role": "assistant", "content": "ok", "status": "unknown_status"},
        {"role": "assistant", "content": "ok", "status": "complete", "verdict": "maybe"},
        {
            "role": "user",
            "content": "x" * (MAX_MESSAGE_CONTENT_LENGTH + 1),
            "status": "complete",
        },
    ):
        async with db_session.begin_nested():
            db_session.add(
                Message(
                    conversation_id=conv.id,
                    user_id=user.id,
                    **bad_kwargs,
                )
            )
            with pytest.raises(IntegrityError):
                await db_session.flush()


@pytest.mark.asyncio
async def test_hard_delete_conversation_cascades_messages(db_session: AsyncSession) -> None:
    user = User(email="del-user@example.com", password_hash="not-a-real-hash")
    db_session.add(user)
    await db_session.flush()

    conv = Conversation(user_id=user.id, title="Delete Me")
    db_session.add(conv)
    await db_session.flush()

    msg = Message(
        conversation_id=conv.id,
        user_id=user.id,
        role="assistant",
        content="Grounded reply [c1]",
        status="complete",
        verdict="answerable",
        model_id="gemma-4-31b-it",
        prompt_tokens=100,
        completion_tokens=20,
        thinking_tokens=0,
        latency_ms=450,
    )
    db_session.add(msg)
    await db_session.flush()
    msg_id = msg.id

    await db_session.delete(conv)
    await db_session.flush()

    remaining = (
        await db_session.execute(select(Message).where(Message.id == msg_id))
    ).scalar_one_or_none()
    assert remaining is None


@pytest.mark.asyncio
async def test_messages_same_transaction_insertion_order_via_seq(
    test_database_url: str,
    tmp_path: Path,
    clean_db: None,
) -> None:
    """Messages inserted in ONE transaction (same created_at) return in exact insertion order."""
    settings = make_settings(
        database_url=test_database_url,
        upload_dir=tmp_path / "uploads",
        llm_provider="fake",
    )
    app = create_app(settings)

    async for client in _client_for(app):
        user_id = await _register(client, "seq-user@example.com")
        c = await client.post(
            "/api/v1/conversations",
            json={"title": "Seq Ordering"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert c.status_code == 201
        conv_id = uuid.UUID(c.json()["id"])

        # Insert 3 messages in ONE transaction without touching created_at (all share now()).
        doc_id = uuid.uuid4()
        async with app.state.session_factory() as session:
            session.add(
                Message(
                    conversation_id=conv_id,
                    user_id=user_id,
                    role="user",
                    content="First message",
                    status="complete",
                )
            )
            await session.flush()
            session.add(
                Message(
                    conversation_id=conv_id,
                    user_id=user_id,
                    role="assistant",
                    content="Second message [c1]",
                    status="complete",
                    verdict="answerable",
                    model_id="fake-llm-v1",
                    prompt_tokens=50,
                    completion_tokens=10,
                    thinking_tokens=0,
                    latency_ms=12,
                    citations=[
                        {
                            "document_id": str(doc_id),
                            "document_title_snapshot": "Physics Notes",
                            "document_version": 1,
                            "page_start": 3,
                            "page_end": 3,
                            "marker": "c1",
                        }
                    ],
                )
            )
            await session.flush()
            session.add(
                Message(
                    conversation_id=conv_id,
                    user_id=user_id,
                    role="assistant",
                    content="Third message refused",
                    status="refused",
                    verdict="unanswerable",
                )
            )
            await session.commit()

        page1 = await client.get(f"/api/v1/conversations/{conv_id}/messages", params={"limit": 2})
        assert page1.status_code == 200
        p1 = page1.json()
        assert [m["content"] for m in p1["items"]] == ["First message", "Second message [c1]"]
        assert p1["items"][0]["seq"] < p1["items"][1]["seq"]
        assert p1["items"][1]["citations"][0]["document_id"] == str(doc_id)
        assert p1["next_cursor"] is not None

        page2 = await client.get(
            f"/api/v1/conversations/{conv_id}/messages",
            params={"limit": 2, "cursor": p1["next_cursor"]},
        )
        assert page2.status_code == 200
        p2 = page2.json()
        assert [m["content"] for m in p2["items"]] == ["Third message refused"]
        assert p2["items"][0]["seq"] > p1["items"][1]["seq"]
        assert p2["next_cursor"] is None


@pytest.mark.asyncio
async def test_inserting_message_bumps_conversation_updated_at_to_top(
    test_database_url: str,
    tmp_path: Path,
    clean_db: None,
) -> None:
    """Inserting a message into an older conversation bumps updated_at and moves it to the top."""
    settings = make_settings(
        database_url=test_database_url,
        upload_dir=tmp_path / "uploads",
        llm_provider="fake",
    )
    app = create_app(settings)

    async for client in _client_for(app):
        user_id = await _register(client, "bump-user@example.com")
        c_old = await client.post(
            "/api/v1/conversations",
            json={"title": "Older Thread"},
            headers={"Origin": TEST_ORIGIN},
        )
        c_new = await client.post(
            "/api/v1/conversations",
            json={"title": "Newer Thread"},
            headers={"Origin": TEST_ORIGIN},
        )
        old_id = c_old.json()["id"]
        new_id = c_new.json()["id"]

        before = (await client.get("/api/v1/conversations")).json()["items"]
        assert [item["id"] for item in before] == [new_id, old_id]

        # Insert a message into the older thread -> DB trigger bumps conversations.updated_at.
        async with app.state.session_factory() as session:
            session.add(
                Message(
                    conversation_id=uuid.UUID(old_id),
                    user_id=user_id,
                    role="user",
                    content="New message in older thread",
                    status="complete",
                )
            )
            await session.commit()

        after = (await client.get("/api/v1/conversations")).json()["items"]
        assert [item["id"] for item in after] == [old_id, new_id]


@pytest.mark.asyncio
async def test_conversations_crud_and_cursor_pagination(
    test_database_url: str,
    tmp_path: Path,
    clean_db: None,
) -> None:
    settings = make_settings(
        database_url=test_database_url,
        upload_dir=tmp_path / "uploads",
        llm_provider="fake",
    )
    app = create_app(settings)

    async for client in _client_for(app):
        await _register(client, "crud-user@example.com")

        c1 = await client.post(
            "/api/v1/conversations",
            json={"first_question": "What is the boiling point of water at sea level?"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert c1.status_code == 201
        c1_id = c1.json()["id"]
        assert c1.json()["title"] == "What is the boiling point of water at sea level?"

        c2 = await client.post(
            "/api/v1/conversations",
            json={"title": "Second Thread"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert c2.status_code == 201

        c3 = await client.post(
            "/api/v1/conversations",
            json={},
            headers={"Origin": TEST_ORIGIN},
        )
        assert c3.status_code == 201
        assert c3.json()["title"] == "New conversation"

        renamed = await client.patch(
            f"/api/v1/conversations/{c1_id}",
            json={"title": "Renamed First Thread"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert renamed.status_code == 200
        assert renamed.json()["title"] == "Renamed First Thread"

        page1 = await client.get("/api/v1/conversations", params={"limit": 2})
        assert page1.status_code == 200
        p1 = page1.json()
        assert len(p1["items"]) == 2
        assert p1["items"][0]["id"] == c1_id
        assert p1["next_cursor"] is not None

        page2 = await client.get(
            "/api/v1/conversations",
            params={"limit": 2, "cursor": p1["next_cursor"]},
        )
        assert page2.status_code == 200
        p2 = page2.json()
        assert len(p2["items"]) == 1
        assert p2["next_cursor"] is None

        deleted = await client.delete(
            f"/api/v1/conversations/{c1_id}",
            headers={"Origin": TEST_ORIGIN},
        )
        assert deleted.status_code == 204
        assert (await client.get(f"/api/v1/conversations/{c1_id}")).status_code == 404


@pytest.mark.asyncio
async def test_conversations_cross_user_404_isolation(
    test_database_url: str,
    tmp_path: Path,
    clean_db: None,
) -> None:
    """User B must receive 404 (never 403) on every route for User A's conversation."""
    settings = make_settings(
        database_url=test_database_url,
        upload_dir=tmp_path / "uploads",
        llm_provider="fake",
    )
    app = create_app(settings)

    async for client_a in _client_for(app):
        await _register(client_a, "iso-a@example.com")
        c = await client_a.post(
            "/api/v1/conversations",
            json={"title": "Alice Private Thread"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert c.status_code == 201
        conv_id = c.json()["id"]

        async for client_b in _client_for(app, start_lifespan=False):
            await _register(client_b, "iso-b@example.com")

            assert (await client_b.get(f"/api/v1/conversations/{conv_id}")).status_code == 404
            assert (
                await client_b.patch(
                    f"/api/v1/conversations/{conv_id}",
                    json={"title": "Hijack"},
                    headers={"Origin": TEST_ORIGIN},
                )
            ).status_code == 404
            assert (
                await client_b.delete(
                    f"/api/v1/conversations/{conv_id}",
                    headers={"Origin": TEST_ORIGIN},
                )
            ).status_code == 404
            assert (
                await client_b.get(f"/api/v1/conversations/{conv_id}/messages")
            ).status_code == 404


@pytest.mark.asyncio
async def test_conversations_require_auth_401_and_origin_403(
    test_database_url: str,
    tmp_path: Path,
    clean_db: None,
) -> None:
    settings = make_settings(
        database_url=test_database_url,
        upload_dir=tmp_path / "uploads",
        llm_provider="fake",
    )
    app = create_app(settings)

    async for client in _client_for(app):
        assert (await client.get("/api/v1/conversations")).status_code == 401
        await _register(client, "auth-conv@example.com")
        assert (
            await client.post("/api/v1/conversations", json={"title": "No Origin"})
        ).status_code == 403
