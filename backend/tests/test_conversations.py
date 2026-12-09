"""DB, CRUD, pagination, citation-schema, and cross-user 404 tests for Phase 4.2 conversations."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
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
async def test_messages_composite_owner_fk_constraints_indexes_and_hard_delete_cascade(
    db_session: AsyncSession,
) -> None:
    # Verify required indexes exist.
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
    assert "ix_messages_conversation_created_id" in idx_names

    user_a = User(email="conv-a@example.com", password_hash="not-a-real-hash")
    user_b = User(email="conv-b@example.com", password_hash="not-a-real-hash")
    db_session.add_all([user_a, user_b])
    await db_session.flush()

    conv_a = Conversation(user_id=user_a.id, title="User A Thread")
    db_session.add(conv_a)
    await db_session.flush()

    # Composite owner FK blocks inserting User B's message into User A's conversation.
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

    # Check constraints block invalid role, status, verdict, and oversized content.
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
                    conversation_id=conv_a.id,
                    user_id=user_a.id,
                    **bad_kwargs,
                )
            )
            with pytest.raises(IntegrityError):
                await db_session.flush()

    # Valid message inserted, then hard-deleting conversation cascades immediately.
    msg = Message(
        conversation_id=conv_a.id,
        user_id=user_a.id,
        role="assistant",
        content="Grounded reply [c1]",
        status="complete",
        verdict="answerable",
        model_id="gemma-4-31b-it",
        prompt_tokens=100,
        completion_tokens=20,
        thinking_tokens=0,
        latency_ms=450,
        citations=[
            {
                "document_id": str(uuid.uuid4()),
                "document_title_snapshot": "Notes",
                "document_version": 1,
                "page_start": 2,
                "page_end": 2,
                "marker": "c1",
            }
        ],
    )
    db_session.add(msg)
    await db_session.flush()
    msg_id = msg.id

    await db_session.delete(conv_a)
    await db_session.flush()

    remaining = (
        await db_session.execute(select(Message).where(Message.id == msg_id))
    ).scalar_one_or_none()
    assert remaining is None


@pytest.mark.asyncio
async def test_conversations_crud_pagination_and_cross_user_404_isolation(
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

    async for client_a in _client_for(app):
        # Unauthenticated request -> 401.
        unauth = await client_a.get("/api/v1/conversations")
        assert unauth.status_code == 401

        reg_a = await client_a.post(
            "/api/v1/auth/register",
            json={"email": "alice-conv@example.com", "password": "StrongPassword123!"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert reg_a.status_code == 201
        user_a_id = uuid.UUID(reg_a.json()["id"])

        # Missing Origin on mutation -> 403.
        no_origin = await client_a.post("/api/v1/conversations", json={"title": "Blocked"})
        assert no_origin.status_code == 403

        # Create 3 conversations (auto-title from first_question, explicit title, default).
        c1 = await client_a.post(
            "/api/v1/conversations",
            json={"first_question": "What is the boiling point of water at sea level?"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert c1.status_code == 201
        c1_data = c1.json()
        assert c1_data["title"] == "What is the boiling point of water at sea level?"

        c2 = await client_a.post(
            "/api/v1/conversations",
            json={"title": "Second Thread"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert c2.status_code == 201
        c2_id = c2.json()["id"]

        c3 = await client_a.post(
            "/api/v1/conversations",
            json={},
            headers={"Origin": TEST_ORIGIN},
        )
        assert c3.status_code == 201
        assert c3.json()["title"] == "New conversation"

        # Rename c1 -> updated_at trigger bumps c1 to the top of GET /conversations.
        renamed = await client_a.patch(
            f"/api/v1/conversations/{c1_data['id']}",
            json={"title": "Renamed First Thread"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert renamed.status_code == 200
        assert renamed.json()["title"] == "Renamed First Thread"

        # Cursor pagination over conversations (limit=2).
        page1 = await client_a.get("/api/v1/conversations", params={"limit": 2})
        assert page1.status_code == 200
        p1_body = page1.json()
        assert len(p1_body["items"]) == 2
        assert p1_body["items"][0]["id"] == c1_data["id"]
        assert p1_body["next_cursor"] is not None

        page2 = await client_a.get(
            "/api/v1/conversations",
            params={"limit": 2, "cursor": p1_body["next_cursor"]},
        )
        assert page2.status_code == 200
        p2_body = page2.json()
        assert len(p2_body["items"]) == 1
        assert p2_body["next_cursor"] is None

        # Seed 3 messages in c1 directly (no LLM calls in 4.2) and test chronological pagination.
        doc_id = uuid.uuid4()
        t_base = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)
        async with app.state.session_factory() as session:
            session.add_all(
                [
                    Message(
                        conversation_id=uuid.UUID(c1_data["id"]),
                        user_id=user_a_id,
                        role="user",
                        content="First question",
                        status="complete",
                        created_at=t_base,
                    ),
                    Message(
                        conversation_id=uuid.UUID(c1_data["id"]),
                        user_id=user_a_id,
                        role="assistant",
                        content="First answer [c1]",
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
                        created_at=t_base + timedelta(seconds=1),
                    ),
                    Message(
                        conversation_id=uuid.UUID(c1_data["id"]),
                        user_id=user_a_id,
                        role="assistant",
                        content="Refused follow-up",
                        status="refused",
                        verdict="unanswerable",
                        created_at=t_base + timedelta(seconds=2),
                    ),
                ]
            )
            await session.commit()

        m_page1 = await client_a.get(
            f"/api/v1/conversations/{c1_data['id']}/messages",
            params={"limit": 2},
        )
        assert m_page1.status_code == 200
        mp1 = m_page1.json()
        assert len(mp1["items"]) == 2
        assert mp1["items"][0]["role"] == "user"
        assert mp1["items"][1]["citations"][0]["document_id"] == str(doc_id)
        assert mp1["next_cursor"] is not None

        m_page2 = await client_a.get(
            f"/api/v1/conversations/{c1_data['id']}/messages",
            params={"limit": 2, "cursor": mp1["next_cursor"]},
        )
        assert m_page2.status_code == 200
        mp2 = m_page2.json()
        assert len(mp2["items"]) == 1
        assert mp2["items"][0]["status"] == "refused"
        assert mp2["next_cursor"] is None

        # Cross-user isolation: User B gets 404 (NOT 403) on every route for User A's thread.
        async for client_b in _client_for(app, start_lifespan=False):
            reg_b = await client_b.post(
                "/api/v1/auth/register",
                json={"email": "bob-conv@example.com", "password": "StrongPassword123!"},
                headers={"Origin": TEST_ORIGIN},
            )
            assert reg_b.status_code == 201

            assert (await client_b.get(f"/api/v1/conversations/{c1_data['id']}")).status_code == 404
            assert (
                await client_b.patch(
                    f"/api/v1/conversations/{c1_data['id']}",
                    json={"title": "Hijack"},
                    headers={"Origin": TEST_ORIGIN},
                )
            ).status_code == 404
            assert (
                await client_b.delete(
                    f"/api/v1/conversations/{c1_data['id']}",
                    headers={"Origin": TEST_ORIGIN},
                )
            ).status_code == 404
            assert (
                await client_b.get(f"/api/v1/conversations/{c1_data['id']}/messages")
            ).status_code == 404

        # User A hard-deletes c1 -> 204 and cascades all messages immediately.
        deleted = await client_a.delete(
            f"/api/v1/conversations/{c1_data['id']}",
            headers={"Origin": TEST_ORIGIN},
        )
        assert deleted.status_code == 204
        assert (await client_a.get(f"/api/v1/conversations/{c1_data['id']}")).status_code == 404

        async with app.state.session_factory() as session:
            leftover = (
                (
                    await session.execute(
                        select(Message).where(Message.conversation_id == uuid.UUID(c1_data["id"]))
                    )
                )
                .scalars()
                .all()
            )
            assert leftover == []

        # c2 is still intact.
        assert (await client_a.get(f"/api/v1/conversations/{c2_id}")).status_code == 200
