"""Conversation & message CRUD business logic (Phase 4.2 — no LLM calls)."""

import base64
import json
import re
import uuid

from sqlalchemy import and_, delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AppError
from app.core.pagination import decode_cursor, encode_cursor
from app.models.conversation import (
    DEFAULT_CONVERSATION_TITLE,
    MAX_CONVERSATION_TITLE_LENGTH,
    Conversation,
)
from app.models.message import Message

_WS_RE = re.compile(r"\s+")
_AUTO_TITLE_MAX_LEN = 80


def derive_conversation_title(first_question: str, *, max_len: int = _AUTO_TITLE_MAX_LEN) -> str:
    """Derive a conversation title by truncating the first question (no LLM call)."""
    cleaned = _WS_RE.sub(" ", first_question).strip()
    if not cleaned:
        return DEFAULT_CONVERSATION_TITLE
    effective_max = min(max_len, MAX_CONVERSATION_TITLE_LENGTH)
    if len(cleaned) <= effective_max:
        return cleaned
    return cleaned[: effective_max - 1].rstrip() + "…"


async def create_conversation(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    title: str | None = None,
    first_question: str | None = None,
) -> Conversation:
    resolved_title = (
        title
        if title is not None
        else (
            derive_conversation_title(first_question)
            if first_question is not None
            else DEFAULT_CONVERSATION_TITLE
        )
    )
    conv = Conversation(user_id=user_id, title=resolved_title)
    session.add(conv)
    await session.commit()
    await session.refresh(conv)
    return conv


async def list_conversations(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    limit: int = 20,
    cursor: str | None = None,
) -> tuple[list[Conversation], str | None]:
    stmt = (
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        .limit(limit + 1)
    )
    if cursor is not None:
        cursor_updated, cursor_id = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                Conversation.updated_at < cursor_updated,
                and_(Conversation.updated_at == cursor_updated, Conversation.id < cursor_id),
            )
        )

    rows = list((await session.execute(stmt)).scalars().all())
    next_cursor: str | None = None
    if len(rows) > limit:
        rows = rows[:limit]
        last = rows[-1]
        next_cursor = encode_cursor(last.updated_at, last.id)
    return rows, next_cursor


async def get_conversation(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
) -> Conversation:
    conv = (
        await session.execute(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
            )
        )
    ).scalar_one_or_none()
    if conv is None:
        raise AppError(
            "Conversation not found",
            code="conversation_not_found",
            status_code=404,
        )
    return conv


async def update_conversation(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    title: str,
) -> Conversation:
    conv = await get_conversation(session, user_id=user_id, conversation_id=conversation_id)
    conv.title = title
    await session.commit()
    await session.refresh(conv)
    return conv


async def delete_conversation(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
) -> None:
    """Hard-delete a conversation; ``ON DELETE CASCADE`` immediately removes its messages."""
    res = await session.execute(
        delete(Conversation)
        .where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
        .returning(Conversation.id)
    )
    if res.scalar_one_or_none() is None:
        raise AppError(
            "Conversation not found",
            code="conversation_not_found",
            status_code=404,
        )
    await session.commit()


def _encode_seq_cursor(seq: int) -> str:
    raw = json.dumps({"s": seq}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_seq_cursor(cursor: str) -> int:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
        seq = data["s"]
        if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1:
            raise ValueError("invalid seq")
        return seq
    except Exception as exc:
        raise AppError("Invalid pagination cursor", code="invalid_cursor", status_code=400) from exc


async def list_messages(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    limit: int = 50,
    cursor: str | None = None,
) -> tuple[list[Message], str | None]:
    # Enforce owner-scoped 404 before listing messages.
    await get_conversation(session, user_id=user_id, conversation_id=conversation_id)

    stmt = (
        select(Message)
        .where(
            Message.conversation_id == conversation_id,
            Message.user_id == user_id,
        )
        .order_by(Message.seq.asc())
        .limit(limit + 1)
    )
    if cursor is not None:
        cursor_seq = _decode_seq_cursor(cursor)
        stmt = stmt.where(Message.seq > cursor_seq)

    rows = list((await session.execute(stmt)).scalars().all())
    next_cursor: str | None = None
    if len(rows) > limit:
        rows = rows[:limit]
        next_cursor = _encode_seq_cursor(rows[-1].seq)
    return rows, next_cursor
