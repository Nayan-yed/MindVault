"""Pydantic schemas for conversations and messages (Phase 4.2)."""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.conversation import MAX_CONVERSATION_TITLE_LENGTH
from app.models.message import MAX_MESSAGE_CONTENT_LENGTH
from app.schemas.search import SearchFilters

MessageRole = Literal["user", "assistant"]
MessageStatus = Literal["complete", "failed", "truncated", "refused", "streaming"]
MessageVerdict = Literal["answerable", "unanswerable", "malformed"]
CitationSourceStatus = Literal["active", "updated", "removed"]
AnswerMode = Literal["rag", "agent"]
MAX_USER_QUESTION_CHARS = 2_000


class MessageCitation(BaseModel):
    """Document-level citation stored in ``messages.citations`` (never ``chunk_id``)."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID
    document_title_snapshot: str = Field(min_length=1, max_length=500)
    document_version: int | None = Field(default=None, ge=1)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    marker: str = Field(min_length=1, max_length=32)
    source_status: CitationSourceStatus = "active"


class ConversationCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, max_length=MAX_CONVERSATION_TITLE_LENGTH)
    first_question: str | None = Field(default=None, max_length=MAX_MESSAGE_CONTENT_LENGTH)

    @field_validator("title")
    @classmethod
    def _normalize_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = " ".join(value.split())
        if not stripped:
            raise ValueError("title must not be blank")
        return stripped


class ConversationUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=MAX_CONVERSATION_TITLE_LENGTH)

    @field_validator("title")
    @classmethod
    def _normalize_title(cls, value: str) -> str:
        stripped = " ".join(value.split())
        if not stripped:
            raise ValueError("title must not be blank")
        return stripped


class ConversationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    items: list[ConversationResponse]
    next_cursor: str | None


class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    seq: int
    conversation_id: uuid.UUID
    role: MessageRole
    content: str
    status: MessageStatus
    verdict: MessageVerdict | None
    model_id: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    thinking_tokens: int | None
    latency_ms: int | None
    citations: list[MessageCitation]
    created_at: datetime


class MessageListResponse(BaseModel):
    items: list[MessageResponse]
    next_cursor: str | None


class MessageCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=MAX_USER_QUESTION_CHARS)
    filters: SearchFilters | None = None
    mode: AnswerMode = "rag"

    @field_validator("content")
    @classmethod
    def _strip_content(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("content must not be blank")
        return stripped


class MessageExchangeResponse(BaseModel):
    user_message: MessageResponse
    assistant_message: MessageResponse
