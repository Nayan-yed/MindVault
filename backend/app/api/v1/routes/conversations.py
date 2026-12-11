"""Conversation CRUD, message listing, and grounded answering HTTP routes."""

import asyncio
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.adapters.llm import LLMProvider, RateLimitPacer
from app.adapters.vector_store import PgVectorStore
from app.agent.graph import BoundedInMemorySaver, answer_in_conversation_agent
from app.agent.metrics import AgentMetrics
from app.api.v1.deps import get_current_user, get_current_user_detached
from app.core.config import Settings
from app.db.session import get_db_session
from app.models.user import User
from app.schemas.conversation import (
    ConversationCreateRequest,
    ConversationListResponse,
    ConversationResponse,
    ConversationUpdateRequest,
    MessageCreateRequest,
    MessageExchangeResponse,
    MessageListResponse,
)
from app.services.conversation_service import (
    create_conversation,
    delete_conversation,
    get_conversation,
    list_conversations,
    list_messages,
    update_conversation,
)
from app.services.rag_service import answer_in_conversation, hydrate_message_responses

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.post("", response_model=ConversationResponse, status_code=status.HTTP_201_CREATED)
async def create(
    payload: ConversationCreateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ConversationResponse:
    conv = await create_conversation(
        session,
        user_id=current_user.id,
        title=payload.title,
        first_question=payload.first_question,
    )
    return ConversationResponse.model_validate(conv)


@router.get("", response_model=ConversationListResponse)
async def list_user_conversations(
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    cursor: Annotated[str | None, Query()] = None,
) -> ConversationListResponse:
    rows, next_cursor = await list_conversations(
        session,
        user_id=current_user.id,
        limit=limit,
        cursor=cursor,
    )
    return ConversationListResponse(
        items=[ConversationResponse.model_validate(r) for r in rows],
        next_cursor=next_cursor,
    )


@router.get("/{conversation_id}", response_model=ConversationResponse)
async def read_conversation(
    conversation_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ConversationResponse:
    conv = await get_conversation(
        session,
        user_id=current_user.id,
        conversation_id=conversation_id,
    )
    return ConversationResponse.model_validate(conv)


@router.patch("/{conversation_id}", response_model=ConversationResponse)
async def rename_conversation(
    conversation_id: uuid.UUID,
    payload: ConversationUpdateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ConversationResponse:
    conv = await update_conversation(
        session,
        user_id=current_user.id,
        conversation_id=conversation_id,
        title=payload.title,
    )
    return ConversationResponse.model_validate(conv)


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_conversation(
    conversation_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> Response:
    await delete_conversation(
        session,
        user_id=current_user.id,
        conversation_id=conversation_id,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{conversation_id}/messages", response_model=MessageListResponse)
async def list_conversation_messages(
    conversation_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    cursor: Annotated[str | None, Query()] = None,
) -> MessageListResponse:
    rows, next_cursor = await list_messages(
        session,
        user_id=current_user.id,
        conversation_id=conversation_id,
        limit=limit,
        cursor=cursor,
    )
    items = await hydrate_message_responses(session, user_id=current_user.id, messages=rows)
    return MessageListResponse(
        items=items,
        next_cursor=next_cursor,
    )


@router.post(
    "/{conversation_id}/messages",
    response_model=MessageExchangeResponse,
    status_code=status.HTTP_201_CREATED,
)
async def post_conversation_message(
    conversation_id: uuid.UUID,
    payload: MessageCreateRequest,
    request: Request,
    current_user: Annotated[User, Depends(get_current_user_detached)],
) -> MessageExchangeResponse:
    settings: Settings = request.app.state.settings
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    vector_store: PgVectorStore = request.app.state.vector_store
    embed_semaphore: asyncio.Semaphore = request.app.state.query_embed_semaphore
    injected_provider: LLMProvider | None = getattr(request.app.state, "llm_provider", None)
    pacer: RateLimitPacer = request.app.state.llm_pacer

    if payload.mode == "agent":
        checkpointer: BoundedInMemorySaver | None = getattr(
            request.app.state, "agent_checkpointer", None
        )
        metrics: AgentMetrics | None = getattr(request.app.state, "agent_metrics", None)
        user_msg, assistant_msg = await answer_in_conversation_agent(
            session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=embed_semaphore,
            provider=injected_provider,
            pacer=pacer,
            checkpointer=checkpointer,
            metrics=metrics,
            user=current_user,
            conversation_id=conversation_id,
            content=payload.content,
            filters=payload.filters,
        )
    else:
        user_msg, assistant_msg = await answer_in_conversation(
            session_factory,
            settings=settings,
            vector_store=vector_store,
            embed_semaphore=embed_semaphore,
            provider=injected_provider,
            pacer=pacer,
            user=current_user,
            conversation_id=conversation_id,
            content=payload.content,
            filters=payload.filters,
        )
    return MessageExchangeResponse(
        user_message=user_msg,
        assistant_message=assistant_msg,
    )
