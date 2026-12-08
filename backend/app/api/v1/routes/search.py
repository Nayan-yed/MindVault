"""Search HTTP route (``POST /api/v1/search``)."""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.vector_store import VectorStore
from app.api.v1.deps import get_current_user
from app.core.config import Settings
from app.db.session import get_db_session
from app.ingestion.embeddings import Embedder
from app.models.user import User
from app.schemas.search import SearchRequest, SearchResponse
from app.services.search_service import execute_search

router = APIRouter(prefix="/search", tags=["search"])


@router.post("", response_model=SearchResponse)
async def search_documents(
    payload: SearchRequest,
    request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> SearchResponse:
    """Search the authenticated user's active document chunks (vector or keyword mode).

    Note: ``score`` is cosine similarity in ``vector`` mode and PostgreSQL
    ``ts_rank_cd`` in ``keyword`` mode — scores are not comparable across modes.
    """
    settings: Settings = request.app.state.settings
    vector_store: VectorStore = request.app.state.vector_store
    embed_semaphore: asyncio.Semaphore = request.app.state.query_embed_semaphore
    embedder: Embedder | None = getattr(request.app.state, "query_embedder", None)

    return await execute_search(
        session,
        settings=settings,
        vector_store=vector_store,
        embed_semaphore=embed_semaphore,
        user_id=current_user.id,
        payload=payload,
        embedder=embedder,
    )
