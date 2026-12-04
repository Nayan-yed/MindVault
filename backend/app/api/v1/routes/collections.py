"""Collection CRUD and document membership HTTP routes."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.deps import get_current_user
from app.db.session import get_db_session
from app.models.user import User
from app.schemas.collection import (
    CollectionCreateRequest,
    CollectionListResponse,
    CollectionResponse,
    CollectionUpdateRequest,
)
from app.schemas.document import DocumentListResponse, DocumentResponse
from app.services.collection_service import (
    add_document_to_collection,
    create_collection,
    delete_collection,
    get_collection,
    list_collection_documents,
    list_collections,
    remove_document_from_collection,
    update_collection,
)

router = APIRouter(prefix="/collections", tags=["collections"])


@router.post("", response_model=CollectionResponse, status_code=status.HTTP_201_CREATED)
async def create(
    payload: CollectionCreateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> CollectionResponse:
    col = await create_collection(
        session,
        user_id=current_user.id,
        name=payload.name,
        description=payload.description,
    )
    return CollectionResponse.model_validate(col)


@router.get("", response_model=CollectionListResponse)
async def list_user_collections(
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    cursor: Annotated[str | None, Query()] = None,
) -> CollectionListResponse:
    rows, next_cursor = await list_collections(
        session,
        user_id=current_user.id,
        limit=limit,
        cursor=cursor,
    )
    return CollectionListResponse(
        items=[CollectionResponse.model_validate(r) for r in rows],
        next_cursor=next_cursor,
    )


@router.get("/{collection_id}", response_model=CollectionResponse)
async def read_collection(
    collection_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> CollectionResponse:
    col = await get_collection(session, user_id=current_user.id, collection_id=collection_id)
    return CollectionResponse.model_validate(col)


@router.patch("/{collection_id}", response_model=CollectionResponse)
async def patch_collection(
    collection_id: uuid.UUID,
    payload: CollectionUpdateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> CollectionResponse:
    col = await update_collection(
        session,
        user_id=current_user.id,
        collection_id=collection_id,
        name=payload.name,
        description=payload.description,
        fields_set=payload.model_fields_set,
    )
    return CollectionResponse.model_validate(col)


@router.delete("/{collection_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_collection(
    collection_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> Response:
    await delete_collection(session, user_id=current_user.id, collection_id=collection_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{collection_id}/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def add_document(
    collection_id: uuid.UUID,
    document_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> Response:
    await add_document_to_collection(
        session,
        user_id=current_user.id,
        collection_id=collection_id,
        document_id=document_id,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/{collection_id}/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_document_membership(
    collection_id: uuid.UUID,
    document_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> Response:
    await remove_document_from_collection(
        session,
        user_id=current_user.id,
        collection_id=collection_id,
        document_id=document_id,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{collection_id}/documents", response_model=DocumentListResponse)
async def list_documents_in_collection(
    collection_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    cursor: Annotated[str | None, Query()] = None,
) -> DocumentListResponse:
    rows, next_cursor = await list_collection_documents(
        session,
        user_id=current_user.id,
        collection_id=collection_id,
        limit=limit,
        cursor=cursor,
    )
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(r) for r in rows],
        next_cursor=next_cursor,
    )
