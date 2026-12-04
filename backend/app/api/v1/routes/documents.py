"""Document HTTP routes (thin layer delegating to document_service).

NOTE on upload auth ordering: ``POST /api/v1/documents`` intentionally avoids
declaring ``UploadFile`` as a route parameter. Instead, ``Depends(get_current_user)``
runs first, and ``await request.form()`` is only called inside the handler body
after authentication succeeds — so unauthenticated uploads are rejected with
``401`` before Starlette ever parses or spools the multipart body.
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import UploadFile

from app.adapters.storage import FileStorage
from app.api.v1.deps import get_current_user
from app.core.config import Settings
from app.core.errors import AppError
from app.db.session import get_db_session
from app.models.user import User
from app.schemas.document import DocumentListResponse, DocumentRenameRequest, DocumentResponse
from app.services.document_service import (
    build_content_disposition,
    delete_document,
    get_document,
    list_documents,
    rename_document,
    upload_document,
)

router = APIRouter(prefix="/documents", tags=["documents"])


def _get_storage(request: Request) -> FileStorage:
    storage: FileStorage = request.app.state.storage
    return storage


@router.post("", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload(
    request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> DocumentResponse:
    settings: Settings = request.app.state.settings
    storage = _get_storage(request)

    # Only parse multipart AFTER get_current_user has succeeded.
    form = await request.form()
    raw_file = form.get("file")
    if not isinstance(raw_file, UploadFile):
        raise AppError("Missing multipart 'file' field", code="missing_file", status_code=422)

    raw_title = form.get("title")
    title = raw_title if isinstance(raw_title, str) else None

    try:
        doc = await upload_document(
            session,
            storage,
            settings,
            user_id=current_user.id,
            upload=raw_file,
            title=title,
        )
    finally:
        await raw_file.close()

    return DocumentResponse.model_validate(doc)


@router.get("", response_model=DocumentListResponse)
async def list_user_documents(
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    cursor: Annotated[str | None, Query()] = None,
) -> DocumentListResponse:
    rows, next_cursor = await list_documents(
        session,
        user_id=current_user.id,
        limit=limit,
        cursor=cursor,
    )
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(r) for r in rows],
        next_cursor=next_cursor,
    )


@router.get("/{document_id}", response_model=DocumentResponse)
async def read_document(
    document_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> DocumentResponse:
    doc = await get_document(session, user_id=current_user.id, document_id=document_id)
    return DocumentResponse.model_validate(doc)


@router.patch("/{document_id}", response_model=DocumentResponse)
async def patch_document(
    document_id: uuid.UUID,
    payload: DocumentRenameRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> DocumentResponse:
    doc = await rename_document(
        session,
        user_id=current_user.id,
        document_id=document_id,
        title=payload.title,
    )
    return DocumentResponse.model_validate(doc)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_document(
    document_id: uuid.UUID,
    request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> Response:
    await delete_document(
        session,
        _get_storage(request),
        user_id=current_user.id,
        document_id=document_id,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{document_id}/download")
async def download_document(
    document_id: uuid.UUID,
    request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> StreamingResponse:
    storage = _get_storage(request)
    doc = await get_document(session, user_id=current_user.id, document_id=document_id)
    if not await storage.exists(doc.storage_key):
        raise AppError("Document file not found", code="not_found", status_code=404)

    headers = {
        "Content-Disposition": build_content_disposition(doc.original_filename),
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "sandbox",
        "Cache-Control": "private, no-store",
        "Content-Length": str(doc.size_bytes),
    }
    return StreamingResponse(
        storage.open_chunks(doc.storage_key),
        media_type=doc.mime_type,
        headers=headers,
    )
