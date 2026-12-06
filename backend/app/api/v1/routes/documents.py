"""Document HTTP routes (thin layer delegating to document_service).

NOTE on upload auth ordering: ``POST /api/v1/documents`` intentionally avoids
declaring ``UploadFile`` as a route parameter. Instead, ``Depends(get_current_user)``
runs first, and ``await request.form()`` is only called inside the handler body
after authentication succeeds — so unauthenticated uploads are rejected with
``401`` before Starlette ever parses or spools the multipart body.
"""

import asyncio
import logging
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
from app.schemas.ingestion import (
    ChunkListResponse,
    ChunkResponse,
    IngestionJobListResponse,
    IngestionJobResponse,
)
from app.services.document_service import (
    build_content_disposition,
    delete_document,
    get_document,
    list_documents,
    rename_document,
    upload_document,
)
from app.services.ingestion_service import (
    JobDispatcher,
    create_ingestion_job,
    list_document_chunks,
    list_document_jobs,
    record_job_dispatched,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


def _get_storage(request: Request) -> FileStorage:
    storage: FileStorage = request.app.state.storage
    return storage


def _get_dispatcher(request: Request) -> JobDispatcher:
    dispatcher: JobDispatcher = request.app.state.dispatcher
    return dispatcher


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

    # Commit the ingestion job before dispatching to Celery; if dispatch fails
    # (e.g., temporary broker outage), the committed queued job will be picked
    # up by the periodic reaper without losing the upload.
    job = await create_ingestion_job(
        session,
        document_id=doc.id,
        user_id=current_user.id,
        max_attempts=settings.ingestion_max_attempts,
    )
    dispatcher = _get_dispatcher(request)
    try:
        task_id = await asyncio.to_thread(dispatcher.dispatch_ingestion, job.id)
        await record_job_dispatched(session, job_id=job.id, celery_task_id=task_id)
    except Exception as exc:
        logger.warning(
            "Failed to dispatch ingestion job after upload; reaper will recover it",
            extra={"document_id": str(doc.id), "job_id": str(job.id), "error": repr(exc)},
        )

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


@router.get("/{document_id}/jobs", response_model=IngestionJobListResponse)
async def list_jobs_for_document(
    document_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> IngestionJobListResponse:
    jobs = await list_document_jobs(
        session,
        user_id=current_user.id,
        document_id=document_id,
        limit=limit,
    )
    return IngestionJobListResponse(items=[IngestionJobResponse.model_validate(j) for j in jobs])


@router.get("/{document_id}/chunks", response_model=ChunkListResponse)
async def list_chunks_for_document(
    document_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ChunkListResponse:
    chunks, total, active_version, job = await list_document_chunks(
        session,
        user_id=current_user.id,
        document_id=document_id,
        limit=limit,
        offset=offset,
    )
    return ChunkListResponse(
        items=[ChunkResponse.model_validate(c) for c in chunks],
        total=total,
        active_version=active_version,
        extractor_name=job.extractor_name if job is not None else None,
        extractor_version=job.extractor_version if job is not None else None,
        cleaner_version=job.cleaner_version if job is not None else None,
    )
