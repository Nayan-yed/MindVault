"""Document upload, CRUD, soft-delete, and download business logic.

Orphan-file note:
* Every normal exception — validation error, duplicate SHA-256 ``409``,
  non-duplicate DB error, client disconnect, and ``asyncio.CancelledError`` —
  cleans up both the temporary file and any promoted final file before
  re-raising.
* An abrupt process crash (e.g. ``SIGKILL`` or OOM kill) between promoting a
  file to storage and committing the DB transaction (or between DB soft-delete
  and ``storage.delete``) can still leave an unreferenced blob on disk; a
  scheduled sweep job in Phase 2 will reclaim orphaned blobs.
"""

import asyncio
import hashlib
import logging
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

from sqlalchemy import and_, delete, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import UploadFile

from app.adapters.storage import FileStorage, generate_storage_key
from app.core.config import Settings
from app.core.errors import AppError
from app.core.file_validation import StreamingFileValidator, resolve_allowed_format
from app.core.pagination import decode_cursor, encode_cursor
from app.models.collection_document import CollectionDocument
from app.models.document import Document
from app.models.ingestion_job import IngestionJob

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 65_536
_DUPLICATE_SHA_CONSTRAINT = "uq_documents_user_sha256_active"
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


def _constraint_name(exc: IntegrityError) -> str | None:
    diag = getattr(exc.orig, "diag", None)
    name = getattr(diag, "constraint_name", None)
    return name if isinstance(name, str) else None


def _sanitize_original_filename(raw_name: str | None) -> str:
    # Strip any client directory components and control characters.
    base = Path((raw_name or "").replace("\\", "/")).name.strip()
    base = re.sub(r"[\x00-\x1f\x7f]+", "", base)
    if not base or base in (".", ".."):
        raise AppError("Filename is required", code="invalid_filename", status_code=422)
    return base[:255]


def build_content_disposition(filename: str) -> str:
    """Return a safe ``attachment`` Content-Disposition header (ASCII fallback + RFC 5987)."""
    cleaned = _SAFE_FILENAME_RE.sub("_", filename).strip(" .") or "download"
    quoted_utf8 = quote(filename, safe="")
    return f"attachment; filename=\"{cleaned}\"; filename*=UTF-8''{quoted_utf8}"


async def upload_document(
    session: AsyncSession,
    storage: FileStorage,
    settings: Settings,
    *,
    user_id: uuid.UUID,
    upload: UploadFile,
    title: str | None = None,
) -> Document:
    original_filename = _sanitize_original_filename(upload.filename)
    fmt = resolve_allowed_format(original_filename)
    clean_title = (title.strip() if title else "") or Path(original_filename).stem or "Untitled"
    clean_title = clean_title[:255]

    temp_path = storage.make_temp_path()
    promoted_key: str | None = None
    hasher = hashlib.sha256()
    validator = StreamingFileValidator(fmt)
    size_bytes = 0

    try:
        # Stream chunks to a temp file while hashing, validating UTF-8/magic bytes,
        # and enforcing the exact max_upload_bytes cap.
        file_obj = await asyncio.to_thread(temp_path.open, "wb")
        try:
            while True:
                chunk = await upload.read(_CHUNK_SIZE)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > settings.max_upload_bytes:
                    raise AppError(
                        f"File exceeds maximum size of {settings.max_upload_bytes} bytes",
                        code="payload_too_large",
                        status_code=413,
                    )
                validator.feed(chunk)
                hasher.update(chunk)
                await asyncio.to_thread(file_obj.write, chunk)
        finally:
            await asyncio.to_thread(file_obj.close)

        if size_bytes == 0:
            raise AppError("Uploaded file is empty", code="empty_file", status_code=422)

        await asyncio.to_thread(validator.finalize, temp_path)

        sha256_hex = hasher.hexdigest()
        storage_key = generate_storage_key(user_id, fmt.canonical_extension)
        await storage.promote_temp_file(temp_path, storage_key)
        promoted_key = storage_key

        doc = Document(
            user_id=user_id,
            title=clean_title,
            original_filename=original_filename,
            storage_key=storage_key,
            mime_type=fmt.mime_type,
            size_bytes=size_bytes,
            sha256=sha256_hex,
            source_type="file",
            status="uploaded",
        )
        session.add(doc)
        try:
            await session.commit()
        except IntegrityError as exc:
            await session.rollback()
            if _constraint_name(exc) == _DUPLICATE_SHA_CONSTRAINT:
                existing_id = (
                    await session.execute(
                        select(Document.id).where(
                            Document.user_id == user_id,
                            Document.sha256 == sha256_hex,
                            Document.deleted_at.is_(None),
                        )
                    )
                ).scalar_one_or_none()
                raise AppError(
                    "A document with identical content already exists",
                    code="duplicate_document",
                    status_code=409,
                    details=(
                        {"existing_document_id": str(existing_id)}
                        if existing_id is not None
                        else None
                    ),
                ) from exc
            raise

        await session.refresh(doc)
        return doc

    except BaseException:
        # Clean up both temp and promoted files on every failure path, including
        # non-duplicate DB errors, client disconnect, and asyncio.CancelledError.
        if promoted_key is not None:
            try:
                await asyncio.shield(storage.delete(promoted_key))
            except Exception:
                logger.warning(
                    "Failed to clean up promoted file after upload error",
                    extra={"storage_key": promoted_key},
                )
        try:
            await asyncio.shield(storage.delete_path(temp_path))
        except Exception:
            logger.warning(
                "Failed to clean up temp file after upload error",
                extra={"temp_path": str(temp_path)},
            )
        raise


async def list_documents(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    limit: int = 20,
    cursor: str | None = None,
) -> tuple[list[Document], str | None]:
    stmt = (
        select(Document)
        .where(Document.user_id == user_id, Document.deleted_at.is_(None))
        .order_by(Document.created_at.desc(), Document.id.desc())
        .limit(limit + 1)
    )
    if cursor is not None:
        cursor_created, cursor_id = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                Document.created_at < cursor_created,
                and_(Document.created_at == cursor_created, Document.id < cursor_id),
            )
        )

    rows = list((await session.execute(stmt)).scalars().all())
    next_cursor: str | None = None
    if len(rows) > limit:
        rows = rows[:limit]
        last = rows[-1]
        next_cursor = encode_cursor(last.created_at, last.id)
    return rows, next_cursor


async def get_document(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    document_id: uuid.UUID,
) -> Document:
    doc = (
        await session.execute(
            select(Document).where(
                Document.id == document_id,
                Document.user_id == user_id,
                Document.deleted_at.is_(None),
            )
        )
    ).scalar_one_or_none()
    if doc is None:
        raise AppError("Document not found", code="not_found", status_code=404)
    return doc


async def rename_document(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    document_id: uuid.UUID,
    title: str,
) -> Document:
    doc = await get_document(session, user_id=user_id, document_id=document_id)
    doc.title = title
    await session.commit()
    await session.refresh(doc)
    return doc


async def delete_document(
    session: AsyncSession,
    storage: FileStorage,
    *,
    user_id: uuid.UUID,
    document_id: uuid.UUID,
) -> None:
    """Soft-delete document (DB-first, storage-second) under a document row lock.

    Locking the ``documents`` row ``FOR UPDATE`` serializes with
    ``add_document_to_collection``, preventing a concurrent add from linking a
    soft-deleted document into a collection.
    """
    doc = (
        await session.execute(
            select(Document)
            .where(Document.id == document_id, Document.user_id == user_id)
            .with_for_update()
        )
    ).scalar_one_or_none()
    if doc is None or doc.deleted_at is not None:
        raise AppError("Document not found", code="not_found", status_code=404)

    storage_key = doc.storage_key
    now = datetime.now(UTC)
    doc.deleted_at = now
    await session.execute(
        delete(CollectionDocument).where(CollectionDocument.document_id == doc.id)
    )
    await session.execute(
        update(IngestionJob)
        .where(IngestionJob.document_id == doc.id, IngestionJob.status == "queued")
        .values(status="cancelled", finished_at=now)
    )
    await session.commit()

    # Delete physical blob after DB commit: if storage fails, the document is
    # already hidden (404) and the orphan blob is logged for Phase 2 sweep.
    try:
        await storage.delete(storage_key)
    except Exception as exc:
        logger.warning(
            "Storage delete failed after document soft-delete; blob queued for sweep",
            extra={"document_id": str(doc.id), "storage_key": storage_key, "error": repr(exc)},
        )
