"""Collection CRUD and document membership business logic."""

import uuid

from sqlalchemy import and_, delete, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AppError
from app.core.pagination import decode_cursor, encode_cursor
from app.models.collection import Collection
from app.models.collection_document import CollectionDocument
from app.models.document import Document

_DUPLICATE_COLLECTION_NAME_CONSTRAINT = "uq_collections_user_name_lower"


def _constraint_name(exc: IntegrityError) -> str | None:
    diag = getattr(exc.orig, "diag", None)
    name = getattr(diag, "constraint_name", None)
    return name if isinstance(name, str) else None


async def create_collection(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    name: str,
    description: str | None,
) -> Collection:
    collection = Collection(user_id=user_id, name=name, description=description)
    session.add(collection)
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        if _constraint_name(exc) == _DUPLICATE_COLLECTION_NAME_CONSTRAINT:
            raise AppError(
                "A collection with this name already exists",
                code="collection_name_exists",
                status_code=409,
            ) from exc
        raise
    await session.refresh(collection)
    return collection


async def list_collections(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    limit: int = 20,
    cursor: str | None = None,
) -> tuple[list[Collection], str | None]:
    stmt = (
        select(Collection)
        .where(Collection.user_id == user_id)
        .order_by(Collection.created_at.desc(), Collection.id.desc())
        .limit(limit + 1)
    )
    if cursor is not None:
        cursor_created, cursor_id = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                Collection.created_at < cursor_created,
                and_(Collection.created_at == cursor_created, Collection.id < cursor_id),
            )
        )

    rows = list((await session.execute(stmt)).scalars().all())
    next_cursor: str | None = None
    if len(rows) > limit:
        rows = rows[:limit]
        last = rows[-1]
        next_cursor = encode_cursor(last.created_at, last.id)
    return rows, next_cursor


async def get_collection(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    collection_id: uuid.UUID,
) -> Collection:
    collection = (
        await session.execute(
            select(Collection).where(
                Collection.id == collection_id,
                Collection.user_id == user_id,
            )
        )
    ).scalar_one_or_none()
    if collection is None:
        raise AppError("Collection not found", code="not_found", status_code=404)
    return collection


async def update_collection(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    collection_id: uuid.UUID,
    name: str | None,
    description: str | None,
    fields_set: set[str],
) -> Collection:
    collection = await get_collection(session, user_id=user_id, collection_id=collection_id)
    if "name" in fields_set and name is not None:
        collection.name = name
    if "description" in fields_set:
        collection.description = description
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        if _constraint_name(exc) == _DUPLICATE_COLLECTION_NAME_CONSTRAINT:
            raise AppError(
                "A collection with this name already exists",
                code="collection_name_exists",
                status_code=409,
            ) from exc
        raise
    await session.refresh(collection)
    return collection


async def delete_collection(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    collection_id: uuid.UUID,
) -> None:
    collection = await get_collection(session, user_id=user_id, collection_id=collection_id)
    await session.delete(collection)
    await session.commit()


async def _insert_membership(
    session: AsyncSession,
    *,
    collection_id: uuid.UUID,
    document_id: uuid.UUID,
    user_id: uuid.UUID,
) -> None:
    stmt = (
        pg_insert(CollectionDocument)
        .values(collection_id=collection_id, document_id=document_id, user_id=user_id)
        .on_conflict_do_nothing(index_elements=["collection_id", "document_id"])
    )
    await session.execute(stmt)


async def add_document_to_collection(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    collection_id: uuid.UUID,
    document_id: uuid.UUID,
) -> None:
    """Link an active document to a collection under a document row lock.

    Locking the ``documents`` row ``FOR UPDATE`` serializes with
    ``delete_document`` so a soft-deleted document can never be linked into a
    collection.
    """
    await get_collection(session, user_id=user_id, collection_id=collection_id)

    doc = (
        await session.execute(
            select(Document)
            .where(Document.id == document_id, Document.user_id == user_id)
            .with_for_update()
        )
    ).scalar_one_or_none()
    if doc is None or doc.deleted_at is not None:
        raise AppError("Document not found", code="not_found", status_code=404)

    await _insert_membership(
        session,
        collection_id=collection_id,
        document_id=doc.id,
        user_id=user_id,
    )
    await session.commit()


async def remove_document_from_collection(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    collection_id: uuid.UUID,
    document_id: uuid.UUID,
) -> None:
    await get_collection(session, user_id=user_id, collection_id=collection_id)
    result = await session.execute(
        delete(CollectionDocument).where(
            CollectionDocument.collection_id == collection_id,
            CollectionDocument.document_id == document_id,
            CollectionDocument.user_id == user_id,
        )
    )
    await session.commit()
    if result.rowcount == 0:  # type: ignore[attr-defined]
        raise AppError("Document membership not found", code="not_found", status_code=404)


async def list_collection_documents(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    collection_id: uuid.UUID,
    limit: int = 20,
    cursor: str | None = None,
) -> tuple[list[Document], str | None]:
    await get_collection(session, user_id=user_id, collection_id=collection_id)

    stmt = (
        select(Document)
        .join(CollectionDocument, CollectionDocument.document_id == Document.id)
        .where(
            CollectionDocument.collection_id == collection_id,
            CollectionDocument.user_id == user_id,
            Document.deleted_at.is_(None),
        )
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
