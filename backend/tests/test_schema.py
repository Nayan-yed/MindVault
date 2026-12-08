"""Schema, migration round-trip, trigger, and constraint tests against real PostgreSQL."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.ingestion.embeddings import DeterministicFakeEmbedder, compute_content_hash
from app.models import (
    Chunk,
    ChunkEmbedding,
    Collection,
    CollectionDocument,
    Document,
    RefreshToken,
    User,
)
from tests.conftest import assert_test_database, run_alembic

SAMPLE_SHA256_A = "a" * 64
SAMPLE_SHA256_B = "b" * 64


async def _create_user(session: AsyncSession, email: str) -> User:
    user = User(email=email, password_hash="$argon2id$v=19$m=65536,t=3,p=4$fake$hash")
    session.add(user)
    await session.flush()
    return user


def _make_document(
    user_id: uuid.UUID,
    *,
    sha256: str = SAMPLE_SHA256_A,
    storage_key: str | None = None,
    size_bytes: int = 1024,
    status: str = "uploaded",
    source_type: str = "file",
    title: str = "Notes",
    original_filename: str = "notes.txt",
    deleted_at: datetime | None = None,
) -> Document:
    return Document(
        user_id=user_id,
        title=title,
        original_filename=original_filename,
        storage_key=storage_key or f"uploads/{uuid.uuid4()}.txt",
        mime_type="text/plain",
        size_bytes=size_bytes,
        sha256=sha256,
        source_type=source_type,
        status=status,
        deleted_at=deleted_at,
    )


def test_guard_refuses_non_test_database() -> None:
    with pytest.raises(RuntimeError, match="_test"):
        assert_test_database("postgresql+psycopg://mindvault:pw@localhost:5433/mindvault")
    assert assert_test_database("postgresql+psycopg://u:p@localhost:5433/mindvault_test") == (
        "mindvault_test"
    )


async def test_migration_upgrade_downgrade_upgrade_and_alembic_check(
    test_database_url: str,
    db_engine: AsyncEngine,
) -> None:
    # 1. Starting at head: pgvector extension and all 5 tables must exist.
    async with db_engine.connect() as conn:
        ext = (
            await conn.execute(text("SELECT extname FROM pg_extension WHERE extname = 'vector'"))
        ).scalar_one_or_none()
        tables = set(
            (
                await conn.execute(
                    text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
                )
            ).scalars()
        )
    assert ext == "vector"
    expected_tables = {
        "users",
        "refresh_tokens",
        "collections",
        "documents",
        "collection_documents",
    }
    assert expected_tables.issubset(tables)

    # 2. Downgrade to base: all 5 tables and the vector extension must be removed.
    down = run_alembic(test_database_url, "downgrade", "base")
    assert down.returncode == 0, f"{down.stdout}\n{down.stderr}"

    async with db_engine.connect() as conn:
        ext_after_down = (
            await conn.execute(text("SELECT extname FROM pg_extension WHERE extname = 'vector'"))
        ).scalar_one_or_none()
        tables_after_down = set(
            (
                await conn.execute(
                    text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
                )
            ).scalars()
        )
    assert ext_after_down is None
    assert expected_tables.isdisjoint(tables_after_down)

    # 3. Re-upgrade to head and verify zero model/migration drift via `alembic check`.
    up = run_alembic(test_database_url, "upgrade", "head")
    assert up.returncode == 0, f"{up.stdout}\n{up.stderr}"

    check = run_alembic(test_database_url, "check")
    assert check.returncode == 0, f"{check.stdout}\n{check.stderr}"
    assert "No new upgrade operations detected." in check.stdout


async def test_redundant_indexes_are_absent(db_session: AsyncSession) -> None:
    result = await db_session.execute(
        text(
            "SELECT indexname FROM pg_indexes WHERE schemaname = 'public' "
            "AND indexname IN ('ix_collections_user_id', 'ix_collection_documents_user_id')"
        )
    )
    assert result.scalars().all() == []


async def test_users_defaults_and_unique_lower_email(db_session: AsyncSession) -> None:
    user = await _create_user(db_session, "Alice@Example.com")
    assert isinstance(user.id, uuid.UUID)
    assert user.is_active is True
    assert user.settings == {}
    assert user.created_at is not None
    assert user.updated_at is not None

    # Same email with different casing must violate uq_users_email_lower.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            await _create_user(db_session, "alice@example.com")

    # Blank email must violate ck_users_email_not_blank.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            await _create_user(db_session, "   ")


async def test_updated_at_trigger_updates_on_orm_and_sql(db_session: AsyncSession) -> None:
    user = await _create_user(db_session, "trigger@example.com")
    collection = Collection(user_id=user.id, name="Inbox")
    doc = _make_document(user.id)
    db_session.add_all([collection, doc])
    await db_session.commit()

    orig_user_updated = user.updated_at
    orig_col_updated = collection.updated_at
    orig_doc_updated = doc.updated_at

    await asyncio.sleep(0.02)

    # ORM update on User
    user.display_name = "Updated Name"
    # Core/SQL update on Collection (proves trigger fires even outside ORM)
    await db_session.execute(
        text("UPDATE collections SET description = 'updated' WHERE id = :id"),
        {"id": collection.id},
    )
    # ORM update on Document
    doc.title = "Renamed Notes"
    await db_session.commit()

    await db_session.refresh(user)
    await db_session.refresh(collection)
    await db_session.refresh(doc)

    assert user.updated_at > orig_user_updated
    assert collection.updated_at > orig_col_updated
    assert doc.updated_at > orig_doc_updated


async def test_refresh_tokens_constraints_and_cascade(db_session: AsyncSession) -> None:
    user = await _create_user(db_session, "tokens@example.com")
    now = datetime.now(UTC)
    family_id = uuid.uuid4()

    valid = RefreshToken(
        user_id=user.id,
        family_id=family_id,
        token_hash=SAMPLE_SHA256_A,
        created_at=now,
        expires_at=now + timedelta(days=7),
    )
    db_session.add(valid)
    await db_session.flush()

    # expires_at <= created_at must violate ck_refresh_tokens_expires_after_created.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                RefreshToken(
                    user_id=user.id,
                    family_id=family_id,
                    token_hash=SAMPLE_SHA256_B,
                    created_at=now,
                    expires_at=now,
                )
            )
            await db_session.flush()

    # Wrong hash length must violate ck_refresh_tokens_token_hash_sha256_len.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                RefreshToken(
                    user_id=user.id,
                    family_id=family_id,
                    token_hash="short",
                    created_at=now,
                    expires_at=now + timedelta(hours=1),
                )
            )
            await db_session.flush()

    # Duplicate token_hash must fail.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                RefreshToken(
                    user_id=user.id,
                    family_id=family_id,
                    token_hash=SAMPLE_SHA256_A,
                    created_at=now,
                    expires_at=now + timedelta(days=1),
                )
            )
            await db_session.flush()

    # Deleting user cascades to refresh_tokens.
    await db_session.delete(user)
    await db_session.flush()
    remaining = (await db_session.execute(select(RefreshToken))).scalars().all()
    assert remaining == []


async def test_collections_unique_lower_name_per_user(db_session: AsyncSession) -> None:
    user_a = await _create_user(db_session, "col-a@example.com")
    user_b = await _create_user(db_session, "col-b@example.com")

    db_session.add(Collection(user_id=user_a.id, name="Research"))
    await db_session.flush()

    # Same user, different case must violate uq_collections_user_name_lower.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(Collection(user_id=user_a.id, name="research"))
            await db_session.flush()

    # Different user may reuse the same collection name.
    db_session.add(Collection(user_id=user_b.id, name="research"))
    await db_session.flush()

    # Blank name must violate ck_collections_name_not_blank.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(Collection(user_id=user_a.id, name="   "))
            await db_session.flush()


async def test_documents_constraints_and_active_sha256_dedup(db_session: AsyncSession) -> None:
    user_a = await _create_user(db_session, "doc-a@example.com")
    user_b = await _create_user(db_session, "doc-b@example.com")

    doc_a = _make_document(user_a.id, sha256=SAMPLE_SHA256_A, size_bytes=50_000_000)
    db_session.add(doc_a)
    await db_session.flush()
    assert doc_a.source_type == "file"
    assert doc_a.status == "uploaded"
    assert doc_a.active_version is None

    # Duplicate active (user_id, sha256) must fail.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(_make_document(user_a.id, sha256=SAMPLE_SHA256_A))
            await db_session.flush()

    # Different user may upload a document with the same sha256.
    db_session.add(_make_document(user_b.id, sha256=SAMPLE_SHA256_A))
    await db_session.flush()

    # After soft-deleting doc_a, user_a can re-upload the same sha256.
    doc_a.deleted_at = datetime.now(UTC)
    await db_session.flush()
    db_session.add(_make_document(user_a.id, sha256=SAMPLE_SHA256_A))
    await db_session.flush()

    # size_bytes <= 0 must fail.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(_make_document(user_a.id, sha256=SAMPLE_SHA256_B, size_bytes=0))
            await db_session.flush()

    # Invalid source_type must fail.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                _make_document(user_a.id, sha256=SAMPLE_SHA256_B, source_type="web_clip")
            )
            await db_session.flush()

    # Invalid status must fail.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(_make_document(user_a.id, sha256=SAMPLE_SHA256_B, status="unknown"))
            await db_session.flush()

    # Invalid sha256 format must fail.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(_make_document(user_a.id, sha256="not-a-sha256"))
            await db_session.flush()

    # Duplicate storage_key must fail.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                _make_document(
                    user_a.id,
                    sha256=SAMPLE_SHA256_B,
                    storage_key=doc_a.storage_key,
                )
            )
            await db_session.flush()


async def test_collection_documents_composite_fk_enforces_same_owner(
    db_session: AsyncSession,
) -> None:
    user_a = await _create_user(db_session, "owner-a@example.com")
    user_b = await _create_user(db_session, "owner-b@example.com")

    col_a = Collection(user_id=user_a.id, name="A's Collection")
    doc_a = _make_document(user_a.id, sha256=SAMPLE_SHA256_A)
    doc_b = _make_document(user_b.id, sha256=SAMPLE_SHA256_B)
    db_session.add_all([col_a, doc_a, doc_b])
    await db_session.flush()

    # Same owner succeeds.
    link = CollectionDocument(collection_id=col_a.id, document_id=doc_a.id, user_id=user_a.id)
    db_session.add(link)
    await db_session.flush()

    # Cross-owner link with user_a's user_id must fail (doc_b belongs to user_b).
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                CollectionDocument(collection_id=col_a.id, document_id=doc_b.id, user_id=user_a.id)
            )
            await db_session.flush()

    # Cross-owner link with user_b's user_id must also fail (col_a belongs to user_a).
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                CollectionDocument(collection_id=col_a.id, document_id=doc_b.id, user_id=user_b.id)
            )
            await db_session.flush()

    # Deleting the document cascades to collection_documents.
    await db_session.delete(doc_a)
    await db_session.flush()
    remaining = (await db_session.execute(select(CollectionDocument))).scalars().all()
    assert remaining == []


async def test_chunks_tsv_and_embedding_indexes_exist(db_session: AsyncSession) -> None:
    # Verify chunks.tsv generated column exists as tsvector.
    col_row = (
        await db_session.execute(
            text(
                "SELECT data_type, is_generated "
                "FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name = 'chunks' AND column_name = 'tsv'"
            )
        )
    ).first()
    assert col_row is not None
    assert col_row.data_type == "tsvector"
    assert col_row.is_generated == "ALWAYS"

    # Verify GIN index on chunks.tsv and HNSW cosine index on chunk_embeddings.embedding.
    indexes = {
        row.indexname: row.indexdef
        for row in (
            await db_session.execute(
                text(
                    "SELECT indexname, indexdef FROM pg_indexes "
                    "WHERE schemaname = 'public' "
                    "AND indexname IN ('ix_chunks_tsv_gin', 'ix_chunk_embeddings_embedding_hnsw')"
                )
            )
        ).all()
    }
    assert "ix_chunks_tsv_gin" in indexes
    assert (
        "USING gin" in indexes["ix_chunks_tsv_gin"].lower()
        or "using gin" in indexes["ix_chunks_tsv_gin"].lower()
    )
    assert "ix_chunk_embeddings_embedding_hnsw" in indexes
    hnsw_def = indexes["ix_chunk_embeddings_embedding_hnsw"].lower()
    assert "using hnsw" in hnsw_def
    assert "vector_cosine_ops" in hnsw_def

    # Verify tsv populates automatically when inserting a chunk.
    user = await _create_user(db_session, "tsv-user@example.com")
    doc = _make_document(user.id, sha256=SAMPLE_SHA256_A)
    db_session.add(doc)
    await db_session.flush()

    content = "PostgreSQL full-text search indexes technical documents."
    chunk = Chunk(
        document_id=doc.id,
        user_id=user.id,
        version=1,
        chunk_index=0,
        content=content,
        content_hash=compute_content_hash(content),
        token_count=10,
        char_start=0,
        char_end=len(content),
    )
    db_session.add(chunk)
    await db_session.flush()

    matched = (
        await db_session.execute(
            text(
                "SELECT id FROM chunks "
                "WHERE id = :id AND tsv @@ plainto_tsquery('english', 'technical')"
            ),
            {"id": chunk.id},
        )
    ).scalar_one_or_none()
    assert matched == chunk.id


async def test_chunk_embeddings_composite_fk_enforces_same_owner_and_cascade(
    db_session: AsyncSession,
) -> None:
    user_a = await _create_user(db_session, "emb-owner-a@example.com")
    user_b = await _create_user(db_session, "emb-owner-b@example.com")

    doc_a = _make_document(user_a.id, sha256=SAMPLE_SHA256_A)
    db_session.add(doc_a)
    await db_session.flush()

    content = "Owner A private chunk content."
    content_hash = compute_content_hash(content)
    chunk_a = Chunk(
        document_id=doc_a.id,
        user_id=user_a.id,
        version=1,
        chunk_index=0,
        content=content,
        content_hash=content_hash,
        token_count=6,
        char_start=0,
        char_end=len(content),
    )
    db_session.add(chunk_a)
    await db_session.flush()

    vector = DeterministicFakeEmbedder().embed_passages([content])[0]

    # Cross-user insert (chunk belongs to user_a, embedding claims user_b) MUST fail.
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                ChunkEmbedding(
                    chunk_id=chunk_a.id,
                    model="BAAI/bge-small-en-v1.5",
                    user_id=user_b.id,
                    content_hash=content_hash,
                    embedding=vector,
                )
            )
            await db_session.flush()

    # Same-owner insert succeeds.
    db_session.add(
        ChunkEmbedding(
            chunk_id=chunk_a.id,
            model="BAAI/bge-small-en-v1.5",
            user_id=user_a.id,
            content_hash=content_hash,
            embedding=vector,
        )
    )
    await db_session.flush()

    # Deleting the chunk cascades to chunk_embeddings.
    await db_session.delete(chunk_a)
    await db_session.flush()
    remaining = (await db_session.execute(select(ChunkEmbedding))).scalars().all()
    assert remaining == []
