"""Vector embeddings for document chunks (pgvector HNSW cosine index).

Each row stores one normalized 384-d embedding for ``(chunk_id, model)`` along
with ``content_hash`` (SHA-256 of the embedded chunk text) so interrupted
ingestion jobs can safely resume without duplicating rows or reusing stale
vectors if chunk text changed.
"""

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    PrimaryKeyConstraint,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

EMBEDDING_DIMENSIONS = 384


class ChunkEmbedding(Base):
    __tablename__ = "chunk_embeddings"
    __table_args__ = (
        PrimaryKeyConstraint("chunk_id", "model", name="pk_chunk_embeddings"),
        # Composite FK enforces same-owner isolation at the DB level and
        # cascades automatically when chunks are purged or superseded.
        ForeignKeyConstraint(
            ["chunk_id", "user_id"],
            ["chunks.id", "chunks.user_id"],
            ondelete="CASCADE",
            name="fk_chunk_embeddings_chunk_owner",
        ),
        CheckConstraint("btrim(model) <> ''", name="model_not_blank"),
        CheckConstraint("length(content_hash) = 64", name="content_hash_sha256"),
        Index("ix_chunk_embeddings_user_model", "user_id", "model"),
        Index(
            "ix_chunk_embeddings_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    chunk_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMENSIONS), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )
