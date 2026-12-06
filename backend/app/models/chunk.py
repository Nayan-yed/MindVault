"""Document text chunk model with DB-enforced user isolation and 512-token cap.

Note: Full-text search ``tsv`` (``tsvector`` + GIN index) is intentionally
deferred to a Phase 3 migration.
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPrimaryKeyMixin


class Chunk(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "chunks"
    __table_args__ = (
        # Composite FK enforces same-owner integrity between chunk and document.
        ForeignKeyConstraint(
            ["document_id", "user_id"],
            ["documents.id", "documents.user_id"],
            ondelete="CASCADE",
            name="fk_chunks_document_owner",
        ),
        UniqueConstraint(
            "document_id",
            "version",
            "chunk_index",
            name="uq_chunks_document_version_index",
        ),
        CheckConstraint("version >= 1", name="version_positive"),
        CheckConstraint("chunk_index >= 0", name="chunk_index_non_negative"),
        CheckConstraint("btrim(content) <> ''", name="content_not_blank"),
        # Hard 512-token cap (including overlap and [CLS]/[SEP] special tokens).
        CheckConstraint(
            "token_count > 0 AND token_count <= 512",
            name="token_count_valid",
        ),
        CheckConstraint("char_start >= 0", name="char_start_non_negative"),
        CheckConstraint("char_end > char_start", name="char_end_after_start"),
        CheckConstraint(
            "page_start IS NULL OR page_start >= 1",
            name="page_start_positive",
        ),
        CheckConstraint(
            "page_end IS NULL OR (page_start IS NOT NULL AND page_end >= page_start)",
            name="page_end_valid",
        ),
        # Fast user-scoped paginated chunk reads for a document's active version.
        Index(
            "ix_chunks_user_doc_version_idx",
            "user_id",
            "document_id",
            "version",
            "chunk_index",
        ),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    page_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section_path: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )
