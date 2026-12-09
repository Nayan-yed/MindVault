"""Conversation ORM model (Phase 4.2).

Conversations are hard-deleted on user deletion (``ON DELETE CASCADE`` removes
all messages immediately) rather than soft-deleted, so private Q&A history is
not retained after a user deletes it.
"""

import uuid

from sqlalchemy import CheckConstraint, ForeignKey, Index, Text, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

DEFAULT_CONVERSATION_TITLE = "New conversation"
MAX_CONVERSATION_TITLE_LENGTH = 200


class Conversation(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "conversations"
    __table_args__ = (
        CheckConstraint("btrim(title) <> ''", name="title_not_blank"),
        CheckConstraint(
            f"char_length(title) <= {MAX_CONVERSATION_TITLE_LENGTH}",
            name="title_max_length",
        ),
        # Composite unique key referenced by messages for DB-level same-owner enforcement.
        UniqueConstraint("id", "user_id", name="uq_conversations_id_user_id"),
        # Per-user paginated listing ordered by most recently updated first.
        Index(
            "ix_conversations_user_updated_id",
            "user_id",
            text("updated_at DESC"),
            text("id DESC"),
        ),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    title: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default=DEFAULT_CONVERSATION_TITLE,
        server_default=text(f"'{DEFAULT_CONVERSATION_TITLE}'"),
    )
