"""Per-user daily LLM usage counter (PostgreSQL, Pacific midnight window).

Stores aggregate call and token counts per ``(user_id, usage_day, model)``.
Never stores prompt text, chunk text, or generated answers.
"""

import uuid
from datetime import date, datetime

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    PrimaryKeyConstraint,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class LlmDailyUsage(Base):
    __tablename__ = "llm_daily_usage"
    __table_args__ = (
        PrimaryKeyConstraint("user_id", "usage_day", "model", name="pk_llm_daily_usage"),
        CheckConstraint("btrim(model) <> ''", name="model_not_blank"),
        CheckConstraint("calls >= 0", name="calls_non_negative"),
        CheckConstraint("tokens >= 0", name="tokens_non_negative"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    usage_day: Mapped[date] = mapped_column(Date, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    calls: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=text("0"))
    tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )
