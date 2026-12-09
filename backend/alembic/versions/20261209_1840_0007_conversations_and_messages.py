"""add conversations and messages tables with composite owner FKs (Phase 4.2)

Revision ID: 0007_conversations_and_messages
Revises: 0006_llm_daily_usage
Create Date: 2026-12-09 18:40:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0007_conversations_and_messages"
down_revision: str | Sequence[str] | None = "0006_llm_daily_usage"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "title",
            sa.Text(),
            server_default=sa.text("'New conversation'"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_conversations"),
        sa.UniqueConstraint("id", "user_id", name="uq_conversations_id_user_id"),
        sa.CheckConstraint("btrim(title) <> ''", name="ck_conversations_title_not_blank"),
        sa.CheckConstraint("char_length(title) <= 200", name="ck_conversations_title_max_length"),
    )
    op.create_index(
        "ix_conversations_user_updated_id",
        "conversations",
        ["user_id", sa.text("updated_at DESC"), sa.text("id DESC")],
    )
    op.execute(
        """
        CREATE TRIGGER trg_conversations_set_updated_at
        BEFORE UPDATE ON conversations
        FOR EACH ROW
        EXECUTE FUNCTION set_updated_at();
        """
    )

    op.create_table(
        "messages",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("seq", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("conversation_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column(
            "status",
            sa.Text(),
            server_default=sa.text("'complete'"),
            nullable=False,
        ),
        sa.Column("verdict", sa.Text(), nullable=True),
        sa.Column("model_id", sa.Text(), nullable=True),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column("thinking_tokens", sa.Integer(), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column(
            "citations",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_messages"),
        sa.ForeignKeyConstraint(
            ["conversation_id", "user_id"],
            ["conversations.id", "conversations.user_id"],
            ondelete="CASCADE",
            name="fk_messages_conversation_owner",
        ),
        sa.CheckConstraint("role IN ('user', 'assistant')", name="ck_messages_role_valid"),
        sa.CheckConstraint("char_length(content) <= 32000", name="ck_messages_content_max_length"),
        sa.CheckConstraint(
            "status IN ('complete', 'failed', 'truncated', 'refused', 'streaming')",
            name="ck_messages_status_valid",
        ),
        sa.CheckConstraint(
            "verdict IS NULL OR verdict IN ('answerable', 'unanswerable', 'malformed')",
            name="ck_messages_verdict_valid",
        ),
        sa.CheckConstraint(
            "prompt_tokens IS NULL OR prompt_tokens >= 0",
            name="ck_messages_prompt_tokens_non_negative",
        ),
        sa.CheckConstraint(
            "completion_tokens IS NULL OR completion_tokens >= 0",
            name="ck_messages_completion_tokens_non_negative",
        ),
        sa.CheckConstraint(
            "thinking_tokens IS NULL OR thinking_tokens >= 0",
            name="ck_messages_thinking_tokens_non_negative",
        ),
        sa.CheckConstraint(
            "latency_ms IS NULL OR latency_ms >= 0",
            name="ck_messages_latency_ms_non_negative",
        ),
    )
    op.create_index(
        "ix_messages_conversation_seq",
        "messages",
        ["conversation_id", "seq"],
    )
    op.execute(
        """
        CREATE OR REPLACE FUNCTION bump_conversation_updated_at()
        RETURNS TRIGGER AS $$
        BEGIN
            UPDATE conversations
            SET updated_at = clock_timestamp()
            WHERE id = NEW.conversation_id AND user_id = NEW.user_id;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute(
        """
        CREATE TRIGGER trg_messages_bump_conversation_updated_at
        AFTER INSERT ON messages
        FOR EACH ROW
        EXECUTE FUNCTION bump_conversation_updated_at();
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_messages_bump_conversation_updated_at ON messages;")
    op.execute("DROP FUNCTION IF EXISTS bump_conversation_updated_at();")
    op.drop_index("ix_messages_conversation_seq", table_name="messages", if_exists=True)
    op.drop_table("messages")
    op.execute("DROP TRIGGER IF EXISTS trg_conversations_set_updated_at ON conversations;")
    op.drop_index("ix_conversations_user_updated_id", table_name="conversations", if_exists=True)
    op.drop_table("conversations")
