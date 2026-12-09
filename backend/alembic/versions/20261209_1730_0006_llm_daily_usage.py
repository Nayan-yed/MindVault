"""add llm_daily_usage table for per-user daily LLM quota tracking

Revision ID: 0006_llm_daily_usage
Revises: 0005_chunk_embeddings_and_tsv
Create Date: 2026-12-09 17:30:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0006_llm_daily_usage"
down_revision: str | Sequence[str] | None = "0005_chunk_embeddings_and_tsv"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "llm_daily_usage",
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("usage_day", sa.Date(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("calls", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("tokens", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("user_id", "usage_day", "model", name="pk_llm_daily_usage"),
        sa.CheckConstraint("btrim(model) <> ''", name="ck_llm_daily_usage_model_not_blank"),
        sa.CheckConstraint("calls >= 0", name="ck_llm_daily_usage_calls_non_negative"),
        sa.CheckConstraint("tokens >= 0", name="ck_llm_daily_usage_tokens_non_negative"),
    )
    op.execute(
        """
        CREATE TRIGGER trg_llm_daily_usage_set_updated_at
        BEFORE UPDATE ON llm_daily_usage
        FOR EACH ROW
        EXECUTE FUNCTION set_updated_at();
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_llm_daily_usage_set_updated_at ON llm_daily_usage;")
    op.drop_table("llm_daily_usage")
