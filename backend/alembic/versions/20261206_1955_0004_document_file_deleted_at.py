"""add file_deleted_at on documents for soft-delete blob and chunk purge

Revision ID: 0004_document_file_deleted_at
Revises: 0003_chunks
Create Date: 2026-12-06 19:55:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004_document_file_deleted_at"
down_revision: str | Sequence[str] | None = "0003_chunks"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("file_deleted_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_documents_soft_deleted_pending_purge",
        "documents",
        ["deleted_at"],
        unique=False,
        postgresql_where=sa.text("deleted_at IS NOT NULL AND file_deleted_at IS NULL"),
    )


def downgrade() -> None:
    op.drop_index("ix_documents_soft_deleted_pending_purge", table_name="documents")
    op.drop_column("documents", "file_deleted_at")
