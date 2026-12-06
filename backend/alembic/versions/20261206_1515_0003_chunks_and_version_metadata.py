"""chunks table with user-level composite FK and per-version extractor/cleaner metadata

Full-text search ``tsv`` (``tsvector`` + GIN index) is intentionally deferred
to a Phase 3 migration.

Revision ID: 0003_chunks
Revises: 0002_ingestion_jobs
Create Date: 2026-12-06 15:15:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_chunks"
down_revision: str | Sequence[str] | None = "0002_ingestion_jobs"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("ingestion_jobs", sa.Column("extractor_name", sa.Text(), nullable=True))
    op.add_column("ingestion_jobs", sa.Column("extractor_version", sa.Text(), nullable=True))
    op.add_column("ingestion_jobs", sa.Column("cleaner_version", sa.Text(), nullable=True))

    op.create_table(
        "chunks",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.Column("page_start", sa.Integer(), nullable=True),
        sa.Column("page_end", sa.Integer(), nullable=True),
        sa.Column(
            "section_path",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("version >= 1", name=op.f("ck_chunks_version_positive")),
        sa.CheckConstraint("chunk_index >= 0", name=op.f("ck_chunks_chunk_index_non_negative")),
        sa.CheckConstraint("btrim(content) <> ''", name=op.f("ck_chunks_content_not_blank")),
        sa.CheckConstraint(
            "token_count > 0 AND token_count <= 512",
            name=op.f("ck_chunks_token_count_valid"),
        ),
        sa.CheckConstraint("char_start >= 0", name=op.f("ck_chunks_char_start_non_negative")),
        sa.CheckConstraint("char_end > char_start", name=op.f("ck_chunks_char_end_after_start")),
        sa.CheckConstraint(
            "page_start IS NULL OR page_start >= 1",
            name=op.f("ck_chunks_page_start_positive"),
        ),
        sa.CheckConstraint(
            "page_end IS NULL OR (page_start IS NOT NULL AND page_end >= page_start)",
            name=op.f("ck_chunks_page_end_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["document_id", "user_id"],
            ["documents.id", "documents.user_id"],
            name="fk_chunks_document_owner",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_chunks")),
        sa.UniqueConstraint(
            "document_id",
            "version",
            "chunk_index",
            name="uq_chunks_document_version_index",
        ),
    )

    op.create_index(
        "ix_chunks_user_doc_version_idx",
        "chunks",
        ["user_id", "document_id", "version", "chunk_index"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_chunks_user_doc_version_idx", table_name="chunks")
    op.drop_table("chunks")
    op.drop_column("ingestion_jobs", "cleaner_version")
    op.drop_column("ingestion_jobs", "extractor_version")
    op.drop_column("ingestion_jobs", "extractor_name")
