"""add chunk_embeddings (HNSW cosine), chunks.tsv (GIN), content_hash, and embedding stage

Note on ``chunks.tsv``: uses PostgreSQL's ``'english'`` text-search config,
which stems English well but has reduced recall for French/Spanish/non-English
text (documented Phase 3 limitation; vector search covers multilingual queries).

Revision ID: 0005_chunk_embeddings_and_tsv
Revises: 0004_document_file_deleted_at
Create Date: 2026-12-07 14:45:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0005_chunk_embeddings_and_tsv"
down_revision: str | Sequence[str] | None = "0004_document_file_deleted_at"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Add content_hash (backfilled for any existing rows), tsv generated column,
    #    GIN index, and (id, user_id) unique constraint on chunks.
    op.add_column("chunks", sa.Column("content_hash", sa.Text(), nullable=True))
    op.execute(
        sa.text(
            "UPDATE chunks SET content_hash = encode(sha256(convert_to(content, 'UTF8')), 'hex') "
            "WHERE content_hash IS NULL"
        )
    )
    op.alter_column("chunks", "content_hash", nullable=False)
    op.create_check_constraint(
        "content_hash_sha256",
        "chunks",
        "length(content_hash) = 64",
    )

    op.add_column(
        "chunks",
        sa.Column(
            "tsv",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english', content)", persisted=True),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_chunks_tsv_gin",
        "chunks",
        ["tsv"],
        unique=False,
        postgresql_using="gin",
    )
    op.create_unique_constraint("uq_chunks_id_user", "chunks", ["id", "user_id"])

    # 2. Create chunk_embeddings with composite PK (chunk_id, model), same-owner
    #    composite FK (ON DELETE CASCADE), and HNSW cosine index.
    op.create_table(
        "chunk_embeddings",
        sa.Column("chunk_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("content_hash", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(384), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("chunk_id", "model", name="pk_chunk_embeddings"),
        sa.ForeignKeyConstraint(
            ["chunk_id", "user_id"],
            ["chunks.id", "chunks.user_id"],
            name="fk_chunk_embeddings_chunk_owner",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("btrim(model) <> ''", name="model_not_blank"),
        sa.CheckConstraint(
            "length(content_hash) = 64",
            name="content_hash_sha256",
        ),
    )
    op.create_index(
        "ix_chunk_embeddings_user_model",
        "chunk_embeddings",
        ["user_id", "model"],
        unique=False,
    )
    op.create_index(
        "ix_chunk_embeddings_embedding_hnsw",
        "chunk_embeddings",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    # 3. Extend ingestion_jobs with 'embedding' stage and embedding_model provenance.
    op.drop_constraint("stage_valid", "ingestion_jobs", type_="check")
    op.create_check_constraint(
        "stage_valid",
        "ingestion_jobs",
        "stage IN ('queued', 'verifying', 'extracting', 'cleaning', 'chunking', 'embedding', "
        "'completed')",
    )
    op.add_column("ingestion_jobs", sa.Column("embedding_model", sa.Text(), nullable=True))
    op.add_column(
        "ingestion_jobs",
        sa.Column(
            "continuation_count",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
    )
    op.add_column(
        "ingestion_jobs",
        sa.Column(
            "embedded_chunks",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
    )
    op.add_column("ingestion_jobs", sa.Column("total_chunks", sa.Integer(), nullable=True))
    op.add_column(
        "ingestion_jobs",
        sa.Column("embedding_started_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_check_constraint(
        "continuation_count_non_negative",
        "ingestion_jobs",
        "continuation_count >= 0",
    )
    op.create_check_constraint(
        "embedded_chunks_non_negative",
        "ingestion_jobs",
        "embedded_chunks >= 0",
    )
    op.create_check_constraint(
        "total_chunks_non_negative",
        "ingestion_jobs",
        "total_chunks IS NULL OR total_chunks >= 0",
    )


def downgrade() -> None:
    op.drop_constraint("total_chunks_non_negative", "ingestion_jobs", type_="check")
    op.drop_constraint("embedded_chunks_non_negative", "ingestion_jobs", type_="check")
    op.drop_constraint("continuation_count_non_negative", "ingestion_jobs", type_="check")
    op.drop_column("ingestion_jobs", "embedding_started_at")
    op.drop_column("ingestion_jobs", "total_chunks")
    op.drop_column("ingestion_jobs", "embedded_chunks")
    op.drop_column("ingestion_jobs", "continuation_count")
    op.drop_column("ingestion_jobs", "embedding_model")
    op.drop_constraint("stage_valid", "ingestion_jobs", type_="check")
    op.create_check_constraint(
        "stage_valid",
        "ingestion_jobs",
        "stage IN ('queued', 'verifying', 'extracting', 'cleaning', 'chunking', 'completed')",
    )

    op.drop_index("ix_chunk_embeddings_embedding_hnsw", table_name="chunk_embeddings")
    op.drop_index("ix_chunk_embeddings_user_model", table_name="chunk_embeddings")
    op.drop_table("chunk_embeddings")

    op.drop_constraint("uq_chunks_id_user", "chunks", type_="unique")
    op.drop_index("ix_chunks_tsv_gin", table_name="chunks")
    op.drop_column("chunks", "tsv")
    op.drop_constraint("content_hash_sha256", "chunks", type_="check")
    op.drop_column("chunks", "content_hash")
