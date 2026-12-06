"""ingestion_jobs table with leases, dispatch tracking, and active-job uniqueness

Revision ID: 0002_ingestion_jobs
Revises: 0001_initial
Create Date: 2026-12-06 10:35:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002_ingestion_jobs"
down_revision: str | Sequence[str] | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "ingestion_jobs",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("celery_task_id", sa.Text(), nullable=True),
        sa.Column("status", sa.Text(), server_default=sa.text("'queued'"), nullable=False),
        sa.Column("stage", sa.Text(), server_default=sa.text("'queued'"), nullable=False),
        sa.Column("attempt_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("max_attempts", sa.Integer(), server_default=sa.text("3"), nullable=False),
        sa.Column("dispatch_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("last_dispatched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("worker_id", sa.Text(), nullable=True),
        sa.Column("lease_token", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_code", sa.Text(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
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
        sa.CheckConstraint("version >= 1", name=op.f("ck_ingestion_jobs_version_positive")),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')",
            name=op.f("ck_ingestion_jobs_status_valid"),
        ),
        sa.CheckConstraint(
            "stage IN ('queued', 'verifying', 'extracting', 'cleaning', 'chunking', 'completed')",
            name=op.f("ck_ingestion_jobs_stage_valid"),
        ),
        sa.CheckConstraint(
            "attempt_count >= 0",
            name=op.f("ck_ingestion_jobs_attempt_count_non_negative"),
        ),
        sa.CheckConstraint(
            "max_attempts >= 1",
            name=op.f("ck_ingestion_jobs_max_attempts_positive"),
        ),
        sa.CheckConstraint(
            "dispatch_count >= 0",
            name=op.f("ck_ingestion_jobs_dispatch_count_non_negative"),
        ),
        sa.ForeignKeyConstraint(
            ["document_id", "user_id"],
            ["documents.id", "documents.user_id"],
            name="fk_ingestion_jobs_document_owner",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ingestion_jobs")),
        sa.UniqueConstraint("document_id", "version", name="uq_ingestion_jobs_document_version"),
    )

    op.create_index(
        "uq_ingestion_jobs_document_active",
        "ingestion_jobs",
        ["document_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running')"),
    )
    op.create_index(
        "ix_ingestion_jobs_user_doc_created",
        "ingestion_jobs",
        ["user_id", "document_id", sa.text("created_at DESC")],
        unique=False,
    )
    op.create_index(
        "ix_ingestion_jobs_queued_reap",
        "ingestion_jobs",
        ["last_dispatched_at", "created_at"],
        unique=False,
        postgresql_where=sa.text("status = 'queued'"),
    )
    op.create_index(
        "ix_ingestion_jobs_running_lease",
        "ingestion_jobs",
        ["lease_expires_at"],
        unique=False,
        postgresql_where=sa.text("status = 'running'"),
    )

    op.execute(
        """
        CREATE TRIGGER trg_ingestion_jobs_set_updated_at
        BEFORE UPDATE ON ingestion_jobs
        FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_ingestion_jobs_set_updated_at ON ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_running_lease", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_queued_reap", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_user_doc_created", table_name="ingestion_jobs")
    op.drop_index("uq_ingestion_jobs_document_active", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")
