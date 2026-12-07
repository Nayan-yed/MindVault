"""Celery tasks and dispatcher for document ingestion jobs."""

from __future__ import annotations

import logging
import os
import socket
import uuid
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.services.backfill_service import backfill_missing_embeddings
from app.services.cleanup_service import cleanup_deleted_and_orphaned_files
from app.services.ingestion_service import (
    execute_ingestion_job,
    reap_stale_jobs,
)
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)

RUN_INGESTION_TASK_NAME = "app.workers.tasks.run_ingestion_job"


class CeleryJobDispatcher:
    """Dispatches ingestion jobs to the Celery broker."""

    def __init__(self, broker_url: str | None = None) -> None:
        self._broker_url = broker_url

    def dispatch_ingestion(self, job_id: uuid.UUID, *, countdown: int = 0) -> str:
        if self._broker_url and celery_app.conf.broker_url != self._broker_url:
            celery_app.conf.broker_url = self._broker_url
        async_result = celery_app.send_task(
            RUN_INGESTION_TASK_NAME,
            args=[str(job_id)],
            countdown=countdown if countdown > 0 else None,
        )
        return str(async_result.id)


@lru_cache
def _get_sync_engine(database_url: str) -> Engine:
    return create_engine(database_url, pool_pre_ping=True, pool_size=4, max_overflow=4)


def _get_sync_session_factory(settings: Settings) -> sessionmaker[Session]:
    engine = _get_sync_engine(str(settings.database_url))
    return sessionmaker(engine, expire_on_commit=False)


def _worker_identity() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


@celery_app.task(
    name=RUN_INGESTION_TASK_NAME,
    soft_time_limit=600,
    time_limit=660,
)  # type: ignore[untyped-decorator]
def run_ingestion_job(job_id: str) -> str:
    """Execute one ingestion job by UUID."""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    dispatcher = CeleryJobDispatcher(settings.redis_url)
    session_factory = _get_sync_session_factory(settings)

    def _dispatch(jid: uuid.UUID, countdown: int) -> str | None:
        return dispatcher.dispatch_ingestion(jid, countdown=countdown)

    return execute_ingestion_job(
        session_factory,
        settings,
        job_id=uuid.UUID(job_id),
        worker_id=_worker_identity(),
        dispatch_fn=_dispatch,
    )


@celery_app.task(name="app.workers.tasks.reap_stale_ingestion_jobs")  # type: ignore[untyped-decorator]
def reap_stale_ingestion_jobs() -> dict[str, int]:
    """Periodic Celery Beat task that recovers stale queued and expired running jobs."""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    dispatcher = CeleryJobDispatcher(settings.redis_url)
    session_factory = _get_sync_session_factory(settings)

    def _dispatch(jid: uuid.UUID, countdown: int) -> str | None:
        return dispatcher.dispatch_ingestion(jid, countdown=countdown)

    report = reap_stale_jobs(session_factory, settings, dispatch_fn=_dispatch)
    return {
        "requeued_expired": report.requeued_expired,
        "failed_crash_limit": report.failed_crash_limit,
        "redispatched_stale_queued": report.redispatched_stale_queued,
        "failed_dispatch_timeout": report.failed_dispatch_timeout,
    }


@celery_app.task(name="app.workers.tasks.cleanup_storage_and_deleted_docs")  # type: ignore[untyped-decorator]
def cleanup_storage_and_deleted_docs() -> dict[str, int]:
    """Periodic & on-demand task purging soft-deleted blobs/chunks and old orphan files."""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    session_factory = _get_sync_session_factory(settings)
    report = cleanup_deleted_and_orphaned_files(session_factory, settings)
    return {
        "purged_documents": report.purged_documents,
        "deleted_chunks": report.deleted_chunks,
        "deleted_orphan_files": report.deleted_orphan_files,
    }


@celery_app.task(
    name="app.workers.tasks.backfill_missing_embeddings",
    soft_time_limit=600,
    time_limit=660,
)  # type: ignore[untyped-decorator]
def backfill_missing_embeddings_task() -> dict[str, int]:
    """On-demand task that embeds active-version chunks missing embeddings."""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    session_factory = _get_sync_session_factory(settings)
    report = backfill_missing_embeddings(session_factory, settings)
    return {
        "scanned_documents": report.scanned_documents,
        "embedded_chunks": report.embedded_chunks,
        "skipped_active_job": report.skipped_active_job,
        "skipped_version_changed": report.skipped_version_changed,
        "skipped_lock_busy": report.skipped_lock_busy,
    }
