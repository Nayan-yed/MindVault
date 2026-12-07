"""Celery application configuration (Valkey broker, Postgres source of truth)."""

from __future__ import annotations

import os

from celery import Celery  # type: ignore[import-untyped]

DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"
DEFAULT_REAPER_INTERVAL_SECONDS = 30.0
DEFAULT_CLEANUP_INTERVAL_SECONDS = 3600.0


def _broker_url() -> str:
    return os.environ.get("MINDVAULT_REDIS_URL", DEFAULT_REDIS_URL)


def _env_positive_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
        return value if value > 0 else default
    except ValueError:
        return default


_REAPER_INTERVAL = _env_positive_float(
    "MINDVAULT_INGESTION_REAPER_INTERVAL_SECONDS",
    DEFAULT_REAPER_INTERVAL_SECONDS,
)
_CLEANUP_INTERVAL = _env_positive_float(
    "MINDVAULT_CLEANUP_INTERVAL_SECONDS",
    DEFAULT_CLEANUP_INTERVAL_SECONDS,
)


celery_app = Celery(
    "mindvault",
    broker=_broker_url(),
    include=["app.workers.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    # Acknowledge only after task finishes; redeliver if worker dies unexpectedly.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    # Explicit Valkey/Redis visibility_timeout (1h), strictly above ingestion
    # task hard time_limit (660s) and lease duration (300s).
    broker_transport_options={"visibility_timeout": 3600},
    # Default time limits for short maintenance tasks; run_ingestion_job overrides
    # these per-task with longer limits for multi-batch embedding.
    task_soft_time_limit=240,
    task_time_limit=300,
    broker_connection_retry_on_startup=True,
    beat_schedule={
        "reap-stale-ingestion-jobs": {
            "task": "app.workers.tasks.reap_stale_ingestion_jobs",
            "schedule": _REAPER_INTERVAL,
            # Discard queued reaper copies if worker was down longer than one interval.
            "options": {"expires": max(1.0, _REAPER_INTERVAL - 1.0)},
        },
        "cleanup-deleted-and-orphaned-files": {
            "task": "app.workers.tasks.cleanup_storage_and_deleted_docs",
            "schedule": _CLEANUP_INTERVAL,
            "options": {"expires": max(1.0, _CLEANUP_INTERVAL - 1.0)},
        },
    },
)
