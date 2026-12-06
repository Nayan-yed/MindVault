"""Celery application configuration (Valkey broker, Postgres source of truth)."""

from __future__ import annotations

import os

from celery import Celery  # type: ignore[import-untyped]

DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"
DEFAULT_REAPER_INTERVAL_SECONDS = 30.0


def _broker_url() -> str:
    return os.environ.get("MINDVAULT_REDIS_URL", DEFAULT_REDIS_URL)


def _reaper_interval_seconds() -> float:
    raw = os.environ.get("MINDVAULT_INGESTION_REAPER_INTERVAL_SECONDS")
    if raw is None:
        return DEFAULT_REAPER_INTERVAL_SECONDS
    try:
        value = float(raw)
        return value if value > 0 else DEFAULT_REAPER_INTERVAL_SECONDS
    except ValueError:
        return DEFAULT_REAPER_INTERVAL_SECONDS


celery_app = Celery(
    "mindvault",
    broker=_broker_url(),
    include=["app.workers.tasks"],
)

_REAPER_INTERVAL = _reaper_interval_seconds()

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
    task_soft_time_limit=240,
    task_time_limit=300,
    broker_connection_retry_on_startup=True,
    beat_schedule={
        "reap-stale-ingestion-jobs": {
            "task": "app.workers.tasks.reap_stale_ingestion_jobs",
            "schedule": _REAPER_INTERVAL,
            # Discard queued reaper copies if worker was down longer than one interval.
            "options": {"expires": max(1.0, _REAPER_INTERVAL - 1.0)},
        }
    },
)
