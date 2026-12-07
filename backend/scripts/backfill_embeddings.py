"""CLI entry point to backfill missing chunk embeddings for existing ready documents.

Usage:
    uv run python -m scripts.backfill_embeddings
"""

from __future__ import annotations

import json

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.backfill_service import backfill_missing_embeddings


def main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    engine = create_engine(str(settings.database_url), pool_pre_ping=True)
    try:
        session_factory = sessionmaker(engine, expire_on_commit=False)
        report = backfill_missing_embeddings(session_factory, settings)
        print(
            json.dumps(
                {
                    "scanned_documents": report.scanned_documents,
                    "embedded_chunks": report.embedded_chunks,
                    "skipped_active_job": report.skipped_active_job,
                    "skipped_version_changed": report.skipped_version_changed,
                    "skipped_lock_busy": report.skipped_lock_busy,
                }
            )
        )
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
