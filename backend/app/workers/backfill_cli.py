"""CLI entry point to backfill missing chunk embeddings inside the runtime container.

Usage:
    docker compose exec worker python -m app.workers.backfill_cli --dry-run
    docker compose exec worker python -m app.workers.backfill_cli
"""

from __future__ import annotations

import argparse
import json

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.backfill_service import backfill_missing_embeddings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backfill missing chunk embeddings for ready documents."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report candidate documents and missing chunk counts without embedding or writing.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    engine = create_engine(str(settings.database_url), pool_pre_ping=True)
    try:
        session_factory = sessionmaker(engine, expire_on_commit=False)
        report = backfill_missing_embeddings(session_factory, settings, dry_run=args.dry_run)
        print(
            json.dumps(
                {
                    "dry_run": report.dry_run,
                    "scanned_documents": report.scanned_documents,
                    "missing_chunks": report.missing_chunks,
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
