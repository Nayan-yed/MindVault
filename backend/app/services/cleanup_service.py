"""Cleanup of soft-deleted document blobs/chunks and orphaned storage files.

Two-phase sweep:
1. **Soft-deleted document purge:** For documents with ``deleted_at`` older than
   ``soft_delete_grace_seconds`` and ``file_deleted_at IS NULL``, delete the
   stored file (if still on disk), delete all associated ``chunks`` rows, and
   record ``file_deleted_at = now`` while retaining the soft-deleted
   ``documents`` row for auditability.
2. **Orphaned file sweep:** Walk ``upload_dir`` and remove regular files older
   than ``orphan_file_min_age_seconds`` whose relative key is not referenced by
   any ``documents.storage_key`` row in Postgres. The minimum-age guard ensures
   active in-flight uploads (including ``tmp_*`` staging files) are never
   deleted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from app.adapters.vector_store import PgVectorStore
from app.core.config import Settings
from app.models.chunk import Chunk
from app.models.document import Document

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CleanupReport:
    purged_documents: int
    deleted_chunks: int
    deleted_orphan_files: int


def _safe_unlink(base: Path, storage_key: str) -> bool:
    target = (base / storage_key).resolve()
    if base not in target.parents:
        logger.warning("Refusing to unlink path outside upload_dir", extra={"key": storage_key})
        return False
    try:
        target.unlink()
        return True
    except FileNotFoundError:
        return False


def cleanup_deleted_and_orphaned_files(
    session_factory: sessionmaker[Session],
    settings: Settings,
    *,
    now: datetime | None = None,
) -> CleanupReport:
    """Purge soft-deleted blobs/chunks past grace period and sweep old orphan files."""
    ts = now or datetime.now(UTC)
    base = settings.upload_dir.resolve()
    purged_documents = 0
    deleted_chunks = 0
    deleted_orphan_files = 0

    # 1. Purge soft-deleted documents past the grace period.
    grace_cutoff = ts - timedelta(seconds=settings.soft_delete_grace_seconds)
    with session_factory() as session:
        eligible_docs = list(
            session.execute(
                select(Document)
                .where(
                    Document.deleted_at.is_not(None),
                    Document.file_deleted_at.is_(None),
                    Document.deleted_at <= grace_cutoff,
                )
                .with_for_update(skip_locked=True)
            )
            .scalars()
            .all()
        )
        for doc in eligible_docs:
            _safe_unlink(base, doc.storage_key)
            PgVectorStore().delete_by_document(session, document_id=doc.id)
            removed_ids = (
                session.execute(
                    delete(Chunk).where(Chunk.document_id == doc.id).returning(Chunk.id)
                )
                .scalars()
                .all()
            )
            deleted_chunks += len(removed_ids)
            doc.file_deleted_at = ts
            purged_documents += 1
        session.commit()

    # 2. Sweep orphaned files in upload_dir older than orphan_file_min_age_seconds.
    if base.is_dir():
        min_mtime_cutoff = (
            ts - timedelta(seconds=settings.orphan_file_min_age_seconds)
        ).timestamp()
        candidates: list[tuple[Path, str]] = []
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            if stat.st_mtime > min_mtime_cutoff:
                # Never touch recent files (protects active uploads / tmp staging).
                continue
            rel_key = path.relative_to(base).as_posix()
            candidates.append((path, rel_key))

        if candidates:
            candidate_keys = [rel_key for _, rel_key in candidates]
            with session_factory() as session:
                known_keys = set(
                    session.execute(
                        select(Document.storage_key).where(Document.storage_key.in_(candidate_keys))
                    )
                    .scalars()
                    .all()
                )
            for path, rel_key in candidates:
                if rel_key in known_keys:
                    continue
                try:
                    path.unlink()
                    deleted_orphan_files += 1
                except FileNotFoundError:
                    pass

    return CleanupReport(
        purged_documents=purged_documents,
        deleted_chunks=deleted_chunks,
        deleted_orphan_files=deleted_orphan_files,
    )
