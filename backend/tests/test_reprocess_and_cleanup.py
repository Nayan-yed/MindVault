"""Tests for Milestone 2.5: /reprocess API, latest-job document fields, and cleanup task."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta

import httpx
from sqlalchemy import create_engine as create_sync_engine
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.models.chunk import Chunk
from app.models.document import Document
from app.services.cleanup_service import cleanup_deleted_and_orphaned_files
from app.services.ingestion_service import execute_ingestion_job
from app.workers.celery_app import celery_app
from tests.conftest import TEST_ORIGIN


async def test_reprocess_endpoint_202_409_404_and_latest_job_fields(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": "reproc-owner@example.com", "password": "StrongPassword123!"},
        headers={"Origin": TEST_ORIGIN},
    )
    assert reg.status_code == 201

    up = await client.post(
        "/api/v1/documents",
        files={"file": ("doc.txt", b"Reprocess test content for MindVault.\n", "text/plain")},
        headers={"Origin": TEST_ORIGIN},
    )
    assert up.status_code == 201
    doc = up.json()
    doc_id = uuid.UUID(doc["id"])
    assert doc["latest_job_status"] == "queued"
    assert doc["latest_job_stage"] == "queued"

    # Active queued job -> POST /reprocess returns 409 job_already_active.
    conflict = await client.post(
        f"/api/v1/documents/{doc_id}/reprocess",
        headers={"Origin": TEST_ORIGIN},
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "job_already_active"

    # Complete v1 job.
    jobs = (await client.get(f"/api/v1/documents/{doc_id}/jobs")).json()["items"]
    sync_engine = create_sync_engine(str(settings.database_url), pool_pre_ping=True)
    sync_sf: sessionmaker[Session] = sessionmaker(sync_engine, expire_on_commit=False)
    try:
        assert (
            execute_ingestion_job(
                sync_sf,
                settings,
                job_id=uuid.UUID(jobs[0]["id"]),
                worker_id="w1",
                dispatch_fn=lambda jid, c: "t",
            )
            == "succeeded"
        )

        # Document list & detail expose latest_job_status="succeeded" and active_version=1.
        detail = (await client.get(f"/api/v1/documents/{doc_id}")).json()
        assert detail["status"] == "ready"
        assert detail["active_version"] == 1
        assert detail["latest_job_status"] == "succeeded"

        listing = (await client.get("/api/v1/documents")).json()["items"]
        assert listing[0]["latest_job_status"] == "succeeded"
        assert listing[0]["active_version"] == 1

        # /chunks includes explicit version field matching active_version.
        chunks_resp = (await client.get(f"/api/v1/documents/{doc_id}/chunks")).json()
        assert chunks_resp["version"] == 1
        assert chunks_resp["active_version"] == 1

        # Reprocess now succeeds with 202 and version=2.
        reproc = await client.post(
            f"/api/v1/documents/{doc_id}/reprocess",
            headers={"Origin": TEST_ORIGIN},
        )
        assert reproc.status_code == 202
        reproc_job = reproc.json()
        assert reproc_job["version"] == 2
        assert reproc_job["status"] == "queued"

        # Another user gets 404 on /reprocess.
        await client.post("/api/v1/auth/logout", headers={"Origin": TEST_ORIGIN})
        reg2 = await client.post(
            "/api/v1/auth/register",
            json={"email": "reproc-other@example.com", "password": "StrongPassword123!"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert reg2.status_code == 201
        other_reproc = await client.post(
            f"/api/v1/documents/{doc_id}/reprocess",
            headers={"Origin": TEST_ORIGIN},
        )
        assert other_reproc.status_code == 404

        # Owner logs back in, deletes document -> /reprocess on deleted doc returns 404.
        await client.post("/api/v1/auth/logout", headers={"Origin": TEST_ORIGIN})
        await client.post(
            "/api/v1/auth/login",
            json={"email": "reproc-owner@example.com", "password": "StrongPassword123!"},
            headers={"Origin": TEST_ORIGIN},
        )
        assert (
            await client.delete(f"/api/v1/documents/{doc_id}", headers={"Origin": TEST_ORIGIN})
        ).status_code == 204
        del_reproc = await client.post(
            f"/api/v1/documents/{doc_id}/reprocess",
            headers={"Origin": TEST_ORIGIN},
        )
        assert del_reproc.status_code == 404
    finally:
        sync_engine.dispose()


async def test_cleanup_purges_soft_deleted_file_and_chunks_and_sweeps_only_old_orphans(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": "cleanup-owner@example.com", "password": "StrongPassword123!"},
        headers={"Origin": TEST_ORIGIN},
    )
    assert reg.status_code == 201

    up = await client.post(
        "/api/v1/documents",
        files={"file": ("purge.txt", b"Document to be purged after grace period.\n", "text/plain")},
        headers={"Origin": TEST_ORIGIN},
    )
    assert up.status_code == 201
    doc_id = uuid.UUID(up.json()["id"])
    job_id = uuid.UUID(
        (await client.get(f"/api/v1/documents/{doc_id}/jobs")).json()["items"][0]["id"]
    )

    sync_engine = create_sync_engine(str(settings.database_url), pool_pre_ping=True)
    sync_sf: sessionmaker[Session] = sessionmaker(sync_engine, expire_on_commit=False)
    try:
        # Ingest v1 so chunks exist in DB.
        assert (
            execute_ingestion_job(
                sync_sf,
                settings,
                job_id=job_id,
                worker_id="w-clean",
                dispatch_fn=lambda jid, c: "t",
            )
            == "succeeded"
        )

        # Simulate soft-delete where the physical file remained on disk
        # (e.g. crash or transient storage error).
        t_del = datetime.now(UTC)
        with sync_sf() as s:
            doc = s.execute(select(Document).where(Document.id == doc_id)).scalar_one()
            doc.deleted_at = t_del
            storage_key = doc.storage_key
            s.commit()

        stored_file = settings.upload_dir / storage_key
        assert stored_file.is_file()

        # Create two orphan files: one recent (must NOT be touched) and one old (must be deleted).
        recent_orphan = settings.upload_dir / "tmp" / "active-upload.tmp"
        recent_orphan.parent.mkdir(parents=True, exist_ok=True)
        recent_orphan.write_bytes(b"in-flight upload")

        old_orphan = settings.upload_dir / "orphans" / "stale-crash.bin"
        old_orphan.parent.mkdir(parents=True, exist_ok=True)
        old_orphan.write_bytes(b"abandoned blob")
        old_ts = (t_del - timedelta(hours=3)).timestamp()
        os.utime(old_orphan, (old_ts, old_ts))

        # 1. Before grace period expires: soft-deleted doc is NOT purged yet; old orphan IS swept;
        #    recent tmp file is untouched.
        rep_early = cleanup_deleted_and_orphaned_files(
            sync_sf,
            settings,
            now=t_del + timedelta(minutes=10),
        )
        assert rep_early.purged_documents == 0
        assert rep_early.deleted_chunks == 0
        assert rep_early.deleted_orphan_files == 1
        assert not old_orphan.exists()
        assert recent_orphan.exists()
        assert stored_file.is_file()

        # 2. After grace period expires (> 24h): stored file AND chunks are deleted,
        #    while soft-deleted documents row is RETAINED with file_deleted_at set.
        t_after_grace = t_del + timedelta(seconds=settings.soft_delete_grace_seconds + 60)
        # Keep recent_orphan mtime fresh relative to t_after_grace so it stays protected.
        fresh_ts = (t_after_grace - timedelta(minutes=5)).timestamp()
        os.utime(recent_orphan, (fresh_ts, fresh_ts))

        rep_purge = cleanup_deleted_and_orphaned_files(
            sync_sf,
            settings,
            now=t_after_grace,
        )
        assert rep_purge.purged_documents == 1
        assert rep_purge.deleted_chunks >= 1
        assert rep_purge.deleted_orphan_files == 0
        assert not stored_file.exists()
        assert recent_orphan.exists()

        with sync_sf() as s:
            doc_after = s.execute(select(Document).where(Document.id == doc_id)).scalar_one()
            assert doc_after.deleted_at is not None
            assert doc_after.file_deleted_at is not None
            remaining_chunks = (
                s.execute(select(Chunk).where(Chunk.document_id == doc_id)).scalars().all()
            )
            assert remaining_chunks == []
    finally:
        sync_engine.dispose()


def test_beat_cleanup_task_has_expires_under_interval() -> None:
    entry = celery_app.conf.beat_schedule["cleanup-deleted-and-orphaned-files"]
    schedule = float(entry["schedule"])
    expires = float(entry["options"]["expires"])
    assert 0 < expires < schedule
