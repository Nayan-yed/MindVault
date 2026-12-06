"""Tests for Milestone 2.2 ingestion jobs: leases, retries, reaper, and isolation."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine as create_sync_engine
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.errors import AppError
from app.models.document import Document
from app.models.ingestion_job import IngestionJob
from app.services.ingestion_service import (
    ClaimedJob,
    PermanentIngestionError,
    TransientIngestionError,
    claim_job,
    complete_job,
    create_ingestion_job,
    execute_ingestion_job,
    fail_job_permanently,
    reap_stale_jobs,
    release_lease_for_retry,
)
from tests.conftest import TEST_ORIGIN


async def _register_and_upload(
    client: httpx.AsyncClient,
    *,
    email: str,
    filename: str = "notes.txt",
    content: bytes = b"Hello MindVault ingestion test.\n",
) -> dict[str, object]:
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPassword123!", "display_name": "Tester"},
        headers={"Origin": TEST_ORIGIN},
    )
    assert reg.status_code == 201, reg.text
    up = await client.post(
        "/api/v1/documents",
        files={"file": (filename, content, "text/plain")},
        headers={"Origin": TEST_ORIGIN},
    )
    assert up.status_code == 201, up.text
    data: dict[str, object] = up.json()
    return data


def _make_sync_session_factory(database_url: str) -> tuple[object, sessionmaker[Session]]:
    engine = create_sync_engine(database_url, pool_pre_ping=True)
    return engine, sessionmaker(engine, expire_on_commit=False)


async def test_upload_enqueues_job_and_lists_with_cross_user_404_isolation(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    doc = await _register_and_upload(client, email="owner-22@example.com")
    doc_id = uuid.UUID(str(doc["id"]))

    jobs_resp = await client.get(f"/api/v1/documents/{doc_id}/jobs")
    assert jobs_resp.status_code == 200, jobs_resp.text
    items = jobs_resp.json()["items"]
    assert len(items) == 1
    assert items[0]["version"] == 1
    assert items[0]["status"] == "queued"
    assert items[0]["dispatch_count"] == 1
    assert items[0]["last_dispatched_at"] is not None

    # Execute the job synchronously via the worker orchestration function.
    sync_engine, sync_sf = _make_sync_session_factory(str(settings.database_url))
    try:
        outcome = execute_ingestion_job(
            sync_sf,
            settings,
            job_id=uuid.UUID(items[0]["id"]),
            worker_id="test-worker-1",
            dispatch_fn=lambda jid, countdown: f"task-{jid}",
        )
        assert outcome == "succeeded"
    finally:
        sync_engine.dispose()  # type: ignore[attr-defined]

    # Job succeeded and chunks were persisted -> document is now ready at active_version=1.
    doc_after = (await client.get(f"/api/v1/documents/{doc_id}")).json()
    assert doc_after["status"] == "ready"
    assert doc_after["active_version"] == 1

    jobs_after = (await client.get(f"/api/v1/documents/{doc_id}/jobs")).json()["items"]
    assert jobs_after[0]["status"] == "succeeded"
    assert jobs_after[0]["stage"] == "completed"
    assert jobs_after[0]["attempt_count"] == 1

    # Another user must get 404 on the document's jobs endpoint.
    await client.post("/api/v1/auth/logout", headers={"Origin": TEST_ORIGIN})
    reg2 = await client.post(
        "/api/v1/auth/register",
        json={"email": "other-22@example.com", "password": "StrongPassword123!"},
        headers={"Origin": TEST_ORIGIN},
    )
    assert reg2.status_code == 201
    other_resp = await client.get(f"/api/v1/documents/{doc_id}/jobs")
    assert other_resp.status_code == 404


async def test_unique_document_version_and_single_active_job_constraints(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    settings: Settings,
) -> None:
    doc_data = await _register_and_upload(client, email="constraints-22@example.com")
    doc_id = uuid.UUID(str(doc_data["id"]))
    doc = (await db_session.execute(select(Document).where(Document.id == doc_id))).scalar_one()
    user_id = doc.user_id

    # Second active job while v1 is queued must raise 409 job_already_active.
    with pytest.raises(AppError) as exc_info:
        await create_ingestion_job(
            db_session,
            document_id=doc_id,
            user_id=user_id,
            max_attempts=3,
        )
    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "job_already_active"

    # Direct duplicate (document_id, version=1) insert must violate UNIQUE constraint.
    dup = IngestionJob(
        document_id=doc_id,
        user_id=user_id,
        version=1,
        status="succeeded",
        stage="completed",
    )
    db_session.add(dup)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

    # Complete v1, then creating a new job must succeed with version=2.
    job1 = (
        await db_session.execute(select(IngestionJob).where(IngestionJob.document_id == doc_id))
    ).scalar_one()
    sync_engine, sync_sf = _make_sync_session_factory(str(settings.database_url))
    try:
        assert (
            execute_ingestion_job(
                sync_sf,
                settings,
                job_id=job1.id,
                worker_id="w1",
                dispatch_fn=lambda jid, c: "t",
            )
            == "succeeded"
        )
    finally:
        sync_engine.dispose()  # type: ignore[attr-defined]

    job2 = await create_ingestion_job(
        db_session,
        document_id=doc_id,
        user_id=user_id,
        max_attempts=3,
    )
    assert job2.version == 2
    assert job2.status == "queued"


async def test_duplicate_delivery_claims_only_once(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    doc_data = await _register_and_upload(client, email="dup-delivery@example.com")
    doc_id = uuid.UUID(str(doc_data["id"]))
    job_id = uuid.UUID(
        (await client.get(f"/api/v1/documents/{doc_id}/jobs")).json()["items"][0]["id"]
    )

    sync_engine, sync_sf = _make_sync_session_factory(str(settings.database_url))
    try:

        def _try_claim(wid: str) -> ClaimedJob | None:
            with sync_sf() as session:
                return claim_job(session, job_id=job_id, worker_id=wid, lease_seconds=60)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_try_claim, "worker-A")
            f2 = pool.submit(_try_claim, "worker-B")
            claims = [f1.result(), f2.result()]

        winners = [c for c in claims if c is not None]
        assert len(winners) == 1
        assert winners[0].attempt_count == 1

        # A duplicate execute_ingestion_job delivery while running is a no-op.
        assert (
            execute_ingestion_job(
                sync_sf,
                settings,
                job_id=job_id,
                worker_id="worker-C",
                dispatch_fn=lambda jid, c: "t",
            )
            == "skipped"
        )
    finally:
        sync_engine.dispose()  # type: ignore[attr-defined]


async def test_lost_lease_worker_cannot_commit_results(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    doc_data = await _register_and_upload(client, email="lost-lease@example.com")
    doc_id = uuid.UUID(str(doc_data["id"]))
    job_id = uuid.UUID(
        (await client.get(f"/api/v1/documents/{doc_id}/jobs")).json()["items"][0]["id"]
    )

    sync_engine, sync_sf = _make_sync_session_factory(str(settings.database_url))
    try:
        t0 = datetime.now(UTC)
        with sync_sf() as s:
            claim1 = claim_job(s, job_id=job_id, worker_id="worker-1", lease_seconds=10, now=t0)
            assert claim1 is not None

        # Lease expires; reaper re-queues and worker-2 claims with a new lease_token.
        report = reap_stale_jobs(
            sync_sf,
            settings,
            dispatch_fn=lambda jid, c: "reaped-task",
            now=t0 + timedelta(seconds=30),
        )
        assert report.requeued_expired == 1

        with sync_sf() as s:
            claim2 = claim_job(
                s,
                job_id=job_id,
                worker_id="worker-2",
                lease_seconds=60,
                now=t0 + timedelta(seconds=31),
            )
            assert claim2 is not None
            assert claim2.lease_token != claim1.lease_token

        # Stale worker-1 cannot complete, fail, or release worker-2's job.
        with sync_sf() as s:
            assert complete_job(s, job_id=job_id, lease_token=claim1.lease_token) == "lease_lost"
            assert (
                fail_job_permanently(
                    s,
                    job_id=job_id,
                    lease_token=claim1.lease_token,
                    error_code="STALE",
                    error_message="stale",
                )
                == "lease_lost"
            )
            assert (
                release_lease_for_retry(
                    s,
                    job_id=job_id,
                    lease_token=claim1.lease_token,
                    error_code="STALE",
                    error_message="stale",
                )
                is False
            )

        # Worker-2 still holds the lease and commits cleanly.
        with sync_sf() as s:
            assert complete_job(s, job_id=job_id, lease_token=claim2.lease_token) == "succeeded"
    finally:
        sync_engine.dispose()  # type: ignore[attr-defined]


async def test_transient_error_releases_lease_back_to_queued_and_retry_claims_it(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    doc_data = await _register_and_upload(client, email="transient-retry@example.com")
    doc_id = uuid.UUID(str(doc_data["id"]))
    job_id = uuid.UUID(
        (await client.get(f"/api/v1/documents/{doc_id}/jobs")).json()["items"][0]["id"]
    )

    dispatched: list[tuple[uuid.UUID, int]] = []

    def _record_dispatch(jid: uuid.UUID, countdown: int) -> str:
        dispatched.append((jid, countdown))
        return f"retry-task-{len(dispatched)}"

    attempts = {"n": 0}

    def _flaky_process(doc: Document, claimed: ClaimedJob) -> None:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TransientIngestionError("TEMP_IO", "Temporary disk hiccup")

    sync_engine, sync_sf = _make_sync_session_factory(str(settings.database_url))
    try:
        # First attempt fails transiently -> releases lease back to queued and dispatches retry.
        outcome1 = execute_ingestion_job(
            sync_sf,
            settings,
            job_id=job_id,
            worker_id="w1",
            dispatch_fn=_record_dispatch,
            process_fn=_flaky_process,
        )
        assert outcome1 == "requeued"
        assert len(dispatched) == 1

        with sync_sf() as s:
            job = s.execute(select(IngestionJob).where(IngestionJob.id == job_id)).scalar_one()
            assert job.status == "queued"
            assert job.lease_token is None
            assert job.worker_id is None
            assert job.attempt_count == 1
            assert job.error_code == "TEMP_IO"

        # Retry delivery now claims the queued job and succeeds.
        outcome2 = execute_ingestion_job(
            sync_sf,
            settings,
            job_id=job_id,
            worker_id="w2",
            dispatch_fn=_record_dispatch,
            process_fn=_flaky_process,
        )
        assert outcome2 == "succeeded"

        with sync_sf() as s:
            job = s.execute(select(IngestionJob).where(IngestionJob.id == job_id)).scalar_one()
            assert job.status == "succeeded"
            assert job.attempt_count == 2
            assert job.error_code is None
    finally:
        sync_engine.dispose()  # type: ignore[attr-defined]


async def test_failed_reprocess_preserves_previous_active_version(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    settings: Settings,
) -> None:
    doc_data = await _register_and_upload(client, email="failed-reprocess@example.com")
    doc_id = uuid.UUID(str(doc_data["id"]))

    # Simulate an already-ready document at active_version=1 (as produced in 2.4).
    sync_engine, sync_sf = _make_sync_session_factory(str(settings.database_url))
    try:
        with sync_sf() as s:
            job1 = s.execute(
                select(IngestionJob).where(IngestionJob.document_id == doc_id)
            ).scalar_one()
            job1.status = "succeeded"
            job1.stage = "completed"
            doc = s.execute(select(Document).where(Document.id == doc_id)).scalar_one()
            doc.active_version = 1
            doc.status = "ready"
            s.commit()
            user_id = doc.user_id

        # Enqueue version=2 reprocess job and fail it permanently.
        job2 = await create_ingestion_job(
            db_session,
            document_id=doc_id,
            user_id=user_id,
            max_attempts=3,
        )
        assert job2.version == 2

        def _always_fail(doc: Document, claimed: ClaimedJob) -> None:
            raise PermanentIngestionError("CORRUPT_FILE", "Simulated reprocess parse failure")

        outcome = execute_ingestion_job(
            sync_sf,
            settings,
            job_id=job2.id,
            worker_id="w1",
            dispatch_fn=lambda jid, c: "t",
            process_fn=_always_fail,
        )
        assert outcome == "failed"

        with sync_sf() as s:
            doc_after = s.execute(select(Document).where(Document.id == doc_id)).scalar_one()
            job2_after = s.execute(
                select(IngestionJob).where(IngestionJob.id == job2.id)
            ).scalar_one()
            assert doc_after.active_version == 1
            assert doc_after.status == "ready"
            assert job2_after.status == "failed"
            assert job2_after.error_code == "CORRUPT_FILE"
    finally:
        sync_engine.dispose()  # type: ignore[attr-defined]


async def test_repeated_worker_crash_stops_at_max_attempts(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    doc_data = await _register_and_upload(client, email="crash-loop@example.com")
    doc_id = uuid.UUID(str(doc_data["id"]))
    job_id = uuid.UUID(
        (await client.get(f"/api/v1/documents/{doc_id}/jobs")).json()["items"][0]["id"]
    )

    sync_engine, sync_sf = _make_sync_session_factory(str(settings.database_url))
    try:
        t = datetime.now(UTC)
        # Simulate 3 consecutive worker crashes right after claim (max_attempts=3).
        for attempt in range(1, 4):
            with sync_sf() as s:
                claimed = claim_job(
                    s, job_id=job_id, worker_id=f"crash-w{attempt}", lease_seconds=10, now=t
                )
                assert claimed is not None
                assert claimed.attempt_count == attempt
            # Worker dies without releasing lease; advance clock past lease_expires_at.
            t += timedelta(seconds=20)
            report = reap_stale_jobs(
                sync_sf,
                settings,
                dispatch_fn=lambda jid, c: f"reap-{jid}",
                now=t,
            )
            if attempt < 3:
                assert report.requeued_expired == 1
                assert report.failed_crash_limit == 0
            else:
                assert report.requeued_expired == 0
                assert report.failed_crash_limit == 1

        # Job is now permanently failed and cannot be claimed again.
        with sync_sf() as s:
            job = s.execute(select(IngestionJob).where(IngestionJob.id == job_id)).scalar_one()
            doc = s.execute(select(Document).where(Document.id == doc_id)).scalar_one()
            assert job.status == "failed"
            assert job.error_code == "WORKER_CRASH_LIMIT"
            assert job.attempt_count == 3
            assert doc.status == "failed"
            assert claim_job(s, job_id=job_id, worker_id="w4", lease_seconds=10, now=t) is None
    finally:
        sync_engine.dispose()  # type: ignore[attr-defined]


async def test_reaper_recovers_stale_queued_job_and_respects_busy_worker_backlog(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    doc_data = await _register_and_upload(client, email="reaper-backlog@example.com")
    doc_id = uuid.UUID(str(doc_data["id"]))
    job_id = uuid.UUID(
        (await client.get(f"/api/v1/documents/{doc_id}/jobs")).json()["items"][0]["id"]
    )

    sync_engine, sync_sf = _make_sync_session_factory(str(settings.database_url))
    try:
        # 1. Backlog case: job queued for 60s (< 180s stale threshold) must NOT be touched.
        dispatched: list[uuid.UUID] = []

        def _record(jid: uuid.UUID, countdown: int) -> str:
            dispatched.append(jid)
            return f"t-{len(dispatched)}"

        with sync_sf() as s:
            job = s.execute(select(IngestionJob).where(IngestionJob.id == job_id)).scalar_one()
            base_time = job.last_dispatched_at or job.created_at

        report_backlog = reap_stale_jobs(
            sync_sf,
            settings,
            dispatch_fn=_record,
            now=base_time + timedelta(seconds=60),
        )
        assert report_backlog.redispatched_stale_queued == 0
        assert report_backlog.failed_dispatch_timeout == 0
        assert dispatched == []

        # 2. Stale queued case: once past ingestion_stale_queued_seconds, reaper re-dispatches
        #    up to ingestion_max_dispatches, then fails with DISPATCH_TIMEOUT.
        t = base_time
        # Initial upload already set dispatch_count=1; max_dispatches=5 -> 4 more re-dispatches.
        for expected_count in range(2, settings.ingestion_max_dispatches + 1):
            t += timedelta(seconds=settings.ingestion_stale_queued_seconds + 5)
            rep = reap_stale_jobs(
                sync_sf,
                settings,
                dispatch_fn=_record,
                now=t,
            )
            assert rep.redispatched_stale_queued == 1
            assert rep.failed_dispatch_timeout == 0
            with sync_sf() as s:
                j = s.execute(select(IngestionJob).where(IngestionJob.id == job_id)).scalar_one()
                assert j.dispatch_count == expected_count
                assert j.status == "queued"

        # Next stale sweep exceeds ingestion_max_dispatches -> fails with DISPATCH_TIMEOUT.
        t += timedelta(seconds=settings.ingestion_stale_queued_seconds + 5)
        rep_final = reap_stale_jobs(
            sync_sf,
            settings,
            dispatch_fn=_record,
            now=t,
        )
        assert rep_final.redispatched_stale_queued == 0
        assert rep_final.failed_dispatch_timeout == 1

        with sync_sf() as s:
            j = s.execute(select(IngestionJob).where(IngestionJob.id == job_id)).scalar_one()
            assert j.status == "failed"
            assert j.error_code == "DISPATCH_TIMEOUT"
    finally:
        sync_engine.dispose()  # type: ignore[attr-defined]


async def test_soft_delete_cancels_queued_and_running_jobs(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    # Case 1: soft-delete cancels queued job immediately.
    doc1 = await _register_and_upload(client, email="cancel-22@example.com", filename="a.txt")
    doc1_id = uuid.UUID(str(doc1["id"]))
    job1_id = uuid.UUID(
        (await client.get(f"/api/v1/documents/{doc1_id}/jobs")).json()["items"][0]["id"]
    )

    del1 = await client.delete(f"/api/v1/documents/{doc1_id}", headers={"Origin": TEST_ORIGIN})
    assert del1.status_code == 204

    sync_engine, sync_sf = _make_sync_session_factory(str(settings.database_url))
    try:
        with sync_sf() as s:
            j1 = s.execute(select(IngestionJob).where(IngestionJob.id == job1_id)).scalar_one()
            assert j1.status == "cancelled"

        # Case 2: document deleted while worker holds lease -> complete_job cancels job.
        up2 = await client.post(
            "/api/v1/documents",
            files={"file": ("b.txt", b"Second document content.\n", "text/plain")},
            headers={"Origin": TEST_ORIGIN},
        )
        assert up2.status_code == 201
        doc2_id = uuid.UUID(str(up2.json()["id"]))
        job2_id = uuid.UUID(
            (await client.get(f"/api/v1/documents/{doc2_id}/jobs")).json()["items"][0]["id"]
        )

        with sync_sf() as s:
            claimed = claim_job(s, job_id=job2_id, worker_id="w-del", lease_seconds=60)
            assert claimed is not None

        del2 = await client.delete(f"/api/v1/documents/{doc2_id}", headers={"Origin": TEST_ORIGIN})
        assert del2.status_code == 204

        with sync_sf() as s:
            assert complete_job(s, job_id=job2_id, lease_token=claimed.lease_token) == "cancelled"
            j2 = s.execute(select(IngestionJob).where(IngestionJob.id == job2_id)).scalar_one()
            assert j2.status == "cancelled"
    finally:
        sync_engine.dispose()  # type: ignore[attr-defined]


async def test_missing_file_fails_permanently_without_retry(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    doc_data = await _register_and_upload(client, email="missing-file@example.com")
    doc_id = uuid.UUID(str(doc_data["id"]))
    job_id = uuid.UUID(
        (await client.get(f"/api/v1/documents/{doc_id}/jobs")).json()["items"][0]["id"]
    )

    # Remove the stored file before worker runs.
    sync_engine, sync_sf = _make_sync_session_factory(str(settings.database_url))
    try:
        with sync_sf() as s:
            doc = s.execute(select(Document).where(Document.id == doc_id)).scalar_one()
            stored_path = Path(settings.upload_dir) / doc.storage_key
            stored_path.unlink()

        dispatched: list[uuid.UUID] = []

        def _record_missing(jid: uuid.UUID, countdown: int) -> str:
            dispatched.append(jid)
            return "t"

        outcome = execute_ingestion_job(
            sync_sf,
            settings,
            job_id=job_id,
            worker_id="w1",
            dispatch_fn=_record_missing,
        )
        assert outcome == "failed"
        assert dispatched == []

        with sync_sf() as s:
            job = s.execute(select(IngestionJob).where(IngestionJob.id == job_id)).scalar_one()
            doc = s.execute(select(Document).where(Document.id == doc_id)).scalar_one()
            assert job.status == "failed"
            assert job.error_code == "FILE_MISSING"
            assert job.attempt_count == 1
            assert doc.status == "failed"
    finally:
        sync_engine.dispose()  # type: ignore[attr-defined]
