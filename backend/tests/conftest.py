"""Shared test fixtures.

Tests run against a REAL PostgreSQL test database whose name MUST end in
``_test`` (never against the development ``mindvault`` database). The URL comes
from ``MINDVAULT_TEST_DATABASE_URL``, or is derived from ``MINDVAULT_DATABASE_URL``
by appending ``_test`` to the database name.
"""

import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path

import httpx
import psycopg
import pytest
from fastapi import FastAPI
from psycopg import sql
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.session import create_engine, create_session_factory
from app.main import create_app

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TEST_DATABASE_URL = "postgresql+psycopg://mindvault:mindvault@localhost:5433/mindvault_test"
DEFAULT_TEST_REDIS_URL = "redis://127.0.0.1:6379/1"
TEST_JWT_SECRET = "test-only-jwt-secret-value-at-least-32-characters-long"
TEST_ORIGIN = "http://localhost:3000"


def resolve_test_redis_url() -> str:
    explicit = os.environ.get("MINDVAULT_TEST_REDIS_URL")
    if explicit:
        return explicit
    base = os.environ.get("MINDVAULT_REDIS_URL")
    if not base:
        return DEFAULT_TEST_REDIS_URL
    # Isolate pytest from dev worker queue on DB 0 by using Redis DB 1.
    if base.rstrip("/").endswith("/0"):
        return base.rstrip("/")[:-2] + "/1"
    return base


def pytest_asyncio_loop_factories(
    config: pytest.Config, item: pytest.Item
) -> Mapping[str, Callable[[], asyncio.AbstractEventLoop]]:
    # psycopg's async mode cannot run on Windows' default ProactorEventLoop, so
    # always use a selector loop (which is already the default on Linux/macOS).
    return {"selector": asyncio.SelectorEventLoop}


def resolve_test_database_url() -> str:
    explicit = os.environ.get("MINDVAULT_TEST_DATABASE_URL")
    if explicit:
        return explicit

    base_raw = os.environ.get("MINDVAULT_DATABASE_URL")
    if not base_raw:
        return DEFAULT_TEST_DATABASE_URL

    parsed = make_url(base_raw)
    db_name = parsed.database or "mindvault"
    if not db_name.endswith("_test"):
        parsed = parsed.set(database=f"{db_name}_test")
    return parsed.render_as_string(hide_password=False)


def assert_test_database(database_url: str) -> str:
    """Refuse destructive operations (downgrade / truncate) unless DB ends in ``_test``."""
    db_name = make_url(database_url).database
    if not db_name or not db_name.endswith("_test"):
        raise RuntimeError(
            f"Refusing to run destructive test operation against non-test database {db_name!r}; "
            "database name must end with '_test'."
        )
    return db_name


def ensure_test_database_exists(database_url: str) -> None:
    """Create the ``*_test`` database on the same Postgres server if it does not exist."""
    db_name = assert_test_database(database_url)
    admin_url = (
        make_url(database_url)
        .set(drivername="postgresql", database="postgres")
        .render_as_string(hide_password=False)
    )
    with psycopg.connect(admin_url, autocommit=True) as conn:
        exists = conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s",
            (db_name,),
        ).fetchone()
        if not exists:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))


def run_alembic(database_url: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Run an Alembic CLI command against the verified ``*_test`` database."""
    assert_test_database(database_url)
    env = os.environ.copy()
    env["MINDVAULT_DATABASE_URL"] = database_url
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "alembic", *args],
        cwd=BACKEND_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "environment": "test",
        "log_format": "console",
        "database_url": resolve_test_database_url(),
        "redis_url": resolve_test_redis_url(),
        "jwt_secret": TEST_JWT_SECRET,
        "cookie_secure": False,
        "allowed_origins": [TEST_ORIGIN],
        "embedding_backend": "fake",
    }
    values.update(overrides)
    # model_validate builds Settings from exactly these values (no .env, no other
    # environment variables), so tests are not affected by a developer's local setup.
    return Settings.model_validate(values)


@pytest.fixture(scope="session")
def test_database_url() -> str:
    url = resolve_test_database_url()
    assert_test_database(url)
    ensure_test_database_exists(url)
    result = run_alembic(url, "upgrade", "head")
    assert result.returncode == 0, f"alembic upgrade head failed:\n{result.stdout}\n{result.stderr}"
    return url


@pytest.fixture
def settings(test_database_url: str, tmp_path: Path) -> Settings:
    return make_settings(database_url=test_database_url, upload_dir=tmp_path / "uploads")


@pytest.fixture
async def db_engine(settings: Settings) -> AsyncIterator[AsyncEngine]:
    engine = create_engine(settings)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def db_session(
    db_engine: AsyncEngine,
    test_database_url: str,
) -> AsyncIterator[AsyncSession]:
    """Yield an AsyncSession and truncate all app tables after each test."""
    assert_test_database(test_database_url)
    session_factory: async_sessionmaker[AsyncSession] = create_session_factory(db_engine)
    async with session_factory() as session:
        yield session
    # Clean up between tests without dropping schema.
    async with db_engine.begin() as conn:
        await conn.execute(
            text(
                "TRUNCATE TABLE chunk_embeddings, chunks, ingestion_jobs, collection_documents, "
                "documents, collections, refresh_tokens, users RESTART IDENTITY CASCADE"
            )
        )


async def _client_for(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    # httpx's ASGITransport does not run the lifespan, so enter it explicitly:
    # that is where the engine and session factory are created.
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client


@pytest.fixture
async def clean_db(
    db_engine: AsyncEngine,
    test_database_url: str,
) -> AsyncIterator[None]:
    """Truncate all app tables after a test (refuses non-``_test`` DBs)."""
    assert_test_database(test_database_url)
    try:
        yield
    finally:
        async with db_engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE TABLE collection_documents, documents, collections, "
                    "refresh_tokens, users RESTART IDENTITY CASCADE"
                )
            )


@pytest.fixture
async def client(
    settings: Settings,
    clean_db: None,
) -> AsyncIterator[httpx.AsyncClient]:
    async for c in _client_for(create_app(settings)):
        yield c


@pytest.fixture
async def client_without_db() -> AsyncIterator[httpx.AsyncClient]:
    """Client whose database URL points at a closed port (connection refused)."""
    settings = make_settings(
        database_url="postgresql+psycopg://nobody:nothing@127.0.0.1:1/none",
        db_ready_timeout_seconds=2.0,
    )
    async for c in _client_for(create_app(settings)):
        yield c


@pytest.fixture
async def client_without_redis(
    test_database_url: str,
    tmp_path: Path,
) -> AsyncIterator[httpx.AsyncClient]:
    """Client whose Redis/Valkey URL points at a closed port."""
    settings = make_settings(
        database_url=test_database_url,
        redis_url="redis://127.0.0.1:1/0",
        redis_ready_timeout_seconds=1.0,
        upload_dir=tmp_path / "uploads",
    )
    async for c in _client_for(create_app(settings)):
        yield c
