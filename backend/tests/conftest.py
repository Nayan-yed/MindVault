"""Shared test fixtures.

Tests run against a REAL PostgreSQL (no SQLite, no mocks), because later phases
depend on Postgres-only features (pgvector, JSONB, full-text search). The URL comes
from ``MINDVAULT_DATABASE_URL`` - locally that is the docker compose database,
in CI a postgres service container.
"""

import asyncio
import os
from collections.abc import AsyncIterator, Callable, Mapping

import httpx
import pytest
from fastapi import FastAPI

from app.core.config import Settings
from app.main import create_app

DEFAULT_TEST_DATABASE_URL = "postgresql+psycopg://mindvault:mindvault@localhost:5432/mindvault"


def pytest_asyncio_loop_factories(
    config: pytest.Config, item: pytest.Item
) -> Mapping[str, Callable[[], asyncio.AbstractEventLoop]]:
    # psycopg's async mode cannot run on Windows' default ProactorEventLoop, so
    # always use a selector loop (which is already the default on Linux/macOS).
    return {"selector": asyncio.SelectorEventLoop}


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "environment": "test",
        "log_format": "console",
        "database_url": os.environ.get("MINDVAULT_DATABASE_URL", DEFAULT_TEST_DATABASE_URL),
    }
    values.update(overrides)
    # model_validate builds Settings from exactly these values (no .env, no other
    # environment variables), so tests are not affected by a developer's local setup.
    return Settings.model_validate(values)


@pytest.fixture
def settings() -> Settings:
    return make_settings()


async def _client_for(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    # httpx's ASGITransport does not run the lifespan, so enter it explicitly:
    # that is where the engine and session factory are created.
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client


@pytest.fixture
async def client(settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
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
