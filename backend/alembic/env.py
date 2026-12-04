"""Alembic environment (async).

Reads the database URL from ``sqlalchemy.url`` (if overridden programmatically,
e.g. by tests) or from application settings (``MINDVAULT_DATABASE_URL``), and
uses ``Base.metadata`` with all ORM models imported as the autogenerate target.
"""

import asyncio
import os
import sys
from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

import app.models  # noqa: F401  # register all ORM models on Base.metadata
from alembic import context
from app.core.config import get_settings
from app.db.base import Base

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _get_database_url() -> str:
    configured = config.get_main_option("sqlalchemy.url")
    if configured:
        return configured
    # Read MINDVAULT_DATABASE_URL directly so the one-shot migrate container
    # does not need unrelated runtime secrets such as MINDVAULT_JWT_SECRET.
    env_url = os.environ.get("MINDVAULT_DATABASE_URL")
    if env_url:
        return env_url
    return str(get_settings().database_url)


def run_migrations_offline() -> None:
    """Emit SQL to stdout instead of executing it (``alembic upgrade --sql``)."""
    context.configure(
        url=_get_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    # NullPool: a one-shot migration process should not keep pooled connections.
    engine = create_async_engine(_get_database_url(), poolclass=pool.NullPool)
    async with engine.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
elif sys.platform == "win32":
    # psycopg async cannot run on Windows' default ProactorEventLoop.
    asyncio.run(run_migrations_online(), loop_factory=asyncio.SelectorEventLoop)
else:
    asyncio.run(run_migrations_online())
