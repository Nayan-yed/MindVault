"""Application settings.

All configuration comes from environment variables (prefixed ``MINDVAULT_``) or an
optional ``.env`` file. Settings are validated once at startup, so a missing or
malformed value fails fast instead of on the first request that needs it.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MINDVAULT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "MindVault AI"
    environment: Literal["development", "test", "production"] = "development"

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    # "json" for containers/log shippers, "console" for human-friendly local output.
    log_format: Literal["json", "console"] = "json"

    # SQLAlchemy URL using the psycopg 3 driver, e.g.
    # postgresql+psycopg://user:pass@host:5432/dbname
    database_url: PostgresDsn
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=10, ge=0)
    # Upper bound for the readiness probe's database round trip.
    db_ready_timeout_seconds: float = Field(default=2.0, gt=0)


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings (cached after the first call)."""
    return Settings()  # required values (e.g. database_url) come from the environment
