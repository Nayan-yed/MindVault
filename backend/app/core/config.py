"""Application settings.

All configuration comes from environment variables (prefixed ``MINDVAULT_``) or an
optional ``.env`` file. Settings are validated once at startup, so a missing or
malformed value fails fast instead of on the first request that needs it.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, PostgresDsn, SecretStr, field_validator, model_validator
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

    # --- Queue broker (Valkey / Redis-compatible) & ingestion jobs ---
    redis_url: str = "redis://127.0.0.1:6379/0"
    redis_ready_timeout_seconds: float = Field(default=2.0, gt=0)
    ingestion_max_attempts: int = Field(default=3, ge=1)
    ingestion_lease_seconds: int = Field(default=300, ge=1)
    # Time a queued job may wait before the reaper re-dispatches it. Kept generous
    # by default so jobs waiting behind a busy worker are not re-dispatched early.
    ingestion_stale_queued_seconds: int = Field(default=180, ge=1)
    ingestion_max_dispatches: int = Field(default=5, ge=1)
    ingestion_reaper_interval_seconds: int = Field(default=30, ge=1)
    ingestion_retry_base_delay_seconds: int = Field(default=5, ge=0)
    ingestion_retry_max_delay_seconds: int = Field(default=60, ge=1)

    # --- Extraction safety limits ---
    max_pdf_pages: int = Field(default=500, ge=1)
    max_extracted_text_chars: int = Field(default=5_000_000, ge=1)
    max_docx_uncompressed_bytes: int = Field(default=100_000_000, ge=1)

    # --- Chunking (real BAAI/bge-small-en-v1.5 tokenizer; hard cap 512) ---
    chunk_target_tokens: int = Field(default=420, ge=16, le=512)
    chunk_max_tokens: int = Field(default=512, ge=16, le=512)
    chunk_overlap_tokens: int = Field(default=64, ge=0, le=256)

    # --- Embeddings (ONNX Runtime bge-small-en-v1.5; weights baked at build time) ---
    embedding_backend: Literal["onnx", "fake"] = "onnx"
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_model_dir: Path = Path("/app/models/bge-small-en-v1.5")
    # Measured default (2.34 chunks/s at 671 MiB RSS vs 1,124 MiB for batch 16).
    embedding_batch_size: int = Field(default=8, ge=1, le=128)
    # Paired with Celery --concurrency=1 on 4-vCPU / 6.2 GB Docker host.
    embedding_intra_op_threads: int = Field(default=4, ge=1, le=32)
    # Applied to search queries ONLY (never to stored document chunks).
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    # Per-task wall-clock budget before releasing lease and re-dispatching a continuation.
    max_embedding_seconds: int = Field(default=300, ge=1)
    # Total cumulative wall-clock budget across continuations -> permanent EMBEDDING_TIMEOUT.
    max_embedding_total_seconds: int = Field(default=7_200, ge=1)
    # Maximum number of continuations per job before permanent EMBEDDING_TIMEOUT.
    max_embedding_continuations: int = Field(default=30, ge=0)

    # --- Search & API query embedding ---
    query_embedding_threads: int = Field(default=2, ge=1, le=32)
    query_embedding_max_concurrency: int = Field(default=2, ge=1, le=16)
    vector_search_strategy: Literal["auto", "exact"] = "auto"
    hnsw_ef_search: int = Field(default=64, ge=1, le=1000)
    hnsw_max_scan_tuples: int = Field(default=20_000, ge=1_000, le=1_000_000)
    hnsw_iterative_scan: Literal["relaxed_order", "strict_order", "off"] = "relaxed_order"

    # --- LLM provider & quota pacing (Phase 4) ---
    llm_provider: Literal["gemini", "fake"] = "gemini"
    llm_model: str = "gemma-4-31b-it"
    # Explicit opt-in only (never silent fallback between models).
    llm_fallback_model: str | None = None
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("MINDVAULT_GEMINI_API_KEY", "GEMINI_API_KEY"),
    )
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    # Client-side RPM/TPM pacing defaults tuned for Gemma 4 31B free tier (30 RPM / 16K TPM).
    llm_rpm_limit: int = Field(default=30, ge=1)
    llm_tpm_limit: int = Field(default=16_000, ge=1_000)
    # Optional thinkingConfig knobs (mutually exclusive: Gemini 3 uses thinkingLevel;
    # Gemini 2.5 uses thinkingBudget). Left None by default so non-thinking models
    # (e.g., Gemma) receive no thinkingConfig field.
    llm_thinking_level: Literal["MINIMAL", "LOW", "MEDIUM", "HIGH"] | None = None
    llm_thinking_budget: int | None = Field(default=None, ge=0)
    # Extra output token reserve added to maxOutputTokens whenever thinking is enabled
    # (capped by HARD_MAX_OUTPUT_TOKENS_CEILING) and included in TPM pacing.
    llm_thinking_token_reserve: int = Field(default=1536, ge=0)
    # Bounded retries for transient 503/timeouts on non-streaming calls only (never 429).
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    # Per-user daily call cap in PostgreSQL (aligned to Pacific midnight).
    llm_user_daily_limit: int = Field(default=20, ge=1)
    llm_quota_timezone: str = "America/Los_Angeles"

    # --- RAG retrieval context options (Phase 5) ---
    rag_top_k: int = Field(default=5, ge=1, le=20)
    # Attach chunk_index +/-1 neighbours within the 2,500-token context cap (off by default).
    rag_neighbour_chunks: bool = False

    # --- Storage cleanup (soft-deleted purge & orphan sweep) ---
    soft_delete_grace_seconds: int = Field(default=86_400, ge=0)
    orphan_file_min_age_seconds: int = Field(default=3_600, ge=0)
    cleanup_interval_seconds: int = Field(default=3_600, ge=1)

    # --- Authentication ---
    # Required with NO default: startup fails immediately if unset or weak.
    jwt_secret: SecretStr
    jwt_algorithm: Literal["HS256"] = "HS256"
    jwt_issuer: str = "mindvault"
    access_token_ttl_minutes: int = Field(default=15, ge=1)
    refresh_token_ttl_days: int = Field(default=14, ge=1)

    # Set false only for local HTTP development; defaults to true for safety.
    cookie_secure: bool = True

    # Allowed browser origins for state-changing requests (CSRF defense).
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    # Empty by default: never trust X-Forwarded-For unless the immediate peer is
    # explicitly listed here. Behind the Next.js proxy with an empty list, all
    # web traffic shares the proxy container's IP.
    trusted_proxy_cidrs: list[str] = Field(default_factory=list)

    # In-memory rate limits (assumes a single API process; moves to Redis later).
    # Because web users behind the Next.js proxy share the proxy IP when
    # trusted_proxy_cidrs is empty, the IP-only limit is set much higher than
    # the (IP, email) limit.
    login_rate_limit_email_attempts: int = Field(default=5, ge=1)
    login_rate_limit_ip_attempts: int = Field(default=60, ge=1)
    register_rate_limit_ip_attempts: int = Field(default=20, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)
    rate_limit_max_keys: int = Field(default=10_000, ge=100)

    # --- File storage & upload limits ---
    upload_dir: Path = Path("./uploads")
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, ge=1)
    # Headroom for multipart boundaries/headers in the ASGI body-size limiter.
    multipart_overhead_bytes: int = Field(default=1 * 1024 * 1024, ge=1024)

    @field_validator(
        "llm_fallback_model",
        "llm_thinking_level",
        "llm_thinking_budget",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("jwt_secret")
    @classmethod
    def _validate_jwt_secret_length(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value()) < 32:
            raise ValueError("MINDVAULT_JWT_SECRET must be at least 32 characters long")
        return value

    @model_validator(mode="after")
    def _reject_fake_backends_outside_dev_or_test(self) -> "Settings":
        if self.embedding_backend == "fake" and self.environment not in ("development", "test"):
            raise ValueError(
                "MINDVAULT_EMBEDDING_BACKEND=fake is only allowed in development or test"
            )
        if self.llm_provider == "fake" and self.environment not in ("development", "test"):
            raise ValueError("MINDVAULT_LLM_PROVIDER=fake is only allowed in development or test")
        if self.llm_thinking_level is not None and self.llm_thinking_budget is not None:
            raise ValueError(
                "Set at most one of MINDVAULT_LLM_THINKING_LEVEL or MINDVAULT_LLM_THINKING_BUDGET"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings (cached after the first call)."""
    return Settings()  # required values (database_url, jwt_secret) come from the environment
