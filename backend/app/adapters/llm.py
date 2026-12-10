"""LLM provider interface, Gemini free-tier adapter, FakeLLMProvider, pacing & usage guards.

Design invariants (Phase 4.1):
* All LLM calls flow through the ``LLMProvider`` protocol; model IDs come from
  config (never hardcoded) with NO silent fallback between models.
* ``GEMINI_API_KEY`` is sent only in the ``x-goog-api-key`` HTTP header (never
  in URL query parameters, logs, or error messages).
* Structured logs record ONLY ``provider``, ``model``, ``prompt_tokens``,
  ``completion_tokens``, ``total_tokens``, ``latency_ms``, ``outcome``, and
  ``error_code`` — NEVER prompt text, retrieved chunks, or generated answers.
* Client-side RPM/TPM pacing prevents bursting past free-tier limits (e.g.,
  Gemma 4 31B's 16K TPM ceiling).
* Per-user cloud consent (``users.settings["llm_cloud_consent"]``) and daily
  usage caps (PostgreSQL ``llm_daily_usage`` aligned to ``America/Los_Angeles``
  midnight) gate cloud calls; ``FakeLLMProvider`` is exempt from consent.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal, Protocol
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.errors import AppError

logger = logging.getLogger(__name__)

LLM_CLOUD_CONSENT_SETTING_KEY = "llm_cloud_consent"
_VERDICT_RE = re.compile(r"^\s*VERDICT\s*:\s*(ANSWERABLE|UNANSWERABLE)\s*$", re.IGNORECASE)
_CITATION_MARKER_RE = re.compile(r"\[(c\d+)\]")
_DAILY_QUOTA_HINTS = ("perday", "per_day", "daily", "requestsperday", "rpd")


# --- Domain errors (mapped to standard API error envelopes) ---


class LLMConsentRequiredError(AppError):
    def __init__(self) -> None:
        super().__init__(
            "Cloud LLM consent is required before sending document excerpts to an external model.",
            code="llm_consent_required",
            status_code=403,
        )


class LLMUserDailyLimitError(AppError):
    def __init__(self, daily_limit: int) -> None:
        super().__init__(
            (
                f"Daily LLM call limit ({daily_limit}) reached for your account. "
                "Resets at Pacific midnight."
            ),
            code="llm_user_daily_limit_reached",
            status_code=429,
        )


class LLMDailyQuotaExhaustedError(AppError):
    def __init__(self) -> None:
        super().__init__(
            "Upstream LLM daily quota has been exhausted. Try again after quota reset.",
            code="llm_daily_quota_exhausted",
            status_code=429,
        )


class LLMRateLimitedError(AppError):
    def __init__(self, retry_after_seconds: int | None = None) -> None:
        self.retry_after_seconds = retry_after_seconds
        details = (
            {"retry_after_seconds": retry_after_seconds}
            if retry_after_seconds is not None and retry_after_seconds > 0
            else None
        )
        super().__init__(
            "Upstream LLM rate limit reached. Please retry shortly.",
            code="llm_rate_limited",
            status_code=429,
            details=details,
        )


class LLMUnavailableError(AppError):
    def __init__(self, message: str = "LLM provider is currently unavailable.") -> None:
        super().__init__(message, code="llm_unavailable", status_code=503)


class LLMOutputTruncatedError(AppError):
    def __init__(self) -> None:
        super().__init__(
            "LLM output was truncated before completion (MAX_TOKENS).",
            code="llm_output_truncated",
            status_code=502,
        )


# --- Request / response / verdict data types ---


@dataclass(frozen=True)
class LLMMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class LLMRequest:
    messages: tuple[LLMMessage, ...]
    system_instruction: str | None = None
    max_output_tokens: int = 600
    temperature: float = 0.0
    response_mime_type: str | None = None
    estimated_input_tokens: int | None = None


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    thinking_tokens: int = 0
    finish_reason: str | None = None


@dataclass(frozen=True)
class LLMStreamEvent:
    kind: Literal["token", "done"]
    text: str = ""
    response: LLMResponse | None = None


@dataclass(frozen=True)
class ParsedVerdictResponse:
    answerable: bool
    body: str
    cited_markers: tuple[str, ...]
    malformed: bool


class LLMProvider(Protocol):
    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    async def generate(self, request: LLMRequest) -> LLMResponse: ...

    def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamEvent]: ...


def parse_verdict_response(raw_text: str) -> ParsedVerdictResponse:
    """Parse ``VERDICT: ANSWERABLE|UNANSWERABLE`` line 1 + body + ``[cN]`` markers.

    Malformed outputs are NEVER retried automatically; they are flagged with
    ``malformed=True`` and default conservatively to ``answerable=False``.
    """
    stripped = raw_text.lstrip()
    if not stripped:
        return ParsedVerdictResponse(
            answerable=False,
            body="",
            cited_markers=(),
            malformed=True,
        )

    lines = stripped.splitlines()
    first_line = lines[0]
    match = _VERDICT_RE.match(first_line)
    if not match:
        markers = tuple(dict.fromkeys(_CITATION_MARKER_RE.findall(stripped)))
        return ParsedVerdictResponse(
            answerable=False,
            body=stripped.strip(),
            cited_markers=markers,
            malformed=True,
        )

    verdict = match.group(1).upper()
    body = "\n".join(lines[1:]).strip()
    markers = tuple(dict.fromkeys(_CITATION_MARKER_RE.findall(body)))
    return ParsedVerdictResponse(
        answerable=(verdict == "ANSWERABLE"),
        body=body,
        cited_markers=markers,
        malformed=False,
    )


def estimate_request_tokens(request: LLMRequest, *, thinking_reserve: int = 0) -> int:
    """Conservative token estimate (input + reserved output + thinking reserve) for TPM pacing."""
    if request.estimated_input_tokens is not None:
        input_est = max(1, request.estimated_input_tokens)
    else:
        total_chars = len(request.system_instruction or "") + sum(
            len(m.content) for m in request.messages
        )
        # ~3.5 chars/token conservative upper bound for English/punctuation.
        input_est = max(1, int(total_chars / 3.5) + 32)
    return input_est + max(1, request.max_output_tokens) + max(0, thinking_reserve)


# --- Client-side RPM / TPM sliding-window pacer ---


@dataclass
class _PacerEntry:
    timestamp: float
    tokens: int


class RateLimitPacer:
    """Async sliding-window pacer enforcing RPM and TPM ceilings over 60 seconds."""

    def __init__(
        self,
        *,
        rpm_limit: int,
        tpm_limit: int,
        window_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._rpm_limit = max(1, rpm_limit)
        self._tpm_limit = max(1, tpm_limit)
        self._window = window_seconds
        self._clock = clock if clock is not None else time.monotonic
        self._sleep = sleeper if sleeper is not None else asyncio.sleep
        self._entries: deque[_PacerEntry] = deque()
        self._lock = asyncio.Lock()

    def _evict_expired(self, now: float) -> None:
        cutoff = now - self._window
        while self._entries and self._entries[0].timestamp <= cutoff:
            self._entries.popleft()

    async def acquire(self, estimated_tokens: int) -> _PacerEntry:
        """Wait until 1 request and ``estimated_tokens`` fit within RPM/TPM limits."""
        tokens_needed = max(1, min(estimated_tokens, self._tpm_limit))
        while True:
            async with self._lock:
                now = self._clock()
                self._evict_expired(now)
                current_reqs = len(self._entries)
                current_tokens = sum(e.tokens for e in self._entries)
                if (
                    current_reqs + 1 <= self._rpm_limit
                    and current_tokens + tokens_needed <= self._tpm_limit
                ):
                    entry = _PacerEntry(timestamp=now, tokens=tokens_needed)
                    self._entries.append(entry)
                    return entry

                # Compute earliest expiry that frees capacity.
                wait_s = max(0.05, (self._entries[0].timestamp + self._window) - now)
            await self._sleep(wait_s)

    async def reconcile(self, entry: _PacerEntry, actual_tokens: int) -> None:
        """Update the recorded token count once actual API usage is known."""
        async with self._lock:
            entry.tokens = max(1, actual_tokens)


# --- Consent gate & PostgreSQL daily usage counter ---


def require_llm_consent(
    user_settings: Mapping[str, object] | None,
    *,
    provider_name: str,
    bypass_for_dry_run: bool = False,
) -> None:
    """Enforce per-user cloud LLM consent on all API providers (including ``fake``).

    Only offline CLI dry-runs (``rag_eval --dry-run``) may pass
    ``bypass_for_dry_run=True`` when ``provider_name == "fake"``.
    """
    if bypass_for_dry_run and provider_name == "fake":
        return
    consented = (user_settings or {}).get(LLM_CLOUD_CONSENT_SETTING_KEY) is True
    if not consented:
        raise LLMConsentRequiredError()


def current_quota_day(
    tz_name: str = "America/Los_Angeles",
    *,
    now: datetime | None = None,
) -> date:
    """Return the current quota date in the configured timezone (Pacific midnight)."""
    tz = ZoneInfo(tz_name)
    ref = now if now is not None else datetime.now(UTC)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=UTC)
    return ref.astimezone(tz).date()


async def reserve_daily_llm_call(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    model: str,
    daily_limit: int,
    tz_name: str = "America/Los_Angeles",
    now: datetime | None = None,
) -> date:
    """Atomically increment per-user daily call count in PostgreSQL if under ``daily_limit``."""
    usage_day = current_quota_day(tz_name, now=now)
    stmt = text(
        """
        INSERT INTO llm_daily_usage (user_id, usage_day, model, calls, tokens)
        VALUES (:user_id, :usage_day, :model, 1, 0)
        ON CONFLICT (user_id, usage_day, model)
        DO UPDATE SET calls = llm_daily_usage.calls + 1
        WHERE llm_daily_usage.calls < :daily_limit
        RETURNING calls
        """
    )
    row = (
        await session.execute(
            stmt,
            {
                "user_id": user_id,
                "usage_day": usage_day,
                "model": model,
                "daily_limit": daily_limit,
            },
        )
    ).first()
    if row is None:
        raise LLMUserDailyLimitError(daily_limit)
    return usage_day


async def record_daily_llm_tokens(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    usage_day: date,
    model: str,
    tokens: int,
) -> None:
    """Add actual tokens consumed to an existing ``llm_daily_usage`` row."""
    if tokens <= 0:
        return
    stmt = text(
        """
        UPDATE llm_daily_usage
        SET tokens = tokens + :tokens
        WHERE user_id = :user_id AND usage_day = :usage_day AND model = :model
        """
    )
    await session.execute(
        stmt,
        {
            "user_id": user_id,
            "usage_day": usage_day,
            "model": model,
            "tokens": int(tokens),
        },
    )


async def release_daily_llm_call(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    usage_day: date,
    model: str,
) -> None:
    """Decrement a previously reserved daily call slot when no provider answer was processed."""
    stmt = text(
        """
        UPDATE llm_daily_usage
        SET calls = GREATEST(calls - 1, 0)
        WHERE user_id = :user_id AND usage_day = :usage_day AND model = :model
        """
    )
    await session.execute(
        stmt,
        {
            "user_id": user_id,
            "usage_day": usage_day,
            "model": model,
        },
    )


# --- GeminiProvider (Google AI Studio REST API via httpx) ---


_TRANSIENT_HTTP_STATUSES = frozenset({502, 503, 504})


def _classify_429_error(body_text: str, retry_after_header: str | None) -> AppError:
    """Classify Google 429 RESOURCE_EXHAUSTED into daily quota vs per-minute rate limit.

    Inspects structured ``error.details[].violations[].quotaId`` / ``quotaMetric``
    first, falling back to ``error.message`` / raw body inspection.
    """
    quota_tokens: list[str] = []
    try:
        parsed = json.loads(body_text)
    except (json.JSONDecodeError, TypeError):
        parsed = None

    if isinstance(parsed, dict):
        err_obj = parsed.get("error")
        if isinstance(err_obj, dict):
            details = err_obj.get("details")
            if isinstance(details, list):
                for detail in details:
                    if not isinstance(detail, dict):
                        continue
                    violations = detail.get("violations")
                    if isinstance(violations, list):
                        for v in violations:
                            if not isinstance(v, dict):
                                continue
                            qid = v.get("quotaId")
                            qmetric = v.get("quotaMetric")
                            if isinstance(qid, str):
                                quota_tokens.append(qid.lower())
                            if isinstance(qmetric, str):
                                quota_tokens.append(qmetric.lower())
            msg = err_obj.get("message")
            if isinstance(msg, str):
                quota_tokens.append(msg.lower())

    haystack = " ".join(quota_tokens) if quota_tokens else body_text.lower()
    if any(hint in haystack for hint in _DAILY_QUOTA_HINTS):
        return LLMDailyQuotaExhaustedError()

    retry_after: int | None = None
    if retry_after_header:
        try:
            retry_after = max(1, int(float(retry_after_header)))
        except ValueError:
            retry_after = None
    return LLMRateLimitedError(retry_after_seconds=retry_after)


DEFAULT_THINKING_TOKEN_RESERVE = 1536
HARD_MAX_OUTPUT_TOKENS_CEILING = 4096


def compute_effective_max_output_tokens(
    answer_max_tokens: int,
    *,
    thinking_level: str | None,
    thinking_budget: int | None,
    thinking_token_reserve: int,
    hard_ceiling: int = HARD_MAX_OUTPUT_TOKENS_CEILING,
) -> int:
    """Compute effective Gemini ``maxOutputTokens`` (capped at ``hard_ceiling``).

    Thinking tokens count against Gemini's ``maxOutputTokens``. Whenever thinking is
    enabled (``thinking_level is not None`` or ``thinking_budget is not None and
    thinking_budget > 0``), add ``thinking_token_reserve`` to ``answer_max_tokens``
    so hidden reasoning does not starve the visible answer, while enforcing a hard
    ceiling against runaway values.
    """
    thinking_enabled = thinking_level is not None or (
        thinking_budget is not None and thinking_budget > 0
    )
    raw_cap = answer_max_tokens + (max(0, thinking_token_reserve) if thinking_enabled else 0)
    return min(max(1, raw_cap), hard_ceiling)


def _build_gemini_payload(
    request: LLMRequest,
    *,
    thinking_level: str | None = None,
    thinking_budget: int | None = None,
    effective_max_output_tokens: int | None = None,
) -> dict[str, Any]:
    contents = [
        {
            "role": "model" if msg.role == "assistant" else "user",
            "parts": [{"text": msg.content}],
        }
        for msg in request.messages
    ]
    max_tokens = (
        effective_max_output_tokens
        if effective_max_output_tokens is not None
        else request.max_output_tokens
    )
    gen_config: dict[str, Any] = {
        "temperature": request.temperature,
        "maxOutputTokens": max_tokens,
    }
    if request.response_mime_type:
        gen_config["responseMimeType"] = request.response_mime_type
    if thinking_level is not None:
        gen_config["thinkingConfig"] = {"thinkingLevel": thinking_level}
    elif thinking_budget is not None:
        gen_config["thinkingConfig"] = {"thinkingBudget": thinking_budget}

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": gen_config,
    }
    if request.system_instruction:
        payload["systemInstruction"] = {
            "parts": [{"text": request.system_instruction}],
        }
    return payload


def _extract_gemini_text_and_usage(
    data: dict[str, Any],
) -> tuple[str, int, int, int, int, str | None]:
    candidates = data.get("candidates") or []
    parts_text: list[str] = []
    finish_reason: str | None = None
    if candidates and isinstance(candidates[0], dict):
        finish_reason = candidates[0].get("finishReason")
        content = candidates[0].get("content") or {}
        for part in content.get("parts") or []:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts_text.append(part["text"])
    usage = data.get("usageMetadata") or {}
    prompt_tokens = int(usage.get("promptTokenCount") or 0)
    completion_tokens = int(usage.get("candidatesTokenCount") or 0)
    raw_thoughts = usage.get("thoughtsTokenCount")
    total_tokens = int(usage.get("totalTokenCount") or (prompt_tokens + completion_tokens))
    if raw_thoughts is not None:
        thinking_tokens = max(0, int(raw_thoughts))
    else:
        thinking_tokens = max(0, total_tokens - prompt_tokens - completion_tokens)
    return (
        "".join(parts_text),
        prompt_tokens,
        completion_tokens,
        thinking_tokens,
        total_tokens,
        finish_reason,
    )


class GeminiProvider:
    """Google Gemini API provider using ``httpx.AsyncClient`` (no silent model fallback)."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 60.0,
        pacer: RateLimitPacer | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        thinking_level: str | None = None,
        thinking_budget: int | None = None,
        thinking_token_reserve: int = DEFAULT_THINKING_TOKEN_RESERVE,
        max_retries: int = 2,
        retry_base_seconds: float = 0.5,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise LLMUnavailableError("GEMINI_API_KEY is not configured.")
        if not model_name or not model_name.strip():
            raise LLMUnavailableError("MINDVAULT_LLM_MODEL is not configured.")
        if thinking_level is not None and thinking_budget is not None:
            raise ValueError("Set at most one of thinking_level or thinking_budget.")
        self._api_key = api_key.strip()
        self._model_name = model_name.strip()
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._pacer = pacer
        self._transport = transport
        self._thinking_level = thinking_level
        self._thinking_budget = thinking_budget
        self._thinking_token_reserve = max(0, thinking_token_reserve)
        self._max_retries = max(0, max_retries)
        self._retry_base_seconds = max(0.0, retry_base_seconds)
        self._sleep = sleeper if sleeper is not None else asyncio.sleep

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model_name

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self._timeout, transport=self._transport)

    async def list_models(self) -> list[dict[str, Any]]:
        """List models available to the configured API key (used by manual spike)."""
        url = f"{self._base_url}/models"
        async with self._client() as client:
            resp = await client.get(url, headers=self._headers(), params={"pageSize": 100})
            if resp.status_code != 200:
                raise LLMUnavailableError(f"Failed to list Gemini models (HTTP {resp.status_code})")
            payload = resp.json()
            models = payload.get("models") or []
            return [m for m in models if isinstance(m, dict)]

    def _effective_max_output_tokens(self, request: LLMRequest) -> int:
        return compute_effective_max_output_tokens(
            request.max_output_tokens,
            thinking_level=self._thinking_level,
            thinking_budget=self._thinking_budget,
            thinking_token_reserve=self._thinking_token_reserve,
        )

    async def generate(self, request: LLMRequest) -> LLMResponse:
        effective_max_output_tokens = self._effective_max_output_tokens(request)
        effective_reserve = max(0, effective_max_output_tokens - request.max_output_tokens)
        est_tokens = estimate_request_tokens(request, thinking_reserve=effective_reserve)
        url = f"{self._base_url}/models/{self._model_name}:generateContent"
        payload = _build_gemini_payload(
            request,
            thinking_level=self._thinking_level,
            thinking_budget=self._thinking_budget,
            effective_max_output_tokens=effective_max_output_tokens,
        )
        t0 = time.perf_counter()
        max_attempts = 1 + self._max_retries
        resp: httpx.Response | None = None
        pacer_entry: _PacerEntry | None = None
        attempts = 0

        for attempt in range(1, max_attempts + 1):
            attempts = attempt
            pacer_entry = await self._pacer.acquire(est_tokens) if self._pacer else None
            try:
                async with self._client() as client:
                    resp = await client.post(url, headers=self._headers(), json=payload)
            except httpx.HTTPError as exc:
                if attempt < max_attempts:
                    delay = self._retry_base_seconds * (2 ** (attempt - 1))
                    jitter = random.uniform(0.0, delay * 0.5) if delay > 0 else 0.0  # noqa: S311
                    await self._sleep(delay + jitter)
                    continue
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                logger.warning(
                    "LLM call failed",
                    extra={
                        "provider": self.provider_name,
                        "model": self._model_name,
                        "attempts": attempts,
                        "latency_ms": latency_ms,
                        "outcome": "error",
                        "error_code": "llm_unavailable",
                    },
                )
                raise LLMUnavailableError("Network error contacting Gemini API.") from exc

            # Never retry 429 (rate-limited or daily quota exhausted).
            if resp.status_code == 429:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                err = _classify_429_error(resp.text, resp.headers.get("Retry-After"))
                logger.warning(
                    "LLM call rate-limited",
                    extra={
                        "provider": self.provider_name,
                        "model": self._model_name,
                        "attempts": attempts,
                        "latency_ms": latency_ms,
                        "outcome": "error",
                        "error_code": err.code,
                    },
                )
                raise err

            if resp.status_code in _TRANSIENT_HTTP_STATUSES and attempt < max_attempts:
                delay = self._retry_base_seconds * (2 ** (attempt - 1))
                jitter = random.uniform(0.0, delay * 0.5) if delay > 0 else 0.0  # noqa: S311
                await self._sleep(delay + jitter)
                continue

            if resp.status_code >= 400:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                logger.warning(
                    "LLM call error",
                    extra={
                        "provider": self.provider_name,
                        "model": self._model_name,
                        "attempts": attempts,
                        "latency_ms": latency_ms,
                        "outcome": "error",
                        "error_code": "llm_unavailable",
                        "upstream_status": resp.status_code,
                    },
                )
                raise LLMUnavailableError(f"Gemini API returned HTTP {resp.status_code}.")
            break

        assert resp is not None  # noqa: S101
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        data = resp.json()
        out_text, p_tok, c_tok, th_tok, t_tok, finish_reason = _extract_gemini_text_and_usage(data)
        if self._pacer and pacer_entry is not None and t_tok > 0:
            await self._pacer.reconcile(pacer_entry, t_tok)

        if finish_reason == "MAX_TOKENS":
            logger.warning(
                "LLM output truncated",
                extra={
                    "provider": self.provider_name,
                    "model": self._model_name,
                    "attempts": attempts,
                    "max_output_tokens": effective_max_output_tokens,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "thinking_tokens": th_tok,
                    "total_tokens": t_tok,
                    "latency_ms": latency_ms,
                    "outcome": "truncated",
                    "error_code": "llm_output_truncated",
                },
            )
            raise LLMOutputTruncatedError()

        logger.info(
            "LLM call completed",
            extra={
                "provider": self.provider_name,
                "model": self._model_name,
                "attempts": attempts,
                "max_output_tokens": effective_max_output_tokens,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "thinking_tokens": th_tok,
                "total_tokens": t_tok,
                "latency_ms": latency_ms,
                "outcome": "ok",
            },
        )
        return LLMResponse(
            text=out_text,
            model=self._model_name,
            provider=self.provider_name,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            thinking_tokens=th_tok,
            total_tokens=t_tok,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamEvent]:
        effective_max_output_tokens = self._effective_max_output_tokens(request)
        effective_reserve = max(0, effective_max_output_tokens - request.max_output_tokens)
        est_tokens = estimate_request_tokens(request, thinking_reserve=effective_reserve)
        pacer_entry = await self._pacer.acquire(est_tokens) if self._pacer else None

        url = f"{self._base_url}/models/{self._model_name}:streamGenerateContent"
        payload = _build_gemini_payload(
            request,
            thinking_level=self._thinking_level,
            thinking_budget=self._thinking_budget,
            effective_max_output_tokens=effective_max_output_tokens,
        )
        t0 = time.perf_counter()
        chunks: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        thinking_tokens = 0
        total_tokens = 0
        finish_reason: str | None = None

        try:
            async with (
                self._client() as client,
                client.stream(
                    "POST",
                    url,
                    headers=self._headers(),
                    params={"alt": "sse"},
                    json=payload,
                ) as resp,
            ):
                if resp.status_code == 429:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise _classify_429_error(body, resp.headers.get("Retry-After"))
                if resp.status_code >= 400:
                    raise LLMUnavailableError(f"Gemini API returned HTTP {resp.status_code}.")

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw_json = line[5:].strip()
                    if not raw_json or raw_json == "[DONE]":
                        continue
                    event_data = json.loads(raw_json)
                    delta, p_tok, c_tok, th_tok, t_tok, fin = _extract_gemini_text_and_usage(
                        event_data
                    )
                    if p_tok:
                        prompt_tokens = p_tok
                    if c_tok:
                        completion_tokens = c_tok
                    if th_tok:
                        thinking_tokens = th_tok
                    if t_tok:
                        total_tokens = t_tok
                    if fin:
                        finish_reason = fin
                    if delta:
                        chunks.append(delta)
                        yield LLMStreamEvent(kind="token", text=delta)
        except httpx.HTTPError as exc:
            raise LLMUnavailableError("Network error streaming from Gemini API.") from exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if total_tokens == 0:
            total_tokens = prompt_tokens + completion_tokens + thinking_tokens
        if self._pacer and pacer_entry is not None and total_tokens > 0:
            await self._pacer.reconcile(pacer_entry, total_tokens)

        if finish_reason == "MAX_TOKENS":
            logger.warning(
                "LLM stream truncated",
                extra={
                    "provider": self.provider_name,
                    "model": self._model_name,
                    "attempts": 1,
                    "max_output_tokens": effective_max_output_tokens,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "thinking_tokens": thinking_tokens,
                    "total_tokens": total_tokens,
                    "latency_ms": latency_ms,
                    "outcome": "truncated",
                    "error_code": "llm_output_truncated",
                },
            )
            raise LLMOutputTruncatedError()

        logger.info(
            "LLM stream completed",
            extra={
                "provider": self.provider_name,
                "model": self._model_name,
                "attempts": 1,
                "max_output_tokens": effective_max_output_tokens,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "thinking_tokens": thinking_tokens,
                "total_tokens": total_tokens,
                "latency_ms": latency_ms,
                "outcome": "ok",
            },
        )
        yield LLMStreamEvent(
            kind="done",
            response=LLMResponse(
                text="".join(chunks),
                model=self._model_name,
                provider=self.provider_name,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                thinking_tokens=thinking_tokens,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
                finish_reason=finish_reason,
            ),
        )


# --- Deterministic FakeLLMProvider (CI, unit tests, Playwright E2E) ---


class FakeLLMProvider:
    """Deterministic test/CI LLM provider (exempt from cloud consent gate)."""

    def __init__(
        self,
        *,
        model_name: str = "fake-llm-v1",
        fixed_response: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._fixed_response = fixed_response

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:
        return self._model_name

    def _build_reply(self, request: LLMRequest) -> str:
        if self._fixed_response is not None:
            return self._fixed_response
        last_user = next(
            (m.content for m in reversed(request.messages) if m.role == "user"),
            "",
        )
        if "<passage id=" in last_user:
            return (
                "VERDICT: ANSWERABLE\n"
                "Based on the retrieved passage, the relevant information is documented here [c1]."
            )
        return (
            "VERDICT: UNANSWERABLE\n"
            "The retrieved passages do not contain enough information to answer this question."
        )

    async def generate(self, request: LLMRequest) -> LLMResponse:
        t0 = time.perf_counter()
        reply = self._build_reply(request)
        p_tok = estimate_request_tokens(request) - request.max_output_tokens
        c_tok = max(1, len(reply.split()))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(
            "LLM call completed",
            extra={
                "provider": self.provider_name,
                "model": self._model_name,
                "prompt_tokens": max(1, p_tok),
                "completion_tokens": c_tok,
                "total_tokens": max(1, p_tok) + c_tok,
                "latency_ms": latency_ms,
                "outcome": "ok",
            },
        )
        return LLMResponse(
            text=reply,
            model=self._model_name,
            provider=self.provider_name,
            prompt_tokens=max(1, p_tok),
            completion_tokens=c_tok,
            total_tokens=max(1, p_tok) + c_tok,
            latency_ms=latency_ms,
            finish_reason="STOP",
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamEvent]:
        resp = await self.generate(request)
        for token in resp.text.splitlines(keepends=True):
            yield LLMStreamEvent(kind="token", text=token)
        yield LLMStreamEvent(kind="done", response=resp)


def create_llm_provider(
    settings: Settings,
    *,
    pacer: RateLimitPacer | None = None,
) -> LLMProvider:
    """Instantiate the configured LLM provider (never falls back silently)."""
    if settings.llm_provider == "fake":
        return FakeLLMProvider(model_name=settings.llm_model)
    api_key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
    active_pacer = (
        pacer
        if pacer is not None
        else RateLimitPacer(
            rpm_limit=settings.llm_rpm_limit,
            tpm_limit=settings.llm_tpm_limit,
        )
    )
    return GeminiProvider(
        api_key=api_key,
        model_name=settings.llm_model,
        base_url=settings.gemini_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
        pacer=active_pacer,
        thinking_level=settings.llm_thinking_level,
        thinking_budget=settings.llm_thinking_budget,
        thinking_token_reserve=settings.llm_thinking_token_reserve,
        max_retries=settings.llm_max_retries,
    )
