"""Unit and DB integration tests for Phase 4.1 LLMProvider, pacing, consent, and daily usage."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest
import yaml  # type: ignore[import-untyped]
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.llm import (
    DEFAULT_THINKING_TOKEN_RESERVE,
    HARD_MAX_OUTPUT_TOKENS_CEILING,
    FakeLLMProvider,
    GeminiProvider,
    LLMConsentRequiredError,
    LLMDailyQuotaExhaustedError,
    LLMMessage,
    LLMOutputTruncatedError,
    LLMRateLimitedError,
    LLMRequest,
    LLMUnavailableError,
    LLMUserDailyLimitError,
    RateLimitPacer,
    compute_effective_max_output_tokens,
    current_quota_day,
    parse_verdict_response,
    record_daily_llm_tokens,
    require_llm_consent,
    reserve_daily_llm_call,
)
from app.core.config import Settings
from app.models.llm_daily_usage import LlmDailyUsage
from app.models.user import User
from tests.conftest import make_settings


def test_fake_llm_provider_rejected_in_production() -> None:
    """MINDVAULT_LLM_PROVIDER=fake must only be permitted in development or test."""
    assert make_settings(environment="development", llm_provider="fake").llm_provider == "fake"
    assert make_settings(environment="test", llm_provider="fake").llm_provider == "fake"
    assert (
        make_settings(
            environment="production", embedding_backend="onnx", llm_provider="gemini"
        ).llm_provider
        == "gemini"
    )

    with pytest.raises(ValidationError, match="MINDVAULT_LLM_PROVIDER=fake"):
        make_settings(environment="production", embedding_backend="onnx", llm_provider="fake")


def test_parse_verdict_response_valid_and_malformed() -> None:
    ans = parse_verdict_response(
        "VERDICT: ANSWERABLE\nThe answer is 42 [c2] and confirmed [c1] [c2]."
    )
    assert ans.malformed is False
    assert ans.answerable is True
    assert ans.cited_markers == ("c2", "c1")
    assert "The answer is 42" in ans.body

    refusal = parse_verdict_response("verdict: unanswerable\nNot enough evidence.")
    assert refusal.malformed is False
    assert refusal.answerable is False
    assert refusal.cited_markers == ()

    malformed = parse_verdict_response("Here is an answer without a verdict header [c1].")
    assert malformed.malformed is True
    assert malformed.answerable is False
    assert malformed.cited_markers == ("c1",)

    empty = parse_verdict_response("   ")
    assert empty.malformed is True
    assert empty.answerable is False


@pytest.mark.asyncio
async def test_rate_limit_pacer_enforces_rpm_and_tpm() -> None:
    now = 100.0
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    pacer = RateLimitPacer(
        rpm_limit=2,
        tpm_limit=1_000,
        window_seconds=60.0,
        clock=fake_clock,
        sleeper=fake_sleep,
    )

    e1 = await pacer.acquire(400)
    await pacer.reconcile(e1, 450)
    e2 = await pacer.acquire(450)
    await pacer.reconcile(e2, 450)
    assert sleeps == []

    # 3rd call hits RPM=2 (and TPM=900+400 > 1000) -> waits until window expires at t=160.
    await pacer.acquire(400)
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(60.0, abs=0.1)


def test_consent_gate_required_for_all_providers_including_fake() -> None:
    # Both cloud and fake providers require explicit llm_cloud_consent=True on API paths.
    for pname in ("gemini", "fake"):
        with pytest.raises(LLMConsentRequiredError) as exc_info:
            require_llm_consent({}, provider_name=pname)
        assert exc_info.value.status_code == 403
        assert exc_info.value.code == "llm_consent_required"

        with pytest.raises(LLMConsentRequiredError):
            require_llm_consent({"llm_cloud_consent": False}, provider_name=pname)

        # Explicit True passes.
        require_llm_consent({"llm_cloud_consent": True}, provider_name=pname)

    # Dry-run bypass is honored ONLY for fake provider.
    require_llm_consent(None, provider_name="fake", bypass_for_dry_run=True)
    with pytest.raises(LLMConsentRequiredError):
        require_llm_consent(None, provider_name="gemini", bypass_for_dry_run=True)

    require_llm_consent({"llm_cloud_consent": True}, provider_name="gemini")


@pytest.mark.asyncio
async def test_gemini_provider_generate_stream_errors_and_privacy_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "super-secret-gemini-test-key-xyz"
    secret_prompt = "CONFIDENTIAL_PROMPT_TEXT_999"
    secret_answer = "VERDICT: ANSWERABLE\nCONFIDENTIAL_ANSWER_TEXT_888 [c1]"

    seen_headers: dict[str, str] = {}
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_headers.update(dict(request.headers))
        if "streamGenerateContent" in str(request.url):
            sse = (
                "data: "
                + json.dumps(
                    {
                        "candidates": [{"content": {"parts": [{"text": "VERDICT: ANSWERABLE\n"}]}}],
                    }
                )
                + "\n\n"
                + "data: "
                + json.dumps(
                    {
                        "candidates": [
                            {
                                "content": {"parts": [{"text": "Streamed body [c1]"}]},
                                "finishReason": "STOP",
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 25,
                            "candidatesTokenCount": 7,
                            "totalTokenCount": 32,
                        },
                    }
                )
                + "\n\n"
            )
            return httpx.Response(200, text=sse, headers={"Content-Type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": secret_answer}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 40,
                    "candidatesTokenCount": 12,
                    "totalTokenCount": 52,
                },
            },
        )

    provider = GeminiProvider(
        api_key=secret_key,
        model_name="gemma-4-31b-it",
        transport=httpx.MockTransport(handler),
    )
    req = LLMRequest(
        messages=(LLMMessage(role="user", content=secret_prompt),),
        system_instruction="Be grounded.",
    )

    with caplog.at_level(logging.INFO, logger="app.adapters.llm"):
        resp = await provider.generate(req)

    assert resp.text == secret_answer
    assert resp.prompt_tokens == 40
    assert resp.completion_tokens == 12
    assert resp.total_tokens == 52
    assert seen_headers.get("x-goog-api-key") == secret_key
    assert all(secret_key not in url for url in seen_urls)

    # Privacy guarantee: no prompt, answer, or API key in any log record.
    for rec in caplog.records:
        blob = f"{rec.getMessage()} {rec.__dict__}"
        assert secret_key not in blob
        assert secret_prompt not in blob
        assert secret_answer not in blob

    # Streaming works and emits tokens + done event.
    events = [ev async for ev in provider.stream(req)]
    assert [e.kind for e in events] == ["token", "token", "done"]
    assert events[-1].response is not None
    assert events[-1].response.total_tokens == 32

    # 429 daily quota vs per-minute rate limit vs 500 unavailable.
    daily_provider = GeminiProvider(
        api_key=secret_key,
        model_name="gemini-2.5-flash-lite",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                429,
                json={"error": {"message": "Quota exceeded for GenerateRequestsPerDayPerProject"}},
            )
        ),
    )
    with pytest.raises(LLMDailyQuotaExhaustedError) as daily_exc:
        await daily_provider.generate(req)
    assert daily_exc.value.code == "llm_daily_quota_exhausted"

    rpm_provider = GeminiProvider(
        api_key=secret_key,
        model_name="gemini-2.5-flash-lite",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                429,
                headers={"Retry-After": "15"},
                json={"error": {"message": "Resource exhausted: requests per minute limit"}},
            )
        ),
    )
    with pytest.raises(LLMRateLimitedError) as rpm_exc:
        await rpm_provider.generate(req)
    assert rpm_exc.value.code == "llm_rate_limited"
    assert rpm_exc.value.retry_after_seconds == 15

    err_provider = GeminiProvider(
        api_key=secret_key,
        model_name="gemini-2.5-flash-lite",
        transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="overloaded")),
    )
    with pytest.raises(LLMUnavailableError):
        await err_provider.generate(req)


@pytest.mark.asyncio
async def test_postgres_daily_usage_counter_and_pacific_midnight(
    db_session: AsyncSession,
) -> None:
    # Verify Pacific midnight boundary (PST = UTC-8 in December).
    before_midnight_pt = datetime(2026, 12, 9, 7, 59, 0, tzinfo=UTC)  # 2026-12-08 23:59 PT
    after_midnight_pt = datetime(2026, 12, 9, 8, 1, 0, tzinfo=UTC)  # 2026-12-09 00:01 PT
    assert current_quota_day("America/Los_Angeles", now=before_midnight_pt) == date(2026, 12, 8)
    assert current_quota_day("America/Los_Angeles", now=after_midnight_pt) == date(2026, 12, 9)

    user = User(email="quota-user@example.com", password_hash="not-a-real-hash")
    db_session.add(user)
    await db_session.flush()

    day1 = await reserve_daily_llm_call(
        db_session,
        user_id=user.id,
        model="gemma-4-31b-it",
        daily_limit=2,
        now=before_midnight_pt,
    )
    await record_daily_llm_tokens(
        db_session,
        user_id=user.id,
        usage_day=day1,
        model="gemma-4-31b-it",
        tokens=1500,
    )
    await reserve_daily_llm_call(
        db_session,
        user_id=user.id,
        model="gemma-4-31b-it",
        daily_limit=2,
        now=before_midnight_pt,
    )

    # 3rd call on the same Pacific day hits the per-user daily cap.
    with pytest.raises(LLMUserDailyLimitError) as limit_exc:
        await reserve_daily_llm_call(
            db_session,
            user_id=user.id,
            model="gemma-4-31b-it",
            daily_limit=2,
            now=before_midnight_pt,
        )
    assert limit_exc.value.status_code == 429
    assert limit_exc.value.code == "llm_user_daily_limit_reached"

    # After Pacific midnight, a fresh day starts cleanly.
    day2 = await reserve_daily_llm_call(
        db_session,
        user_id=user.id,
        model="gemma-4-31b-it",
        daily_limit=2,
        now=after_midnight_pt,
    )
    assert day2 == date(2026, 12, 9)

    row1 = (
        await db_session.execute(
            select(LlmDailyUsage).where(
                LlmDailyUsage.user_id == user.id,
                LlmDailyUsage.usage_day == date(2026, 12, 8),
            )
        )
    ).scalar_one()
    assert row1.calls == 2
    assert row1.tokens == 1500


@pytest.mark.asyncio
async def test_fake_llm_provider_generate_and_stream() -> None:
    fake = FakeLLMProvider()
    req_with_ctx = LLMRequest(
        messages=(LLMMessage(role="user", content='<passage id="c1">Earth orbits Sun.</passage>'),)
    )
    resp = await fake.generate(req_with_ctx)
    parsed = parse_verdict_response(resp.text)
    assert parsed.malformed is False
    assert parsed.answerable is True
    assert parsed.cited_markers == ("c1",)

    stream_events = [ev async for ev in fake.stream(req_with_ctx)]
    assert stream_events[-1].kind == "done"
    assert stream_events[-1].response is not None


@pytest.mark.asyncio
async def test_thinking_config_and_thinking_tokens_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Mutual exclusion in Settings.
    assert make_settings(llm_thinking_level="LOW").llm_thinking_level == "LOW"
    assert make_settings(llm_thinking_budget=128).llm_thinking_budget == 128
    with pytest.raises(ValidationError, match="MINDVAULT_LLM_THINKING_LEVEL"):
        make_settings(llm_thinking_level="LOW", llm_thinking_budget=128)

    captured_body: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "VERDICT: ANSWERABLE\nOk [c1]"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 50,
                    "candidatesTokenCount": 10,
                    "thoughtsTokenCount": 42,
                    "totalTokenCount": 102,
                },
            },
        )

    provider = GeminiProvider(
        api_key="test-key",
        model_name="gemini-3-flash-preview",
        thinking_level="LOW",
        transport=httpx.MockTransport(handler),
    )
    req = LLMRequest(messages=(LLMMessage(role="user", content="Hi"),))
    with caplog.at_level(logging.INFO, logger="app.adapters.llm"):
        resp = await provider.generate(req)

    gen_cfg = captured_body["generationConfig"]
    assert isinstance(gen_cfg, dict)
    assert gen_cfg["thinkingConfig"] == {"thinkingLevel": "LOW"}
    assert resp.thinking_tokens == 42
    done_logs = [r for r in caplog.records if r.getMessage() == "LLM call completed"]
    assert len(done_logs) == 1
    assert getattr(done_logs[0], "thinking_tokens", None) == 42
    assert getattr(done_logs[0], "attempts", None) == 1


@pytest.mark.asyncio
async def test_max_tokens_truncation_raises_llm_output_truncated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def trunc_handler(request: httpx.Request) -> httpx.Response:
        if "streamGenerateContent" in str(request.url):
            sse = (
                "data: "
                + json.dumps(
                    {
                        "candidates": [
                            {
                                "content": {"parts": [{"text": "VERDICT: ANSWERABLE\nCut off"}]},
                                "finishReason": "MAX_TOKENS",
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 30,
                            "candidatesTokenCount": 5,
                            "thoughtsTokenCount": 95,
                            "totalTokenCount": 130,
                        },
                    }
                )
                + "\n\n"
            )
            return httpx.Response(200, text=sse, headers={"Content-Type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "VERDICT: ANSWERABLE\nCut off"}]},
                        "finishReason": "MAX_TOKENS",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 30,
                    "candidatesTokenCount": 5,
                    "thoughtsTokenCount": 95,
                    "totalTokenCount": 130,
                },
            },
        )

    provider = GeminiProvider(
        api_key="test-key",
        model_name="gemini-3-flash-preview",
        transport=httpx.MockTransport(trunc_handler),
    )
    req = LLMRequest(messages=(LLMMessage(role="user", content="Q"),))

    with (
        caplog.at_level(logging.WARNING, logger="app.adapters.llm"),
        pytest.raises(LLMOutputTruncatedError) as gen_exc,
    ):
        await provider.generate(req)
    assert gen_exc.value.code == "llm_output_truncated"
    assert gen_exc.value.status_code == 502
    trunc_logs = [r for r in caplog.records if r.getMessage() == "LLM output truncated"]
    assert len(trunc_logs) == 1
    assert getattr(trunc_logs[0], "thinking_tokens", None) == 95

    with pytest.raises(LLMOutputTruncatedError) as stream_exc:
        async for _ in provider.stream(req):
            pass
    assert stream_exc.value.code == "llm_output_truncated"


@pytest.mark.asyncio
async def test_transient_503_and_timeout_bounded_retry_never_retries_429(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    # 1) 503 twice then 200 -> succeeds on attempt 3 with 2 backoff sleeps.
    call_count = 0

    def flaky_503(_req: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            return httpx.Response(503, text="service temporarily overloaded")
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "VERDICT: ANSWERABLE\nOk [c1]"}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
            },
        )

    provider = GeminiProvider(
        api_key="test-key",
        model_name="gemma-4-31b-it",
        max_retries=2,
        retry_base_seconds=0.1,
        sleeper=fake_sleep,
        transport=httpx.MockTransport(flaky_503),
    )
    req = LLMRequest(messages=(LLMMessage(role="user", content="Hi"),))
    with caplog.at_level(logging.INFO, logger="app.adapters.llm"):
        resp = await provider.generate(req)
    assert resp.text.startswith("VERDICT: ANSWERABLE")
    assert call_count == 3
    assert len(sleeps) == 2
    ok_logs = [r for r in caplog.records if r.getMessage() == "LLM call completed"]
    assert getattr(ok_logs[-1], "attempts", None) == 3

    # 2) Persistent timeout exhausts max_retries=2 (3 total attempts) -> LLMUnavailableError.
    sleeps.clear()
    timeout_calls = 0

    def always_timeout(_req: httpx.Request) -> httpx.Response:
        nonlocal timeout_calls
        timeout_calls += 1
        raise httpx.ReadTimeout("timed out")

    timeout_provider = GeminiProvider(
        api_key="test-key",
        model_name="gemma-4-31b-it",
        max_retries=2,
        retry_base_seconds=0.1,
        sleeper=fake_sleep,
        transport=httpx.MockTransport(always_timeout),
    )
    with pytest.raises(LLMUnavailableError):
        await timeout_provider.generate(req)
    assert timeout_calls == 3
    assert len(sleeps) == 2

    # 3) 429 is NEVER retried (1 attempt, 0 sleeps).
    sleeps.clear()
    rate_calls = 0

    def always_429(_req: httpx.Request) -> httpx.Response:
        nonlocal rate_calls
        rate_calls += 1
        return httpx.Response(429, json={"error": {"message": "per minute limit"}})

    rate_provider = GeminiProvider(
        api_key="test-key",
        model_name="gemini-3-flash-preview",
        max_retries=2,
        retry_base_seconds=0.1,
        sleeper=fake_sleep,
        transport=httpx.MockTransport(always_429),
    )
    with pytest.raises(LLMRateLimitedError):
        await rate_provider.generate(req)
    assert rate_calls == 1
    assert sleeps == []


@pytest.mark.asyncio
async def test_google_429_quota_failure_sanitised_bodies() -> None:
    req = LLMRequest(messages=(LLMMessage(role="user", content="Hi"),))

    # Sanitised Google QuotaFailure body for daily RPD exhaustion.
    daily_body = {
        "error": {
            "code": 429,
            "message": (
                "You exceeded your current quota, please check your plan and billing details."
            ),
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": (
                                "generativelanguage.googleapis.com/"
                                "generate_content_free_tier_requests"
                            ),
                            "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                            "quotaDimensions": {"location": "global", "model": "gemini-3-flash"},
                            "quotaValue": "20",
                        }
                    ],
                }
            ],
        }
    }
    daily_prov = GeminiProvider(
        api_key="test-key",
        model_name="gemini-3-flash-preview",
        max_retries=2,
        transport=httpx.MockTransport(lambda _r: httpx.Response(429, json=daily_body)),
    )
    with pytest.raises(LLMDailyQuotaExhaustedError) as daily_exc:
        await daily_prov.generate(req)
    assert daily_exc.value.code == "llm_daily_quota_exhausted"

    # Sanitised Google QuotaFailure body for per-minute RPM/TPM exhaustion.
    rpm_body = {
        "error": {
            "code": 429,
            "message": (
                "You exceeded your current quota, please check your plan and billing details."
            ),
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": (
                                "generativelanguage.googleapis.com/"
                                "generate_content_free_tier_input_token_count"
                            ),
                            "quotaId": "GenerateContentInputTokensPerModelPerMinute-FreeTier",
                            "quotaDimensions": {"location": "global", "model": "gemma-4-31b"},
                            "quotaValue": "16000",
                        }
                    ],
                }
            ],
        }
    }
    rpm_prov = GeminiProvider(
        api_key="test-key",
        model_name="gemma-4-31b-it",
        max_retries=2,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(429, headers={"Retry-After": "30"}, json=rpm_body)
        ),
    )
    with pytest.raises(LLMRateLimitedError) as rpm_exc:
        await rpm_prov.generate(req)
    assert rpm_exc.value.code == "llm_rate_limited"
    assert rpm_exc.value.retry_after_seconds == 30


def test_effective_max_output_tokens_with_and_without_thinking_and_ceiling() -> None:
    """Thinking reserve is added only when thinking is enabled and capped at hard ceiling."""
    assert DEFAULT_THINKING_TOKEN_RESERVE == 1536
    assert (
        compute_effective_max_output_tokens(
            600,
            thinking_level=None,
            thinking_budget=None,
            thinking_token_reserve=DEFAULT_THINKING_TOKEN_RESERVE,
        )
        == 600
    )
    assert (
        compute_effective_max_output_tokens(
            600,
            thinking_level=None,
            thinking_budget=0,
            thinking_token_reserve=DEFAULT_THINKING_TOKEN_RESERVE,
        )
        == 600
    )
    assert (
        compute_effective_max_output_tokens(
            600,
            thinking_level="LOW",
            thinking_budget=None,
            thinking_token_reserve=DEFAULT_THINKING_TOKEN_RESERVE,
        )
        == 600 + 1536
    )
    assert (
        compute_effective_max_output_tokens(
            600,
            thinking_level=None,
            thinking_budget=512,
            thinking_token_reserve=1500,
        )
        == 2100
    )
    # Runaway reserve is clamped to HARD_MAX_OUTPUT_TOKENS_CEILING.
    assert (
        compute_effective_max_output_tokens(
            600,
            thinking_level="HIGH",
            thinking_budget=None,
            thinking_token_reserve=10_000,
        )
        == HARD_MAX_OUTPUT_TOKENS_CEILING
    )


@pytest.mark.asyncio
async def test_gemini_provider_sends_effective_max_output_tokens_and_logs_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Mocked HTTP: verify maxOutputTokens with/without thinking, logging, and truncation."""
    captured_payloads: list[dict[str, object]] = []

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": "VERDICT: ANSWERABLE\nOk [c1]."}]},
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 12,
                    "thoughtsTokenCount": 200,
                    "totalTokenCount": 312,
                },
            },
        )

    req = LLMRequest(
        messages=(LLMMessage(role="user", content="Question"),),
        max_output_tokens=600,
    )

    # 1. With thinking enabled (thinking_level=LOW) -> maxOutputTokens = 600 + 1536 = 2136.
    prov_thinking = GeminiProvider(
        api_key="test-key",
        model_name="gemini-3-flash-preview",
        thinking_level="LOW",
        thinking_token_reserve=1536,
        transport=httpx.MockTransport(_ok_handler),
    )
    with caplog.at_level(logging.INFO, logger="app.adapters.llm"):
        await prov_thinking.generate(req)

    gen_cfg_thinking = captured_payloads[0]["generationConfig"]
    assert isinstance(gen_cfg_thinking, dict)
    assert gen_cfg_thinking["maxOutputTokens"] == 2136
    assert gen_cfg_thinking["thinkingConfig"] == {"thinkingLevel": "LOW"}
    completed_records = [r for r in caplog.records if r.getMessage() == "LLM call completed"]
    assert completed_records[-1].__dict__["max_output_tokens"] == 2136

    # 2. Without thinking -> maxOutputTokens stays 600 and no thinkingConfig sent.
    prov_plain = GeminiProvider(
        api_key="test-key",
        model_name="gemma-4-31b-it",
        thinking_level=None,
        thinking_budget=None,
        thinking_token_reserve=1536,
        transport=httpx.MockTransport(_ok_handler),
    )
    with caplog.at_level(logging.INFO, logger="app.adapters.llm"):
        await prov_plain.generate(req)

    gen_cfg_plain = captured_payloads[1]["generationConfig"]
    assert isinstance(gen_cfg_plain, dict)
    assert gen_cfg_plain["maxOutputTokens"] == 600
    assert "thinkingConfig" not in gen_cfg_plain
    completed_records = [r for r in caplog.records if r.getMessage() == "LLM call completed"]
    assert completed_records[-1].__dict__["max_output_tokens"] == 600

    # 3. Truncation detection still raises LLMOutputTruncatedError and logs max_output_tokens.
    def _trunc_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "MAX_TOKENS",
                        "content": {"parts": [{"text": "VERDICT: ANSWERABLE\nCut off"}]},
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 36,
                    "thoughtsTokenCount": 2100,
                    "totalTokenCount": 2236,
                },
            },
        )

    prov_trunc = GeminiProvider(
        api_key="test-key",
        model_name="gemini-3-flash-preview",
        thinking_level="LOW",
        thinking_token_reserve=1536,
        transport=httpx.MockTransport(_trunc_handler),
    )
    with (
        caplog.at_level(logging.WARNING, logger="app.adapters.llm"),
        pytest.raises(LLMOutputTruncatedError),
    ):
        await prov_trunc.generate(req)
    trunc_records = [r for r in caplog.records if r.getMessage() == "LLM output truncated"]
    assert trunc_records[-1].__dict__["max_output_tokens"] == 2136


def test_all_llm_settings_passed_in_compose_and_documented_in_env_example() -> None:
    """Every MINDVAULT_LLM_* field in Settings must exist in docker-compose.yml & .env.example."""
    repo_root = Path(__file__).resolve().parents[2]
    compose_path = repo_root / "docker-compose.yml"
    env_example_path = repo_root / ".env.example"

    expected_env_vars = {
        f"MINDVAULT_{field_name.upper()}"
        for field_name in Settings.model_fields
        if field_name.startswith("llm_")
    }
    assert expected_env_vars, "Expected at least one llm_* field in Settings"

    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    api_env = compose["services"]["api"]["environment"]
    api_env_keys = set(api_env.keys()) if isinstance(api_env, dict) else set()

    missing_in_compose = sorted(expected_env_vars - api_env_keys)
    assert not missing_in_compose, (
        f"MINDVAULT_LLM_* fields missing from docker-compose.yml api.environment: "
        f"{missing_in_compose}"
    )

    # Confirm non-api services never receive GEMINI_API_KEY or MINDVAULT_LLM_* vars.
    for svc_name in ("worker", "beat", "web"):
        svc_env = compose["services"][svc_name].get("environment") or {}
        svc_keys = set(svc_env.keys()) if isinstance(svc_env, dict) else set()
        leaked = sorted((svc_keys & expected_env_vars) | (svc_keys & {"GEMINI_API_KEY"}))
        assert not leaked, f"LLM env vars leaked into {svc_name}: {leaked}"

    env_example_text = env_example_path.read_text(encoding="utf-8")
    documented_vars = set(re.findall(r"\b(MINDVAULT_LLM_[A-Z0-9_]+)\b", env_example_text))
    missing_in_example = sorted(expected_env_vars - documented_vars)
    assert not missing_in_example, (
        f"MINDVAULT_LLM_* fields missing from .env.example: {missing_in_example}"
    )

    # Default provider in Settings, docker-compose.yml, and .env.example must never be "fake".
    assert Settings.model_fields["llm_provider"].default == "gemini"
    assert "MINDVAULT_LLM_PROVIDER=fake" not in env_example_text
    assert api_env.get("MINDVAULT_LLM_PROVIDER") != "fake"
    assert ":-fake" not in str(api_env.get("MINDVAULT_LLM_PROVIDER", ""))

    # Empty strings (as passed by Compose `${VAR:-}`) must normalize to None on optional fields.
    s = make_settings(
        llm_fallback_model="",
        llm_thinking_level="",
        llm_thinking_budget="",
    )
    assert s.llm_fallback_model is None
    assert s.llm_thinking_level is None
    assert s.llm_thinking_budget is None
    assert s.llm_thinking_token_reserve == 1536
