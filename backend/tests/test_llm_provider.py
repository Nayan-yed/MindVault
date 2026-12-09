"""Unit and DB integration tests for Phase 4.1 LLMProvider, pacing, consent, and daily usage."""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime

import httpx
import pytest
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.llm import (
    FakeLLMProvider,
    GeminiProvider,
    LLMConsentRequiredError,
    LLMDailyQuotaExhaustedError,
    LLMMessage,
    LLMRateLimitedError,
    LLMRequest,
    LLMUnavailableError,
    LLMUserDailyLimitError,
    RateLimitPacer,
    current_quota_day,
    parse_verdict_response,
    record_daily_llm_tokens,
    require_llm_consent,
    reserve_daily_llm_call,
)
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


def test_consent_gate_and_fake_exemption() -> None:
    # Fake provider is always exempt.
    require_llm_consent(None, provider_name="fake")
    require_llm_consent({"llm_cloud_consent": False}, provider_name="fake")

    # Cloud provider requires explicit llm_cloud_consent=True.
    with pytest.raises(LLMConsentRequiredError) as exc_info:
        require_llm_consent({}, provider_name="gemini")
    assert exc_info.value.status_code == 403
    assert exc_info.value.code == "llm_consent_required"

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
