import assert from "node:assert/strict";
import test from "node:test";
import { mapChatError } from "./chat-errors.ts";

test("maps llm_consent_required to requiresConsent without retry", () => {
  const res = mapChatError({ code: "llm_consent_required", status: 403 });
  assert.equal(res.requiresConsent, true);
  assert.equal(res.canRetry, false);
  assert.equal(res.code, "llm_consent_required");
});

test("maps llm_rate_limited to wait-and-retry message", () => {
  const res = mapChatError({ code: "llm_rate_limited", status: 429 });
  assert.equal(res.canRetry, true);
  assert.equal(res.requiresConsent, false);
  assert.match(res.message, /wait/i);
});

test("maps llm_daily_quota_exhausted with no retry button", () => {
  const res = mapChatError({ code: "llm_daily_quota_exhausted", status: 429 });
  assert.equal(res.canRetry, false);
  assert.equal(res.requiresConsent, false);
  assert.match(res.message, /daily/i);
});

test("maps llm_user_daily_limit_reached with no retry button", () => {
  const res = mapChatError({ code: "llm_user_daily_limit_reached", status: 429 });
  assert.equal(res.canRetry, false);
  assert.equal(res.requiresConsent, false);
  assert.match(res.message, /daily/i);
});

test("maps llm_unavailable and network_error with retry button", () => {
  const unavail = mapChatError({ code: "llm_unavailable", status: 503 });
  assert.equal(unavail.canRetry, true);
  assert.match(unavail.message, /unavailable/i);

  const net = mapChatError({ code: "network_error", status: 0 });
  assert.equal(net.canRetry, true);
});

test("maps llm_output_truncated to retry once, then try rephrasing without retry", () => {
  const first = mapChatError({ code: "llm_output_truncated", status: 502 }, { truncatedRetryCount: 0 });
  assert.equal(first.canRetry, true);
  assert.equal(first.isTruncated, true);

  const afterRetry = mapChatError(
    { code: "llm_output_truncated", status: 502 },
    { truncatedRetryCount: 1 },
  );
  assert.equal(afterRetry.canRetry, false);
  assert.equal(afterRetry.isTruncated, true);
  assert.match(afterRetry.message, /rephras/i);
});
