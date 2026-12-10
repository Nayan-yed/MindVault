/** Plain-language error mapping for Chat / RAG endpoints (Phase 4.6). */

export interface ChatErrorLike {
  code?: string;
  status?: number;
  message?: string;
}

export interface ChatErrorDisplay {
  code: string;
  message: string;
  canRetry: boolean;
  requiresConsent: boolean;
  isTruncated: boolean;
}

export interface MapChatErrorOptions {
  /** Number of retries already attempted for llm_output_truncated on this question. */
  truncatedRetryCount?: number;
}

export function mapChatError(
  err: unknown,
  options: MapChatErrorOptions = {},
): ChatErrorDisplay {
  const truncatedRetryCount = options.truncatedRetryCount ?? 0;
  const parsed = (
    typeof err === "object" && err !== null ? (err as ChatErrorLike) : {}
  );
  const code = typeof parsed.code === "string" ? parsed.code : "";
  const status = typeof parsed.status === "number" ? parsed.status : 0;

  if (code === "llm_consent_required" || (status === 403 && code === "llm_consent_required")) {
    return {
      code: "llm_consent_required",
      message: "Cloud AI consent is required before sending questions about your documents.",
      canRetry: false,
      requiresConsent: true,
      isTruncated: false,
    };
  }

  if (code === "llm_rate_limited") {
    return {
      code,
      message: "Too many requests right now. Wait a few seconds and try again.",
      canRetry: true,
      requiresConsent: false,
      isTruncated: false,
    };
  }

  if (code === "llm_daily_quota_exhausted") {
    return {
      code,
      message:
        "The daily free-tier AI quota has been reached. Quota resets at Pacific midnight.",
      canRetry: false,
      requiresConsent: false,
      isTruncated: false,
    };
  }

  if (code === "llm_user_daily_limit_reached") {
    return {
      code,
      message:
        "You have reached your daily question limit for this account. The limit resets at Pacific midnight.",
      canRetry: false,
      requiresConsent: false,
      isTruncated: false,
    };
  }

  if (code === "llm_output_truncated") {
    if (truncatedRetryCount >= 1) {
      return {
        code,
        message:
          "The answer was cut off again before finishing. Try rephrasing your question more specifically.",
        canRetry: false,
        requiresConsent: false,
        isTruncated: true,
      };
    }
    return {
      code,
      message: "The answer was cut off before completion. You can retry once.",
      canRetry: true,
      requiresConsent: false,
      isTruncated: true,
    };
  }

  if (code === "llm_unavailable" || code === "network_error" || status === 503 || status === 0) {
    return {
      code: code || "llm_unavailable",
      message: "The AI service is temporarily unavailable. Please try again in a moment.",
      canRetry: true,
      requiresConsent: false,
      isTruncated: false,
    };
  }

  if (status === 422) {
    return {
      code: code || "validation_error",
      message:
        typeof parsed.message === "string" && parsed.message.trim()
          ? parsed.message
          : "Please enter a valid question.",
      canRetry: false,
      requiresConsent: false,
      isTruncated: false,
    };
  }

  return {
    code: code || "unknown_error",
    message:
      typeof parsed.message === "string" && parsed.message.trim()
        ? parsed.message
        : "Something went wrong while generating an answer. Please try again.",
    canRetry: status >= 500 || status === 429,
    requiresConsent: false,
    isTruncated: false,
  };
}
