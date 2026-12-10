/** Same-origin API client with cross-tab single-flight refresh, logout locking,
 * user-switch guards, and retry-safe uploads.
 *
 * Security & browser notes:
 * - Auth cookies (mv_access, mv_refresh) are HttpOnly and never read by JS.
 * - Only non-sensitive coordination metadata (userId, timestamps) is stored in
 *   localStorage (with an in-memory fallback if storage is blocked).
 * - Cross-tab serialization uses the Web Locks API (`navigator.locks`), which
 *   requires a secure context (HTTPS or localhost/127.0.0.1). Plain HTTP on a
 *   non-localhost address is unsupported; if Web Locks is unavailable we fall
 *   back to an in-tab mutex with a one-time console warning.
 */

import type {
  ApiErrorEnvelope,
  ChunkListResponse,
  CollectionItem,
  CollectionListResponse,
  ConversationItem,
  ConversationListResponse,
  DocumentItem,
  DocumentListResponse,
  IngestionJobItem,
  MessageExchangeResponse,
  MessageListResponse,
  SearchRequest,
  SearchResponse,
  User,
} from "@/lib/types";

const AUTH_LOCK_NAME = "mindvault-auth-refresh";
const AUTH_CHANNEL_NAME = "mindvault-auth";
const AUTH_META_STORAGE_KEY = "mindvault_auth_meta_v1";

export class ApiError extends Error {
  status: number;
  code: string;
  retryable: boolean;
  retryAfterSeconds?: number;
  details?: Record<string, unknown> | Array<Record<string, unknown>>;

  constructor(
    message: string,
    status: number,
    code: string,
    retryable = false,
    retryAfterSeconds?: number,
    details?: Record<string, unknown> | Array<Record<string, unknown>>,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.retryable = retryable;
    this.retryAfterSeconds = retryAfterSeconds;
    this.details = details;
  }
}

interface AuthMeta {
  userId: string | null;
  refreshedAt: number;
  loggedOutAt: number;
}

export type AuthEvent =
  | { type: "login"; userId: string }
  | { type: "logout"; userId: null };

type AuthListener = (event: AuthEvent) => void;

const listeners = new Set<AuthListener>();
let memoryMeta: AuthMeta = { userId: null, refreshedAt: 0, loggedOutAt: 0 };
let warnedMissingLocks = false;
let inTabLockChain: Promise<unknown> = Promise.resolve();
let channel: BroadcastChannel | null = null;

function readAuthMeta(): AuthMeta {
  if (typeof window === "undefined") return memoryMeta;
  try {
    const raw = window.localStorage.getItem(AUTH_META_STORAGE_KEY);
    if (!raw) return memoryMeta;
    const parsed = JSON.parse(raw) as Partial<AuthMeta>;
    const next: AuthMeta = {
      userId: typeof parsed.userId === "string" ? parsed.userId : null,
      refreshedAt: typeof parsed.refreshedAt === "number" ? parsed.refreshedAt : 0,
      loggedOutAt: typeof parsed.loggedOutAt === "number" ? parsed.loggedOutAt : 0,
    };
    memoryMeta = next;
    return next;
  } catch {
    return memoryMeta;
  }
}

function writeAuthMeta(next: AuthMeta): void {
  memoryMeta = next;
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(AUTH_META_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // localStorage unavailable (private mode / blocked storage); memory fallback stays active.
  }
}

export function getCurrentUserId(): string | null {
  return readAuthMeta().userId;
}

export function syncCurrentUserId(userId: string | null): void {
  const prev = readAuthMeta();
  writeAuthMeta({ ...prev, userId });
}

function emitLocal(event: AuthEvent): void {
  for (const listener of listeners) {
    listener(event);
  }
}

function ensureChannel(): BroadcastChannel | null {
  if (typeof window === "undefined" || typeof BroadcastChannel === "undefined") {
    return null;
  }
  if (!channel) {
    channel = new BroadcastChannel(AUTH_CHANNEL_NAME);
    channel.onmessage = (msg: MessageEvent<AuthEvent>) => {
      const event = msg.data;
      if (!event || (event.type !== "login" && event.type !== "logout")) return;
      const prev = readAuthMeta();
      if (event.type === "logout") {
        writeAuthMeta({ ...prev, userId: null, loggedOutAt: Date.now() });
      } else {
        writeAuthMeta({ ...prev, userId: event.userId, refreshedAt: Date.now() });
      }
      emitLocal(event);
    };
  }
  return channel;
}

function broadcastAuthEvent(event: AuthEvent): void {
  emitLocal(event);
  try {
    ensureChannel()?.postMessage(event);
  } catch {
    // Ignore BroadcastChannel errors in restricted contexts.
  }
}

export function subscribeAuthEvents(listener: AuthListener): () => void {
  ensureChannel();
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Serialize refresh and logout across all tabs via Web Locks, with in-tab fallback. */
async function withAuthLock<T>(fn: () => Promise<T>): Promise<T> {
  if (
    typeof navigator !== "undefined" &&
    "locks" in navigator &&
    navigator.locks &&
    typeof navigator.locks.request === "function"
  ) {
    return navigator.locks.request(AUTH_LOCK_NAME, async () => fn());
  }

  if (!warnedMissingLocks && typeof console !== "undefined") {
    warnedMissingLocks = true;
    console.warn(
      "Web Locks API unavailable (plain HTTP on a non-localhost address is unsupported). " +
        "Falling back to single-tab refresh locking.",
    );
  }

  const prev = inTabLockChain;
  let release!: () => void;
  inTabLockChain = new Promise<void>((resolve) => {
    release = resolve;
  });
  await prev;
  try {
    return await fn();
  } finally {
    release();
  }
}

type RefreshResult =
  | { outcome: "refreshed"; userId: string | null }
  | { outcome: "logged_out" }
  | { outcome: "user_changed"; userId: string | null }
  | { outcome: "transient_error"; error: ApiError };

let inFlightRefresh: Promise<RefreshResult> | null = null;

async function parseApiError(response: Response): Promise<ApiError> {
  let code = "request_failed";
  let message = `Request failed (${response.status})`;
  let details: Record<string, unknown> | Array<Record<string, unknown>> | undefined;

  const retryAfterHeader = response.headers.get("retry-after");
  const parsedRetry = retryAfterHeader ? Number.parseInt(retryAfterHeader, 10) : NaN;
  const retryAfterSeconds = Number.isFinite(parsedRetry) ? parsedRetry : undefined;

  try {
    const data = (await response.json()) as ApiErrorEnvelope;
    if (data?.error) {
      if (data.error.code) code = data.error.code;
      if (data.error.message) message = data.error.message;
      if (data.error.details) details = data.error.details;
    }
  } catch {
    // Non-JSON error body (e.g. proxy 502).
  }

  if (response.status === 429 && retryAfterSeconds) {
    message = `${message} Try again in ${retryAfterSeconds}s.`;
  }

  const retryable = response.status === 429 || response.status >= 500;
  return new ApiError(message, response.status, code, retryable, retryAfterSeconds, details);
}

async function coordinateRefresh(
  requestStartedAt: number,
  startedUserId: string | null,
): Promise<RefreshResult> {
  if (inFlightRefresh) {
    return inFlightRefresh;
  }

  const run = withAuthLock<RefreshResult>(async () => {
    const meta = readAuthMeta();

    // Another tab logged out after this request started -> do not refresh.
    if (meta.loggedOutAt >= requestStartedAt) {
      return { outcome: "logged_out" };
    }

    // Another tab already refreshed after this request started -> reuse fresh cookie.
    if (meta.refreshedAt >= requestStartedAt) {
      if (startedUserId !== null && meta.userId !== startedUserId) {
        return { outcome: "user_changed", userId: meta.userId };
      }
      return { outcome: "refreshed", userId: meta.userId };
    }

    let res: Response;
    try {
      res = await fetch("/api/v1/auth/refresh", {
        method: "POST",
        credentials: "same-origin",
        cache: "no-store",
      });
    } catch {
      // Network error -> keep session and let user retry.
      return {
        outcome: "transient_error",
        error: new ApiError(
          "Temporary network error while refreshing session. Please retry.",
          0,
          "network_error",
          true,
        ),
      };
    }

    if (res.status === 401) {
      writeAuthMeta({ ...meta, userId: null, loggedOutAt: Date.now() });
      broadcastAuthEvent({ type: "logout", userId: null });
      return { outcome: "logged_out" };
    }

    if (!res.ok) {
      // 429 or 5xx -> keep session and surface retryable error.
      const err = await parseApiError(res);
      return { outcome: "transient_error", error: err };
    }

    const user = (await res.json()) as User;
    writeAuthMeta({ ...meta, userId: user.id, refreshedAt: Date.now() });

    if (startedUserId !== null && user.id !== startedUserId) {
      broadcastAuthEvent({ type: "login", userId: user.id });
      return { outcome: "user_changed", userId: user.id };
    }

    return { outcome: "refreshed", userId: user.id };
  });

  inFlightRefresh = run;
  try {
    return await run;
  } finally {
    inFlightRefresh = null;
  }
}

export interface ApiFetchOptions {
  method?: string;
  headers?: Record<string, string>;
  body?: BodyInit;
  /** Rebuilds the request body on retry (required for multipart FormData uploads). */
  bodyFactory?: () => BodyInit;
  skipAuthRefresh?: boolean;
  signal?: AbortSignal;
}

export async function apiFetch(path: string, options: ApiFetchOptions = {}): Promise<Response> {
  const {
    method = "GET",
    headers = {},
    body,
    bodyFactory,
    skipAuthRefresh = false,
    signal,
  } = options;
  const isAuthPath = path.startsWith("/api/v1/auth/");
  const startedAt = Date.now();
  const startedUserId = getCurrentUserId();

  const sendOnce = async (): Promise<Response> => {
    const requestBody = bodyFactory ? bodyFactory() : body;
    try {
      return await fetch(path, {
        method,
        headers,
        body: requestBody,
        credentials: "same-origin",
        cache: "no-store",
        signal,
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        throw err;
      }
      throw new ApiError(
        "Network error contacting MindVault API. Please check your connection and retry.",
        0,
        "network_error",
        true,
      );
    }
  };

  let res = await sendOnce();

  if (res.status === 401 && !skipAuthRefresh && !isAuthPath) {
    const refresh = await coordinateRefresh(startedAt, startedUserId);
    if (refresh.outcome === "transient_error") {
      throw refresh.error;
    }
    if (refresh.outcome === "user_changed") {
      throw new ApiError(
        "Signed-in account changed in another tab. Request was cancelled.",
        409,
        "user_changed",
        false,
      );
    }
    if (refresh.outcome === "logged_out") {
      throw new ApiError("Your session has expired. Please sign in again.", 401, "unauthorized");
    }

    // Double-check user ID did not change before retrying (critical for uploads).
    if (startedUserId !== null && getCurrentUserId() !== startedUserId) {
      throw new ApiError(
        "Signed-in account changed in another tab. Request was cancelled.",
        409,
        "user_changed",
        false,
      );
    }

    res = await sendOnce();
  }

  if (!res.ok) {
    throw await parseApiError(res);
  }

  return res;
}

async function apiJson<T>(path: string, options?: ApiFetchOptions): Promise<T> {
  const res = await apiFetch(path, options);
  return (await res.json()) as T;
}

// --- Auth API ---

export async function registerAccount(payload: {
  email: string;
  password: string;
  display_name?: string;
}): Promise<User> {
  const user = await apiJson<User>("/api/v1/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    skipAuthRefresh: true,
  });
  writeAuthMeta({ userId: user.id, refreshedAt: Date.now(), loggedOutAt: 0 });
  broadcastAuthEvent({ type: "login", userId: user.id });
  return user;
}

export async function loginAccount(payload: { email: string; password: string }): Promise<User> {
  const user = await apiJson<User>("/api/v1/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    skipAuthRefresh: true,
  });
  writeAuthMeta({ userId: user.id, refreshedAt: Date.now(), loggedOutAt: 0 });
  broadcastAuthEvent({ type: "login", userId: user.id });
  return user;
}

export async function logoutAccount(): Promise<void> {
  await withAuthLock(async () => {
    const meta = readAuthMeta();
    try {
      await fetch("/api/v1/auth/logout", {
        method: "POST",
        credentials: "same-origin",
        cache: "no-store",
      });
    } catch {
      // Even if network fails, clear client state so the user is logged out locally.
    }
    writeAuthMeta({ ...meta, userId: null, loggedOutAt: Date.now() });
    broadcastAuthEvent({ type: "logout", userId: null });
  });
}

export async function fetchCurrentUser(): Promise<User> {
  const user = await apiJson<User>("/api/v1/users/me");
  syncCurrentUserId(user.id);
  return user;
}

// --- Documents API ---

export async function listDocuments(
  limit = 20,
  cursor?: string | null,
): Promise<DocumentListResponse> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (cursor) params.set("cursor", cursor);
  return apiJson<DocumentListResponse>(`/api/v1/documents?${params.toString()}`);
}

export async function getDocument(documentId: string): Promise<DocumentItem> {
  return apiJson<DocumentItem>(`/api/v1/documents/${documentId}`);
}

export async function uploadDocument(file: File, title?: string): Promise<DocumentItem> {
  return apiJson<DocumentItem>("/api/v1/documents", {
    method: "POST",
    // Rebuild FormData from the reusable File handle if a 401 triggers refresh + retry.
    bodyFactory: () => {
      const form = new FormData();
      form.append("file", file, file.name);
      if (title && title.trim()) {
        form.append("title", title.trim());
      }
      return form;
    },
  });
}

export async function renameDocument(documentId: string, title: string): Promise<DocumentItem> {
  return apiJson<DocumentItem>(`/api/v1/documents/${documentId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
}

export async function deleteDocument(documentId: string): Promise<void> {
  await apiFetch(`/api/v1/documents/${documentId}`, { method: "DELETE" });
}

export async function downloadDocumentFile(doc: DocumentItem): Promise<void> {
  const res = await apiFetch(`/api/v1/documents/${doc.id}/download`);
  const blob = await res.blob();
  const objectUrl = URL.createObjectURL(blob);
  try {
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = doc.original_filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export async function reprocessDocument(documentId: string): Promise<IngestionJobItem> {
  return apiJson<IngestionJobItem>(`/api/v1/documents/${documentId}/reprocess`, {
    method: "POST",
  });
}

export async function listDocumentChunks(
  documentId: string,
  limit = 20,
  offset = 0,
): Promise<ChunkListResponse> {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  return apiJson<ChunkListResponse>(
    `/api/v1/documents/${documentId}/chunks?${params.toString()}`,
  );
}

// --- Collections API ---

export async function listCollections(
  limit = 20,
  cursor?: string | null,
): Promise<CollectionListResponse> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (cursor) params.set("cursor", cursor);
  return apiJson<CollectionListResponse>(`/api/v1/collections?${params.toString()}`);
}

export async function createCollection(payload: {
  name: string;
  description?: string | null;
}): Promise<CollectionItem> {
  return apiJson<CollectionItem>("/api/v1/collections", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function updateCollection(
  collectionId: string,
  payload: { name?: string; description?: string | null },
): Promise<CollectionItem> {
  return apiJson<CollectionItem>(`/api/v1/collections/${collectionId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function deleteCollection(collectionId: string): Promise<void> {
  await apiFetch(`/api/v1/collections/${collectionId}`, { method: "DELETE" });
}

export async function listCollectionDocuments(
  collectionId: string,
  limit = 20,
  cursor?: string | null,
): Promise<DocumentListResponse> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (cursor) params.set("cursor", cursor);
  return apiJson<DocumentListResponse>(
    `/api/v1/collections/${collectionId}/documents?${params.toString()}`,
  );
}

export async function addDocumentToCollection(
  collectionId: string,
  documentId: string,
): Promise<void> {
  await apiFetch(`/api/v1/collections/${collectionId}/documents/${documentId}`, {
    method: "POST",
  });
}

export async function removeDocumentFromCollection(
  collectionId: string,
  documentId: string,
): Promise<void> {
  await apiFetch(`/api/v1/collections/${collectionId}/documents/${documentId}`, {
    method: "DELETE",
  });
}

// --- Search API ---

export async function searchDocuments(
  payload: SearchRequest,
  signal?: AbortSignal,
): Promise<SearchResponse> {
  return apiJson<SearchResponse>("/api/v1/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}

// --- User consent & Conversations / Chat API (Phase 4) ---

export async function updateUserConsent(enabled: boolean): Promise<User> {
  return apiJson<User>("/api/v1/users/me", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ llm_cloud_consent: enabled }),
  });
}

export async function listConversations(
  limit = 50,
  cursor?: string | null,
): Promise<ConversationListResponse> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (cursor) params.set("cursor", cursor);
  return apiJson<ConversationListResponse>(`/api/v1/conversations?${params.toString()}`);
}

export async function createConversation(title?: string): Promise<ConversationItem> {
  return apiJson<ConversationItem>("/api/v1/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(title ? { title } : {}),
  });
}

export async function deleteConversation(conversationId: string): Promise<void> {
  const res = await apiFetch(`/api/v1/conversations/${conversationId}`, {
    method: "DELETE",
  });
  if (!res.ok) {
    throw await parseApiError(res);
  }
}

export async function listMessages(
  conversationId: string,
  limit = 100,
  cursor?: string | null,
): Promise<MessageListResponse> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (cursor) params.set("cursor", cursor);
  return apiJson<MessageListResponse>(
    `/api/v1/conversations/${conversationId}/messages?${params.toString()}`,
  );
}

export async function postConversationMessage(
  conversationId: string,
  content: string,
  signal?: AbortSignal,
): Promise<MessageExchangeResponse> {
  return apiJson<MessageExchangeResponse>(`/api/v1/conversations/${conversationId}/messages`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ content }),
    signal,
  });
}
