"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { useAuth } from "@/components/auth-provider";
import { ChatConsentDialog } from "@/components/chat-consent-dialog";
import { ChatMessage } from "@/components/chat-message";
import { ErrorBanner } from "@/components/error-banner";
import {
  createConversation,
  deleteConversation,
  listConversations,
  listMessages,
  postConversationMessage,
  updateUserConsent,
} from "@/lib/api-client";
import { mapChatError, type ChatErrorDisplay } from "@/lib/chat-errors";
import type { ChatMessageItem, ConversationItem } from "@/lib/types";

interface FailedTurnState {
  question: string;
  error: ChatErrorDisplay;
  truncatedRetryCount: number;
}

export default function ChatPage() {
  const { user, setUser } = useAuth();
  const hasConsent = user?.settings?.llm_cloud_consent === true;

  // Conversations sidebar state
  const [conversations, setConversations] = useState<ConversationItem[]>([]);
  const [loadingConvs, setLoadingConvs] = useState(true);
  const [selectedConvId, setSelectedConvId] = useState<string | null>(null);
  const [mobileListOpen, setMobileListOpen] = useState(false);
  const [deletingConvId, setDeletingConvId] = useState<string | null>(null);

  // Active thread state
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [loadingMessages, setLoadingMessages] = useState(false);
  const [draft, setDraft] = useState("");
  const [pendingConvIds, setPendingConvIds] = useState<Record<string, boolean>>({});
  const inFlightRef = useRef<Set<string>>(new Set());
  const [optimisticQuestion, setOptimisticQuestion] = useState<string | null>(null);
  const [failedTurn, setFailedTurn] = useState<FailedTurnState | null>(null);
  const [pageError, setPageError] = useState<string | null>(null);

  // Consent dialog & settings toggle state
  const [consentDialogOpen, setConsentDialogOpen] = useState(false);
  const [pendingQuestionAfterConsent, setPendingQuestionAfterConsent] = useState<string | null>(
    null,
  );
  const [savingConsent, setSavingConsent] = useState(false);
  const [consentError, setConsentError] = useState<string | null>(null);
  const [consentStatusMsg, setConsentStatusMsg] = useState<string | null>(null);

  const threadEndRef = useRef<HTMLDivElement | null>(null);
  const composerRef = useRef<HTMLTextAreaElement | null>(null);
  const skipNextLoadConvIdRef = useRef<string | null>(null);

  const isSelectedPending = selectedConvId ? Boolean(pendingConvIds[selectedConvId]) : false;

  const refreshConversations = useCallback(async () => {
    try {
      const resp = await listConversations(50);
      setConversations(resp.items);
    } catch (err) {
      setPageError(err instanceof Error ? err.message : "Failed to load conversations.");
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const resp = await listConversations(50);
        if (cancelled) return;
        setConversations(resp.items);
        setSelectedConvId((prev) => prev ?? resp.items[0]?.id ?? null);
      } catch (err) {
        if (!cancelled) {
          setPageError(err instanceof Error ? err.message : "Failed to load conversations.");
        }
      } finally {
        if (!cancelled) {
          setLoadingConvs(false);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!selectedConvId) return;
    if (skipNextLoadConvIdRef.current === selectedConvId) {
      skipNextLoadConvIdRef.current = null;
      return;
    }
    let cancelled = false;
    void (async () => {
      setLoadingMessages(true);
      setPageError(null);
      setFailedTurn(null);
      try {
        const resp = await listMessages(selectedConvId, 100);
        if (cancelled) return;
        const visible = resp.items.filter(
          (m) => !(m.role === "assistant" && (m.status === "failed" || m.status === "truncated")),
        );
        setMessages(visible);
      } catch (err) {
        if (!cancelled) {
          setPageError(err instanceof Error ? err.message : "Failed to load messages.");
          setMessages([]);
        }
      } finally {
        if (!cancelled) {
          setLoadingMessages(false);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedConvId]);

  useEffect(() => {
    threadEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, optimisticQuestion, failedTurn]);

  const handleNewConversation = async () => {
    setPageError(null);
    setFailedTurn(null);
    try {
      const created = await createConversation();
      skipNextLoadConvIdRef.current = created.id;
      setConversations((prev) => [created, ...prev]);
      setSelectedConvId(created.id);
      setMessages([]);
      setMobileListOpen(false);
      composerRef.current?.focus();
    } catch (err) {
      setPageError(err instanceof Error ? err.message : "Could not create a new conversation.");
    }
  };

  const handleDeleteConversation = async (convId: string) => {
    if (deletingConvId) return;
    setDeletingConvId(convId);
    setPageError(null);
    try {
      await deleteConversation(convId);
      setConversations((prev) => {
        const next = prev.filter((c) => c.id !== convId);
        if (selectedConvId === convId) {
          setSelectedConvId(next[0]?.id ?? null);
          setMessages([]);
          setFailedTurn(null);
        }
        return next;
      });
    } catch (err) {
      setPageError(err instanceof Error ? err.message : "Could not delete conversation.");
    } finally {
      setDeletingConvId(null);
    }
  };

  const executeSend = useCallback(
    async (questionText: string, options: { isRetry?: boolean; truncatedRetries?: number } = {}) => {
      const trimmed = questionText.trim();
      if (!trimmed) return;

      let convId = selectedConvId;
      if (!convId) {
        try {
          const created = await createConversation();
          convId = created.id;
          skipNextLoadConvIdRef.current = created.id;
          setConversations((prev) => [created, ...prev]);
          setSelectedConvId(created.id);
        } catch (err) {
          setPageError(err instanceof Error ? err.message : "Could not start conversation.");
          return;
        }
      }

      // Enforce strictly one in-flight request per conversation (prevents double-send on retry).
      if (inFlightRef.current.has(convId)) {
        return;
      }
      inFlightRef.current.add(convId);
      setPendingConvIds((prev) => ({ ...prev, [convId]: true }));
      setPageError(null);
      setFailedTurn(null);
      setOptimisticQuestion(trimmed);
      if (!options.isRetry) {
        setDraft("");
      }

      try {
        const exchange = await postConversationMessage(convId, trimmed);
        setOptimisticQuestion(null);
        setMessages((prev) => {
          // Deduplicate by message id just in case.
          const existingIds = new Set(prev.map((m) => m.id));
          const appended: ChatMessageItem[] = [];
          if (!existingIds.has(exchange.user_message.id)) appended.push(exchange.user_message);
          if (!existingIds.has(exchange.assistant_message.id)) {
            appended.push(exchange.assistant_message);
          }
          return [...prev, ...appended];
        });
        // Refresh sidebar so auto-derived title and updated_at ordering appear immediately.
        void refreshConversations();
      } catch (err) {
        setOptimisticQuestion(null);
        const priorTruncRetries = options.truncatedRetries ?? 0;
        const mapped = mapChatError(err, { truncatedRetryCount: priorTruncRetries });
        if (mapped.requiresConsent) {
          // Sync local user consent state to false and open consent dialog for this question.
          if (user) {
            setUser({
              ...user,
              settings: { ...(user.settings ?? {}), llm_cloud_consent: false },
            });
          }
          setPendingQuestionAfterConsent(trimmed);
          setDraft(trimmed);
          setConsentDialogOpen(true);
          return;
        }

        setFailedTurn({
          question: trimmed,
          error: mapped,
          truncatedRetryCount: mapped.isTruncated ? priorTruncRetries + 1 : priorTruncRetries,
        });
      } finally {
        inFlightRef.current.delete(convId);
        setPendingConvIds((prev) => ({ ...prev, [convId]: false }));
      }
    },
    [refreshConversations, selectedConvId, setUser, user],
  );

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    const trimmed = draft.trim();
    if (!trimmed || isSelectedPending) return;

    if (!hasConsent) {
      setPendingQuestionAfterConsent(trimmed);
      setConsentError(null);
      setConsentDialogOpen(true);
      return;
    }

    void executeSend(trimmed);
  };

  const handleEnableConsent = async () => {
    setSavingConsent(true);
    setConsentError(null);
    try {
      const updated = await updateUserConsent(true);
      setUser(updated);
      setConsentDialogOpen(false);
      setConsentStatusMsg("Cloud AI consent enabled.");
      const queued = pendingQuestionAfterConsent;
      setPendingQuestionAfterConsent(null);
      if (queued) {
        void executeSend(queued);
      }
    } catch (err) {
      setConsentError(
        err instanceof Error ? err.message : "Could not save consent setting. Please try again.",
      );
    } finally {
      setSavingConsent(false);
    }
  };

  const handleToggleConsentSetting = async () => {
    setSavingConsent(true);
    setConsentStatusMsg(null);
    setPageError(null);
    try {
      const nextVal = !hasConsent;
      const updated = await updateUserConsent(nextVal);
      setUser(updated);
      setConsentStatusMsg(
        nextVal ? "Cloud AI consent enabled." : "Cloud AI consent turned off.",
      );
    } catch (err) {
      setPageError(err instanceof Error ? err.message : "Could not update consent setting.");
    } finally {
      setSavingConsent(false);
    }
  };

  const selectedConv = conversations.find((c) => c.id === selectedConvId) ?? null;

  return (
    <div className="flex min-h-[70vh] flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
            Chat
          </h1>
          <p className="text-sm text-zinc-600 dark:text-zinc-400">
            Ask grounded questions across your indexed documents.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setMobileListOpen((v) => !v)}
            aria-expanded={mobileListOpen}
            aria-controls="chat-conversation-sidebar"
            className="rounded-md border border-zinc-300 px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100 md:hidden dark:border-zinc-700 dark:text-zinc-200 dark:hover:bg-zinc-800"
          >
            {mobileListOpen ? "Hide chats" : `Chats (${conversations.length})`}
          </button>

          <button
            type="button"
            disabled={savingConsent}
            onClick={() => void handleToggleConsentSetting()}
            data-testid="consent-toggle-button"
            className="rounded-md border border-zinc-300 px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 dark:border-zinc-700 dark:text-zinc-200 dark:hover:bg-zinc-800"
          >
            Cloud AI: {hasConsent ? "On" : "Off"}
          </button>
        </div>
      </div>

      {consentStatusMsg && (
        <p
          role="status"
          aria-live="polite"
          data-testid="consent-status-message"
          className="text-xs text-zinc-600 dark:text-zinc-400"
        >
          {consentStatusMsg}
        </p>
      )}

      <ErrorBanner message={pageError} />

      <div className="grid min-h-[58vh] grid-cols-1 gap-4 md:grid-cols-[240px_1fr]">
        {/* Conversation list sidebar */}
        <aside
          id="chat-conversation-sidebar"
          aria-label="Conversations"
          className={`${
            mobileListOpen ? "flex" : "hidden"
          } flex-col gap-3 rounded-xl border border-zinc-200 bg-zinc-50/70 p-3 md:flex dark:border-zinc-800 dark:bg-zinc-900/40`}
        >
          <button
            type="button"
            onClick={() => void handleNewConversation()}
            data-testid="new-conversation-button"
            className="w-full rounded-md bg-zinc-900 px-3 py-2 text-sm font-medium text-white hover:bg-zinc-800 focus-visible:outline-2 focus-visible:outline-offset-2 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-200"
          >
            + New chat
          </button>

          {loadingConvs ? (
            <p role="status" className="px-2 py-4 text-xs text-zinc-500">
              Loading conversations…
            </p>
          ) : conversations.length === 0 ? (
            <p className="px-2 py-4 text-xs text-zinc-500 dark:text-zinc-400">
              No conversations yet. Start one above or ask a question.
            </p>
          ) : (
            <ul className="space-y-1" data-testid="conversation-list">
              {conversations.map((conv) => {
                const active = conv.id === selectedConvId;
                return (
                  <li key={conv.id} className="group flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedConvId(conv.id);
                        setMobileListOpen(false);
                      }}
                      aria-current={active ? "true" : undefined}
                      className={`min-w-0 flex-1 truncate rounded-md px-2.5 py-2 text-left text-sm transition-colors focus-visible:outline-2 focus-visible:outline-offset-1 ${
                        active
                          ? "bg-zinc-900 font-medium text-white dark:bg-zinc-100 dark:text-zinc-900"
                          : "text-zinc-700 hover:bg-zinc-200/70 dark:text-zinc-300 dark:hover:bg-zinc-800"
                      }`}
                    >
                      {conv.title}
                    </button>
                    <button
                      type="button"
                      disabled={deletingConvId === conv.id}
                      onClick={() => void handleDeleteConversation(conv.id)}
                      aria-label={`Delete conversation ${conv.title}`}
                      data-testid={`delete-conversation-${conv.id}`}
                      className="shrink-0 rounded px-1.5 py-1 text-xs text-zinc-500 hover:bg-red-100 hover:text-red-700 disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-1 dark:text-zinc-400 dark:hover:bg-red-950 dark:hover:text-red-300"
                    >
                      Delete
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </aside>

        {/* Main message thread + composer */}
        <section
          aria-label={selectedConv ? `Conversation: ${selectedConv.title}` : "Chat thread"}
          className="flex min-w-0 flex-col rounded-xl border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-950"
        >
          <div className="border-b border-zinc-200 px-4 py-3 dark:border-zinc-800">
            <h2
              data-testid="active-conversation-title"
              className="truncate text-sm font-semibold text-zinc-900 dark:text-zinc-100"
            >
              {selectedConv ? selectedConv.title : "New conversation"}
            </h2>
          </div>

          <div
            aria-live="polite"
            data-testid="chat-thread"
            className="flex flex-1 flex-col gap-4 overflow-y-auto p-4"
          >
            {loadingMessages ? (
              <p role="status" className="text-sm text-zinc-500">
                Loading messages…
              </p>
            ) : messages.length === 0 && !optimisticQuestion && !failedTurn ? (
              <div className="my-auto py-8 text-center">
                <p className="text-sm font-medium text-zinc-700 dark:text-zinc-300">
                  Ask a question about your uploaded documents
                </p>
                <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
                  Answers cite retrieved passages and refuse when your documents don&apos;t cover
                  the question.
                </p>
              </div>
            ) : (
              <>
                {messages.map((msg) => (
                  <ChatMessage key={msg.id} message={msg} />
                ))}

                {optimisticQuestion && (
                  <>
                    <article
                      data-testid="chat-message-user-pending"
                      className="ml-auto max-w-[85%] rounded-2xl rounded-br-sm bg-zinc-900 px-4 py-3 text-sm whitespace-pre-wrap break-words text-white opacity-90 dark:bg-zinc-100 dark:text-zinc-900"
                    >
                      {optimisticQuestion}
                    </article>
                    <div
                      role="status"
                      data-testid="chat-loading-indicator"
                      className="mr-auto flex items-center gap-2 rounded-2xl rounded-bl-sm border border-zinc-200 bg-zinc-50 px-4 py-3 text-sm text-zinc-600 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300"
                    >
                      <span
                        aria-hidden="true"
                        className="inline-block h-2 w-2 animate-pulse rounded-full bg-zinc-500"
                      />
                      Searching your documents and generating an answer…
                    </div>
                  </>
                )}

                {failedTurn && !optimisticQuestion && (
                  <div
                    role="alert"
                    data-testid="chat-error-panel"
                    className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-900 dark:border-red-900/70 dark:bg-red-950/50 dark:text-red-200"
                  >
                    <p className="font-medium">{failedTurn.error.message}</p>
                    <div className="mt-2.5 flex flex-wrap items-center gap-2">
                      {failedTurn.error.canRetry && (
                        <button
                          type="button"
                          disabled={isSelectedPending}
                          onClick={() =>
                            void executeSend(failedTurn.question, {
                              isRetry: true,
                              truncatedRetries: failedTurn.truncatedRetryCount,
                            })
                          }
                          data-testid="chat-retry-button"
                          className="rounded-md bg-red-800 px-3 py-1.5 text-xs font-medium text-white hover:bg-red-700 disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 dark:bg-red-200 dark:text-red-950 dark:hover:bg-red-100"
                        >
                          Retry
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => {
                          setDraft(failedTurn.question);
                          setFailedTurn(null);
                          composerRef.current?.focus();
                        }}
                        className="rounded-md border border-red-300 px-3 py-1.5 text-xs font-medium text-red-900 hover:bg-red-100 focus-visible:outline-2 focus-visible:outline-offset-2 dark:border-red-800 dark:text-red-200 dark:hover:bg-red-900/50"
                      >
                        Edit question
                      </button>
                    </div>
                  </div>
                )}
              </>
            )}
            <div ref={threadEndRef} />
          </div>

          <form
            onSubmit={handleSubmit}
            className="border-t border-zinc-200 p-3 dark:border-zinc-800"
          >
            <label htmlFor="chat-composer" className="sr-only">
              Ask a question
            </label>
            <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
              <textarea
                ref={composerRef}
                id="chat-composer"
                rows={2}
                maxLength={2000}
                value={draft}
                disabled={isSelectedPending}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    if (draft.trim() && !isSelectedPending) {
                      handleSubmit(e);
                    }
                  }
                }}
                placeholder="Ask a question about your documents… (Enter to send, Shift+Enter for new line)"
                data-testid="chat-composer"
                className="min-h-[44px] w-full resize-none rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-zinc-900 focus:outline-none disabled:opacity-60 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100 dark:focus:border-zinc-300"
              />
              <button
                type="submit"
                disabled={isSelectedPending || !draft.trim()}
                data-testid="chat-send-button"
                className="shrink-0 rounded-lg bg-zinc-900 px-4 py-2.5 text-sm font-medium text-white hover:bg-zinc-800 disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-200"
              >
                {isSelectedPending ? "Sending…" : "Send"}
              </button>
            </div>
          </form>
        </section>
      </div>

      <ChatConsentDialog
        open={consentDialogOpen}
        saving={savingConsent}
        error={consentError}
        onEnable={() => void handleEnableConsent()}
        onCancel={() => {
          setConsentDialogOpen(false);
          setPendingQuestionAfterConsent(null);
          setConsentError(null);
        }}
      />
    </div>
  );
}
