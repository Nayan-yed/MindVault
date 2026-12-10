"use client";

import Link from "next/link";
import type { ReactNode } from "react";
import type { ChatMessageItem, MessageCitation } from "@/lib/types";

const CITATION_SPLIT_RE = /(\[c\d+\])/g;
const CITATION_TOKEN_RE = /^\[(c\d+)\]$/;

function formatPageRange(cit: MessageCitation): string {
  if (cit.page_start === null) return "page unknown";
  if (cit.page_end !== null && cit.page_end !== cit.page_start) {
    return `p. ${cit.page_start}–${cit.page_end}`;
  }
  return `p. ${cit.page_start}`;
}

function citationHref(cit: MessageCitation): string {
  const params = new URLSearchParams({ doc: cit.document_id });
  if (cit.page_start !== null) {
    params.set("page", String(cit.page_start));
  }
  return `/documents?${params.toString()}`;
}

/** Render plain text safely (no HTML) with clickable inline [cN] citation chips. */
function renderTextWithCitations(
  content: string,
  citationsByMarker: Map<string, MessageCitation>,
): ReactNode[] {
  const parts = content.split(CITATION_SPLIT_RE);
  return parts.map((part, idx) => {
    const match = CITATION_TOKEN_RE.exec(part);
    if (!match) {
      return <span key={idx}>{part}</span>;
    }
    const marker = match[1];
    const cit = citationsByMarker.get(marker);
    if (!cit) {
      return <span key={idx}>{part}</span>;
    }
    if (cit.source_status === "removed") {
      return (
        <span
          key={idx}
          title="Document removed"
          data-testid={`citation-chip-${marker}`}
          className="mx-0.5 inline-flex items-center rounded bg-zinc-200 px-1.5 py-0.5 text-xs font-medium text-zinc-600 line-through dark:bg-zinc-800 dark:text-zinc-400"
        >
          [{marker}]
        </span>
      );
    }
    return (
      <Link
        key={idx}
        href={citationHref(cit)}
        title={`${cit.document_title_snapshot} (${formatPageRange(cit)})`}
        data-testid={`citation-chip-${marker}`}
        className="mx-0.5 inline-flex items-center rounded bg-blue-100 px-1.5 py-0.5 text-xs font-medium text-blue-800 hover:bg-blue-200 focus-visible:outline-2 focus-visible:outline-offset-1 dark:bg-blue-950 dark:text-blue-200 dark:hover:bg-blue-900"
      >
        [{marker}]
      </Link>
    );
  });
}

interface ChatMessageProps {
  message: ChatMessageItem;
}

export function ChatMessage({ message }: ChatMessageProps) {
  if (message.role === "user") {
    return (
      <article
        data-testid="chat-message-user"
        aria-label="Your question"
        className="ml-auto max-w-[85%] rounded-2xl rounded-br-sm bg-zinc-900 px-4 py-3 text-sm whitespace-pre-wrap break-words text-white dark:bg-zinc-100 dark:text-zinc-900"
      >
        {message.content}
      </article>
    );
  }

  const isRefused = message.status === "refused";
  const citations = message.citations ?? [];
  const citationsByMarker = new Map<string, MessageCitation>(
    citations.map((c) => [c.marker, c]),
  );

  if (isRefused) {
    return (
      <article
        data-testid="chat-message-refused"
        aria-label="Assistant refusal"
        className="mr-auto max-w-[90%] rounded-2xl rounded-bl-sm border border-zinc-200 bg-zinc-50 px-4 py-3 text-sm text-zinc-700 dark:border-zinc-800 dark:bg-zinc-900/70 dark:text-zinc-300"
      >
        <p className="mb-1 text-xs font-medium tracking-wide text-zinc-500 uppercase dark:text-zinc-400">
          Not answered from your documents
        </p>
        <p className="whitespace-pre-wrap break-words">{message.content}</p>
      </article>
    );
  }

  return (
    <article
      data-testid="chat-message-assistant"
      aria-label="Assistant answer"
      className="mr-auto max-w-[90%] space-y-3 rounded-2xl rounded-bl-sm border border-zinc-200 bg-white px-4 py-3 text-sm text-zinc-900 shadow-xs dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
    >
      <div className="whitespace-pre-wrap break-words leading-relaxed">
        {renderTextWithCitations(message.content, citationsByMarker)}
      </div>

      {citations.length > 0 && (
        <div
          data-testid="citation-sources"
          className="border-t border-zinc-100 pt-2.5 dark:border-zinc-800"
        >
          <p className="mb-1.5 text-xs font-medium text-zinc-500 dark:text-zinc-400">Sources</p>
          <ul className="space-y-1">
            {citations.map((cit) => (
              <li
                key={`${cit.marker}-${cit.document_id}`}
                className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs"
              >
                <span className="font-mono font-semibold text-zinc-500 dark:text-zinc-400">
                  [{cit.marker}]
                </span>
                {cit.source_status === "removed" ? (
                  <span
                    data-testid={`citation-removed-${cit.marker}`}
                    className="text-zinc-500 dark:text-zinc-400"
                  >
                    {cit.document_title_snapshot} ({formatPageRange(cit)}) — document removed
                  </span>
                ) : (
                  <>
                    <Link
                      href={citationHref(cit)}
                      data-testid={`citation-source-${cit.marker}`}
                      className="font-medium text-blue-700 underline-offset-2 hover:underline focus-visible:outline-2 focus-visible:outline-offset-1 dark:text-blue-300"
                    >
                      {cit.document_title_snapshot}
                    </Link>
                    <span className="text-zinc-500 dark:text-zinc-400">
                      ({formatPageRange(cit)})
                    </span>
                    {cit.source_status === "updated" && (
                      <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[11px] font-medium text-amber-900 dark:bg-amber-950 dark:text-amber-200">
                        updated
                      </span>
                    )}
                  </>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}
    </article>
  );
}
