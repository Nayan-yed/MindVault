"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ErrorBanner } from "@/components/error-banner";
import { ApiError, listDocumentChunks } from "@/lib/api-client";
import type { ChunkItem, DocumentItem } from "@/lib/types";

const CHUNKS_PAGE_SIZE = 20;

interface ChunkViewerDrawerProps {
  doc: DocumentItem;
  onClose: () => void;
  returnFocusTo: HTMLElement | null;
  resultPage?: number | null;
}

const FOCUSABLE_SELECTOR =
  'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

export function ChunkViewerDrawer({
  doc,
  onClose,
  returnFocusTo,
  resultPage = null,
}: ChunkViewerDrawerProps) {
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);
  const loadedVersionRef = useRef<number | null>(null);

  const [chunks, setChunks] = useState<ChunkItem[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [version, setVersion] = useState<number | null>(doc.active_version);
  const [extractorInfo, setExtractorInfo] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const applyResponse = useCallback(
    async (
      res: Awaited<ReturnType<typeof listDocumentChunks>>,
      requestedOffset: number,
    ): Promise<void> => {
      const servedVersion = res.version ?? res.active_version;

      // If a reprocess swapped the active version while paginating, reset to page 1
      // so chunks from two different versions are never mixed.
      if (
        requestedOffset > 0 &&
        loadedVersionRef.current !== null &&
        servedVersion !== loadedVersionRef.current
      ) {
        loadedVersionRef.current = servedVersion;
        setNotice(
          servedVersion !== null
            ? `Document updated to v${servedVersion}; reset to page 1.`
            : "Document version changed; reset to page 1.",
        );
        const fresh = await listDocumentChunks(doc.id, CHUNKS_PAGE_SIZE, 0);
        const freshVersion = fresh.version ?? fresh.active_version;
        loadedVersionRef.current = freshVersion;
        setChunks(fresh.items);
        setTotal(fresh.total);
        setVersion(freshVersion);
        setOffset(0);
        setExtractorInfo(
          fresh.extractor_name
            ? `${fresh.extractor_name} ${fresh.extractor_version ?? ""} · cleaner ${fresh.cleaner_version ?? ""}`.trim()
            : null,
        );
        return;
      }

      loadedVersionRef.current = servedVersion;
      setChunks(res.items);
      setTotal(res.total);
      setVersion(servedVersion);
      setOffset(requestedOffset);
      setExtractorInfo(
        res.extractor_name
          ? `${res.extractor_name} ${res.extractor_version ?? ""} · cleaner ${res.cleaner_version ?? ""}`.trim()
          : null,
      );
    },
    [doc.id],
  );

  const loadPage = useCallback(
    async (nextOffset: number) => {
      setLoading(true);
      setError(null);
      try {
        const res = await listDocumentChunks(doc.id, CHUNKS_PAGE_SIZE, nextOffset);
        await applyResponse(res, nextOffset);
      } catch (err) {
        setError(err instanceof ApiError ? err.message : "Failed to load chunks.");
      } finally {
        setLoading(false);
      }
    },
    [applyResponse, doc.id],
  );

  useEffect(() => {
    let active = true;
    loadedVersionRef.current = null;
    (async () => {
      try {
        const res = await listDocumentChunks(doc.id, CHUNKS_PAGE_SIZE, 0);
        if (!active) return;
        await applyResponse(res, 0);
      } catch (err) {
        if (!active) return;
        setError(err instanceof ApiError ? err.message : "Failed to load chunks.");
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [applyResponse, doc.id]);

  // Focus management: focus close button on open, trap Tab/Shift+Tab, Escape closes,
  // and return focus to the triggering "View chunks" button on close.
  useEffect(() => {
    closeButtonRef.current?.focus();

    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.key !== "Tab" || !dialogRef.current) return;

      const focusables = Array.from(
        dialogRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR),
      );
      if (focusables.length === 0) return;

      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (e.shiftKey) {
        if (document.activeElement === first || !dialogRef.current.contains(document.activeElement)) {
          e.preventDefault();
          last.focus();
        }
      } else if (
        document.activeElement === last ||
        !dialogRef.current.contains(document.activeElement)
      ) {
        e.preventDefault();
        first.focus();
      }
    }

    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      returnFocusTo?.focus();
    };
  }, [onClose, returnFocusTo]);

  const currentPage = Math.floor(offset / CHUNKS_PAGE_SIZE) + 1;
  const totalPages = Math.max(1, Math.ceil(total / CHUNKS_PAGE_SIZE));

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/40"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="chunk-viewer-title"
        className="flex h-full w-full max-w-2xl flex-col bg-white shadow-xl dark:bg-zinc-950"
      >
        <div className="flex items-start justify-between gap-3 border-b border-zinc-200 px-5 py-4 dark:border-zinc-800">
          <div className="min-w-0 flex-1">
            <h2 id="chunk-viewer-title" className="break-words text-lg font-semibold">
              Chunks: {doc.title}
            </h2>
            <p className="mt-1 text-xs text-zinc-500">
              {version !== null ? `Version v${version}` : "No active version"} · {total}{" "}
              {total === 1 ? "chunk" : "chunks"}
              {extractorInfo ? ` · ${extractorInfo}` : ""}
            </p>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            onClick={onClose}
            className="shrink-0 rounded-md border border-zinc-300 px-3 py-1.5 text-xs font-medium hover:bg-zinc-100 focus-visible:outline-2 focus-visible:outline-offset-2 dark:border-zinc-700 dark:hover:bg-zinc-800"
          >
            Close
          </button>
        </div>

        <div className="flex flex-1 flex-col gap-3 overflow-y-auto px-5 py-4">
          <ErrorBanner message={error} onDismiss={() => setError(null)} />

          {resultPage !== null && resultPage >= 1 ? (
            <p
              data-testid="chunk-viewer-result-page"
              className="rounded-lg border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-700 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300"
            >
              Result was on page {resultPage}.
            </p>
          ) : null}

          {notice ? (
            <p
              role="status"
              className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-200"
            >
              {notice}
            </p>
          ) : null}

          {loading ? (
            <p role="status" className="text-sm text-zinc-500">
              Loading chunks…
            </p>
          ) : chunks.length === 0 ? (
            <p className="text-sm text-zinc-500">No chunks available for this document yet.</p>
          ) : (
            <ol className="flex flex-col gap-3">
              {chunks.map((chunk) => {
                const pageLabel =
                  chunk.page_start !== null
                    ? chunk.page_end !== null && chunk.page_end !== chunk.page_start
                      ? `pp. ${chunk.page_start}–${chunk.page_end}`
                      : `p. ${chunk.page_start}`
                    : null;
                return (
                  <li
                    key={chunk.id}
                    className="rounded-lg border border-zinc-200 p-3.5 dark:border-zinc-800"
                  >
                    <div className="mb-2 flex flex-wrap items-center gap-2 text-xs text-zinc-500">
                      <span className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono font-medium text-zinc-800 dark:bg-zinc-800 dark:text-zinc-200">
                        #{chunk.chunk_index}
                      </span>
                      <span className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono dark:bg-zinc-800">
                        {chunk.token_count} / 512 tokens
                      </span>
                      {pageLabel ? (
                        <span className="rounded bg-blue-50 px-1.5 py-0.5 font-medium text-blue-800 dark:bg-blue-950 dark:text-blue-200">
                          {pageLabel}
                        </span>
                      ) : null}
                      {chunk.section_path.length > 0 ? (
                        <span className="break-words text-zinc-600 dark:text-zinc-400">
                          {chunk.section_path.join(" › ")}
                        </span>
                      ) : null}
                    </div>
                    <p className="whitespace-pre-wrap break-words font-sans text-sm leading-relaxed text-zinc-900 dark:text-zinc-100">
                      {chunk.content}
                    </p>
                  </li>
                );
              })}
            </ol>
          )}
        </div>

        <div className="flex items-center justify-between gap-2 border-t border-zinc-200 px-5 py-3 text-xs dark:border-zinc-800">
          <span className="text-zinc-500">
            Page {currentPage} of {totalPages}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={loading || offset === 0}
              onClick={() => void loadPage(Math.max(0, offset - CHUNKS_PAGE_SIZE))}
              className="rounded-md border border-zinc-300 px-3 py-1.5 font-medium hover:bg-zinc-100 disabled:opacity-50 dark:border-zinc-700 dark:hover:bg-zinc-800"
            >
              Previous
            </button>
            <button
              type="button"
              disabled={loading || offset + CHUNKS_PAGE_SIZE >= total}
              onClick={() => void loadPage(offset + CHUNKS_PAGE_SIZE)}
              className="rounded-md border border-zinc-300 px-3 py-1.5 font-medium hover:bg-zinc-100 disabled:opacity-50 dark:border-zinc-700 dark:hover:bg-zinc-800"
            >
              Next
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
