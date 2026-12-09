"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { ChunkViewerDrawer } from "@/components/chunk-viewer-drawer";
import { ErrorBanner } from "@/components/error-banner";
import {
  ApiError,
  deleteDocument,
  downloadDocumentFile,
  getDocument,
  listDocuments,
  renameDocument,
  reprocessDocument,
  uploadDocument,
} from "@/lib/api-client";
import { ACCEPT_ATTR, formatBytes, validateFileForUpload } from "@/lib/file-checks";
import type { DocumentItem } from "@/lib/types";

const PAGE_SIZE = 10;
const POLL_BACKOFF_MS = [2000, 3000, 5000, 8000, 10000];
const MAX_POLL_DURATION_MS = 5 * 60 * 1000;

function isJobActive(doc: DocumentItem): boolean {
  return doc.latest_job_status === "queued" || doc.latest_job_status === "running";
}

function getStatusBadge(doc: DocumentItem): { label: string; className: string } {
  if (doc.latest_job_status === "queued") {
    return {
      label: "Queued",
      className:
        "bg-amber-100 text-amber-900 dark:bg-amber-950 dark:text-amber-200",
    };
  }
  if (doc.latest_job_status === "running") {
    const stage = doc.latest_job_stage ? ` (${doc.latest_job_stage})` : "";
    return {
      label: `Processing${stage}`,
      className:
        "bg-blue-100 text-blue-900 dark:bg-blue-950 dark:text-blue-200",
    };
  }
  if (doc.status === "ready" && doc.active_version !== null) {
    return {
      label: `Ready · v${doc.active_version}`,
      className:
        "bg-emerald-100 text-emerald-900 dark:bg-emerald-950 dark:text-emerald-200",
    };
  }
  if (doc.status === "failed") {
    return {
      label: "Failed",
      className: "bg-red-100 text-red-900 dark:bg-red-950 dark:text-red-200",
    };
  }
  // Uploaded documents with no active job (e.g., ingested in 2.2/2.3 before chunking).
  return {
    label: "Not processed yet — Reprocess",
    className: "bg-zinc-200 text-zinc-800 dark:bg-zinc-800 dark:text-zinc-200",
  };
}

export default function DocumentsPage() {
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [retryAction, setRetryAction] = useState<(() => void) | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Upload form state
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploadTitle, setUploadTitle] = useState("");
  const [uploading, setUploading] = useState(false);

  // Inline rename state
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState("");
  const [busyId, setBusyId] = useState<string | null>(null);

  // Chunk viewer drawer state
  const [viewingDoc, setViewingDoc] = useState<DocumentItem | null>(null);
  const [viewingResultPage, setViewingResultPage] = useState<number | null>(null);
  const viewerTriggerRef = useRef<HTMLElement | null>(null);

  // Bounded polling state (only active when latest_job_status is queued/running)
  const [pollCapped, setPollCapped] = useState(false);
  const pollStartedAtRef = useRef<number | null>(null);
  const pollStepRef = useRef(0);

  const loadInitial = useCallback(async (opts?: { silent?: boolean }) => {
    if (!opts?.silent) {
      setLoading(true);
      setError(null);
      setRetryAction(null);
      setPollCapped(false);
      pollStartedAtRef.current = null;
      pollStepRef.current = 0;
    }
    try {
      const page = await listDocuments(PAGE_SIZE);
      setDocs(page.items);
      setNextCursor(page.next_cursor);
    } catch (err) {
      if (!opts?.silent) {
        if (err instanceof ApiError) {
          setError(err.message);
          if (err.retryable) setRetryAction(() => () => void loadInitial());
        } else {
          setError("Failed to load documents.");
        }
      }
    } finally {
      if (!opts?.silent) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadInitial();
  }, [loadInitial]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    const docId = params.get("doc");
    if (!docId) return;
    const rawPage = params.get("page");
    const parsedPage = rawPage ? Number(rawPage) : null;
    const validPage =
      parsedPage !== null && Number.isInteger(parsedPage) && parsedPage >= 1 ? parsedPage : null;

    let cancelled = false;
    void (async () => {
      try {
        const fetched = await getDocument(docId);
        if (cancelled) return;
        setViewingDoc(fetched);
        setViewingResultPage(validPage);
      } catch {
        // Ignore unknown or inaccessible doc IDs in URL params.
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const hasActiveJobs = docs.some(isJobActive);

  useEffect(() => {
    if (!hasActiveJobs) {
      pollStartedAtRef.current = null;
      pollStepRef.current = 0;
      return;
    }
    if (pollCapped) return;

    if (pollStartedAtRef.current === null) {
      pollStartedAtRef.current = Date.now();
    }

    let timerId: number | null = null;
    let cancelled = false;

    const scheduleNext = () => {
      if (cancelled || document.hidden) return;
      const started = pollStartedAtRef.current ?? Date.now();
      if (Date.now() - started >= MAX_POLL_DURATION_MS) {
        setPollCapped(true);
        return;
      }
      const delay = POLL_BACKOFF_MS[Math.min(pollStepRef.current, POLL_BACKOFF_MS.length - 1)];
      timerId = window.setTimeout(async () => {
        if (cancelled || document.hidden) return;
        pollStepRef.current += 1;
        await loadInitial({ silent: true });
        scheduleNext();
      }, delay);
    };

    const handleVisibility = () => {
      if (!document.hidden && timerId === null) {
        scheduleNext();
      } else if (document.hidden && timerId !== null) {
        window.clearTimeout(timerId);
        timerId = null;
      }
    };

    scheduleNext();
    document.addEventListener("visibilitychange", handleVisibility);
    return () => {
      cancelled = true;
      if (timerId !== null) window.clearTimeout(timerId);
      document.removeEventListener("visibilitychange", handleVisibility);
    };
  }, [hasActiveJobs, pollCapped, loadInitial]);

  async function handleLoadMore() {
    if (!nextCursor) return;
    setLoadingMore(true);
    setError(null);
    setRetryAction(null);
    try {
      const page = await listDocuments(PAGE_SIZE, nextCursor);
      setDocs((prev) => [...prev, ...page.items]);
      setNextCursor(page.next_cursor);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
        if (err.retryable) setRetryAction(() => () => void handleLoadMore());
      } else {
        setError("Failed to load more documents.");
      }
    } finally {
      setLoadingMore(false);
    }
  }

  async function handleUpload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError(null);
    setRetryAction(null);
    setStatusMessage(null);

    if (!selectedFile) {
      setError("Please select a file to upload.");
      return;
    }

    const clientValidationError = validateFileForUpload(selectedFile);
    if (clientValidationError) {
      setError(clientValidationError);
      return;
    }

    setUploading(true);
    try {
      const created = await uploadDocument(selectedFile, uploadTitle);
      setDocs((prev) => [created, ...prev]);
      setSelectedFile(null);
      setUploadTitle("");
      setPollCapped(false);
      pollStartedAtRef.current = null;
      pollStepRef.current = 0;
      if (fileInputRef.current) fileInputRef.current.value = "";
      setStatusMessage(`Uploaded "${created.title}".`);
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 409) {
          const existingId =
            err.details && !Array.isArray(err.details)
              ? err.details.existing_document_id
              : undefined;
          setError(
            existingId
              ? `Duplicate document: this file is already in your vault (ID: ${String(existingId)}).`
              : "Duplicate document: this file is already in your vault.",
          );
        } else {
          setError(err.message);
          if (err.retryable) {
            const fileToRetry = selectedFile;
            const titleToRetry = uploadTitle;
            setRetryAction(() => () => {
              setSelectedFile(fileToRetry);
              setUploadTitle(titleToRetry);
            });
          }
        }
      } else {
        setError("Upload failed. Please try again.");
      }
    } finally {
      setUploading(false);
    }
  }

  async function handleRenameSubmit(documentId: string) {
    const trimmed = editingTitle.trim();
    if (!trimmed) {
      setError("Document title cannot be empty.");
      return;
    }
    setBusyId(documentId);
    setError(null);
    try {
      const updated = await renameDocument(documentId, trimmed);
      setDocs((prev) => prev.map((d) => (d.id === documentId ? updated : d)));
      setEditingId(null);
      setStatusMessage(`Renamed to "${updated.title}".`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to rename document.");
    } finally {
      setBusyId(null);
    }
  }

  async function handleDelete(doc: DocumentItem) {
    setBusyId(doc.id);
    setError(null);
    setStatusMessage(null);
    try {
      await deleteDocument(doc.id);
      setDocs((prev) => prev.filter((d) => d.id !== doc.id));
      setStatusMessage(`Deleted "${doc.title}".`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to delete document.");
    } finally {
      setBusyId(null);
    }
  }

  async function handleDownload(doc: DocumentItem) {
    setBusyId(doc.id);
    setError(null);
    try {
      await downloadDocumentFile(doc);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to download document.");
    } finally {
      setBusyId(null);
    }
  }

  async function handleReprocess(doc: DocumentItem) {
    setBusyId(doc.id);
    setError(null);
    setStatusMessage(null);
    try {
      const job = await reprocessDocument(doc.id);
      setDocs((prev) =>
        prev.map((d) =>
          d.id === doc.id
            ? {
                ...d,
                latest_job_status: job.status,
                latest_job_stage: job.stage,
                latest_job_error_code: null,
                latest_job_error_message: null,
              }
            : d,
        ),
      );
      setPollCapped(false);
      pollStartedAtRef.current = null;
      pollStepRef.current = 0;
      setStatusMessage(`Queued reprocessing (v${job.version}) for "${doc.title}".`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to reprocess document.");
    } finally {
      setBusyId(null);
    }
  }

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-2xl font-semibold tracking-tight">Documents</h1>
        <button
          type="button"
          onClick={() => void loadInitial()}
          disabled={loading}
          className="rounded-md border border-zinc-300 px-3 py-1.5 text-sm font-medium hover:bg-zinc-100 disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 dark:border-zinc-700 dark:hover:bg-zinc-800"
        >
          Refresh list
        </button>
      </div>

      <ErrorBanner
        message={error}
        onRetry={retryAction ?? undefined}
        onDismiss={() => {
          setError(null);
          setRetryAction(null);
        }}
      />

      {statusMessage ? (
        <p
          role="status"
          aria-live="polite"
          className="rounded-lg border border-emerald-300 bg-emerald-50 px-4 py-2.5 text-sm text-emerald-900 dark:border-emerald-900 dark:bg-emerald-950/60 dark:text-emerald-200"
        >
          {statusMessage}
        </p>
      ) : null}

      {pollCapped && hasActiveJobs ? (
        <p
          role="status"
          className="rounded-lg border border-amber-300 bg-amber-50 px-4 py-2.5 text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-200"
        >
          Automatic status checks paused after 5 minutes. Click{" "}
          <button
            type="button"
            onClick={() => void loadInitial()}
            className="font-medium underline"
          >
            Refresh list
          </button>{" "}
          to check again.
        </p>
      ) : null}

      <section
        aria-labelledby="upload-heading"
        className="rounded-xl border border-zinc-200 p-5 dark:border-zinc-800"
      >
        <h2 id="upload-heading" className="text-base font-medium">
          Upload document
        </h2>
        <p className="mt-1 text-xs text-zinc-500">
          Supported formats: PDF, DOCX, TXT, MD, HTML (max 25 MB).
        </p>

        <form onSubmit={handleUpload} className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-end">
          <div className="flex min-w-0 flex-1 flex-col gap-1">
            <label htmlFor="doc-file" className="text-sm font-medium">
              File
            </label>
            <input
              ref={fileInputRef}
              id="doc-file"
              type="file"
              accept={ACCEPT_ATTR}
              onChange={(e) => {
                const file = e.target.files?.[0] ?? null;
                setSelectedFile(file);
                setError(null);
              }}
              className="w-full min-w-0 rounded-md border border-zinc-300 px-3 py-1.5 text-sm file:mr-3 file:rounded file:border-0 file:bg-zinc-200 file:px-2.5 file:py-1 file:text-xs file:font-medium dark:border-zinc-700 dark:file:bg-zinc-800"
            />
          </div>

          <div className="flex min-w-0 flex-1 flex-col gap-1">
            <label htmlFor="doc-title" className="text-sm font-medium">
              Title (optional)
            </label>
            <input
              id="doc-title"
              type="text"
              maxLength={255}
              value={uploadTitle}
              onChange={(e) => setUploadTitle(e.target.value)}
              placeholder="Defaults to filename"
              className="rounded-md border border-zinc-300 bg-transparent px-3 py-2 text-sm focus-visible:outline-2 focus-visible:outline-offset-2 dark:border-zinc-700"
            />
          </div>

          <button
            type="submit"
            disabled={uploading || !selectedFile}
            className="rounded-md bg-zinc-900 px-4 py-2 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-300"
          >
            {uploading ? "Uploading…" : "Upload"}
          </button>
        </form>
      </section>

      <section aria-labelledby="documents-list-heading" className="flex flex-col gap-3">
        <h2 id="documents-list-heading" className="text-base font-medium">
          Your documents
        </h2>

        {loading ? (
          <p role="status" className="text-sm text-zinc-500">
            Loading documents…
          </p>
        ) : docs.length === 0 ? (
          <div className="rounded-xl border border-dashed border-zinc-300 p-8 text-center text-sm text-zinc-500 dark:border-zinc-700">
            No documents yet. Upload your first file above.
          </div>
        ) : (
          <ul className="divide-y divide-zinc-200 rounded-xl border border-zinc-200 dark:divide-zinc-800 dark:border-zinc-800">
            {docs.map((doc) => {
              const isEditing = editingId === doc.id;
              const isBusy = busyId === doc.id;
              return (
                <li
                  key={doc.id}
                  className="flex flex-col justify-between gap-3 p-4 sm:flex-row sm:items-center"
                >
                  <div className="min-w-0 flex-1">
                    {isEditing ? (
                      <form
                        onSubmit={(e) => {
                          e.preventDefault();
                          void handleRenameSubmit(doc.id);
                        }}
                        className="flex flex-wrap items-center gap-2"
                      >
                        <label htmlFor={`rename-${doc.id}`} className="sr-only">
                          New title
                        </label>
                        <input
                          id={`rename-${doc.id}`}
                          type="text"
                          value={editingTitle}
                          onChange={(e) => setEditingTitle(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Escape") setEditingId(null);
                          }}
                          autoFocus
                          className="rounded-md border border-zinc-300 bg-transparent px-2.5 py-1 text-sm dark:border-zinc-700"
                        />
                        <button
                          type="submit"
                          disabled={isBusy}
                          className="rounded-md bg-zinc-900 px-3 py-1 text-xs font-medium text-white dark:bg-zinc-100 dark:text-zinc-900"
                        >
                          Save
                        </button>
                        <button
                          type="button"
                          onClick={() => setEditingId(null)}
                          className="rounded-md border border-zinc-300 px-3 py-1 text-xs dark:border-zinc-700"
                        >
                          Cancel
                        </button>
                      </form>
                    ) : (
                      <>
                        <p className="truncate font-medium">{doc.title}</p>
                        <p className="mt-0.5 flex flex-wrap items-center gap-1.5 text-xs text-zinc-500">
                          <span className="max-w-full truncate">
                            {doc.original_filename} · {formatBytes(doc.size_bytes)}
                          </span>
                          <span
                            className={`rounded px-1.5 py-0.5 font-mono text-[11px] ${getStatusBadge(doc).className}`}
                          >
                            {getStatusBadge(doc).label}
                          </span>
                        </p>
                        {doc.latest_job_status === "failed" || doc.status === "failed" ? (
                          <p
                            role="alert"
                            className="mt-1 break-words text-xs text-red-700 dark:text-red-300"
                          >
                            {doc.latest_job_error_code ? `[${doc.latest_job_error_code}] ` : ""}
                            {doc.latest_job_error_message ??
                              doc.error_message ??
                              "Document processing failed."}
                          </p>
                        ) : null}
                      </>
                    )}
                  </div>

                  {!isEditing ? (
                    <div className="flex shrink-0 flex-wrap items-center gap-2">
                      {doc.active_version !== null ? (
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={(e) => {
                            viewerTriggerRef.current = e.currentTarget;
                            setViewingDoc(doc);
                          }}
                          className="rounded-md border border-zinc-300 px-2.5 py-1 text-xs font-medium hover:bg-zinc-100 disabled:opacity-50 dark:border-zinc-700 dark:hover:bg-zinc-800"
                        >
                          View chunks
                        </button>
                      ) : null}
                      <button
                        type="button"
                        disabled={isBusy || isJobActive(doc)}
                        onClick={() => void handleReprocess(doc)}
                        className="rounded-md border border-zinc-300 px-2.5 py-1 text-xs font-medium hover:bg-zinc-100 disabled:opacity-50 dark:border-zinc-700 dark:hover:bg-zinc-800"
                      >
                        {isJobActive(doc) ? "Processing…" : "Reprocess"}
                      </button>
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => void handleDownload(doc)}
                        className="rounded-md border border-zinc-300 px-2.5 py-1 text-xs font-medium hover:bg-zinc-100 disabled:opacity-50 dark:border-zinc-700 dark:hover:bg-zinc-800"
                      >
                        Download
                      </button>
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => {
                          setEditingId(doc.id);
                          setEditingTitle(doc.title);
                        }}
                        className="rounded-md border border-zinc-300 px-2.5 py-1 text-xs font-medium hover:bg-zinc-100 disabled:opacity-50 dark:border-zinc-700 dark:hover:bg-zinc-800"
                      >
                        Rename
                      </button>
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => void handleDelete(doc)}
                        className="rounded-md border border-red-300 px-2.5 py-1 text-xs font-medium text-red-700 hover:bg-red-50 disabled:opacity-50 dark:border-red-800 dark:text-red-300 dark:hover:bg-red-950"
                      >
                        Delete
                      </button>
                    </div>
                  ) : null}
                </li>
              );
            })}
          </ul>
        )}

        {nextCursor ? (
          <div>
            <button
              type="button"
              disabled={loadingMore}
              onClick={() => void handleLoadMore()}
              className="rounded-md border border-zinc-300 px-4 py-2 text-sm font-medium hover:bg-zinc-100 disabled:opacity-50 dark:border-zinc-700 dark:hover:bg-zinc-800"
            >
              {loadingMore ? "Loading…" : "Load more"}
            </button>
          </div>
        ) : null}
      </section>
      {viewingDoc ? (
        <ChunkViewerDrawer
          key={viewingDoc.id}
          doc={viewingDoc}
          resultPage={viewingResultPage}
          onClose={() => {
            setViewingDoc(null);
            setViewingResultPage(null);
          }}
          returnFocusTo={viewerTriggerRef.current}
        />
      ) : null}
    </div>
  );
}
