"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { ErrorBanner } from "@/components/error-banner";
import {
  ApiError,
  listCollections,
  listDocuments,
  searchDocuments,
} from "@/lib/api-client";
import type {
  CollectionItem,
  DocumentItem,
  SearchFilters,
  SearchMode,
  SearchRequest,
  SearchResponse,
} from "@/lib/types";

const TOP_K_OPTIONS = [5, 10, 20, 50] as const;

function formatPageRange(pageStart: number | null, pageEnd: number | null): string | null {
  if (pageStart === null) return null;
  if (pageEnd !== null && pageEnd !== pageStart) {
    return `p. ${pageStart}–${pageEnd}`;
  }
  return `p. ${pageStart}`;
}

function buildDocumentHref(documentId: string, pageStart: number | null): string {
  const params = new URLSearchParams({ doc: documentId });
  if (pageStart !== null && pageStart >= 1) {
    params.set("page", String(pageStart));
  }
  return `/documents?${params.toString()}`;
}

export default function SearchPage() {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<SearchMode>("vector");
  const [topK, setTopK] = useState<number>(10);
  const [selectedCollectionId, setSelectedCollectionId] = useState("");
  const [selectedDocumentId, setSelectedDocumentId] = useState("");
  const [pageStart, setPageStart] = useState("");
  const [pageEnd, setPageEnd] = useState("");

  const [collections, setCollections] = useState<CollectionItem[]>([]);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [filtersLoaded, setFiltersLoaded] = useState(false);

  const [loading, setLoading] = useState(false);
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [lastExecutedMode, setLastExecutedMode] = useState<SearchMode | null>(null);
  const [lastRequest, setLastRequest] = useState<SearchRequest | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [bannerError, setBannerError] = useState<{
    message: string;
    retryable: boolean;
  } | null>(null);

  const inFlightRef = useRef(false);
  const abortControllerRef = useRef<AbortController | null>(null);
  const resultsHeadingRef = useRef<HTMLHeadingElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const [colRes, docRes] = await Promise.all([
          listCollections(50),
          listDocuments(50),
        ]);
        if (cancelled) return;
        setCollections(colRes.items);
        setDocuments(docRes.items);
      } catch {
        // Non-fatal: search still works without optional filter dropdowns.
      } finally {
        if (!cancelled) setFiltersLoaded(true);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  const executeSearchRequest = useCallback(async (payload: SearchRequest) => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setLoading(true);
    setValidationError(null);
    setBannerError(null);
    setLastRequest(payload);

    try {
      const res = await searchDocuments(payload, controller.signal);
      if (controller.signal.aborted) return;
      setResponse(res);
      setLastExecutedMode(res.mode);
      requestAnimationFrame(() => {
        resultsHeadingRef.current?.focus();
      });
    } catch (err) {
      if (controller.signal.aborted) return;
      if (err instanceof DOMException && err.name === "AbortError") return;

      if (err instanceof ApiError) {
        if (err.status === 401) {
          // api-client already attempted refresh; ProtectedShell handles redirect to /login.
          setBannerError({
            message: "Your session expired. Please sign in again.",
            retryable: false,
          });
        } else if (err.status === 403) {
          setBannerError({
            message:
              "This search request was rejected (403). Reload the page or sign in again.",
            retryable: false,
          });
        } else if (err.status === 422) {
          if (err.code === "query_too_long") {
            setValidationError(
              "Your query is too long (exceeds the 512-token embedding limit). Please shorten it and search again.",
            );
          } else {
            setValidationError(err.message || "Please check your query and filters.");
          }
        } else if (
          err.status === 503 &&
          (err.code === "model_unavailable" || err.code === "embedding_failed")
        ) {
          setBannerError({
            message:
              "Semantic search model is currently unavailable. Retry in a moment or switch to Keyword (exact words) mode.",
            retryable: true,
          });
        } else {
          setBannerError({
            message: err.message || "Search failed. Please try again.",
            retryable: err.retryable || err.status >= 500 || err.status === 0,
          });
        }
      } else {
        setBannerError({
          message: "Unable to reach the server. Check your connection and try again.",
          retryable: true,
        });
      }
    } finally {
      if (abortControllerRef.current === controller) {
        inFlightRef.current = false;
        setLoading(false);
      }
    }
  }, []);

  const handleSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (inFlightRef.current) return;

    const trimmed = query.trim();
    if (!trimmed) {
      setValidationError("Enter a search query.");
      return;
    }

    const filters: SearchFilters = {};
    if (selectedCollectionId) {
      filters.collection_id = selectedCollectionId;
    }
    if (selectedDocumentId) {
      filters.document_ids = [selectedDocumentId];
      const parsedStart = pageStart.trim() ? Number(pageStart.trim()) : null;
      const parsedEnd = pageEnd.trim() ? Number(pageEnd.trim()) : null;
      if (parsedStart !== null && (!Number.isInteger(parsedStart) || parsedStart < 1)) {
        setValidationError("Start page must be a whole number of at least 1.");
        return;
      }
      if (parsedEnd !== null && (!Number.isInteger(parsedEnd) || parsedEnd < 1)) {
        setValidationError("End page must be a whole number of at least 1.");
        return;
      }
      if (parsedStart !== null && parsedEnd !== null && parsedEnd < parsedStart) {
        setValidationError("End page must be greater than or equal to start page.");
        return;
      }
      if (parsedStart !== null) filters.page_start = parsedStart;
      if (parsedEnd !== null) filters.page_end = parsedEnd;
    }

    const payload: SearchRequest = {
      query: trimmed,
      mode,
      top_k: topK,
      ...(Object.keys(filters).length > 0 ? { filters } : {}),
    };

    void executeSearchRequest(payload);
  };

  const handleDocumentChange = (nextDocId: string) => {
    setSelectedDocumentId(nextDocId);
    if (!nextDocId) {
      setPageStart("");
      setPageEnd("");
    }
  };

  const statusAnnouncement = loading
    ? "Searching…"
    : response !== null
      ? `Showing ${response.items.length} ${response.items.length === 1 ? "result" : "results"} for ${lastExecutedMode === "keyword" ? "keyword" : "semantic"} search.`
      : "";

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-1">
        <h1 className="text-2xl font-semibold tracking-tight">Search</h1>
        <p className="text-sm text-zinc-600 dark:text-zinc-400">
          Search across your indexed documents by meaning or exact words.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        noValidate
        aria-label="Document search"
        className="flex flex-col gap-4 rounded-xl border border-zinc-200 bg-white p-5 shadow-xs dark:border-zinc-800 dark:bg-zinc-950"
      >
        <div className="flex flex-col gap-2">
          <label htmlFor="search-query" className="text-sm font-medium">
            Search your documents
          </label>
          <div className="flex flex-col gap-2 sm:flex-row">
            <input
              id="search-query"
              name="query"
              type="search"
              autoComplete="off"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                if (validationError) setValidationError(null);
              }}
              aria-invalid={validationError ? "true" : "false"}
              aria-describedby={validationError ? "search-validation-error" : "search-mode-helper"}
              placeholder={
                mode === "vector"
                  ? "Ask a question or describe a topic…"
                  : 'Enter words or "exact phrase"…'
              }
              className="flex-1 rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 placeholder:text-zinc-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-zinc-900 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100 dark:focus-visible:outline-zinc-100"
            />
            <button
              type="submit"
              disabled={loading}
              className="shrink-0 rounded-md bg-zinc-900 px-5 py-2 text-sm font-medium text-white transition-colors hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-zinc-900 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-200 dark:focus-visible:outline-zinc-100"
            >
              {loading ? "Searching…" : "Search"}
            </button>
          </div>
          {validationError && (
            <p
              id="search-validation-error"
              role="alert"
              className="text-sm text-red-700 dark:text-red-400"
            >
              {validationError}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-start justify-between gap-4 border-t border-zinc-100 pt-4 dark:border-zinc-800">
          <fieldset className="flex flex-col gap-1.5">
            <legend className="text-xs font-medium uppercase tracking-wide text-zinc-500 dark:text-zinc-400">
              Search mode
            </legend>
            <div className="flex flex-wrap items-center gap-4 pt-1">
              <label className="inline-flex cursor-pointer items-center gap-2 text-sm">
                <input
                  type="radio"
                  name="search-mode"
                  value="vector"
                  checked={mode === "vector"}
                  onChange={() => setMode("vector")}
                  className="h-4 w-4 accent-zinc-900 dark:accent-zinc-100"
                />
                <span>Semantic</span>
              </label>
              <label className="inline-flex cursor-pointer items-center gap-2 text-sm">
                <input
                  type="radio"
                  name="search-mode"
                  value="keyword"
                  checked={mode === "keyword"}
                  onChange={() => setMode("keyword")}
                  className="h-4 w-4 accent-zinc-900 dark:accent-zinc-100"
                />
                <span>Keyword (exact words)</span>
              </label>
            </div>
            <p id="search-mode-helper" className="text-xs text-zinc-500 dark:text-zinc-400">
              {mode === "vector"
                ? "Finds passages closest in meaning to your query."
                : "Matches passages containing all words; use quotes for exact phrases."}
            </p>
          </fieldset>

          <div className="flex flex-col gap-1">
            <label
              htmlFor="search-top-k"
              className="text-xs font-medium uppercase tracking-wide text-zinc-500 dark:text-zinc-400"
            >
              Results limit
            </label>
            <select
              id="search-top-k"
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="rounded-md border border-zinc-300 bg-white px-2.5 py-1.5 text-sm dark:border-zinc-700 dark:bg-zinc-900"
            >
              {TOP_K_OPTIONS.map((k) => (
                <option key={k} value={k}>
                  Top {k}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 border-t border-zinc-100 pt-4 sm:grid-cols-2 dark:border-zinc-800">
          <div className="flex flex-col gap-1">
            <label
              htmlFor="search-filter-collection"
              className="text-xs font-medium uppercase tracking-wide text-zinc-500 dark:text-zinc-400"
            >
              Collection (optional)
            </label>
            <select
              id="search-filter-collection"
              value={selectedCollectionId}
              onChange={(e) => setSelectedCollectionId(e.target.value)}
              disabled={!filtersLoaded}
              className="rounded-md border border-zinc-300 bg-white px-2.5 py-1.5 text-sm disabled:opacity-60 dark:border-zinc-700 dark:bg-zinc-900"
            >
              <option value="">All collections</option>
              {collections.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-1">
            <label
              htmlFor="search-filter-document"
              className="text-xs font-medium uppercase tracking-wide text-zinc-500 dark:text-zinc-400"
            >
              Document (optional)
            </label>
            <select
              id="search-filter-document"
              value={selectedDocumentId}
              onChange={(e) => handleDocumentChange(e.target.value)}
              disabled={!filtersLoaded}
              className="rounded-md border border-zinc-300 bg-white px-2.5 py-1.5 text-sm disabled:opacity-60 dark:border-zinc-700 dark:bg-zinc-900"
            >
              <option value="">All documents</option>
              {documents.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.title}
                </option>
              ))}
            </select>
          </div>

          {selectedDocumentId !== "" && (
            <div className="grid grid-cols-2 gap-3 sm:col-span-2">
              <div className="flex flex-col gap-1">
                <label
                  htmlFor="search-filter-page-start"
                  className="text-xs font-medium uppercase tracking-wide text-zinc-500 dark:text-zinc-400"
                >
                  Start page (optional)
                </label>
                <input
                  id="search-filter-page-start"
                  type="number"
                  min={1}
                  step={1}
                  inputMode="numeric"
                  value={pageStart}
                  onChange={(e) => setPageStart(e.target.value)}
                  placeholder="e.g. 1"
                  className="rounded-md border border-zinc-300 bg-white px-2.5 py-1.5 text-sm dark:border-zinc-700 dark:bg-zinc-900"
                />
              </div>
              <div className="flex flex-col gap-1">
                <label
                  htmlFor="search-filter-page-end"
                  className="text-xs font-medium uppercase tracking-wide text-zinc-500 dark:text-zinc-400"
                >
                  End page (optional)
                </label>
                <input
                  id="search-filter-page-end"
                  type="number"
                  min={1}
                  step={1}
                  inputMode="numeric"
                  value={pageEnd}
                  onChange={(e) => setPageEnd(e.target.value)}
                  placeholder="e.g. 10"
                  className="rounded-md border border-zinc-300 bg-white px-2.5 py-1.5 text-sm dark:border-zinc-700 dark:bg-zinc-900"
                />
              </div>
            </div>
          )}
        </div>
      </form>

      {bannerError && (
        <ErrorBanner
          message={bannerError.message}
          onRetry={
            bannerError.retryable && lastRequest
              ? () => void executeSearchRequest(lastRequest)
              : undefined
          }
        />
      )}

      <div role="status" aria-live="polite" className="sr-only">
        {statusAnnouncement}
      </div>

      {loading && (
        <div
          data-testid="search-loading"
          className="rounded-xl border border-zinc-200 bg-white p-6 text-sm text-zinc-500 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-400"
        >
          Searching…
        </div>
      )}

      {!loading && response !== null && (
        <section aria-labelledby="search-results-heading" className="flex flex-col gap-3">
          <div className="flex flex-col gap-1">
            <h2
              id="search-results-heading"
              ref={resultsHeadingRef}
              tabIndex={-1}
              className="text-lg font-semibold tracking-tight focus:outline-none"
            >
              Results ({response.items.length})
            </h2>
            {lastExecutedMode === "vector" && response.items.length > 0 && (
              <p className="text-xs text-zinc-500 dark:text-zinc-400">
                Closest matching passages, not guaranteed answers.
              </p>
            )}
          </div>

          {response.items.length === 0 ? (
            <div
              data-testid="search-empty"
              className="rounded-xl border border-zinc-200 bg-white p-6 text-sm text-zinc-600 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-400"
            >
              <p className="font-medium text-zinc-900 dark:text-zinc-100">
                No matching passages found.
              </p>
              <p className="mt-1">
                {lastExecutedMode === "keyword"
                  ? "Keyword mode requires all words to appear in a single passage (use quotes for exact phrases). Try fewer words, remove quotes, or switch to Semantic mode."
                  : "Try rephrasing your query or relaxing your filters."}
              </p>
            </div>
          ) : (
            <ol className="flex flex-col gap-3" data-testid="search-results-list">
              {response.items.map((item, idx) => {
                const pageLabel = formatPageRange(item.page_start, item.page_end);
                const docHref = buildDocumentHref(item.document_id, item.page_start);
                return (
                  <li
                    key={item.chunk_id}
                    data-testid="search-result-item"
                    className="rounded-xl border border-zinc-200 bg-white p-4 shadow-xs dark:border-zinc-800 dark:bg-zinc-950"
                  >
                    <div className="flex flex-wrap items-baseline justify-between gap-2">
                      <div className="flex min-w-0 items-baseline gap-2">
                        <span
                          data-testid="search-result-rank"
                          className="shrink-0 font-mono text-xs font-semibold text-zinc-500 dark:text-zinc-400"
                        >
                          #{idx + 1}
                        </span>
                        <Link
                          href={docHref}
                          className="truncate text-sm font-semibold text-zinc-900 underline decoration-zinc-300 underline-offset-2 hover:decoration-zinc-900 focus-visible:outline-2 focus-visible:outline-offset-2 dark:text-zinc-100 dark:decoration-zinc-700 dark:hover:decoration-zinc-100"
                        >
                          {item.document_title}
                        </Link>
                      </div>
                      {pageLabel && (
                        <span
                          data-testid="search-result-pages"
                          className="shrink-0 rounded bg-zinc-100 px-2 py-0.5 text-xs font-medium text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300"
                        >
                          {pageLabel}
                        </span>
                      )}
                    </div>
                    <p
                      data-testid="search-result-snippet"
                      className="mt-2 whitespace-pre-wrap break-words text-sm leading-relaxed text-zinc-700 dark:text-zinc-300"
                    >
                      {item.snippet}
                    </p>
                  </li>
                );
              })}
            </ol>
          )}
        </section>
      )}
    </div>
  );
}
