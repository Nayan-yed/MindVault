"use client";

import { useCallback, useEffect, useState, type FormEvent } from "react";
import { ErrorBanner } from "@/components/error-banner";
import {
  ApiError,
  addDocumentToCollection,
  createCollection,
  deleteCollection,
  listCollectionDocuments,
  listCollections,
  listDocuments,
  removeDocumentFromCollection,
  updateCollection,
} from "@/lib/api-client";
import { formatBytes } from "@/lib/file-checks";
import type { CollectionItem, DocumentItem } from "@/lib/types";

const PAGE_SIZE = 10;

export default function CollectionsPage() {
  const [collections, setCollections] = useState<CollectionItem[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Create form
  const [newName, setNewName] = useState("");
  const [newDesc, setNewDesc] = useState("");
  const [creating, setCreating] = useState(false);

  // Inline edit state
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [editDesc, setEditDesc] = useState("");

  // Selected collection membership panel
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [memberDocs, setMemberDocs] = useState<DocumentItem[]>([]);
  const [membersLoading, setMembersLoading] = useState(false);
  const [allDocs, setAllDocs] = useState<DocumentItem[]>([]);
  const [docToAdd, setDocToAdd] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let active = true;
    Promise.all([listCollections(PAGE_SIZE), listDocuments(100)])
      .then(([colPage, docPage]) => {
        if (!active) return;
        setCollections(colPage.items);
        setNextCursor(colPage.next_cursor);
        setAllDocs(docPage.items);
        setError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof ApiError ? err.message : "Failed to load collections.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const loadMembers = useCallback(async (collectionId: string) => {
    setMembersLoading(true);
    setError(null);
    try {
      const page = await listCollectionDocuments(collectionId, 50);
      setMemberDocs(page.items);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load collection documents.");
    } finally {
      setMembersLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    let active = true;
    listCollectionDocuments(selectedId, 50)
      .then((page) => {
        if (!active) return;
        setMemberDocs(page.items);
        setError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof ApiError ? err.message : "Failed to load collection documents.");
      })
      .finally(() => {
        if (active) setMembersLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedId]);

  async function handleLoadMore() {
    if (!nextCursor) return;
    setLoadingMore(true);
    try {
      const page = await listCollections(PAGE_SIZE, nextCursor);
      setCollections((prev) => [...prev, ...page.items]);
      setNextCursor(page.next_cursor);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load more collections.");
    } finally {
      setLoadingMore(false);
    }
  }

  async function handleCreate(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError(null);
    setStatusMessage(null);
    if (!newName.trim()) {
      setError("Collection name is required.");
      return;
    }
    setCreating(true);
    try {
      const created = await createCollection({
        name: newName.trim(),
        description: newDesc.trim() || null,
      });
      setCollections((prev) => [created, ...prev]);
      setNewName("");
      setNewDesc("");
      setSelectedId(created.id);
      setStatusMessage(`Created collection "${created.name}".`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to create collection.");
    } finally {
      setCreating(false);
    }
  }

  async function handleUpdate(collectionId: string) {
    if (!editName.trim()) {
      setError("Collection name cannot be empty.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const updated = await updateCollection(collectionId, {
        name: editName.trim(),
        description: editDesc.trim() || null,
      });
      setCollections((prev) => prev.map((c) => (c.id === collectionId ? updated : c)));
      setEditingId(null);
      setStatusMessage(`Updated collection "${updated.name}".`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to update collection.");
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete(col: CollectionItem) {
    setBusy(true);
    setError(null);
    try {
      await deleteCollection(col.id);
      setCollections((prev) => prev.filter((c) => c.id !== col.id));
      if (selectedId === col.id) {
        setSelectedId(null);
        setMemberDocs([]);
      }
      setStatusMessage(`Deleted collection "${col.name}".`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to delete collection.");
    } finally {
      setBusy(false);
    }
  }

  async function handleAddDocument(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!selectedId || !docToAdd) return;
    setBusy(true);
    setError(null);
    try {
      await addDocumentToCollection(selectedId, docToAdd);
      setDocToAdd("");
      await loadMembers(selectedId);
      setStatusMessage("Added document to collection.");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to add document.");
    } finally {
      setBusy(false);
    }
  }

  async function handleRemoveDocument(documentId: string) {
    if (!selectedId) return;
    setBusy(true);
    setError(null);
    try {
      await removeDocumentFromCollection(selectedId, documentId);
      setMemberDocs((prev) => prev.filter((d) => d.id !== documentId));
      setStatusMessage("Removed document from collection.");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to remove document.");
    } finally {
      setBusy(false);
    }
  }

  const selectedCollection = collections.find((c) => c.id === selectedId) ?? null;
  const memberIds = new Set(memberDocs.map((d) => d.id));
  const availableDocs = allDocs.filter((d) => !memberIds.has(d.id));

  return (
    <div className="flex flex-col gap-6">
      <h1 className="text-2xl font-semibold tracking-tight">Collections</h1>

      <ErrorBanner message={error} onDismiss={() => setError(null)} />

      {statusMessage ? (
        <p
          role="status"
          aria-live="polite"
          className="rounded-lg border border-emerald-300 bg-emerald-50 px-4 py-2.5 text-sm text-emerald-900 dark:border-emerald-900 dark:bg-emerald-950/60 dark:text-emerald-200"
        >
          {statusMessage}
        </p>
      ) : null}

      <section
        aria-labelledby="create-collection-heading"
        className="rounded-xl border border-zinc-200 p-5 dark:border-zinc-800"
      >
        <h2 id="create-collection-heading" className="text-base font-medium">
          New collection
        </h2>
        <form onSubmit={handleCreate} className="mt-3 flex flex-col gap-3 sm:flex-row sm:items-end">
          <div className="flex flex-1 flex-col gap-1">
            <label htmlFor="collection-name" className="text-sm font-medium">
              Name
            </label>
            <input
              id="collection-name"
              type="text"
              required
              maxLength={120}
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              className="rounded-md border border-zinc-300 bg-transparent px-3 py-2 text-sm dark:border-zinc-700"
            />
          </div>
          <div className="flex flex-1 flex-col gap-1">
            <label htmlFor="collection-desc" className="text-sm font-medium">
              Description (optional)
            </label>
            <input
              id="collection-desc"
              type="text"
              maxLength={1000}
              value={newDesc}
              onChange={(e) => setNewDesc(e.target.value)}
              className="rounded-md border border-zinc-300 bg-transparent px-3 py-2 text-sm dark:border-zinc-700"
            />
          </div>
          <button
            type="submit"
            disabled={creating || !newName.trim()}
            className="rounded-md bg-zinc-900 px-4 py-2 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-300"
          >
            {creating ? "Creating…" : "Create"}
          </button>
        </form>
      </section>

      <div className="grid gap-6 md:grid-cols-2">
        <section aria-labelledby="collections-list-heading" className="flex min-w-0 flex-col gap-3">
          <h2 id="collections-list-heading" className="text-base font-medium">
            Your collections
          </h2>

          {loading ? (
            <p role="status" className="text-sm text-zinc-500">
              Loading collections…
            </p>
          ) : collections.length === 0 ? (
            <div className="rounded-xl border border-dashed border-zinc-300 p-8 text-center text-sm text-zinc-500 dark:border-zinc-700">
              No collections yet. Create one above to group documents.
            </div>
          ) : (
            <ul className="divide-y divide-zinc-200 rounded-xl border border-zinc-200 dark:divide-zinc-800 dark:border-zinc-800">
              {collections.map((col) => {
                const isEditing = editingId === col.id;
                const isSelected = selectedId === col.id;
                return (
                  <li
                    key={col.id}
                    className={`p-4 ${isSelected ? "bg-zinc-50 dark:bg-zinc-900/60" : ""}`}
                  >
                    {isEditing ? (
                      <form
                        onSubmit={(e) => {
                          e.preventDefault();
                          void handleUpdate(col.id);
                        }}
                        className="flex flex-col gap-2"
                      >
                        <label htmlFor={`edit-col-name-${col.id}`} className="sr-only">
                          Collection name
                        </label>
                        <input
                          id={`edit-col-name-${col.id}`}
                          type="text"
                          value={editName}
                          onChange={(e) => setEditName(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Escape") setEditingId(null);
                          }}
                          autoFocus
                          className="rounded-md border border-zinc-300 bg-transparent px-2.5 py-1 text-sm dark:border-zinc-700"
                        />
                        <label htmlFor={`edit-col-desc-${col.id}`} className="sr-only">
                          Collection description
                        </label>
                        <input
                          id={`edit-col-desc-${col.id}`}
                          type="text"
                          value={editDesc}
                          onChange={(e) => setEditDesc(e.target.value)}
                          placeholder="Description"
                          className="rounded-md border border-zinc-300 bg-transparent px-2.5 py-1 text-sm dark:border-zinc-700"
                        />
                        <div className="flex gap-2">
                          <button
                            type="submit"
                            disabled={busy}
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
                        </div>
                      </form>
                    ) : (
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <button
                          type="button"
                          onClick={() => setSelectedId(col.id)}
                          className="min-w-0 flex-1 text-left focus-visible:outline-2 focus-visible:outline-offset-2"
                        >
                          <p className="truncate font-medium">{col.name}</p>
                          {col.description ? (
                            <p className="mt-0.5 truncate text-xs text-zinc-500">
                              {col.description}
                            </p>
                          ) : null}
                        </button>
                        <div className="flex shrink-0 items-center gap-2">
                          <button
                            type="button"
                            onClick={() => {
                              setEditingId(col.id);
                              setEditName(col.name);
                              setEditDesc(col.description ?? "");
                            }}
                            className="rounded-md border border-zinc-300 px-2.5 py-1 text-xs font-medium hover:bg-zinc-100 dark:border-zinc-700 dark:hover:bg-zinc-800"
                          >
                            Edit
                          </button>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => void handleDelete(col)}
                            className="rounded-md border border-red-300 px-2.5 py-1 text-xs font-medium text-red-700 hover:bg-red-50 dark:border-red-800 dark:text-red-300 dark:hover:bg-red-950"
                          >
                            Delete
                          </button>
                        </div>
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )}

          {nextCursor ? (
            <button
              type="button"
              disabled={loadingMore}
              onClick={() => void handleLoadMore()}
              className="self-start rounded-md border border-zinc-300 px-4 py-2 text-sm font-medium dark:border-zinc-700"
            >
              {loadingMore ? "Loading…" : "Load more"}
            </button>
          ) : null}
        </section>

        <section
          aria-labelledby="collection-members-heading"
          data-testid="collection-members-card"
          className="flex min-w-0 flex-col gap-3 rounded-xl border border-zinc-200 p-5 dark:border-zinc-800"
        >
          <h2 id="collection-members-heading" className="break-words text-base font-medium">
            {selectedCollection
              ? `Documents in "${selectedCollection.name}"`
              : "Collection documents"}
          </h2>

          {!selectedCollection ? (
            <p className="text-sm text-zinc-500">
              Select a collection on the left to manage its documents.
            </p>
          ) : (
            <>
              <form onSubmit={handleAddDocument} className="flex min-w-0 flex-wrap items-end gap-2">
                <div className="flex min-w-0 flex-1 flex-col gap-1">
                  <label htmlFor="add-doc-select" className="text-xs font-medium">
                    Add document
                  </label>
                  <select
                    id="add-doc-select"
                    value={docToAdd}
                    onChange={(e) => setDocToAdd(e.target.value)}
                    className="w-full min-w-0 max-w-full truncate rounded-md border border-zinc-300 bg-transparent px-2.5 py-1.5 text-sm dark:border-zinc-700"
                  >
                    <option value="">Choose a document…</option>
                    {availableDocs.map((d) => (
                      <option key={d.id} value={d.id}>
                        {d.title} ({d.original_filename})
                      </option>
                    ))}
                  </select>
                </div>
                <button
                  type="submit"
                  disabled={busy || !docToAdd}
                  className="shrink-0 rounded-md bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-900"
                >
                  Add
                </button>
              </form>

              {membersLoading ? (
                <p role="status" className="text-sm text-zinc-500">
                  Loading documents…
                </p>
              ) : memberDocs.length === 0 ? (
                <p className="text-sm text-zinc-500">No documents in this collection yet.</p>
              ) : (
                <ul className="divide-y divide-zinc-200 dark:divide-zinc-800">
                  {memberDocs.map((doc) => (
                    <li
                      key={doc.id}
                      className="flex items-center justify-between gap-2 py-2.5 text-sm"
                    >
                      <div className="min-w-0 flex-1">
                        <p className="truncate font-medium">{doc.title}</p>
                        <p className="truncate text-xs text-zinc-500">
                          {doc.original_filename} · {formatBytes(doc.size_bytes)}
                        </p>
                      </div>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleRemoveDocument(doc.id)}
                        className="shrink-0 rounded-md border border-zinc-300 px-2.5 py-1 text-xs font-medium hover:bg-zinc-100 dark:border-zinc-700 dark:hover:bg-zinc-800"
                      >
                        Remove
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  );
}
