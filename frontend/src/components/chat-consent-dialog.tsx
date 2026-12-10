"use client";

import { useEffect, useRef } from "react";

interface ChatConsentDialogProps {
  open: boolean;
  saving: boolean;
  error: string | null;
  onEnable: () => void;
  onCancel: () => void;
}

export function ChatConsentDialog({
  open,
  saving,
  error,
  onEnable,
  onCancel,
}: ChatConsentDialogProps) {
  const enableBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!open) return;
    enableBtnRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !saving) {
        onCancel();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onCancel, saving]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget && !saving) {
          onCancel();
        }
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="chat-consent-title"
        aria-describedby="chat-consent-desc"
        data-testid="consent-dialog"
        className="w-full max-w-md rounded-xl border border-zinc-200 bg-white p-6 shadow-xl dark:border-zinc-800 dark:bg-zinc-950"
      >
        <h2
          id="chat-consent-title"
          className="text-lg font-semibold text-zinc-900 dark:text-zinc-100"
        >
          Enable Cloud AI for Chat?
        </h2>
        <div
          id="chat-consent-desc"
          className="mt-3 space-y-2 text-sm text-zinc-600 dark:text-zinc-300"
        >
          <p>
            Answering questions sends retrieved excerpts of your documents to{" "}
            <strong className="font-medium text-zinc-900 dark:text-zinc-100">
              Google&apos;s free-tier Gemini API
            </strong>
            .
          </p>
          <p>
            On Google&apos;s free tier, prompts and retrieved excerpts may be used by Google to
            improve its products and may be read by human reviewers. Do not enable this if you do
            not want excerpts of your uploaded documents sent externally.
          </p>
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            You can turn Cloud AI consent off again at any time from the Chat sidebar.
          </p>
        </div>

        {error && (
          <p
            role="alert"
            className="mt-3 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800 dark:border-red-900 dark:bg-red-950/60 dark:text-red-200"
          >
            {error}
          </p>
        )}

        <div className="mt-5 flex flex-wrap justify-end gap-2">
          <button
            type="button"
            disabled={saving}
            onClick={onCancel}
            className="rounded-md border border-zinc-300 px-4 py-2 text-sm font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 dark:border-zinc-700 dark:text-zinc-200 dark:hover:bg-zinc-800"
          >
            Cancel
          </button>
          <button
            ref={enableBtnRef}
            type="button"
            disabled={saving}
            onClick={onEnable}
            data-testid="consent-enable-button"
            className="rounded-md bg-zinc-900 px-4 py-2 text-sm font-medium text-white hover:bg-zinc-800 disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-200"
          >
            {saving ? "Enabling…" : "Enable"}
          </button>
        </div>
      </div>
    </div>
  );
}
