"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState, type ReactNode } from "react";
import { useAuth } from "@/components/auth-provider";
import { ErrorBanner } from "@/components/error-banner";

export function ProtectedShell({ children }: { children: ReactNode }) {
  const { user, loading, transientError, sessionVersion, reloadUser, logout } = useAuth();
  const pathname = usePathname();
  const router = useRouter();
  const [loggingOut, setLoggingOut] = useState(false);

  useEffect(() => {
    // Only redirect to /login when auth check completed with NO user and NO transient error.
    if (!loading && !user && !transientError) {
      router.replace("/login");
    }
  }, [loading, router, transientError, user]);

  if (loading && !user) {
    return (
      <main className="mx-auto flex w-full max-w-4xl flex-1 items-center justify-center px-6 py-16">
        <p role="status" aria-live="polite" className="text-sm text-zinc-500">
          Checking session…
        </p>
      </main>
    );
  }

  if (!user && transientError) {
    return (
      <main className="mx-auto flex w-full max-w-2xl flex-1 flex-col justify-center gap-4 px-6 py-16">
        <ErrorBanner message={transientError} onRetry={() => void reloadUser()} />
      </main>
    );
  }

  if (!user) {
    return null;
  }

  const navLinkClass = (href: string) =>
    `rounded-md px-3 py-1.5 text-sm font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-zinc-900 dark:focus-visible:outline-zinc-100 ${
      pathname === href
        ? "bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
        : "text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800"
    }`;

  return (
    <div className="flex min-h-screen flex-col">
      <header className="border-b border-zinc-200 dark:border-zinc-800">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-4 px-6 py-3">
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
            <Link
              href="/documents"
              className="text-base font-semibold tracking-tight focus-visible:outline-2 focus-visible:outline-offset-2"
            >
              MindVault AI
            </Link>
            <nav aria-label="Main navigation" className="flex flex-wrap items-center gap-1">
              <Link href="/documents" className={navLinkClass("/documents")}>
                Documents
              </Link>
              <Link href="/collections" className={navLinkClass("/collections")}>
                Collections
              </Link>
              <Link href="/search" className={navLinkClass("/search")}>
                Search
              </Link>
              <Link href="/chat" className={navLinkClass("/chat")}>
                Chat
              </Link>
            </nav>
          </div>
          <div className="flex min-w-0 items-center gap-3 text-sm">
            <span
              className="max-w-[220px] truncate text-zinc-600 dark:text-zinc-400 sm:max-w-xs"
              data-testid="current-user-email"
            >
              {user.display_name ? `${user.display_name} (${user.email})` : user.email}
            </span>
            <button
              type="button"
              disabled={loggingOut}
              onClick={async () => {
                setLoggingOut(true);
                try {
                  await logout();
                } finally {
                  setLoggingOut(false);
                }
              }}
              className="shrink-0 rounded-md border border-zinc-300 px-3 py-1.5 text-sm font-medium hover:bg-zinc-100 disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 dark:border-zinc-700 dark:hover:bg-zinc-800"
            >
              {loggingOut ? "Logging out…" : "Log out"}
            </button>
          </div>
        </div>
      </header>
      <main
        key={`${user.id}:${sessionVersion}`}
        className="mx-auto flex w-full max-w-5xl flex-1 flex-col gap-6 px-6 py-8"
      >
        <ErrorBanner message={transientError} onRetry={() => void reloadUser()} />
        {children}
      </main>
    </div>
  );
}
