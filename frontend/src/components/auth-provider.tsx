"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { usePathname, useRouter } from "next/navigation";
import {
  ApiError,
  fetchCurrentUser,
  logoutAccount,
  subscribeAuthEvents,
  syncCurrentUserId,
} from "@/lib/api-client";
import type { User } from "@/lib/types";

interface AuthContextValue {
  user: User | null;
  loading: boolean;
  /** Non-fatal transient error (e.g. 503/429/network during refresh) — session kept. */
  transientError: string | null;
  /** Increments when the signed-in user switches so protected pages remount & clear stale data. */
  sessionVersion: number;
  setUser: (user: User | null) => void;
  reloadUser: () => Promise<void>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

const PUBLIC_AUTH_ROUTES = new Set(["/login", "/register"]);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUserState] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);
  const [transientError, setTransientError] = useState<string | null>(null);
  const [sessionVersion, setSessionVersion] = useState(0);
  const router = useRouter();
  const pathname = usePathname();

  const setUser = useCallback((next: User | null) => {
    setUserState((prev) => {
      if (prev && next && prev.id !== next.id) {
        setSessionVersion((v) => v + 1);
      }
      return next;
    });
    syncCurrentUserId(next ? next.id : null);
    setTransientError(null);
    setLoading(false);
  }, []);

  const reloadUser = useCallback(async () => {
    setLoading(true);
    setTransientError(null);
    try {
      const me = await fetchCurrentUser();
      setUserState((prev) => {
        if (prev && prev.id !== me.id) {
          setSessionVersion((v) => v + 1);
        }
        return me;
      });
    } catch (err) {
      if (err instanceof ApiError && err.retryable) {
        // Temporary 5xx / 429 / network error: keep existing session state and let user retry.
        setTransientError(err.message);
      } else {
        setUserState(null);
        syncCurrentUserId(null);
      }
    } finally {
      setLoading(false);
    }
  }, []);

  const logout = useCallback(async () => {
    await logoutAccount();
    setUserState(null);
    setTransientError(null);
    setSessionVersion((v) => v + 1);
    if (!PUBLIC_AUTH_ROUTES.has(pathname)) {
      router.replace("/login");
    }
  }, [pathname, router]);

  useEffect(() => {
    let active = true;
    fetchCurrentUser()
      .then((me) => {
        if (!active) return;
        setUserState((prev) => {
          if (prev && prev.id !== me.id) {
            setSessionVersion((v) => v + 1);
          }
          return me;
        });
        setTransientError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        if (err instanceof ApiError && err.retryable) {
          setTransientError(err.message);
        } else {
          setUserState(null);
          syncCurrentUserId(null);
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return subscribeAuthEvents((event) => {
      if (event.type === "logout") {
        setUserState(null);
        setTransientError(null);
        setSessionVersion((v) => v + 1);
        if (!PUBLIC_AUTH_ROUTES.has(pathname)) {
          router.replace("/login");
        }
      } else if (event.type === "login") {
        // Another tab logged in (possibly as a different user) -> clear page data & reload user.
        setSessionVersion((v) => v + 1);
        void reloadUser();
      }
    });
  }, [pathname, reloadUser, router]);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      loading,
      transientError,
      sessionVersion,
      setUser,
      reloadUser,
      logout,
    }),
    [loading, logout, reloadUser, sessionVersion, setUser, transientError, user],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider");
  }
  return ctx;
}
