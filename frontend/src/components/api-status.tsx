"use client";

import { useEffect, useState } from "react";

type Probe = "live" | "ready";
type ProbeState = { status: "checking" } | { status: "ok" | "error"; httpStatus?: number };

// Calls the backend health probes through the Next.js /api proxy and shows the
// result. This verifies the browser -> Next.js -> FastAPI -> PostgreSQL path.
export function ApiStatus() {
  const [results, setResults] = useState<Record<Probe, ProbeState>>({
    live: { status: "checking" },
    ready: { status: "checking" },
  });

  useEffect(() => {
    const probes: Probe[] = ["live", "ready"];
    for (const probe of probes) {
      fetch(`/api/v1/health/${probe}`, { cache: "no-store" })
        .then((res) =>
          setResults((prev) => ({
            ...prev,
            [probe]: { status: res.ok ? "ok" : "error", httpStatus: res.status },
          })),
        )
        .catch(() => setResults((prev) => ({ ...prev, [probe]: { status: "error" } })));
    }
  }, []);

  return (
    <ul className="space-y-2 text-sm">
      {(Object.keys(results) as Probe[]).map((probe) => {
        const state = results[probe];
        const color =
          state.status === "ok"
            ? "bg-emerald-500"
            : state.status === "error"
              ? "bg-red-500"
              : "bg-zinc-400";
        return (
          <li key={probe} className="flex items-center gap-3">
            <span className={`h-2.5 w-2.5 rounded-full ${color}`} aria-hidden />
            <code className="font-mono">/api/v1/health/{probe}</code>
            <span className="text-zinc-500">
              {state.status}
              {"httpStatus" in state && state.httpStatus ? ` (${state.httpStatus})` : ""}
            </span>
          </li>
        );
      })}
    </ul>
  );
}
