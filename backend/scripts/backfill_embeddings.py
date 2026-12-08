"""Host CLI wrapper for embedding backfill (delegates to ``app.workers.backfill_cli``)."""

from __future__ import annotations

from app.workers.backfill_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
