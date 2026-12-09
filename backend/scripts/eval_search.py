"""CLI wrapper for Phase 3.4 search evaluation (delegates to ``app.eval.search_eval``)."""

from __future__ import annotations

from app.eval.search_eval import main

if __name__ == "__main__":
    raise SystemExit(main())
