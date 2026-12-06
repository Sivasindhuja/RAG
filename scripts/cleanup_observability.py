"""Delete observability traces older than retention window.

Run periodically (cron/scheduler) outside the request path.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag_app.trace_store import get_trace_store


def main() -> int:
    retention_days = int(os.getenv("OBSERVABILITY_RETENTION_DAYS", "7"))
    store = get_trace_store()
    result = store.cleanup(retention_days=retention_days)
    print(result)
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
