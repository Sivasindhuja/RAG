from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from .redaction import redact_value


class TraceStore(Protocol):
    def save_trace(self, trace: Dict[str, Any]) -> None: ...
    def list_traces(self, limit: int = 50) -> List[Dict[str, Any]]: ...
    def get_trace(self, request_id: str) -> Optional[Dict[str, Any]]: ...
    def save_feedback(self, feedback: Dict[str, Any]) -> None: ...
    def list_feedback(self, limit: int = 100) -> List[Dict[str, Any]]: ...
    def cleanup(self, retention_days: int = 7) -> Dict[str, Any]: ...
    def stats(self) -> Dict[str, Any]: ...


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteTraceStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    request_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    session_id TEXT,
                    question TEXT,
                    status TEXT,
                    abstained INTEGER,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    request_id TEXT,
                    session_id TEXT,
                    sentiment TEXT,
                    comment TEXT,
                    report_type TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_traces_created_at ON traces(created_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_created_at ON feedback(created_at)")

    def save_trace(self, trace: Dict[str, Any]) -> None:
        safe = redact_value(trace)
        request_id = str(safe.get("request_id") or safe.get("id") or f"req-{time.time_ns()}")
        created_at = str(safe.get("timestamp") or safe.get("created_at") or _utc_now())
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO traces (request_id, created_at, session_id, question, status, abstained, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    created_at,
                    safe.get("session_id"),
                    safe.get("question"),
                    safe.get("status"),
                    1 if safe.get("abstained") else 0,
                    json.dumps(safe, ensure_ascii=False),
                ),
            )

    def list_traces(self, limit: int = 50) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM traces ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def get_trace(self, request_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT payload_json FROM traces WHERE request_id = ?", (request_id,)
            ).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def save_feedback(self, feedback: Dict[str, Any]) -> None:
        safe = redact_value(feedback)
        created_at = str(safe.get("created_at") or _utc_now())
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT INTO feedback (created_at, request_id, session_id, sentiment, comment, report_type, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    safe.get("request_id"),
                    safe.get("session_id"),
                    safe.get("sentiment"),
                    safe.get("comment"),
                    safe.get("report_type"),
                    json.dumps(safe, ensure_ascii=False),
                ),
            )

    def list_feedback(self, limit: int = 100) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit), 1000))
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM feedback ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def cleanup(self, retention_days: int = 7) -> Dict[str, Any]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, int(retention_days)))).isoformat()
        with self._lock, self._conn() as conn:
            t = conn.execute("DELETE FROM traces WHERE created_at < ?", (cutoff,)).rowcount
            # feedback retention is configurable separately; default keep 30 days for diagnostics unless explicitly cleaned
            f = conn.execute("DELETE FROM feedback WHERE created_at < ?", (cutoff,)).rowcount
        return {"status": "ok", "cutoff": cutoff, "deleted_traces": t, "deleted_feedback": f, "ran_at": _utc_now()}

    def stats(self) -> Dict[str, Any]:
        with self._lock, self._conn() as conn:
            traces = conn.execute("SELECT COUNT(*) AS c FROM traces").fetchone()["c"]
            feedback = conn.execute("SELECT COUNT(*) AS c FROM feedback").fetchone()["c"]
        return {"backend": "sqlite", "path": str(self.path), "trace_count": traces, "feedback_count": feedback}


class CloudflareD1TraceStore:
    """HTTP adapter to a Cloudflare Worker API that fronts D1.

    This keeps FastAPI independent of direct D1 bindings. The Worker is the
    security boundary and owns SQL. Network failures are surfaced to caller.
    """

    def __init__(self, base_url: str, api_token: str | None = None, timeout_s: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.api_token = (api_token or "").strip() or None
        self.timeout_s = timeout_s

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "satcom-rag-observability-client/1.0",
        }
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        return headers

    def _request(self, method: str, path: str, payload: Dict[str, Any] | None = None) -> Any:
        import urllib.request

        data = None if payload is None else json.dumps(redact_value(payload)).encode("utf-8")
        req = urllib.request.Request(self.base_url + path, data=data, method=method.upper(), headers=self._headers())
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else None

    def save_trace(self, trace: Dict[str, Any]) -> None:
        self._request("POST", "/traces", redact_value(trace))

    def list_traces(self, limit: int = 50) -> List[Dict[str, Any]]:
        res = self._request("GET", f"/traces?limit={int(limit)}")
        return (res or {}).get("items", []) if isinstance(res, dict) else (res or [])

    def get_trace(self, request_id: str) -> Optional[Dict[str, Any]]:
        res = self._request("GET", f"/traces/{request_id}")
        return (res or {}).get("item") if isinstance(res, dict) and "item" in res else res

    def save_feedback(self, feedback: Dict[str, Any]) -> None:
        self._request("POST", "/feedback", redact_value(feedback))

    def list_feedback(self, limit: int = 100) -> List[Dict[str, Any]]:
        res = self._request("GET", f"/feedback?limit={int(limit)}")
        return (res or {}).get("items", []) if isinstance(res, dict) else (res or [])

    def cleanup(self, retention_days: int = 7) -> Dict[str, Any]:
        res = self._request("POST", "/cleanup", {"retention_days": retention_days})
        return res or {"status": "unknown"}

    def stats(self) -> Dict[str, Any]:
        res = self._request("GET", "/stats")
        if isinstance(res, dict):
            res.setdefault("backend", "cloudflare_d1")
            return res
        return {"backend": "cloudflare_d1"}


def get_trace_store() -> TraceStore:
    backend = (os.getenv("OBSERVABILITY_STORE_BACKEND") or "sqlite").strip().lower()
    if backend == "cloudflare_d1":
        base_url = (os.getenv("CLOUDFLARE_D1_API_URL") or "").strip()
        token = (os.getenv("CLOUDFLARE_D1_API_TOKEN") or "").strip() or None
        if not base_url:
            raise ValueError("CLOUDFLARE_D1_API_URL is required when OBSERVABILITY_STORE_BACKEND=cloudflare_d1")
        return CloudflareD1TraceStore(base_url=base_url, api_token=token)
    path = os.getenv("OBSERVABILITY_SQLITE_PATH") or str(Path("data/observability/traces.db"))
    return SQLiteTraceStore(path)
