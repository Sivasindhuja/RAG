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
    def metrics(self) -> Dict[str, Any]: ...


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteTraceStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._last_cleanup_monotonic = 0.0
        self._init_db()
        # Enforce local trace retention on startup; subsequent saves run a
        # throttled cleanup so long-lived local processes also honor retention.
        try:
            self.cleanup(retention_days=int(os.getenv("OBSERVABILITY_RETENTION_DAYS", "7")))
            self._last_cleanup_monotonic = time.monotonic()
        except Exception:
            # Storage remains usable if cleanup is temporarily unavailable.
            pass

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
        now = time.monotonic()
        should_cleanup = False
        with self._lock:
            if now - self._last_cleanup_monotonic >= 3600:
                self._last_cleanup_monotonic = now
                should_cleanup = True
        if should_cleanup:
            try:
                self.cleanup(retention_days=int(os.getenv("OBSERVABILITY_RETENTION_DAYS", "7")))
            except Exception:
                pass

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

    def cleanup(self, retention_days: int = 7, feedback_retention_days: int = 30) -> Dict[str, Any]:
        trace_cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, int(retention_days)))).isoformat()
        feedback_cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, int(feedback_retention_days)))).isoformat()
        with self._lock, self._conn() as conn:
            t = conn.execute("DELETE FROM traces WHERE created_at < ?", (trace_cutoff,)).rowcount
            f = conn.execute("DELETE FROM feedback WHERE created_at < ?", (feedback_cutoff,)).rowcount
        return {
            "status": "ok",
            "trace_cutoff": trace_cutoff,
            "feedback_cutoff": feedback_cutoff,
            "trace_retention_days": max(1, int(retention_days)),
            "feedback_retention_days": max(1, int(feedback_retention_days)),
            "deleted_traces": t,
            "deleted_feedback": f,
            "ran_at": _utc_now(),
        }

    def stats(self) -> Dict[str, Any]:
        with self._lock, self._conn() as conn:
            traces = conn.execute("SELECT COUNT(*) AS c FROM traces").fetchone()["c"]
            feedback = conn.execute("SELECT COUNT(*) AS c FROM feedback").fetchone()["c"]
        return {"backend": "sqlite", "path": str(self.path), "trace_count": traces, "feedback_count": feedback}

    def metrics(self) -> Dict[str, Any]:
        # Persistent aggregate over stored traces (bounded read). Tokens/cost are null when unavailable.
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM traces ORDER BY created_at DESC LIMIT 1000"
            ).fetchall()
            feedback_total = conn.execute("SELECT COUNT(*) AS c FROM feedback").fetchone()["c"]
        total = failures = abstained = answered = errors_total = 0
        prompt_tokens = completion_tokens = total_tokens = 0
        has_prompt = has_completion = has_total = False
        cost_total = 0.0
        has_cost = False
        lat = {"total": [], "retrieval": [], "selection": [], "generation": []}
        citation_answered = 0
        citation_with_citations = 0
        for r in rows:
            try:
                t = json.loads(r["payload_json"])
            except Exception:
                continue
            total += 1
            status = (t.get("status") or "").lower()
            is_abstained = bool(t.get("abstained")) or status == "abstained"
            if status == "error":
                failures += 1
            if is_abstained:
                abstained += 1
            if status == "answered" and not is_abstained:
                answered += 1
                citation_answered += 1
                cits = t.get("citations") or []
                if isinstance(cits, list) and len(cits) > 0:
                    citation_with_citations += 1
            errs = t.get("errors") or []
            if isinstance(errs, list):
                errors_total += len(errs)
            timings = t.get("timings_ms") or {}
            if isinstance(timings, dict):
                if timings.get("total") is not None:
                    lat["total"].append(float(timings["total"]))
                if timings.get("retrieval") is not None:
                    lat["retrieval"].append(float(timings["retrieval"]))
                sel = timings.get("selection_and_extractive", timings.get("selection"))
                if sel is not None:
                    lat["selection"].append(float(sel))
                gen = timings.get("gemini_generation", timings.get("generation"))
                if gen is not None:
                    lat["generation"].append(float(gen))
            usage = t.get("token_usage") or {}
            if isinstance(usage, dict):
                for k, dst, flag in [("prompt_tokens","p","has_prompt"),("completion_tokens","c","has_completion"),("total_tokens","t","has_total")]:
                    v = usage.get(k)
                    if v is None:
                        # try alternate names
                        alt = {"prompt_tokens":["prompt_token_count","input_tokens"],"completion_tokens":["candidates_token_count","output_tokens"],"total_tokens":["total_token_count"]}[k]
                        for a in alt:
                            if usage.get(a) is not None:
                                v = usage.get(a); break
                    if v is not None:
                        if k=="prompt_tokens": prompt_tokens += int(v); has_prompt=True
                        if k=="completion_tokens": completion_tokens += int(v); has_completion=True
                        if k=="total_tokens": total_tokens += int(v); has_total=True
            cost = t.get("estimated_cost_usd", t.get("cost_usd"))
            if cost is not None:
                cost_total += float(cost); has_cost=True
        def pct(vals, p):
            if not vals: return None
            s=sorted(vals); i=min(len(s)-1, max(0, int(round((len(s)-1)*p))))
            return round(s[i],3)
        def stat(vals):
            return {"count":len(vals),"mean":(round(sum(vals)/len(vals),3) if vals else None),"p50":pct(vals,0.5),"p95":pct(vals,0.95)}
        return {
            "source": "sqlite",
            "totals": {
                "requests_total": total,
                "failures_total": failures,
                "abstentions_total": abstained,
                "answered_total": answered,
                "errors_total": errors_total,
            },
            "rates": {
                "failure_rate": (round(failures/total,4) if total else None),
                "abstention_rate": (round(abstained/total,4) if total else None),
            },
            "latency_ms": {
                "total": stat(lat["total"]),
                "retrieval": stat(lat["retrieval"]),
                "selection": stat(lat["selection"]),
                "generation": stat(lat["generation"]),
                "window_note": "Latency percentiles computed from up to the most recent 1000 stored traces.",
            },
            "token_consumption": {
                "prompt_tokens_total": prompt_tokens if has_prompt else None,
                "completion_tokens_total": completion_tokens if has_completion else None,
                "total_tokens_total": total_tokens if has_total else None,
            },
            "estimated_cost_usd_total": round(cost_total, 6) if has_cost else None,
            "citation_coverage": {
                "answered_with_citations": citation_with_citations,
                "answered_total": citation_answered,
                "rate": (round(citation_with_citations/citation_answered,4) if citation_answered else None),
            },
            "feedback": {"total": int(feedback_total)},
            "note": "Null token/cost values mean the provider did not report usage/pricing; they do not mean zero. Latency/cost are aggregate views over stored traces.",
        }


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

    def metrics(self) -> Dict[str, Any]:
        res = self._request("GET", "/metrics")
        return res if isinstance(res, dict) else {"source": "cloudflare_d1", "unavailable": True}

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
