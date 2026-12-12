"""FastAPI application for the SATCOM NGP RAG system.

Uses validated rag_core components: corrected production fixed-character index,
EXP-003 extractive selection (default), app-side citation resolution/validation,
explicit abstention, and optional Gemini generation with safe fallback.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # noqa: BLE001
    pass

from src.rag_app import AppConfig, RAGService
from src.rag_app.auth import auth_manager
from src.rag_app.chat_sessions import ChatSessionStore
from src.rag_app.metrics import get_metrics_collector
from src.rag_app.rate_limit import RateLimitRule, client_ip, concurrency_limiter, rate_limiter
from src.rag_app.schemas import AdminLoginRequest, FeedbackRequest, HealthResponse, QueryRequest, QueryResponse
from src.rag_app.trace_store import get_trace_store

DEFAULT_DEV_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]


def _parse_cors_origins(raw: str | None) -> list[str]:
    """Parse comma-separated CORS origins from env.

    - Unset/empty: safe local-dev defaults (no wildcard production default).
    - Explicit "*": wildcard allowed only when explicitly configured.
    - Otherwise: comma-separated explicit origins; whitespace trimmed; empties ignored.
    """
    if raw is None:
        return list(DEFAULT_DEV_CORS_ORIGINS)
    items = [part.strip() for part in raw.split(",")]
    origins = [item for item in items if item]
    if not origins:
        return list(DEFAULT_DEV_CORS_ORIGINS)
    if "*" in origins:
        return ["*"]
    return origins


_cors_origins = _parse_cors_origins(os.getenv("RAG_CORS_ORIGINS"))
_cors_allow_credentials = "*" not in _cors_origins

app = FastAPI(
    title="SATCOM NGP RAG API",
    description=(
        "Grounded RAG over data/satcom-ngp.pdf using validated core "
        "(fixed-char chunking, EXP-003 selection, app-validated citations)."
    ),
    version="0.3.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_allow_credentials,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept", "X-Ingest-Token"],
)


class _BodySizeLimitASGIMiddleware:
    """Enforce max request body bytes by counting actual received bytes.

    Buffers only up to max_bytes+1 to allow 413 without unbounded memory use.
    """

    def __init__(self, app, max_bytes: int = 65536):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        method = (scope.get("method") or "GET").upper()
        if method in {"GET", "HEAD", "OPTIONS"}:
            await self.app(scope, receive, send)
            return

        max_bytes = int(os.getenv("RAG_MAX_REQUEST_BYTES", str(self.max_bytes)))
        received: list[dict] = []
        total = 0
        more = True
        while more:
            message = await receive()
            if message.get("type") != "http.request":
                received.append(message)
                more = bool(message.get("more_body", False))
                continue
            body = message.get("body", b"") or b""
            total += len(body)
            more = bool(message.get("more_body", False))
            if total > max_bytes:
                # Drain remaining body messages so the connection stays usable.
                while more:
                    extra = await receive()
                    if extra.get("type") != "http.request":
                        break
                    more = bool(extra.get("more_body", False))
                resp = Response(content='{"detail":"Request too large."}', status_code=413, media_type="application/json")
                await resp(scope, receive, send)
                return
            received.append({"type": "http.request", "body": body, "more_body": more})

        idx = 0
        async def replay_receive():
            nonlocal idx
            if idx < len(received):
                msg = received[idx]
                idx += 1
                return msg
            return await receive()

        await self.app(scope, replay_receive, send)


app.add_middleware(_BodySizeLimitASGIMiddleware, max_bytes=int(os.getenv("RAG_MAX_REQUEST_BYTES", "65536")))


@app.middleware("http")
async def _security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    path = request.url.path
    if path.startswith("/admin") or path in {"/metrics", "/metrics/public", "/health"}:
        response.headers.setdefault("Cache-Control", "no-store")
    return response

_session_store = ChatSessionStore(
    ttl_seconds=int(os.getenv("CHAT_SESSION_TTL_SECONDS", "3600")),
    max_turns=int(os.getenv("CHAT_SESSION_MAX_TURNS", "20")),
)


@lru_cache(maxsize=1)
def get_service() -> RAGService:
    config = AppConfig.from_env()
    return RAGService(config=config)


@lru_cache(maxsize=1)
def _trace_store_cached():
    try:
        return get_trace_store()
    except Exception:
        return None


def _safe_trace_store():
    return _trace_store_cached()


def _public_metrics_snapshot() -> Dict[str, Any]:
    snap = get_metrics_collector().snapshot()
    # Remove recent request records to avoid exposing questions/responses.
    snap = dict(snap)
    snap.pop("recent", None)
    return snap


def _rate_limit_query(request: Request) -> None:
    ip = client_ip(request)
    limit = int(os.getenv("QUERY_RATE_LIMIT_PER_MINUTE", "30"))
    rate_limiter.check(f"query:{ip}", RateLimitRule(name="query_ip_minute", limit=limit, window_seconds=60))
    burst = int(os.getenv("QUERY_RATE_LIMIT_BURST", "10"))
    rate_limiter.check(f"query-burst:{ip}", RateLimitRule(name="query_ip_burst", limit=burst, window_seconds=10))
    daily = int(os.getenv("QUERY_DAILY_LIMIT_PER_IP", "500"))
    if daily > 0:
        rate_limiter.check(f"query-day:{ip}", RateLimitRule(name="query_ip_daily", limit=daily, window_seconds=86400))


def _validate_question(question: str) -> str:
    q = (question or "").strip()
    max_len = int(os.getenv("QUERY_MAX_CHARS", "2000"))
    if not q:
        raise HTTPException(status_code=400, detail="Question is required.")
    if len(q) > max_len:
        raise HTTPException(status_code=400, detail=f"Question too long (max {max_len} characters).")
    return q


def _persist_trace(response: QueryResponse, session_id: Optional[str]) -> None:
    store = _safe_trace_store()
    if store is None:
        return
    payload = response.model_dump()
    payload["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload["session_id"] = session_id
    try:
        store.save_trace(payload)
    except Exception:
        # Observability must not break chatbot responses.
        return


@app.get("/", response_model=Dict[str, Any])
def root() -> Dict[str, Any]:
    return {
        "service": "satcom-ngp-rag",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/healthz")
def healthz() -> Dict[str, Any]:
    """Lightweight liveness endpoint for deploy platforms/cold starts."""
    return {"status": "ok", "service": "satcom-ngp-rag"}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        return get_service().health()
    except Exception:  # noqa: BLE001
        # On cold starts / Render Free, first request may trigger model load or
        # index recovery. Return a structured 503 rather than crashing.
        raise HTTPException(status_code=503, detail="Health check failed.")


@app.post("/ingest")
def ingest(x_ingest_token: Optional[str] = Header(default=None, alias="X-Ingest-Token")) -> Dict[str, Any]:
    """Rebuild index from PDF (protected). Chroma-only local/dev path.

    Production Weaviate indexing must use the controlled CLI/scripts
    (scripts/weaviate_ingest.py) with versioned collections and validation.
    This endpoint refuses to run when retriever backend is weaviate.
    """
    try:
        config = AppConfig.from_env()
        expected = (config.ingest_token or "").strip()
        if not expected:
            # Fail closed: public ingestion is disabled unless explicitly configured.
            raise HTTPException(status_code=403, detail="Ingestion endpoint is disabled. Configure RAG_INGEST_TOKEN to enable authorized ingestion.")
        provided = x_ingest_token or ""
        if not secrets.compare_digest(provided, expected):
            raise HTTPException(status_code=403, detail="Unauthorized ingestion request.")
        if (config.retriever_backend or "").lower() == "weaviate":
            raise HTTPException(
                status_code=409,
                detail=(
                    "Chroma /ingest is disabled when RAG_RETRIEVER_BACKEND=weaviate. "
                    "Use scripts/weaviate_ingest.py for controlled, versioned Weaviate re-indexing."
                ),
            )

        from src.rag_core import FixedCharacterChunker, StructureAwareChunker, audit_source_coverage, extract_source_document

        doc = extract_source_document(config.pdf_path)
        strategy = (config.chunk_strategy or "fixed_character").lower()
        if strategy == "structure_aware":
            chunker = StructureAwareChunker(max_chars=config.chunk_size)
            chunks = chunker.chunk(doc)
            audit = audit_source_coverage(doc, chunks, max_chars=config.chunk_size, allow_overlap=False)
        else:
            chunker = FixedCharacterChunker(chunk_size=config.chunk_size, overlap=config.chunk_overlap)
            chunks = chunker.chunk(doc)
            audit = audit_source_coverage(doc, chunks, max_chars=config.chunk_size, allow_overlap=True)
        if not audit.get("ok"):
            return {"status": "error", "audit": audit, "message": "Ingestion audit failed; index not rebuilt"}
        service = get_service()
        # rebuild index
        stats = service.index.build(chunks, reset=True)
        # reset retriever cache/corpus
        service._retriever = None
        return {
            "status": "ok",
            "pdf": str(config.pdf_path),
            "strategy": strategy,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap if strategy == "fixed_character" else 0,
            "chunk_count": len(chunks),
            "audit": {k: v for k, v in audit.items() if k in {"ok", "issues", "coverage_percent", "overlap_chars", "uncovered_non_whitespace_chars", "total_chars", "covered_chars"}},
            "index": stats,
            "collection": config.collection_name,
            "persist_dir": str(config.persist_dir),
        }
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=500, detail="Ingestion failed.")


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    """Public aggregate metrics snapshot (no recent request details)."""
    try:
        return _public_metrics_snapshot()
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=500, detail="Metrics unavailable.")


@app.get("/metrics/public")
def metrics_public() -> Dict[str, Any]:
    return metrics()


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest, raw_request: Request) -> QueryResponse:
    max_concurrent = int(os.getenv("QUERY_MAX_CONCURRENT_GENERATIONS", "8"))
    try:
        _rate_limit_query(raw_request)
        question = _validate_question(request.question)
        session = _session_store.get_or_create(request.session_id)
        # Enforce conversation turn limit per session.
        max_turns = int(os.getenv("CHAT_SESSION_MAX_TURNS", "20"))
        if len(session.turns) >= max_turns:
            raise HTTPException(status_code=429, detail="Session turn limit reached. Start a new session.")
        concurrency_limiter.try_acquire(max_concurrent, "query")
        try:
            service = get_service()
            response = service.query(
                question=question,
                mode=request.mode,
                top_k=request.top_k,
                retrieval_mode=getattr(request, "retrieval_mode", None),
            )
        finally:
            concurrency_limiter.release(max_concurrent)
        # Session-only memory (not evidence). Do not use for retrieval.
        _session_store.append_turn(session.session_id, "user", question, request_id=response.request_id)
        _session_store.append_turn(session.session_id, "assistant", response.answer, request_id=response.request_id)
        _persist_trace(response, session.session_id)
        return response
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=500, detail="Query failed.")


@app.post("/query/stream")
def query_stream(request: QueryRequest, raw_request: Request):
    """SSE stream with provider-level Gemini deltas when available.

    Emits status events, incremental delta events (provider tokens for Gemini mode
    when streaming is available), and a final validated response payload.
    Citation validation remains authoritative in the final event.
    """

    def _event(name: str, data: Dict[str, Any]) -> str:
        return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    def _gen():
        import queue, threading
        max_concurrent = int(os.getenv("QUERY_MAX_CONCURRENT_GENERATIONS", "8"))
        acquired = False
        worker_started = False
        worker_done = threading.Event()
        release_lock = threading.Lock()
        released = False

        def _release_once() -> None:
            nonlocal released
            if not acquired:
                return
            with release_lock:
                if released:
                    return
                released = True
            concurrency_limiter.release(max_concurrent)
        try:
            _rate_limit_query(raw_request)
            question = _validate_question(request.question)
            session = _session_store.get_or_create(request.session_id)
            max_turns = int(os.getenv("CHAT_SESSION_MAX_TURNS", "20"))
            if len(session.turns) >= max_turns:
                yield _event("error", {"detail": "Session turn limit reached. Start a new session."})
                return
            concurrency_limiter.try_acquire(max_concurrent, "query")
            acquired = True
            yield _event("status", {"stage": "started"})
            yield _event("status", {"stage": "retrieving"})
            service = get_service()
            q: "queue.Queue[dict|None]" = queue.Queue()
            holder: dict[str, Any] = {}

            def on_delta(text: str) -> None:
                if text:
                    q.put({"type": "delta", "text": text})

            def run():
                try:
                    holder["response"] = service.query(
                        question=question,
                        mode=request.mode,
                        top_k=request.top_k,
                        retrieval_mode=getattr(request, "retrieval_mode", None),
                        on_delta=on_delta,
                    )
                except Exception as exc:  # noqa: BLE001
                    holder["error"] = exc
                finally:
                    q.put(None)
                    worker_done.set()
                    _release_once()

            t = threading.Thread(target=run, daemon=True)
            worker_started = True
            try:
                t.start()
            except Exception:
                worker_started = False
                raise
            saw_delta = False
            while True:
                item = q.get()
                if item is None:
                    break
                if item.get("type") == "delta":
                    saw_delta = True
                    yield _event("delta", {"text": item.get("text", "")})
            t.join(timeout=1)
            if "error" in holder:
                exc = holder["error"]
                if isinstance(exc, HTTPException):
                    yield _event("error", {"detail": exc.detail, "status_code": exc.status_code})
                else:
                    yield _event("error", {"detail": "Query failed."})
                return
            response = holder["response"]
            _session_store.append_turn(session.session_id, "user", question, request_id=response.request_id)
            _session_store.append_turn(session.session_id, "assistant", response.answer, request_id=response.request_id)
            _persist_trace(response, session.session_id)
            if not saw_delta:
                text = response.answer or ""
                for i in range(0, len(text), 120):
                    yield _event("delta", {"text": text[i:i+120]})
            yield _event("final", response.model_dump())
        except HTTPException as exc:
            yield _event("error", {"detail": exc.detail, "status_code": exc.status_code})
        except Exception:  # noqa: BLE001
            yield _event("error", {"detail": "Query failed."})
        finally:
            # If worker started, worker owns release (including disconnect cases)
            # so accounting remains accurate until background work completes.
            if not worker_started:
                _release_once()

    return StreamingResponse(_gen(), media_type="text/event-stream")


# Compatibility alias for local/manual checks; prefer /query.
@app.post("/ask", response_model=QueryResponse)
def ask(request: QueryRequest, raw_request: Request) -> QueryResponse:
    return query(request, raw_request)


@app.post("/feedback")
def feedback(payload: FeedbackRequest, request: Request) -> Dict[str, Any]:
    ip = client_ip(request)
    rate_limiter.check(f"feedback:{ip}", RateLimitRule(name="feedback_ip", limit=30, window_seconds=60))
    store = _safe_trace_store()
    if store is None:
        raise HTTPException(status_code=503, detail="Feedback store unavailable.")
    item = payload.model_dump()
    item["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    item["client_ip_hash"] = secrets.token_hex(8)  # non-reversible placeholder; avoid storing raw IP
    try:
        store.save_feedback(item)
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=500, detail="Failed to store feedback.")
    return {"status": "ok"}


# --- Admin auth ---
@app.post("/admin/login")
def admin_login(payload: AdminLoginRequest, request: Request, response: Response) -> Dict[str, Any]:
    session = auth_manager.authenticate(payload.username, payload.password, client_key=client_ip(request))
    auth_manager.set_cookie(response, session)
    return {"status": "ok", "username": session.username, "expires_at": session.expires_at}


@app.post("/admin/logout")
def admin_logout(request: Request, response: Response) -> Dict[str, Any]:
    auth_manager.logout(request, response)
    return {"status": "ok"}


@app.get("/admin/me")
def admin_me(request: Request) -> Dict[str, Any]:
    session = auth_manager.require_admin(request)
    return {"authenticated": True, "username": session.username, "expires_at": session.expires_at}


@app.get("/admin/metrics")
def admin_metrics(request: Request) -> Dict[str, Any]:
    auth_manager.require_admin(request)
    store = _safe_trace_store()
    if store is not None and hasattr(store, "metrics"):
        try:
            return store.metrics()
        except Exception:  # noqa: BLE001
            # Do not expose internal exception details.
            raise HTTPException(status_code=503, detail="Persistent metrics unavailable.")
    return get_metrics_collector().snapshot()


@app.get("/admin/traces")
def admin_traces(request: Request, limit: int = 50) -> Dict[str, Any]:
    auth_manager.require_admin(request)
    store = _safe_trace_store()
    if store is None:
        raise HTTPException(status_code=503, detail="Trace store unavailable.")
    return {"items": store.list_traces(limit=limit)}


@app.get("/admin/traces/{request_id}")
def admin_trace_detail(request_id: str, request: Request) -> Dict[str, Any]:
    auth_manager.require_admin(request)
    store = _safe_trace_store()
    if store is None:
        raise HTTPException(status_code=503, detail="Trace store unavailable.")
    item = store.get_trace(request_id)
    if not item:
        raise HTTPException(status_code=404, detail="Trace not found.")
    return item


@app.get("/admin/feedback")
def admin_feedback(request: Request, limit: int = 100) -> Dict[str, Any]:
    auth_manager.require_admin(request)
    store = _safe_trace_store()
    if store is None:
        raise HTTPException(status_code=503, detail="Feedback store unavailable.")
    return {"items": store.list_feedback(limit=limit)}


@app.get("/admin/evaluations")
def admin_evaluations(request: Request) -> Dict[str, Any]:
    auth_manager.require_admin(request)
    root = Path(__file__).resolve().parents[1]
    candidates = [
        root / "evaluation" / "results" / "ci" / "report.json",
        root / "evaluation" / "results" / "ci_baseline" / "report.json",
        root / "experiments" / "results" / "m4_baseline" / "summary.json",
    ]
    found = []
    for p in candidates:
        if p.exists():
            try:
                found.append({"path": str(p.relative_to(root)), "data": json.loads(p.read_text(encoding="utf-8"))})
            except Exception:
                found.append({"path": str(p.relative_to(root)), "data": None, "error": "unreadable"})
    return {"items": found}


@app.get("/admin/experiments")
def admin_experiments(request: Request) -> Dict[str, Any]:
    auth_manager.require_admin(request)
    root = Path(__file__).resolve().parents[1]
    docs = []
    for p in sorted((root / "docs").glob("EXP-*.md")):
        docs.append({"name": p.name, "path": str(p.relative_to(root))})
    return {"items": docs}


def _read_json_if_exists(path: Path):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> str:
    # Public aggregate dashboard only. Do not expose internal evaluation artifacts,
    # experiment dumps, file paths, or trace/question-level details.
    live = _public_metrics_snapshot()

    def esc(s: Any) -> str:
        import html

        return html.escape(json.dumps(s, indent=2, ensure_ascii=False) if not isinstance(s, str) else s)

    rates = live.get('rates') or {}
    lat = (live.get('latency_ms') or {}).get('total') or {}
    tok = (live.get('token_consumption') or {}).get('total_tokens') or {}
    cost = live.get('cost_per_request_usd') or {}
    key = {
        "requests_total": (live.get('totals') or {}).get('requests_total'),
        "failure_rate": rates.get('failure_rate'),
        "answered_citation_coverage_rate": rates.get('answered_citation_coverage_rate'),
        "latency_total_p50_ms": lat.get('p50'),
        "latency_total_p95_ms": lat.get('p95'),
        "token_consumption_total_requests_with_usage": tok.get('count'),
        "token_consumption_total_sum": tok.get('sum'),
        "token_consumption_total_mean": tok.get('mean'),
        "cost_per_request_mean_usd": cost.get('mean'),
        "cost_per_request_p95_usd": cost.get('p95'),
    }
    sections = [
        f"<h2>Key live metrics (quick view)</h2><p><strong>Null/unavailable</strong> means not measured/reported (e.g. no Gemini usage, no pricing). <strong>0</strong> means measured zero. Values are from actual in-process requests.</p><pre>{esc(key)}</pre>",
        f"<h2>Live operational metrics (aggregate)</h2><p>Public aggregate runtime metrics only. Resets on restart; per-instance. No prompts, responses, traces, or internal evaluation artifacts are shown.</p><pre>{esc(live)}</pre>",
    ]
    body = "\n".join(sections)
    return f"""<!doctype html>
<html><head><meta charset='utf-8'><title>SATCOM NGP RAG Dashboard</title>
<style>body{{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:24px;max-width:1200px}}pre{{background:#f6f8fa;padding:12px;overflow:auto;border:1px solid #ddd;border-radius:6px}}code{{background:#f6f8fa;padding:2px 4px;border-radius:4px}}h1,h2{{margin-top:1.2em}}</style>
</head><body>
<h1>SATCOM NGP RAG — Metrics Dashboard</h1>
<p>Public aggregate operational metrics only. Unavailable metrics are shown as <code>null</code> (not zero). No fabricated values.</p>
{body}
</body></html>"""
