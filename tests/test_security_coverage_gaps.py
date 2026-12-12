from __future__ import annotations

import importlib
import json
import sqlite3
import time
import urllib.request

from fastapi.testclient import TestClient

from src.rag_app.auth import AdminAuthManager, hash_password
from src.rag_app.rate_limit import RateLimitRule
from src.rag_app.schemas import QueryResponse
from src.rag_app.trace_store import CloudflareD1TraceStore, SQLiteTraceStore


def _load_app(monkeypatch, tmp_path, *, query_limit="100", query_burst="100", login_limit="10", cookie_secure="false"):
    monkeypatch.setenv("OBSERVABILITY_STORE_BACKEND", "sqlite")
    monkeypatch.setenv("OBSERVABILITY_SQLITE_PATH", str(tmp_path / "traces.db"))
    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "secret123")
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", "")
    monkeypatch.setenv("QUERY_RATE_LIMIT_PER_MINUTE", str(query_limit))
    monkeypatch.setenv("QUERY_RATE_LIMIT_BURST", str(query_burst))
    monkeypatch.setenv("QUERY_DAILY_LIMIT_PER_IP", "100")
    monkeypatch.setenv("CHAT_SESSION_MAX_TURNS", "20")
    monkeypatch.setenv("ADMIN_LOGIN_RATE_LIMIT", str(login_limit))
    monkeypatch.setenv("ADMIN_LOGIN_RATE_WINDOW_SECONDS", "300")
    monkeypatch.setenv("ADMIN_SESSION_TTL_SECONDS", "3600")
    monkeypatch.setenv("ADMIN_COOKIE_SECURE", str(cookie_secure))
    monkeypatch.setenv("ADMIN_COOKIE_SAMESITE", "lax")
    monkeypatch.setenv("ADMIN_SESSION_COOKIE", "satcom_admin_session")
    monkeypatch.setenv("RAG_CORS_ORIGINS", "https://app.example.com")
    monkeypatch.setenv("ADMIN_SESSIONS_PATH", str(tmp_path / "sessions.json"))
    import backend.main as main_mod

    importlib.reload(main_mod)
    # Reset shared singleton limiter state (rate_limiter is imported from rate_limit module).
    main_mod.rate_limiter._events.clear()
    main_mod.rate_limiter._last_prune = 0.0
    return main_mod


def _fake_query_response(question: str = "What is X?", *, secret: str = "") -> QueryResponse:
    answer = f"Answer with citation [1]. {secret}".strip()
    return QueryResponse(
        request_id="req-test-1",
        status="answered",
        mode="extractive",
        retrieval_mode="dense",
        question=question,
        answer=answer,
        abstained=False,
        citations=[],
        statements=[],
        retrieved=[],
        selected_evidence_ids=[],
        errors=[],
        debug={"note": secret} if secret else {},
    )


class _FakeService:
    def __init__(self, response: QueryResponse):
        self._response = response

    def query(self, **kwargs):
        return self._response


# -------------------------
# A. Admin session lifecycle
# -------------------------

def test_logout_invalidates_existing_session(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path)
    client = TestClient(main_mod.app)

    login = client.post("/admin/login", json={"username": "admin", "password": "secret123"})
    assert login.status_code == 200
    assert client.get("/admin/traces").status_code == 200

    logout = client.post("/admin/logout", headers={"Origin": "https://app.example.com"})
    assert logout.status_code == 200

    after = client.get("/admin/traces")
    assert after.status_code == 401


def test_login_response_sets_expected_cookie_flags(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path, cookie_secure="true")
    # Deterministic TTL for cookie max-age assertion (helper sets env; force to avoid env-order flake).
    main_mod.auth_manager.ttl_s = 3600
    client = TestClient(main_mod.app)

    resp = client.post("/admin/login", json={"username": "admin", "password": "secret123"})
    assert resp.status_code == 200

    set_cookie = resp.headers.get("set-cookie", "")
    assert "satcom_admin_session=" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "Secure" in set_cookie
    lower = set_cookie.lower()
    assert "samesite=lax" in lower
    assert "path=/" in lower
    assert "max-age=3600" in lower


def test_logout_clears_session_cookie(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path)
    client = TestClient(main_mod.app)

    assert client.post("/admin/login", json={"username": "admin", "password": "secret123"}).status_code == 200
    logout = client.post("/admin/logout", headers={"Origin": "https://app.example.com"})
    assert logout.status_code == 200
    set_cookie = logout.headers.get("set-cookie", "").lower()
    assert "satcom_admin_session=" in set_cookie
    assert ("max-age=0" in set_cookie) or ("expires=" in set_cookie)


def test_expired_session_is_rejected(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path)
    client = TestClient(main_mod.app)

    assert client.post("/admin/login", json={"username": "admin", "password": "secret123"}).status_code == 200
    for session in main_mod.auth_manager._sessions.values():
        session.expires_at = time.time() - 10
    main_mod.auth_manager._save_sessions()

    resp = client.get("/admin/traces")
    assert resp.status_code == 401


def test_invalid_login_returns_401_and_does_not_set_cookie(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path)
    client = TestClient(main_mod.app)

    resp = client.post("/admin/login", json={"username": "admin", "password": "wrong-password"})
    assert resp.status_code == 401
    assert resp.json()["detail"] == "Invalid credentials."
    assert "set-cookie" not in {k.lower() for k in resp.headers.keys()}


def test_logout_without_valid_csrf_origin_is_rejected(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path)
    client = TestClient(main_mod.app)

    assert client.post("/admin/login", json={"username": "admin", "password": "secret123"}).status_code == 200

    missing = client.post("/admin/logout")
    assert missing.status_code == 403
    # Session remains valid because logout was rejected.
    assert client.get("/admin/traces").status_code == 200

    bad = client.post("/admin/logout", headers={"Origin": "https://evil.example"})
    assert bad.status_code == 403


# -------------------------
# B. API-level rate limiting
# -------------------------

def test_query_returns_429_when_rate_limited(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path, query_limit="1", query_burst="1")
    main_mod.get_service = lambda: _FakeService(_fake_query_response())
    client = TestClient(main_mod.app)

    first = client.post("/query", json={"question": "What is A?"})
    assert first.status_code == 200
    second = client.post("/query", json={"question": "What is B?"})
    assert second.status_code == 429


def test_query_stream_rate_limit_returns_error_event(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path, query_limit="1", query_burst="1")
    main_mod.get_service = lambda: _FakeService(_fake_query_response())
    client = TestClient(main_mod.app)

    first = client.post("/query/stream", json={"question": "What is A?"})
    assert first.status_code == 200
    assert "event: final" in first.text

    second = client.post("/query/stream", json={"question": "What is B?"})
    assert second.status_code == 200  # SSE stream emits error event
    assert "event: error" in second.text
    assert "429" in second.text or "Rate limit" in second.text


def test_feedback_returns_429_when_rate_limited(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path)
    client = TestClient(main_mod.app)

    # Pre-fill limiter bucket for TestClient's IP to avoid 30 write calls.
    for _ in range(30):
        main_mod.rate_limiter.check("feedback:testclient", RateLimitRule(name="feedback_ip", limit=30, window_seconds=60))

    resp = client.post("/feedback", json={"request_id": "r1", "sentiment": "up", "comment": "ok"})
    assert resp.status_code == 429


def test_admin_login_returns_429_through_api_route(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path, login_limit="2")
    client = TestClient(main_mod.app)

    for _ in range(2):
        r = client.post("/admin/login", json={"username": "admin", "password": "wrong"})
        assert r.status_code == 401

    third = client.post("/admin/login", json={"username": "admin", "password": "wrong"})
    assert third.status_code == 429


def test_login_rate_limit_isolated_by_client_ip(monkeypatch, tmp_path):
    # Different client keys should not share the same login limiter bucket.
    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", hash_password("secret123"))
    monkeypatch.setenv("ADMIN_LOGIN_RATE_WINDOW_SECONDS", "60")
    monkeypatch.setenv("ADMIN_LOGIN_RATE_LIMIT", "1")
    monkeypatch.setenv("ADMIN_SESSION_COOKIE", "satcom_admin_session")
    monkeypatch.setenv("ADMIN_SESSIONS_PATH", str(tmp_path / "sessions.json"))
    mgr = AdminAuthManager()

    try:
        mgr.authenticate("admin", "wrong", client_key="1.1.1.1")
    except Exception:
        pass
    try:
        mgr.authenticate("admin", "wrong", client_key="1.1.1.1")
        assert False, "expected rate limit for same IP"
    except Exception as e:
        assert getattr(e, "status_code", None) == 429

    session = mgr.authenticate("admin", "secret123", client_key="2.2.2.2")
    assert session.username == "admin"


# -------------------------
# C. Input validation
# -------------------------

def test_query_rejects_empty_missing_and_oversized_questions(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path)
    main_mod.get_service = lambda: _FakeService(_fake_query_response())
    client = TestClient(main_mod.app)

    assert client.post("/query", json={"mode": "extractive"}).status_code == 422
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={"question": "   "}).status_code == 400
    assert client.post("/query", json={"question": "a" * 2001}).status_code == 422


def test_query_rejects_invalid_mode_retrieval_and_parameters(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path)
    main_mod.get_service = lambda: _FakeService(_fake_query_response())
    client = TestClient(main_mod.app)

    assert client.post("/query", json={"question": "ok", "mode": "magic"}).status_code == 422
    assert client.post("/query", json={"question": "ok", "retrieval_mode": "bm99"}).status_code == 422
    assert client.post("/query", json={"question": "ok", "top_k": 0}).status_code == 422
    assert client.post("/query", json={"question": "ok", "top_k": 21}).status_code == 422
    assert client.post("/query", json={"question": "ok", "session_id": "s" * 129}).status_code == 422


def test_feedback_rejects_invalid_fields_and_oversized_values(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path)
    client = TestClient(main_mod.app)

    assert client.post("/feedback", json={"sentiment": "sideways"}).status_code == 422
    assert client.post("/feedback", json={"sentiment": "up", "report_type": "bad"}).status_code == 422
    assert client.post("/feedback", json={"sentiment": "up", "comment": "c" * 2001}).status_code == 422
    assert client.post("/feedback", json={"request_id": "r" * 129, "sentiment": "up"}).status_code == 422


def test_malformed_json_returns_422(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path)
    client = TestClient(main_mod.app)

    resp = client.post("/feedback", data="{bad json", headers={"Content-Type": "application/json"})
    assert resp.status_code == 422


# -------------------------
# D. Observability redaction
# -------------------------

def test_sqlite_save_trace_redacts_secrets_before_persistence(tmp_path):
    db = tmp_path / "traces.db"
    store = SQLiteTraceStore(db)
    secret = "sk-SECRET123456789012345"
    store.save_trace({
        "request_id": "r-secret",
        "question": f"what about {secret}?",
        "status": "answered",
        "abstained": False,
        "timestamp": "2099-01-01T00:00:00Z",
        "debug": {"authorization": f"Bearer {secret}", "nested": {"api_key": secret}},
    })

    got = store.get_trace("r-secret")
    raw = db.read_bytes()
    assert got is not None
    assert secret not in json.dumps(got)
    assert got["debug"]["authorization"] == "[REDACTED]"
    assert got["debug"]["nested"]["api_key"] == "[REDACTED]"
    assert secret.encode() not in raw


def test_sqlite_save_feedback_redacts_secrets_before_persistence(tmp_path):
    db = tmp_path / "traces.db"
    store = SQLiteTraceStore(db)
    secret = "Bearer topsecret-token-value"
    store.save_feedback({
        "request_id": "r1",
        "sentiment": "down",
        "comment": f"contains {secret} and admin@example.com",
        "report_type": "other",
        "metadata": {"password": "hunter2"},
    })

    items = store.list_feedback(limit=10)
    raw = db.read_bytes()
    assert len(items) == 1
    assert secret not in json.dumps(items[0])
    assert "admin@example.com" not in json.dumps(items[0])
    assert items[0]["metadata"]["password"] == "[REDACTED]"
    assert b"topsecret-token-value" not in raw


def test_api_query_persists_redacted_trace(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path)
    secret = "sk-TRACESECRET987654321"
    question = f"Tell me about {secret}"
    main_mod.get_service = lambda: _FakeService(_fake_query_response(question=question, secret=secret))
    client = TestClient(main_mod.app)

    resp = client.post("/query", json={"question": question})
    assert resp.status_code == 200
    request_id = resp.json()["request_id"]

    conn = sqlite3.connect(str(tmp_path / "traces.db"))
    row = conn.execute("SELECT payload_json FROM traces WHERE request_id = ?", (request_id,)).fetchone()
    conn.close()
    assert row is not None
    payload = row[0]
    assert secret not in payload
    stored = json.loads(payload)
    assert secret not in json.dumps(stored)


def test_api_feedback_persists_redacted_feedback(monkeypatch, tmp_path):
    main_mod = _load_app(monkeypatch, tmp_path)
    secret = "sk-FEEDBACKSECRET12345"
    client = TestClient(main_mod.app)

    resp = client.post("/feedback", json={
        "request_id": "r1",
        "sentiment": "down",
        "comment": f"problem with {secret}",
        "report_type": "other",
    })
    assert resp.status_code == 200

    conn = sqlite3.connect(str(tmp_path / "traces.db"))
    row = conn.execute("SELECT payload_json FROM feedback ORDER BY id DESC LIMIT 1").fetchone()
    conn.close()
    assert row is not None
    assert secret not in row[0]
    stored = json.loads(row[0])
    assert secret not in json.dumps(stored)


def test_d1_adapter_redacts_payload_before_transmission(monkeypatch):
    secret = "sk-D1SECRET987654321"
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b'{"status":"ok","request_id":"r1"}'

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = request.data.decode("utf-8")
        captured["auth"] = request.get_header("Authorization")
        return FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    store = CloudflareD1TraceStore("https://worker.example", "worker-secret")

    store.save_trace({
        "request_id": "r1",
        "question": f"contains {secret}",
        "debug": {"api_key": secret, "nested": {"token": secret}},
    })

    assert captured["url"] == "https://worker.example/traces"
    assert secret not in captured["body"]
    sent = json.loads(captured["body"])
    assert sent["debug"]["api_key"] == "[REDACTED]"
    assert sent["debug"]["nested"]["token"] == "[REDACTED]"
