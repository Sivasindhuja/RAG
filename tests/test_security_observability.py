from __future__ import annotations

import os
import sqlite3

from fastapi.testclient import TestClient

from src.rag_app.auth import AdminAuthManager, hash_password, verify_password
from src.rag_app.rate_limit import InMemoryRateLimiter, RateLimitRule
from src.rag_app.redaction import redact_text, redact_value
from src.rag_app.trace_store import SQLiteTraceStore


def test_redaction_masks_common_secrets():
    text = "email a@b.com token=sk-12345678901234567890 bearer Bearer abc.def.ghi"
    redacted = redact_text(text)
    assert "a@b.com" not in redacted
    assert "sk-12345678901234567890" not in redacted
    assert "abc.def.ghi" not in redacted
    assert "[REDACTED_EMAIL]" in redacted


def test_redact_value_redacts_sensitive_keys():
    obj = {"api_key": "secret", "nested": {"authorization": "Bearer x", "ok": "hello a@b.com"}}
    red = redact_value(obj)
    assert red["api_key"] == "[REDACTED]"
    assert red["nested"]["authorization"] == "[REDACTED]"
    assert "[REDACTED_EMAIL]" in red["nested"]["ok"]


def test_sqlite_trace_store_round_trip_and_cleanup(tmp_path):
    db = tmp_path / "traces.db"
    store = SQLiteTraceStore(db)
    store.save_trace({"request_id": "r1", "question": "q", "status": "answered", "abstained": False, "timestamp": "2000-01-01T00:00:00Z"})
    store.save_trace({"request_id": "r2", "question": "q2", "status": "abstained", "abstained": True, "timestamp": "2099-01-01T00:00:00Z"})
    got = store.get_trace("r1")
    assert got and got["request_id"] == "r1"
    listed = store.list_traces(limit=10)
    assert {t["request_id"] for t in listed} == {"r1", "r2"}
    result = store.cleanup(retention_days=7)
    assert result["status"] == "ok"
    assert store.get_trace("r1") is None
    assert store.get_trace("r2") is not None


def test_password_hash_and_verify():
    encoded = hash_password("correct horse battery staple")
    assert verify_password("correct horse battery staple", encoded)
    assert not verify_password("wrong", encoded)


def test_rate_limiter_blocks_after_limit():
    rl = InMemoryRateLimiter()
    rule = RateLimitRule(name="test", limit=2, window_seconds=60)
    rl.check("k", rule)
    rl.check("k", rule)
    try:
        rl.check("k", rule)
        assert False, "expected rate limit"
    except Exception as e:
        assert "Rate limit" in str(e)


def test_admin_auth_manager_login_and_session(monkeypatch):
    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", hash_password("secret123"))
    mgr = AdminAuthManager()
    session = mgr.authenticate("admin", "secret123", client_key="test")
    assert session.username == "admin"
    assert session.token


def test_sqlite_cleanup_retains_feedback_longer_than_traces(tmp_path):
    from datetime import datetime, timedelta, timezone

    store = SQLiteTraceStore(tmp_path / "retention.db")
    now = datetime.now(timezone.utc)
    trace_old = (now - timedelta(days=8)).isoformat()
    feedback_old = (now - timedelta(days=31)).isoformat()
    feedback_recent = (now - timedelta(days=20)).isoformat()
    store.save_trace({"request_id": "trace-old", "timestamp": trace_old})
    store.save_feedback({"request_id": "feedback-old", "created_at": feedback_old})
    store.save_feedback({"request_id": "feedback-recent", "created_at": feedback_recent})

    result = store.cleanup(retention_days=7, feedback_retention_days=30)

    assert result["deleted_traces"] == 1
    assert result["deleted_feedback"] == 1
    assert store.get_trace("trace-old") is None
    assert {item["request_id"] for item in store.list_feedback()} == {"feedback-recent"}


def test_service_langfuse_follows_config_and_defaults_off(monkeypatch):
    from src.rag_app.config import AppConfig
    from src.rag_app.service import RAGService

    class FakeIndex:
        def count(self):
            return 1

    # default: off
    monkeypatch.delenv("LANGFUSE_ENABLED", raising=False)
    service = RAGService(config=AppConfig.from_env(), index=FakeIndex())
    assert service._langfuse.status()["enabled"] is False

    # explicit opt-in: service respects config (actual client still no-ops if creds invalid)
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "not-a-real-key")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "not-a-real-secret")
    service2 = RAGService(config=AppConfig.from_env(), index=FakeIndex())
    assert service2._langfuse.status()["enabled"] is True


def test_d1_trace_store_metrics_uses_authenticated_worker_endpoint(monkeypatch):
    import json
    import urllib.request

    from src.rag_app.trace_store import CloudflareD1TraceStore

    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps({"source": "cloudflare_d1", "totals": {"requests_total": 3}}).encode()

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["authorization"] = request.get_header("Authorization")
        captured["accept"] = request.get_header("Accept")
        captured["content_type"] = request.get_header("Content-type")
        captured["user_agent"] = request.get_header("User-agent")
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    store = CloudflareD1TraceStore("https://worker.example", "worker-secret", timeout_s=4)

    result = store.metrics()

    assert result["source"] == "cloudflare_d1"
    assert result["totals"]["requests_total"] == 3
    assert captured == {
        "url": "https://worker.example/metrics",
        "authorization": "Bearer worker-secret",
        "accept": "application/json",
        "content_type": "application/json",
        "user_agent": "satcom-rag-observability-client/1.0",
        "timeout": 4,
    }


def test_d1_trace_store_omits_authorization_when_no_token_configured(monkeypatch):
    import json
    import urllib.request

    from src.rag_app.trace_store import CloudflareD1TraceStore

    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps({"backend": "cloudflare_d1", "trace_count": 0, "feedback_count": 0, "last_cleanup": None}).encode()

    def fake_urlopen(request, timeout):
        captured["authorization"] = request.get_header("Authorization")
        captured["accept"] = request.get_header("Accept")
        captured["content_type"] = request.get_header("Content-type")
        captured["user_agent"] = request.get_header("User-agent")
        captured["url"] = request.full_url
        return FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    store = CloudflareD1TraceStore("https://worker.example", api_token=None)

    result = store.stats()

    assert result["backend"] == "cloudflare_d1"
    assert captured["authorization"] is None
    assert captured["accept"] == "application/json"
    assert captured["content_type"] == "application/json"
    assert captured["user_agent"] == "satcom-rag-observability-client/1.0"
    assert captured["url"] == "https://worker.example/stats"
