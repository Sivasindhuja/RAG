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
