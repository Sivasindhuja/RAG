from __future__ import annotations

import importlib
import os

from fastapi.testclient import TestClient


def _load_app(monkeypatch, tmp_path):
    monkeypatch.setenv("OBSERVABILITY_STORE_BACKEND", "sqlite")
    monkeypatch.setenv("OBSERVABILITY_SQLITE_PATH", str(tmp_path / "traces.db"))
    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "secret123")
    monkeypatch.setenv("QUERY_RATE_LIMIT_PER_MINUTE", "100")
    monkeypatch.setenv("QUERY_RATE_LIMIT_BURST", "100")
    # Reload module to pick up env for store cache.
    import backend.main as main_mod
    importlib.reload(main_mod)
    return main_mod.app


def test_healthz_and_public_metrics(monkeypatch, tmp_path):
    app = _load_app(monkeypatch, tmp_path)
    client = TestClient(app)
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    assert "totals" in body
    assert "recent" not in body


def test_admin_login_and_protected_traces(monkeypatch, tmp_path):
    app = _load_app(monkeypatch, tmp_path)
    client = TestClient(app)
    r = client.get("/admin/traces")
    assert r.status_code == 401
    r = client.post("/admin/login", json={"username": "admin", "password": "secret123"})
    assert r.status_code == 200
    # cookie is set
    r = client.get("/admin/traces")
    assert r.status_code == 200
    assert "items" in r.json()
    # Cookie-authenticated unsafe request requires a trusted Origin/Referer.
    r = client.post("/admin/logout", headers={"Origin": "http://testserver"})
    assert r.status_code == 200


def test_feedback_endpoint(monkeypatch, tmp_path):
    app = _load_app(monkeypatch, tmp_path)
    client = TestClient(app)
    r = client.post("/feedback", json={"request_id": "r1", "sentiment": "up", "comment": "ok"})
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
