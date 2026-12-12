import os
from fastapi.testclient import TestClient

from src.rag_app.auth import AdminAuthManager, hash_password
from src.rag_app.rate_limit import InMemoryRateLimiter, RateLimitRule, client_ip
from src.rag_app.redaction import redact_text, redact_value


def test_cookie_defaults_secure_in_production_env(monkeypatch):
    monkeypatch.setenv('RENDER', 'true')
    monkeypatch.delenv('ADMIN_COOKIE_SECURE', raising=False)
    monkeypatch.setenv('ADMIN_SESSION_COOKIE', 'satcom_admin_session')
    monkeypatch.setenv('ADMIN_SESSION_TTL_SECONDS', '3600')
    mgr = AdminAuthManager()
    # simulate
    settings = mgr._cookie_settings()
    assert settings['secure'] is True
    assert settings['httponly'] is True
    assert settings['samesite'] == 'lax'


def test_cookie_defaults_insecure_for_local_dev(monkeypatch):
    for k in ['RENDER','RENDER_SERVICE_ID','K_SERVICE','FLY_APP_NAME','ADMIN_COOKIE_SECURE']:
        monkeypatch.delenv(k, raising=False)
    mgr = AdminAuthManager()
    settings = mgr._cookie_settings()
    assert settings['secure'] is False


def test_csrf_rejects_cookie_auth_unsafe_request_without_origin(monkeypatch):
    monkeypatch.setenv('ADMIN_USERNAME', 'admin')
    monkeypatch.setenv('ADMIN_PASSWORD_HASH', hash_password('secret123'))
    monkeypatch.setenv('ADMIN_SESSION_COOKIE', 'satcom_admin_session')
    monkeypatch.delenv('RAG_CORS_ORIGINS', raising=False)
    mgr = AdminAuthManager()
    session = mgr.authenticate('admin', 'secret123', client_key='test')

    from fastapi import FastAPI, Request
    app = FastAPI()
    @app.post('/protected')
    def protected(request: Request):
        mgr.require_admin(request)
        return {'ok': True}

    client = TestClient(app)
    client.cookies.set(mgr.cookie_name, session.token)
    # cookie present but no origin/referer => reject
    r = client.post('/protected')
    assert r.status_code == 403, r.text


def test_csrf_allows_cookie_auth_with_allowed_origin(monkeypatch):
    monkeypatch.setenv('ADMIN_USERNAME', 'admin')
    monkeypatch.setenv('ADMIN_PASSWORD_HASH', hash_password('secret123'))
    monkeypatch.setenv('ADMIN_SESSION_COOKIE', 'satcom_admin_session')
    monkeypatch.setenv('RAG_CORS_ORIGINS', 'https://app.example.com')
    mgr = AdminAuthManager()
    session = mgr.authenticate('admin', 'secret123', client_key='test2')

    from fastapi import FastAPI, Request
    app = FastAPI()
    @app.post('/protected')
    def protected(request: Request):
        mgr.require_admin(request)
        return {'ok': True}

    client = TestClient(app)
    client.cookies.set(mgr.cookie_name, session.token)
    r = client.post('/protected', headers={'Origin': 'https://app.example.com'})
    assert r.status_code == 200, r.text


def test_client_ip_ignores_xff_by_default(monkeypatch):
    monkeypatch.delenv('RAG_TRUST_PROXY_HEADERS', raising=False)
    from starlette.requests import Request
    scope = {
        'type':'http','method':'GET','path':'/','headers':[(b'x-forwarded-for', b'1.2.3.4')],
        'client':('9.9.9.9',1234),'scheme':'http','server':('test',80),'query_string':b''
    }
    req = Request(scope)
    assert client_ip(req) == '9.9.9.9'


def test_client_ip_uses_xff_when_trusted(monkeypatch):
    monkeypatch.setenv('RAG_TRUST_PROXY_HEADERS', 'true')
    from starlette.requests import Request
    scope = {
        'type':'http','method':'GET','path':'/','headers':[(b'x-forwarded-for', b'1.2.3.4, 5.6.7.8')],
        'client':('9.9.9.9',1234),'scheme':'http','server':('test',80),'query_string':b''
    }
    req = Request(scope)
    assert client_ip(req) == '1.2.3.4'


def test_redaction_masks_session_cookie_and_bearer():
    text = 'Cookie: satcom_admin_session=abc123; other=x; Authorization: Bearer secret-token-value'
    red = redact_text(text)
    assert 'abc123' not in red
    assert 'secret-token-value' not in red
    assert '[REDACTED]' in red


def test_rate_limiter_prunes_stale_keys():
    rl = InMemoryRateLimiter()
    rule = RateLimitRule(name='t', limit=2, window_seconds=1)
    rl.check('a', rule)
    rl.check('b', rule)
    # force stale
    rl._events['old'] = [0.0]
    rl._last_prune = 0
    # trigger prune
    rl.check('c', rule)
    assert 'old' not in rl._events

def test_login_rate_limit_blocks_then_resets(monkeypatch, tmp_path):
    monkeypatch.setenv('ADMIN_USERNAME', 'admin')
    monkeypatch.setenv('ADMIN_PASSWORD_HASH', hash_password('secret123'))
    monkeypatch.setenv('ADMIN_LOGIN_RATE_WINDOW_SECONDS', '60')
    monkeypatch.setenv('ADMIN_LOGIN_RATE_LIMIT', '2')
    monkeypatch.setenv('ADMIN_SESSION_COOKIE', 'satcom_admin_session')
    monkeypatch.setenv('ADMIN_SESSIONS_PATH', str(tmp_path / 'sessions.json'))
    mgr = AdminAuthManager()
    # two failures
    for _ in range(2):
        try:
            mgr.authenticate('admin', 'wrong', client_key='1.2.3.4')
        except Exception:
            pass
    # third should be rate limited
    try:
        mgr.authenticate('admin', 'wrong', client_key='1.2.3.4')
        assert False, 'expected rate limit'
    except Exception as e:
        assert getattr(e, 'status_code', None) == 429

    # successful login clears counter (use different manager state key? same key)
    # reset by new key to confirm isolation
    session = mgr.authenticate('admin', 'secret123', client_key='other')
    assert session.username == 'admin'


def test_query_rate_limit_daily(monkeypatch, tmp_path):
    # lightweight endpoint-level check using rate limiter directly
    rl = InMemoryRateLimiter()
    rule = RateLimitRule(name='query_ip_daily', limit=2, window_seconds=86400)
    rl.check('ip1', rule)
    rl.check('ip1', rule)
    try:
        rl.check('ip1', rule)
        assert False, 'expected 429'
    except Exception as e:
        assert getattr(e, 'status_code', None) == 429


def test_metrics_endpoint_has_no_recent_requests(monkeypatch, tmp_path):
    # ensure public metrics snapshot shape excludes recent
    import importlib, backend.main as main_mod
    monkeypatch.setenv("OBSERVABILITY_STORE_BACKEND", "sqlite")
    monkeypatch.setenv("OBSERVABILITY_SQLITE_PATH", str(tmp_path / "traces.db"))
    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "secret123")
    monkeypatch.setenv("QUERY_RATE_LIMIT_PER_MINUTE", "100")
    monkeypatch.setenv("QUERY_RATE_LIMIT_BURST", "100")
    importlib.reload(main_mod)
    client = TestClient(main_mod.app)
    r = client.get('/metrics')
    assert r.status_code == 200
    assert 'recent' not in r.json()

import asyncio
import json
import importlib


def _make_test_app(monkeypatch, tmp_path, max_body=128):
    monkeypatch.setenv("OBSERVABILITY_STORE_BACKEND", "sqlite")
    monkeypatch.setenv("OBSERVABILITY_SQLITE_PATH", str(tmp_path / "traces.db"))
    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "secret123")
    monkeypatch.setenv("QUERY_RATE_LIMIT_PER_MINUTE", "100")
    monkeypatch.setenv("QUERY_RATE_LIMIT_BURST", "100")
    monkeypatch.setenv("QUERY_DAILY_LIMIT_PER_IP", "100")
    monkeypatch.setenv("RAG_MAX_REQUEST_BYTES", str(max_body))
    monkeypatch.setenv("RAG_CORS_ORIGINS", "https://app.example.com")
    import backend.main as main_mod
    importlib.reload(main_mod)
    return main_mod


def test_body_limit_rejects_missing_content_length_oversized(monkeypatch, tmp_path):
    main_mod = _make_test_app(monkeypatch, tmp_path, max_body=64)
    app = main_mod.app
    body = b'{"request_id":"r","sentiment":"up","comment":"' + b"a" * 200 + b'"}'
    sent = {"done": False}

    async def receive():
        if not sent["done"]:
            sent["done"] = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    messages = []
    async def send(msg):
        messages.append(msg)

    scope = {
        "type": "http", "http_version": "1.1", "method": "POST", "path": "/feedback",
        "raw_path": b"/feedback", "scheme": "http", "query_string": b"",
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345), "server": ("testserver", 80),
    }
    asyncio.run(app(scope, receive, send))
    start = next(m for m in messages if m["type"] == "http.response.start")
    assert start["status"] == 413


def test_body_limit_rejects_chunked_oversized(monkeypatch, tmp_path):
    main_mod = _make_test_app(monkeypatch, tmp_path, max_body=32)
    app = main_mod.app
    chunks = [b'{"request_id":"r","sentiment":"up","comment":"', b"a" * 40, b'"}']
    idx = {"i": 0}

    async def receive():
        i = idx["i"]; idx["i"] += 1
        if i < len(chunks):
            return {"type": "http.request", "body": chunks[i], "more_body": i < len(chunks)-1}
        return {"type": "http.disconnect"}

    messages = []
    async def send(msg):
        messages.append(msg)

    scope = {
        "type": "http", "http_version": "1.1", "method": "POST", "path": "/feedback",
        "raw_path": b"/feedback", "scheme": "http", "query_string": b"",
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345), "server": ("testserver", 80),
    }
    asyncio.run(app(scope, receive, send))
    start = next(m for m in messages if m["type"] == "http.response.start")
    assert start["status"] == 413


def test_body_limit_allows_valid_small_request(monkeypatch, tmp_path):
    main_mod = _make_test_app(monkeypatch, tmp_path, max_body=4096)
    client = TestClient(main_mod.app)
    r = client.post("/feedback", json={"request_id": "r1", "sentiment": "up", "comment": "ok"})
    assert r.status_code == 200


def test_csrf_referer_lookalike_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv('ADMIN_USERNAME', 'admin')
    monkeypatch.setenv('ADMIN_PASSWORD_HASH', hash_password('secret123'))
    monkeypatch.setenv('ADMIN_SESSION_COOKIE', 'satcom_admin_session')
    monkeypatch.setenv('RAG_CORS_ORIGINS', 'https://app.example.com')
    monkeypatch.setenv('ADMIN_SESSIONS_PATH', str(tmp_path / 's.json'))
    mgr = AdminAuthManager()
    session = mgr.authenticate('admin', 'secret123', client_key='test')
    from fastapi import FastAPI, Request
    app = FastAPI()
    @app.post('/protected')
    def protected(request: Request):
        mgr.require_admin(request)
        return {'ok': True}
    client = TestClient(app)
    client.cookies.set(mgr.cookie_name, session.token)
    r = client.post('/protected', headers={'Referer': 'https://app.example.com.evil.com/attack'})
    assert r.status_code == 403


def test_csrf_referer_exact_origin_with_path_allowed(monkeypatch, tmp_path):
    monkeypatch.setenv('ADMIN_USERNAME', 'admin')
    monkeypatch.setenv('ADMIN_PASSWORD_HASH', hash_password('secret123'))
    monkeypatch.setenv('ADMIN_SESSION_COOKIE', 'satcom_admin_session')
    monkeypatch.setenv('RAG_CORS_ORIGINS', 'https://app.example.com')
    monkeypatch.setenv('ADMIN_SESSIONS_PATH', str(tmp_path / 's2.json'))
    mgr = AdminAuthManager()
    session = mgr.authenticate('admin', 'secret123', client_key='test')
    from fastapi import FastAPI, Request
    app = FastAPI()
    @app.post('/protected')
    def protected(request: Request):
        mgr.require_admin(request)
        return {'ok': True}
    client = TestClient(app)
    client.cookies.set(mgr.cookie_name, session.token)
    r = client.post('/protected', headers={'Referer': 'https://app.example.com/admin/page?q=1'})
    assert r.status_code == 200


def test_csrf_rejects_bad_scheme_port_malformed_referer(monkeypatch, tmp_path):
    monkeypatch.setenv('ADMIN_USERNAME', 'admin')
    monkeypatch.setenv('ADMIN_PASSWORD_HASH', hash_password('secret123'))
    monkeypatch.setenv('ADMIN_SESSION_COOKIE', 'satcom_admin_session')
    monkeypatch.setenv('RAG_CORS_ORIGINS', 'https://app.example.com')
    monkeypatch.setenv('ADMIN_SESSIONS_PATH', str(tmp_path / 's3.json'))
    mgr = AdminAuthManager()
    session = mgr.authenticate('admin', 'secret123', client_key='test')
    from fastapi import FastAPI, Request
    app = FastAPI()
    @app.post('/protected')
    def protected(request: Request):
        mgr.require_admin(request)
        return {'ok': True}
    client = TestClient(app)
    client.cookies.set(mgr.cookie_name, session.token)
    assert client.post('/protected', headers={'Origin': 'http://app.example.com'}).status_code == 403
    assert client.post('/protected', headers={'Origin': 'https://app.example.com:8443'}).status_code == 403
    assert client.post('/protected', headers={'Referer': 'not a url'}).status_code == 403


def test_csrf_bearer_auth_exempt(monkeypatch, tmp_path):
    monkeypatch.setenv('ADMIN_USERNAME', 'admin')
    monkeypatch.setenv('ADMIN_PASSWORD_HASH', hash_password('secret123'))
    monkeypatch.setenv('ADMIN_SESSION_COOKIE', 'satcom_admin_session')
    monkeypatch.setenv('RAG_CORS_ORIGINS', 'https://app.example.com')
    monkeypatch.setenv('ADMIN_SESSIONS_PATH', str(tmp_path / 's4.json'))
    mgr = AdminAuthManager()
    session = mgr.authenticate('admin', 'secret123', client_key='test')
    from fastapi import FastAPI, Request
    app = FastAPI()
    @app.post('/protected')
    def protected(request: Request):
        mgr.require_admin(request)
        return {'ok': True}
    client = TestClient(app)
    r = client.post('/protected', headers={'Authorization': f'Bearer {session.token}'})
    assert r.status_code == 200


def test_redaction_env_style_secrets(monkeypatch):
    assert 'abc123' not in redact_text('OPENAI_API_KEY=abc123')
    assert 'abc123' not in redact_text('MY_SECRET=abc123')
    assert 'abc123' not in redact_text('AWS_SECRET_ACCESS_KEY=abc123')
    assert 'abc123' not in redact_text('DB_PASSWORD=abc123')
    assert 'abc123' not in redact_text('SOME_TOKEN=abc123')
    assert 'abc123' not in redact_text('PRIVATE_KEY=abc123')
    # multiline
    text = "OPENAI_API_KEY=abc123\nMY_SECRET=topsecret\nPLAIN=ok"
    red = redact_text(text)
    assert 'abc123' not in red
    assert 'topsecret' not in red
    assert 'PLAIN=ok' in red
    # dict redaction
    d = redact_value({'OPENAI_API_KEY': 'abc123', 'nested': {'MY_SECRET': 'x'}})
    assert d['OPENAI_API_KEY'] == '[REDACTED]'
    assert d['nested']['MY_SECRET'] == '[REDACTED]'



def test_admin_metrics_error_is_generic(monkeypatch, tmp_path):
    main_mod = _make_test_app(monkeypatch, tmp_path, max_body=4096)
    client = TestClient(main_mod.app)
    r = client.post('/admin/login', json={'username':'admin','password':'secret123'})
    assert r.status_code == 200
    # force store.metrics failure
    class BadStore:
        def metrics(self):
            raise RuntimeError('secret-internal-details')
        def list_traces(self, limit=50):
            return []
    main_mod._trace_store_cached = lambda: BadStore()
    main_mod._safe_trace_store = lambda: BadStore()
    r = client.get('/admin/metrics')
    assert r.status_code == 503
    assert r.json()['detail'] == 'Persistent metrics unavailable.'
    assert 'RuntimeError' not in r.text
    assert 'secret-internal-details' not in r.text

def test_body_limit_rejects_misleading_small_content_length(monkeypatch, tmp_path):
    main_mod = _make_test_app(monkeypatch, tmp_path, max_body=32)
    app = main_mod.app
    body = b'{"request_id":"r","sentiment":"up","comment":"' + b"a" * 200 + b'"}'
    sent = {"done": False}
    async def receive():
        if not sent["done"]:
            sent["done"] = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}
    messages = []
    async def send(msg):
        messages.append(msg)
    scope = {
        "type": "http", "http_version": "1.1", "method": "POST", "path": "/feedback",
        "raw_path": b"/feedback", "scheme": "http", "query_string": b"",
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json"), (b"content-length", b"10")],
        "client": ("127.0.0.1", 12345), "server": ("testserver", 80),
    }
    asyncio.run(app(scope, receive, send))
    start = next(m for m in messages if m["type"] == "http.response.start")
    assert start["status"] == 413


def test_body_limit_allows_exact_limit(monkeypatch, tmp_path):
    main_mod = _make_test_app(monkeypatch, tmp_path, max_body=10)
    app = main_mod.app
    body = b'1234567890'  # exactly 10
    sent = {"done": False}
    async def receive():
        if not sent["done"]:
            sent["done"] = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}
    messages = []
    async def send(msg):
        messages.append(msg)
    scope = {
        "type": "http", "http_version": "1.1", "method": "POST", "path": "/feedback",
        "raw_path": b"/feedback", "scheme": "http", "query_string": b"",
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345), "server": ("testserver", 80),
    }
    asyncio.run(app(scope, receive, send))
    start = next(m for m in messages if m["type"] == "http.response.start")
    # not 413; may be 422/400 because not valid JSON feedback, but body was accepted by size guard
    assert start["status"] != 413

def test_public_dashboard_exposes_only_aggregate_metrics(monkeypatch, tmp_path):
    main_mod = _make_test_app(monkeypatch, tmp_path, max_body=4096)
    client = TestClient(main_mod.app)
    r = client.get('/dashboard')
    assert r.status_code == 200
    body = r.text.lower()
    # aggregate metrics present
    assert 'key live metrics' in body
    assert 'live operational metrics (aggregate)' in body
    # internal artifacts/paths must not be exposed
    for forbidden in [
        'evaluation/results', 'ci/report.json', 'chunking_experiment', 'm4 baseline',
        'm4_baseline', 'selection_rationale', 'offline ci evaluation', 'experiment history',
        'experiments/results', 'docs/exp-',
    ]:
        assert forbidden not in body, forbidden
