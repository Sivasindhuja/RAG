from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import threading
from pathlib import Path
import time
from dataclasses import dataclass
from typing import Dict, Optional

from fastapi import HTTPException, Request, Response


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64d(raw: str) -> bytes:
    pad = "=" * (-len(raw) % 4)
    return base64.urlsafe_b64decode(raw + pad)


def hash_password(password: str, *, iterations: int = 200_000) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${_b64e(salt)}${_b64e(dk)}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, it_s, salt_s, hash_s = encoded.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(it_s)
        salt = _b64d(salt_s)
        expected = _b64d(hash_s)
        got = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(got, expected)
    except Exception:
        return False


@dataclass
class AdminSession:
    token: str
    username: str
    created_at: float
    expires_at: float


class AdminAuthManager:
    def __init__(self) -> None:
        self._sessions: Dict[str, AdminSession] = {}
        self._lock = threading.Lock()
        self.cookie_name = os.getenv("ADMIN_SESSION_COOKIE", "satcom_admin_session")
        self.ttl_s = int(os.getenv("ADMIN_SESSION_TTL_SECONDS", str(8 * 3600)))
        # Rate limiting for login attempts (in-memory; per-process).
        self._login_failures: Dict[str, list[float]] = {}
        self._persist_path = Path(os.getenv("ADMIN_SESSIONS_PATH") or "data/observability/admin_sessions.json")
        self._load_sessions()

    @property
    def enabled(self) -> bool:
        return bool((os.getenv("ADMIN_USERNAME") or "").strip())

    def _configured_username(self) -> str:
        return (os.getenv("ADMIN_USERNAME") or "admin").strip()

    def _configured_password_hash(self) -> Optional[str]:
        pw_hash = (os.getenv("ADMIN_PASSWORD_HASH") or "").strip()
        if pw_hash:
            return pw_hash
        plain = os.getenv("ADMIN_PASSWORD") or ""
        if plain:
            # Convenience for local dev only; deployment should provide a hash.
            return hash_password(plain)
        return None

    def _prune_login_failures_locked(self, now: float, window: int) -> None:
        if len(self._login_failures) < 1000:
            return
        stale_before = now - max(window, 3600)
        for k, arr in list(self._login_failures.items()):
            if not arr or arr[-1] < stale_before:
                self._login_failures.pop(k, None)

    def _check_login_rate(self, key: str) -> None:
        window = int(os.getenv("ADMIN_LOGIN_RATE_WINDOW_SECONDS", "300"))
        limit = int(os.getenv("ADMIN_LOGIN_RATE_LIMIT", "10"))
        now = time.time()
        with self._lock:
            self._prune_login_failures_locked(now, window)
            arr = [t for t in self._login_failures.get(key, []) if now - t < window]
            if len(arr) >= limit:
                self._login_failures[key] = arr
                raise HTTPException(status_code=429, detail="Too many login attempts. Try again later.")
            self._login_failures[key] = arr

    def _record_login_failure(self, key: str) -> None:
        now = time.time()
        with self._lock:
            arr = self._login_failures.setdefault(key, [])
            arr.append(now)
            # hard cap per key
            if len(arr) > 100:
                del arr[:-100]

    def _clear_login_failures(self, key: str) -> None:
        with self._lock:
            self._login_failures.pop(key, None)

    def _load_sessions(self) -> None:
        try:
            if self._persist_path.exists():
                import json
                data = json.loads(self._persist_path.read_text(encoding="utf-8"))
                now = time.time()
                for t, v in (data or {}).items():
                    if v.get("expires_at", 0) > now:
                        self._sessions[t] = AdminSession(token=t, username=v.get("username","admin"), created_at=v.get("created_at",now), expires_at=v.get("expires_at",now))
        except Exception:
            self._sessions = {}

    def _save_sessions(self) -> None:
        try:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            import json
            data = {t: {"username": s.username, "created_at": s.created_at, "expires_at": s.expires_at} for t, s in self._sessions.items() if s.expires_at > time.time()}
            tmp = self._persist_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(data), encoding='utf-8')
            tmp.replace(self._persist_path)
        except Exception:
            pass

    def authenticate(self, username: str, password: str, client_key: str = "unknown") -> AdminSession:
        self._check_login_rate(client_key)
        expected_user = self._configured_username()
        expected_hash = self._configured_password_hash()
        if not expected_hash:
            raise HTTPException(status_code=503, detail="Admin authentication is not configured.")
        if not hmac.compare_digest(username.strip(), expected_user) or not verify_password(password, expected_hash):
            self._record_login_failure(client_key)
            raise HTTPException(status_code=401, detail="Invalid credentials.")
        # Reset failed-attempt counter after successful authentication.
        self._clear_login_failures(client_key)
        token = secrets.token_urlsafe(32)
        now = time.time()
        session = AdminSession(token=token, username=expected_user, created_at=now, expires_at=now + self.ttl_s)
        with self._lock:
            self._sessions[token] = session
            self._save_sessions()
        return session

    def get_session(self, request: Request) -> Optional[AdminSession]:
        token = request.cookies.get(self.cookie_name)
        if not token:
            auth = request.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                token = auth.split(" ", 1)[1].strip()
        if not token:
            return None
        with self._lock:
            session = self._sessions.get(token)
            if not session:
                return None
            if session.expires_at < time.time():
                self._sessions.pop(token, None)
                return None
            return session

    @staticmethod
    def _normalize_origin(value: str) -> str | None:
        # Normalize an origin/URL to scheme://host[:port] for exact comparison.
        from urllib.parse import urlsplit
        try:
            parts = urlsplit(value.strip())
        except Exception:
            return None
        scheme = (parts.scheme or "").lower()
        hostname = (parts.hostname or "").lower()
        if scheme not in {"http", "https"} or not hostname:
            return None
        if parts.username or parts.password:
            return None
        try:
            port = parts.port
        except ValueError:
            return None
        if (scheme == "http" and port in (None, 80)) or (scheme == "https" and port in (None, 443)):
            return f"{scheme}://{hostname}"
        if port is None:
            return f"{scheme}://{hostname}"
        return f"{scheme}://{hostname}:{port}"

    def _allowed_origins(self, request: Request) -> set[str]:
        allowed: set[str] = set()
        cors = os.getenv("RAG_CORS_ORIGINS", "")
        configured = [item.strip() for item in cors.split(",") if item.strip()]
        for item in configured:
            if item == "*":
                continue
            norm = self._normalize_origin(item)
            if norm:
                allowed.add(norm)
        # Only trust Host-derived origin as a local/dev fallback when no explicit
        # CORS origins are configured. Do not blindly trust Host in configured envs.
        if not configured:
            host = (request.headers.get("host") or "").strip()
            if host:
                for scheme in ("http", "https"):
                    norm = self._normalize_origin(f"{scheme}://{host}")
                    if norm:
                        allowed.add(norm)
        return allowed

    def _origin_from_referer(self, referer: str) -> str | None:
        return self._normalize_origin(referer)

    def _csrf_check(self, request: Request) -> None:
        # CSRF mitigation for cookie-authenticated unsafe requests.
        # If using Bearer header auth, CSRF is not applicable.
        auth = request.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            return
        if request.method.upper() in {"GET", "HEAD", "OPTIONS"}:
            return
        has_session_cookie = bool(request.cookies.get(self.cookie_name))
        origin = (request.headers.get("origin") or "").strip()
        referer = (request.headers.get("referer") or "").strip()
        # No cookie => no browser-cookie CSRF risk for this auth mechanism.
        if not has_session_cookie:
            return
        # Cookie-authenticated unsafe request: require Origin/Referer and validate it.
        if not origin and not referer:
            raise HTTPException(status_code=403, detail="CSRF check failed (missing origin).")
        allowed = self._allowed_origins(request)
        if origin:
            norm_origin = self._normalize_origin(origin)
            if not norm_origin or norm_origin not in allowed:
                raise HTTPException(status_code=403, detail="CSRF check failed (origin).")
            return
        if referer:
            ref_origin = self._origin_from_referer(referer)
            if not ref_origin or ref_origin not in allowed:
                raise HTTPException(status_code=403, detail="CSRF check failed (referer).")

    def require_admin(self, request: Request) -> AdminSession:
        session = self.get_session(request)
        if not session:
            raise HTTPException(status_code=401, detail="Admin authentication required.")
        self._csrf_check(request)
        return session

    def _cookie_settings(self) -> dict:
        raw_secure = os.getenv("ADMIN_COOKIE_SECURE")
        if raw_secure is None or str(raw_secure).strip() == "":
            # Do not silently fall back to insecure cookies in apparent production.
            is_prod = bool(os.getenv("RENDER") or os.getenv("RENDER_SERVICE_ID") or os.getenv("K_SERVICE") or os.getenv("FLY_APP_NAME"))
            secure = True if is_prod else False
        else:
            secure = str(raw_secure).strip().lower() == "true"
        samesite = (os.getenv("ADMIN_COOKIE_SAMESITE") or "lax").strip().lower()
        if samesite not in {"lax", "strict", "none"}:
            samesite = "lax"
        if samesite == "none":
            secure = True
        return {"httponly": True, "secure": secure, "samesite": samesite, "path": "/"}

    def set_cookie(self, response: Response, session: AdminSession) -> None:
        settings = self._cookie_settings()
        response.set_cookie(
            self.cookie_name,
            session.token,
            max_age=self.ttl_s,
            **settings,
        )

    def clear_cookie(self, response: Response) -> None:
        settings = self._cookie_settings()
        response.delete_cookie(self.cookie_name, **settings)

    def logout(self, request: Request, response: Response) -> None:
        # Enforce CSRF for cookie-authenticated logout requests.
        self._csrf_check(request)
        token = request.cookies.get(self.cookie_name)
        if token:
            with self._lock:
                self._sessions.pop(token, None)
                self._save_sessions()
        self.clear_cookie(response)


auth_manager = AdminAuthManager()
