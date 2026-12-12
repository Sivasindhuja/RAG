from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from fastapi import HTTPException, Request


@dataclass
class RateLimitRule:
    name: str
    limit: int
    window_seconds: int


class InMemoryRateLimiter:
    def __init__(self) -> None:
        self._events: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self._last_prune = 0.0

    def _prune_locked(self, now: float, max_window: int) -> None:
        # Bound memory growth from stale keys.
        if now - self._last_prune < 60 and len(self._events) < 5000:
            return
        stale_before = now - max(max_window, 3600)
        for k, arr in list(self._events.items()):
            if not arr or arr[-1] < stale_before:
                self._events.pop(k, None)
        self._last_prune = now

    def check(self, key: str, rule: RateLimitRule) -> None:
        now = time.time()
        with self._lock:
            self._prune_locked(now, rule.window_seconds)
            arr = [t for t in self._events.get(key, []) if now - t < rule.window_seconds]
            if len(arr) >= rule.limit:
                # store pruned list only; do not append rejected event
                if arr:
                    self._events[key] = arr
                else:
                    self._events.pop(key, None)
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded for {rule.name}. Please retry later.",
                )
            arr.append(now)
            self._events[key] = arr


class ConcurrencyLimiter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0

    def try_acquire(self, limit: int, name: str) -> None:
        if limit <= 0:
            return
        with self._lock:
            if self._active >= limit:
                raise HTTPException(status_code=429, detail=f"Too many concurrent {name} requests. Please retry.")
            self._active += 1

    def release(self, limit: int) -> None:
        if limit <= 0:
            return
        with self._lock:
            self._active = max(0, self._active - 1)


rate_limiter = InMemoryRateLimiter()
concurrency_limiter = ConcurrencyLimiter()


def client_ip(request: Request) -> str:
    """Best-effort client identifier for rate limiting.

    X-Forwarded-For is trusted only when RAG_TRUST_PROXY_HEADERS=true.
    This avoids trivial spoofing when the app is directly exposed.
    """
    import os
    trust_proxy = (os.getenv("RAG_TRUST_PROXY_HEADERS") or "false").strip().lower() == "true"
    if trust_proxy:
        fwd = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        if fwd:
            return fwd[:128]
    real_ip = (request.headers.get("x-real-ip") or "").strip() if trust_proxy else ""
    if real_ip:
        return real_ip[:128]
    if request.client and request.client.host:
        return str(request.client.host)[:128]
    return "unknown"