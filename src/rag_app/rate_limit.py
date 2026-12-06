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

    def check(self, key: str, rule: RateLimitRule) -> None:
        now = time.time()
        with self._lock:
            arr = [t for t in self._events.get(key, []) if now - t < rule.window_seconds]
            if len(arr) >= rule.limit:
                self._events[key] = arr
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded for {rule.name}. Please retry later.",
                )
            arr.append(now)
            self._events[key] = arr


rate_limiter = InMemoryRateLimiter()


def client_ip(request: Request) -> str:
    # Trust X-Forwarded-For only as a best-effort identifier; deployment should
    # place trusted proxy configuration in front.
    fwd = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    if fwd:
        return fwd
    if request.client and request.client.host:
        return request.client.host
    return "unknown"