from __future__ import annotations

import re
from typing import Any

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?\d[\d\s().-]{7,}\d)\b")
BEARER_RE = re.compile(r"\bBearer\s+(?!Bearer\s)[A-Za-z0-9\-._~+/]{6,}=*\b", re.IGNORECASE)
API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,}|xox[baprs]-[A-Za-z0-9\-]{10,}|ghp_[A-Za-z0-9]{20,}|ya29\.[A-Za-z0-9\-_]+)\b")
# Match env/config style secrets (e.g. OPENAI_API_KEY=..., MY_SECRET=..., DB_PASSWORD=...)
# and common auth fields. Keeps value redacted while preserving key name.
KV_SECRET_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API[_-]?KEY|ACCESS[_-]?KEY|PRIVATE[_-]?KEY|SECRET|TOKEN|PASSWORD|PASSWD|AUTHORIZATION|COOKIE|SESSION|CREDENTIAL)[A-Z0-9_]*)\b\s*[:=]\s*([^\s,;\"']+)"
)
COOKIE_RE = re.compile(r"(?i)\b(set-cookie|cookie)\b\s*:\s*([^\n\r]+)")
SESSION_RE = re.compile(r"(?i)\b(satcom_admin_session|__session|sessionid)\s*=\s*([^;\s,]+)")
LONG_HEX_RE = re.compile(r"\b[a-fA-F0-9]{32,}\b")

REPLACEMENTS = [
    (EMAIL_RE, "[REDACTED_EMAIL]"),
    (BEARER_RE, "Bearer [REDACTED_TOKEN]"),
    (API_KEY_RE, "[REDACTED_SECRET]"),
    (COOKIE_RE, lambda m: f"{m.group(1)}: [REDACTED]"),
    (SESSION_RE, lambda m: f"{m.group(1)}=[REDACTED]"),
    (KV_SECRET_RE, lambda m: f"{m.group(1)}=[REDACTED]"),
    (PHONE_RE, "[REDACTED_PHONE]"),
    (LONG_HEX_RE, "[REDACTED_HEX]"),
]


def redact_text(value: str) -> str:
    if not value:
        return value
    out = value
    for pattern, repl in REPLACEMENTS:
        out = pattern.sub(repl, out)
    return out


def redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [redact_value(v) for v in value]
    if isinstance(value, tuple):
        return [redact_value(v) for v in value]
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for k, v in value.items():
            key = str(k)
            if any(s in key.lower() for s in ("api_key", "apikey", "authorization", "password", "secret", "token", "cookie")):
                redacted[key] = "[REDACTED]"
            else:
                redacted[key] = redact_value(v)
        return redacted
    return value
