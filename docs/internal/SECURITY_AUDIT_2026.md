# Security Audit (2026) — SATCOM NGP RAG

Date: 2026-12-08  
Scope: current working tree (`C:\Users\sindh\Downloads\RAG_Weaviate_updated\RAG`)  
Mode: static code audit + targeted hardening + mocked/local automated tests. No deployment. No production credential changes. No admin-session invalidation.

## Scope reviewed
- Backend/API: `backend/main.py`, `src/rag_app/auth.py`, `src/rag_app/rate_limit.py`, `src/rag_app/redaction.py`, `src/rag_app/trace_store.py`, `src/rag_app/schemas.py`, `src/rag_app/service.py`, `src/rag_app/chat_sessions.py`
- Frontend auth/API surfaces: `frontend/src/pages/AdminDashboardPage.tsx`, `frontend/src/api.ts` (reviewed)
- Config/docs: `.env.example`, `render.yaml`, deployment/security docs
- Existing tests: `tests/test_api_security.py`, `tests/test_security_observability.py`, `tests/test_observability_langfuse.py`, `tests/test_gemini_streaming.py`

## Threats considered
- Admin credential brute force / login abuse
- Session theft/replay/fixation and cookie misuse
- CSRF against cookie-authenticated admin endpoints
- Public chatbot abuse (request flood, oversized input, concurrent generation exhaustion, cost/quota exhaustion)
- Prompt injection / secret extraction through user input or retrieved evidence
- Sensitive-data leakage through traces, feedback, errors, metrics, or logs
- API input/validation and error-handling weaknesses
- CORS misconfiguration and missing security headers

## Findings (before hardening)

### High / Medium
1. **CSRF gap for cookie-authenticated unsafe requests when Origin/Referer missing** (`src/rag_app/auth.py`)
   - Previous behavior allowed unsafe requests with no Origin/Referer. A cookie-authenticated browser request lacking those headers could bypass the check.
2. **Logout did not enforce CSRF** (`src/rag_app/auth.py`)
   - Logout cleared session cookie based on request cookie without CSRF validation.
3. **X-Forwarded-For trusted unconditionally** (`src/rag_app/rate_limit.py`)
   - Client IP for rate limiting could be spoofed when app is directly reachable or proxy headers are untrusted.
4. **Login/session abuse controls had memory-growth risk** (`src/rag_app/auth.py`, `src/rag_app/rate_limit.py`)
   - In-memory failure/rate maps did not prune stale keys aggressively; long-running process could accumulate keys.
5. **Public query abuse controls incomplete** (`backend/main.py`)
   - Per-minute/burst limits existed, but no configurable daily per-IP limit and no concurrent-generation cap.
6. **Internal error details leaked in API responses** (`backend/main.py`)
   - Several handlers returned `type(exc): exc` messages to clients (health/ingest/query/metrics/feedback/stream errors).
7. **Cookie secure fallback was ambiguous** (`src/rag_app/auth.py`)
   - Defaulted to non-secure unless `ADMIN_COOKIE_SECURE=true`; production could be misconfigured silently.
8. **Session tokens stored raw on disk** (`src/rag_app/auth.py`, `data/observability/admin_sessions.json`)
   - File-backed sessions store raw token values. Existing sessions must not be invalidated in this task; migration is pending.

### Low / Hardening
9. **Redaction gaps** (`src/rag_app/redaction.py`)
   - Did not explicitly redact cookie/session key-value patterns or some common token forms (`ghp_`, `ya29.`).
10. **Missing basic security headers / request size guard** (`backend/main.py`)
    - No explicit `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control: no-store` for sensitive endpoints; no Content-Length request size guard.
11. **CORS surface broader than needed** (`backend/main.py`)
    - Allowed all methods/headers. Credentials were not wildcarded (good), but surface could be tightened.
12. **Prompt injection hardening limited to policy text** (`prompts/generation_grounded_v1.txt`)
    - Prompt treated evidence as reference but did not explicitly instruct model to ignore instruction-injection or secret-extraction attempts.

## What was already acceptable
- Password hashing uses PBKDF2-HMAC-SHA256 with random salt and constant-time compare (`hash_password`/`verify_password`).
- Admin endpoints use server-side auth checks (`require_admin`); frontend hiding is not relied on.
- Login response is generic (`Invalid credentials`) and no username enumeration message.
- Session fixation mitigated by generating fresh random token on successful auth.
- Logout clears cookie and removes session from store.
- CORS does not use wildcard origins when credentials are enabled (`allow_credentials` forced false for wildcard).
- Public `/metrics` returns aggregate snapshot without `recent` request details; `/admin/metrics` is protected.
- Trace storage redacts values before SQLite/D1 persistence (`trace_store.py` uses `redact_value`).
- Query input has max length (`QUERY_MAX_CHARS`, default 2000) and schema max_length.
- Chat session turns are capped (`CHAT_SESSION_MAX_TURNS`).

## Not changed (by instruction / risk)
- No admin session invalidation/rotation/revocation.
- No production deploy/config changes.
- No Weaviate/index/model/prompt-behavior redesign.
- No Redis/external paid infrastructure.
- No raw session token migration that would invalidate existing sessions.

## Remediation pass (2026-12-08, local, no deploy)

Confirmed findings from read-only verification and fixes applied:

1. **Body-size guard bypass (FIXED in code):** replaced Content-Length-only check with ASGI body-byte counting middleware (`backend/main.py` `_BodySizeLimitASGIMiddleware`) that counts actual received bytes (including chunked/missing/misleading Content-Length), buffers only up to limit, and returns controlled 413.
2. **CSRF Referer prefix bypass (FIXED in code):** `src/rag_app/auth.py` now parses origins with URL parsing and compares normalized scheme+hostname+effective port exactly; rejects malformed/lookalike/prefix domains. Host-header origin fallback is used only when no explicit CORS origins are configured.
3. **Redaction env-style gaps (FIXED in code):** `src/rag_app/redaction.py` KV secret pattern broadened to match prefixed env/config keys containing API_KEY/ACCESS_KEY/PRIVATE_KEY/SECRET/TOKEN/PASSWORD/PASSWD/AUTHORIZATION/COOKIE/SESSION/CREDENTIAL.
4. **Admin metrics exception leak (FIXED in code):** `backend/main.py` `/admin/metrics` now returns generic `Persistent metrics unavailable.` (no exception type/details).
5. **Streaming concurrency accounting (FIXED for accounting):** `backend/main.py` streaming worker now owns concurrency-slot release; generator disconnect no longer releases slot early. Background worker may still continue until completion (no safe cancellation), but slot remains held until worker completes.

Regression tests added in `tests/test_security_hardening.py` (body-size missing CL/chunked/misleading CL/exact limit/valid request; CSRF lookalike/prefix path/exact referer path/scheme+port/malformed/bearer exempt; redaction env-style keys/multiline; admin metrics generic error).
