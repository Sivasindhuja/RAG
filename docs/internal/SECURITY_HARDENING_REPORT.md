# Security Hardening Report — SATCOM NGP RAG

Date: 2026-12-08  
Working directory: `C:\Users\sindh\Downloads\RAG_Weaviate_updated\RAG`  
Scope: minimal in-place security hardening. No deploy, no commit/push, no Weaviate changes, no admin-session invalidation.

## Files changed (this hardening pass)

- `src/rag_app/auth.py` — CSRF enforcement for cookie-authenticated unsafe requests (Origin/Referer required + validated); logout CSRF check; secure cookie defaults (no silent insecure fallback in apparent production); SameSite validation; login limiter pruning/bounding and reset on success; safer cookie clear attributes.
- `src/rag_app/rate_limit.py` — bounded in-memory rate-limiter pruning; XFF/X-Real-IP trusted only when `RAG_TRUST_PROXY_HEADERS=true`; added simple concurrency limiter.
- `src/rag_app/redaction.py` — expanded redaction for cookie/session/bearer/secret key-value patterns and common token forms (`ghp_`, `ya29.`).
- `backend/main.py` — tightened CORS methods/headers; added security headers + `Cache-Control: no-store` for sensitive endpoints; Content-Length request-size guard; generic client error messages (no internal exception details); query daily limit + concurrent-generation cap; rate-limit import/use updates.
- `prompts/generation_grounded_v1.txt` — minimal prompt-injection/secret-extraction guardrails (treat evidence/question as untrusted; never reveal system/config/secrets).
- `tests/test_security_hardening.py` — new focused security tests (cookies, CSRF, client IP trust, redaction, rate-limit pruning/login/daily, public metrics shape).
- `tests/test_api_security.py` — adjusted logout test to include trusted Origin (matches hardened CSRF behavior).
- `.env.example` — documented new security/abuse-control env vars.
- `docs/SECURITY_AUDIT_2026.md` — audit findings.
- `docs/SECURITY_HARDENING_REPORT.md` — this report.

## Fixes implemented

### Admin auth/session
- Password hashing remains PBKDF2-HMAC-SHA256; verification remains constant-time (`hmac.compare_digest`).
- No hardcoded credentials; credentials loaded from env (`ADMIN_USERNAME`, `ADMIN_PASSWORD_HASH`/`ADMIN_PASSWORD`).
- Generic login failure response preserved (`Invalid credentials`).
- Session fixation resistance preserved: fresh random token generated on successful login.
- Logout invalidates server-side session and clears cookie; logout now requires CSRF for cookie-authenticated requests.
- Expired sessions rejected (existing behavior preserved).

### Cookies / CSRF
- Cookie defaults: `HttpOnly=true`, `SameSite=lax` by default, `Path=/`; `Secure` defaults to true in apparent production env (`RENDER`/`RENDER_SERVICE_ID`/`K_SERVICE`/`FLY_APP_NAME`) unless explicitly configured. `SameSite=None` forces `Secure=true`.
- CSRF: unsafe cookie-authenticated requests require Origin/Referer and validate against configured allowed origins + host origin. Requests with no cookie (no browser-cookie auth risk) are not blocked by this check; Bearer auth is exempt.
- CORS tightened to explicit methods/headers and explicit origins (no wildcard+credentials).

### Abuse protection / validation
- Login rate limit: existing per-client in-memory window/limit retained; stale-key pruning and per-key cap added; failures cleared on successful login.
- Public query limits: existing per-minute + burst retained; added configurable daily per-IP limit (`QUERY_DAILY_LIMIT_PER_IP`, default 500) and concurrent generation cap (`QUERY_MAX_CONCURRENT_GENERATIONS`, default 8).
- `QUERY_MAX_CHARS` (default 2000) enforced; request Content-Length guard added (`RAG_MAX_REQUEST_BYTES`, default 65536).
- Rate limiter memory bounded by pruning stale keys.
- Client IP: XFF/X-Real-IP trusted only when `RAG_TRUST_PROXY_HEADERS=true`.

### Privacy / secrets / prompt safety
- Redaction expanded for cookie/session/secret patterns; applied before trace persistence (existing trace-store behavior preserved).
- API errors return generic messages; no stack traces/internal exception strings returned to clients.
- Minimal prompt guardrails added against instruction override / secret extraction; no broad RAG behavior rewrite.

## Configuration variables (security-relevant)
- `ADMIN_USERNAME`, `ADMIN_PASSWORD_HASH` (preferred), `ADMIN_PASSWORD` (local/dev convenience)
- `ADMIN_SESSION_COOKIE` (default `satcom_admin_session`), `ADMIN_SESSION_TTL_SECONDS` (default 43200)
- `ADMIN_SESSIONS_PATH` (default `data/observability/admin_sessions.json`)
- `ADMIN_LOGIN_RATE_LIMIT` (default 10), `ADMIN_LOGIN_RATE_WINDOW_SECONDS` (default 300)
- `ADMIN_COOKIE_SECURE` (production should be `true`; default auto-secure in apparent prod)
- `ADMIN_COOKIE_SAMESITE` (`lax`/`strict`/`none`; `none` requires secure)
- `RAG_CORS_ORIGINS` (explicit allowed origins; no wildcard with credentials)
- `RAG_TRUST_PROXY_HEADERS` (default `false`; set `true` behind trusted Render/proxy)
- `RAG_MAX_REQUEST_BYTES` (default 65536)
- `QUERY_RATE_LIMIT_PER_MINUTE` (default 30), `QUERY_RATE_LIMIT_BURST` (default 10), `QUERY_DAILY_LIMIT_PER_IP` (default 500)
- `QUERY_MAX_CONCURRENT_GENERATIONS` (default 8), `QUERY_MAX_CHARS` (default 2000)
- `CHAT_SESSION_MAX_TURNS` (default 20)

## Tests executed (exact)

Focused new/changed security tests:
- `PYTHONPATH=. python -m pytest tests/test_security_hardening.py -q`  
  **Result:** `11 passed in 1.39s`

Focused existing security/observability/streaming regression:
- `PYTHONPATH=. python -m pytest tests/test_api_security.py tests/test_security_observability.py tests/test_observability_langfuse.py tests/test_gemini_streaming.py -q`  
  **Result:** `17 passed, 2 warnings in 3.59s`

Full deterministic suite:
- `PYTHONPATH=. python -m pytest tests -q -k "not real_index"`  
  **Result:** `466 passed, 1 deselected, 54 warnings in 137.86s (0:02:17)`

Warnings: pre-existing Python/google SDK deprecation warnings (Python 3.11 / grpc PQC notice) observed in streaming-related tests; no new test failures.

Not run (blocked/not authorized):
- Real Weaviate/index integration tests (`real_index` deselected by command; also requires live services)
- Production Render/Vercel/Cloudflare runtime verification
- Real browser cross-origin cookie/CSRF verification against deployed Vercel/Render
- Live D1/Worker/cron verification
- Any load/stress/concurrency testing beyond small mocked checks

## Remaining risks / limitations
- **Existing admin sessions are NOT invalidated/migrated** (explicitly required). Session tokens remain stored raw in the existing session persistence file; a safe migration+revocation would invalidate existing sessions and must be done separately.
- Admin sessions/login rate limiter/concurrency limiter are **in-memory per process** (sessions also file-backed). Suitable for single-instance deployment; multi-instance would require shared store.
- CSRF protection relies on Origin/Referer validation for cookie-authenticated unsafe requests; non-browser clients must send trusted Origin/Referer when using cookie auth (documented exception).
- Public rate limiting is in-memory per process and IP-based; distributed attackers or multi-instance deployments can bypass limits.
- No WAF/bot-management/captcha; no distributed quota enforcement for Gemini costs.
- Prompt-injection defenses are defense-in-depth only; model behavior is not a security boundary.
- `/metrics` is public but aggregate-only by design; ensure no sensitive fields are added in future.
- No production security verification was performed.

## Manual actions required (operator)
1. **Invalidate/revoke existing admin sessions and rotate admin credentials** after review (PENDING, NOT DONE HERE). Plan migration so active sessions are intentionally revoked/recreated.
2. Confirm/rotate any exposed secrets (SEC-001) outside this code task as appropriate.
3. Set production envs: `ADMIN_COOKIE_SECURE=true`, appropriate `ADMIN_COOKIE_SAMESITE`, `RAG_CORS_ORIGINS` to exact frontend origin(s), `RAG_TRUST_PROXY_HEADERS=true` on Render/proxy, rate-limit values per expected traffic.
4. Deploy and verify real CORS/cookie/CSRF/login/logout/rate-limit behavior in production.
5. Consider moving session persistence to hashed tokens or a shared server-side store in a planned migration.

## Remediation pass (2026-12-08, post-verification)

### Additional fixes
- `backend/main.py`: added `_BodySizeLimitASGIMiddleware` to enforce actual request-body byte limit (counts real bytes; handles missing/chunked/misleading Content-Length; bounded buffering to configured limit; controlled 413). Removed header-only guard.
- `backend/main.py`: `/admin/metrics` returns generic 503 detail (`Persistent metrics unavailable.`) with no exception type/details.
- `backend/main.py`: streaming concurrency slot release moved to worker completion ownership; disconnect does not free slot early (accounting accurate until background work completes). No unsafe thread cancellation.
- `src/rag_app/auth.py`: CSRF origin/referer validation uses URL parsing + normalized scheme/hostname/effective-port exact comparison; malformed/lookalike/prefix referers rejected; Host-derived origin fallback only when no explicit CORS origins configured.
- `src/rag_app/redaction.py`: env-style secret key matching broadened for prefixed names (`*_API_KEY`, `*_SECRET`, `*_TOKEN`, `*_PASSWORD`, `*_ACCESS_KEY`, `*_PRIVATE_KEY`, credential/session/cookie variants).
- `tests/test_security_hardening.py`: added regressions for body-size bypasses, CSRF referer bypass/origin parsing, env-style redaction, generic admin-metrics error.

### Test evidence (exact)
- `PYTHONPATH=. python -m pytest tests/test_security_hardening.py -q` -> **22 passed in 2.13s**
- `PYTHONPATH=. python -m pytest tests/test_security_hardening.py tests/test_api_security.py tests/test_security_observability.py tests/test_observability_langfuse.py tests/test_gemini_streaming.py -q` -> **39 passed, 2 warnings in 4.19s**
- `PYTHONPATH=. python -m pytest tests -q -k "not real_index"` -> **477 passed, 1 deselected, 54 warnings in 74.92s (0:01:14)**

### Remaining limitations (still true)
- Existing admin sessions not invalidated/migrated (PENDING manual action).
- In-memory limits/sessions/concurrency accounting are per-process only.
- Streaming background work may continue after client disconnect (no safe cancellation); concurrency slot is held until completion (accounting correct), so disconnect does not bypass concurrency limit.
- Redaction is pattern-based; natural-language secrets not reliably detectable; no runtime log-scrape proof.
- Prompt-injection resistance is defense-in-depth only; no live adversarial model test.
- No production deploy/runtime verification.
