# Implementation Plan (based on Phase 0 audit)

## Guiding constraints
- Preserve all existing user changes and experiment artifacts.
- Keep Render (backend) + Vercel (frontend) deployment model.
- Keep Gemini as primary generation provider; keep Snowflake Arctic Embed L v2.0 for Weaviate embedding path; keep Weaviate as vector DB target.
- Do not silently promote candidate experiments.
- Make small, traceable changes.

## Phase 1 — Stabilize and secure API (implemented)
- Add request validation limits (`max_length` for question/session/comment).
- Add per-IP rate limiting for query/feedback and login-attempt limiting for admin.
- Add session-only chat sessions with TTL and turn limits (no persistence to user history store).
- Keep `/query` behavior intact while adding `/query/stream` SSE status/final streaming response.
- Sanitize public metrics (`/metrics`) to aggregate-only (remove recent request details).
- Add feedback endpoint (`POST /feedback`) storing redacted feedback linked to request/session.

## Phase 2 — Auth and admin boundaries (implemented)
- Add env-configured admin auth (username + password hash/PBKDF2; plain password fallback only for local convenience).
- HTTP-only cookie session, configurable secure/samesite/TTL.
- Protected admin endpoints: `/admin/me`, `/admin/metrics`, `/admin/traces`, `/admin/traces/{id}`, `/admin/feedback`, `/admin/evaluations`, `/admin/experiments`.
- Frontend hides admin pages behind login, but backend enforces authorization.

## Phase 3 — Observability persistence and privacy (implemented)
- Add redaction utility for emails/phones/tokens/secrets/secret-like keys.
- Add trace store abstraction: SQLite local default (`OBSERVABILITY_SQLITE_PATH`) and Cloudflare D1 Worker HTTP adapter (`OBSERVABILITY_STORE_BACKEND=cloudflare_d1`).
- Persist query traces (redacted) and feedback; observability failures do not break query responses.
- Add retention cleanup script (`scripts/cleanup_observability.py`) and Worker schema/skeleton (`cloudflare/trace_worker/`).
- Cost/token/model fields are carried when available from existing metrics/generation metadata; unavailable values remain null.

## Phase 4 — Frontend UX (implemented)
- Replace single ad-hoc page with routed UI: `/` chat, `/dashboard` public aggregate metrics, `/admin/*` admin login/pages.
- Improve chat UX: clearer layout, answer/citations/evidence panel, abstention/error states, feedback controls, session id shown.
- Keep design simple/professional/responsive with restrained styling.
- Public dashboard shows aggregate metrics only.

## Phase 5 — Evaluation/ops hardening (partially implemented / documented)
- Existing evaluation scripts/artifacts retained.
- Admin evaluations/experiments views surface existing local artifacts/docs.
- CI/deploy verification not executed against live Render/Vercel/Cloudflare/Gemini/Weaviate in this session.
- Quality gates should be wired in CI to run deterministic tests + existing evaluation commands; missing mandatory checks must be treated as NOT RUN/inconclusive.

## Remaining work (not fully verified)
- True Gemini token streaming (provider-stream) with final citation-validation reconciliation.
- Full per-request trace persistence of dense/BM25/fusion/rerank internals across all retriever backends (needs deeper service instrumentation).
- Automated retention scheduler in deployment platform.
- Cloudflare Worker deployment and D1 quota/cleanup verification on real Cloudflare account.
- End-to-end browser UI verification screenshots in desktop/mobile (requires running frontend+backend).
- Re-index controlled CLI end-to-end validation on real Weaviate collection.
- Full evaluation runs (RAGAS/generation/citation metrics) against approved datasets with valid credentials.