# Cloudflare Worker Trace Store (D1 boundary)

This Worker is the HTTP API boundary used by the FastAPI app when
`OBSERVABILITY_STORE_BACKEND=cloudflare_d1`.

## Purpose
- Keep FastAPI independent of direct D1 bindings.
- Store redacted trace/feedback records in D1.
- Support retention cleanup outside request path.

## Endpoints (expected by FastAPI adapter)
- `POST /traces` — store a trace JSON payload (idempotent by `request_id`).
- `GET /traces?limit=N` — list recent traces.
- `GET /traces/:request_id` — fetch one trace.
- `POST /feedback` — store feedback payload.
- `GET /feedback?limit=N` — list recent feedback.
- `POST /cleanup` — delete records older than `retention_days` (default 7).
- `GET /stats` — counts/status.

## Security
- Require `Authorization: Bearer <token>` matching Worker secret.
- Do not log secrets.
- Accept only redacted payloads from the app; Worker should still treat payload as sensitive.

## Deployment (manual / verified separately)
1. Create D1 database and apply `schema.sql`.
2. Configure Worker bindings (`DB` D1 binding, `API_TOKEN` secret).
3. Deploy with Wrangler.
4. Set FastAPI env vars: `OBSERVABILITY_STORE_BACKEND=cloudflare_d1`, `CLOUDFLARE_D1_API_URL`, `CLOUDFLARE_D1_API_TOKEN`.

This skeleton is provided for integration; live Cloudflare deployment was not verified in this workspace session.