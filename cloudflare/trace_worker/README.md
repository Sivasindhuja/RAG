# Cloudflare Worker + D1 observability store

This Worker is the HTTP boundary used by FastAPI when
`OBSERVABILITY_STORE_BACKEND=cloudflare_d1`. It is application-owned observability;
no external tracing vendor is required.

## API

All routes require `Authorization: Bearer <API_TOKEN>`.

- `POST /traces` — store a redacted trace; request IDs are idempotent and existing rows are not overwritten.
- `GET /traces?limit=N` — list recent traces (1–500).
- `GET /traces/:request_id` — fetch one trace.
- `POST /feedback` — store feedback (comment is capped at 2,000 characters).
- `GET /feedback?limit=N` — list recent feedback (1–1,000).
- `POST /cleanup` — run bounded retention cleanup manually.
- `GET /stats` — D1 counts and last cleanup status.
- `GET /metrics` — persistent aggregate counts, latency percentiles (recent 500 requests), token totals and reported estimated cost.

Request bodies must be JSON objects and are limited to 256 KiB. The Worker returns
sanitized error responses rather than SQL/database details. FastAPI must redact
payloads before sending them; the Worker is still a sensitive-data boundary.

## Retention

A Cloudflare Cron Trigger runs daily at 03:17 UTC. It deletes traces older than
7 days and feedback older than 30 days. Deletes run in batches of 100 rows, with a
maximum of 20 batches per table per invocation, to avoid an unbounded D1 statement.
If a backlog exceeds that bound, the Worker records a `partial` cleanup result and
the next scheduled run continues. `GET /stats` exposes the latest cleanup result.

## Deploy

1. Create a Cloudflare D1 database named `satcom-rag-observability`.
2. Apply `schema.sql` using Wrangler (`wrangler d1 execute satcom-rag-observability --remote --file=cloudflare/trace_worker/schema.sql`).
3. Edit `wrangler.toml` and replace `REPLACE_WITH_CLOUDFLARE_D1_DATABASE_ID` with the real D1 database ID.
4. From this directory, set the Worker secret: `wrangler secret put API_TOKEN`.
5. Deploy from this directory: `wrangler deploy`.
6. Confirm the Cron Trigger appears in the Cloudflare Worker settings and invoke `/stats` with the bearer token.
7. Configure the FastAPI service with `OBSERVABILITY_STORE_BACKEND=cloudflare_d1`, `CLOUDFLARE_D1_API_URL` (Worker origin), and `CLOUDFLARE_D1_API_TOKEN` (same secret).
8. Verify a test trace can be written/read and that `last_cleanup` is populated after the first scheduled run.

## Verification status

The Worker stores request-level latency/token/cost fields alongside the redacted trace payload so aggregate metrics survive FastAPI restarts. Values absent from provider usage/pricing remain null, not zero.

The Worker logic has local Node tests (`node --test worker.test.mjs`). These tests use a
mock D1 binding. They do **not** prove that a Cloudflare account, D1 database, secret,
Cron Trigger, or production FastAPI connection has been configured. Production remains
NOT VERIFIED until the deployment steps above are completed and smoke-tested.
