# Portfolio Deployment Report — SATCOM NGP RAG (Portfolio Demo)

**Date:** 2026-12-06  
**Status:** **NOT DEPLOYED (external platform access/credentials required)** — no live public URLs claimed.

## Important disclosure (portfolio demo)
This is a **portfolio demonstration project**, not a production/regulatory/operational system.

Known limitations (must be disclosed):
- **Q10:** evidence-selection failure involving Section **3.6.8** (confirmed release-blocking in project tracker).
- **Q12:** evidence-selection failure involving Section **4.2** (confirmed release-blocking in project tracker).
- Production observability and some security behaviors have not been fully verified.
- Stream cancellation verification remains partial.

## 1) Deployment architecture (intended)
- Frontend: Vercel (Vite/React static build from `frontend/`)
- Backend: Render Python web service (FastAPI/Uvicorn)
- Vector DB: existing Weaviate Cloud collection (read-only at runtime)
- LLM: Gemini (existing configured model)
- Embeddings: Snowflake Arctic Embed L v2.0 (existing configuration)

## 2) Config inspected (no secrets)
- `render.yaml` (Render blueprint): Python web, `pip install -r requirements.weaviate.runtime.txt`, start `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`, health check `/healthz`.
- `frontend/vercel.json`: SPA rewrite to `/index.html`.
- `.env.example`: env var names documented.
- Backend CORS: `RAG_CORS_ORIGINS` env controls allowed origins; credentials enabled only for explicit origins (not `*`).

### Deployment-config correction made (deployment-only)
- `render.yaml`: corrected `WEAVIATE_COLLECTION` to `SatcomNgpClauseRefExpV1` (matches intended existing collection) and added `WEAVIATE_SEARCH_MODE=dense` (matches production candidate). No RAG logic/chunking/prompt/dataset/ground-truth changes.

## 3) Environment configuration checklist (names only; set values in platform secrets)

### Render backend (required)
- `RAG_RETRIEVER_BACKEND=weaviate`
- `WEAVIATE_URL` (secret)
- `WEAVIATE_API_KEY` (secret)
- `WEAVIATE_COLLECTION=SatcomNgpClauseRefExpV1` (existing collection; do not recreate/overwrite/delete)
- `WEAVIATE_EMBEDDING_MODEL=Snowflake/snowflake-arctic-embed-l-v2.0`
- `WEAVIATE_SEARCH_MODE=dense`
- `WEAVIATE_INIT_TIMEOUT_S=10`
- `WEAVIATE_QUERY_TIMEOUT_S=30`
- `RAG_GENERATION_MODE=gemini`
- `RAG_ALLOW_GEMINI=true`
- `RAG_GEMINI_MODEL=gemini-flash-lite-latest`
- `GEMINI_API_KEY` (secret) and/or `GOOGLE_API_KEY` as used by runtime
- `RAG_CORS_ORIGINS=https://<your-vercel-domain>` (exact frontend origin, HTTPS)
- `RAG_INGEST_TOKEN` (secret) only if ingest endpoint will be used

### Render backend (optional)
- `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` / `LANGFUSE_ENABLED`
- `OBSERVABILITY_*` / Cloudflare D1 vars only if intentionally enabling (production D1 not verified)

### Vercel frontend (required)
- `VITE_API_BASE_URL=https://<your-render-backend-domain>` (build-time)

## 4) Required user actions / credentials (I cannot perform without access)
1. Render account access: create/connect web service from this repo using `render.yaml` (or equivalent settings). Provide secrets in Render dashboard (do not share in chat): `WEAVIATE_URL`, `WEAVIATE_API_KEY`, `GEMINI_API_KEY` (and optional Langfuse/ingest tokens).
2. Vercel account access: import `frontend/` project, set `VITE_API_BASE_URL` to deployed Render URL, deploy.
3. After Vercel URL is known, set Render `RAG_CORS_ORIGINS` to that exact HTTPS origin and redeploy backend.
4. Confirm Weaviate/Gemini credentials are valid in deployed environment (I cannot verify from here).

## 5) Safety checks (must be confirmed during deploy)
- **No Weaviate collection recreation/overwrite/delete.** App should only query existing collection `SatcomNgpClauseRefExpV1`.
- Do not run index rebuild/ingest against production collection.
- HTTPS only for public URLs.
- CORS restricted to Vercel frontend origin (no `*`).

## 6) Live smoke tests (NOT RUN — no deployed URLs)
Cannot claim deployment success. After deployment, run:
- [ ] Frontend loads over HTTPS.
- [ ] Backend `/healthz` returns 200.
- [ ] Normal query returns grounded answer with citations.
- [ ] Abstention/out-of-scope question shows abstention.
- [ ] Streaming shows progressive deltas and final answer.
- [ ] Error handling shows user-safe message.
- [ ] Admin/public boundaries (no detailed traces exposed publicly).

## 7) Demonstration evidence
- None (not deployed). Local/verification evidence available in repo: `docs/PHASE9_APPLICATION_OPERATIONAL_VERIFICATION_REPORT.md`, `docs/PHASE10A_FRONTEND_SSE_INTEGRATION_REPORT.md`, `evaluation/results/phase9_operational/sse_http_live.json`, `evaluation/results/phase10a_frontend_sse/`.

## 8) Run locally
- See `docs/RUN_LOCAL.md` and `.env.example`.
- Backend: set required env vars (no secrets committed), run `uvicorn backend.main:app --host 127.0.0.1 --port 8000`.
- Frontend: `cd frontend && npm install && VITE_API_BASE_URL=http://127.0.0.1:8000 npm run dev`.
- Use existing Weaviate collection; do not recreate/delete.

## 9) Result
**Deployment not executed.** Repo is prepared for portfolio deployment (config inspected; render.yaml aligned). Live deployment and smoke tests require user/platform access and secrets configured in Render/Vercel.