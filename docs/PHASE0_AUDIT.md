# Phase 0 — Repository Audit (SATCOM NGP RAG)

Date: 2026-12-04 (local workspace audit)
Auditor: OpenCode agent (Iceman Free)

## 1. Safety / Git State (inspected before changes)

- **Git root:** `C:\Users\sindh\Downloads\RAG_Weaviate_updated\RAG`
- **Branch / HEAD:** `main...origin/main` at `e8c0ebe` ("Prepare Weaviate production deploy: Gemini default, runtime, docs, tests")
- **Recent commits (10):** e8c0ebe, e478a1b, 4187f4d, d850fee, 5f77f7a, 2c3003b, ef2b86b, 03c79d4, fa5fc0d, 1b9a4ec.
- **Working tree:** heavily dirty with **modified, deleted, and untracked** files (captured via `git status --short --branch`). This includes:
  - Modified: `.env.example`, `docker-compose.yml`, many `docs/*`, `evaluation/ci_eval.py`, `src/rag_app/config.py`, `src/rag_app/service.py`, `src/rag_core/*` (chunker/index/pipeline/weaviate_retriever/__init__), tests, etc.
  - Deleted (tracked files removed in working tree): `.github/workflows/rag_eval.yml`, `api/index.py`, many `experiments/*` scripts/results, many `src/chunking/*`, `src/config/*`, `src/generation/models.py`, `src/memory/working.py`, `src/metrics/*`, `src/observability/tracer.py` (old), `src/retrieval/*` (old), `src/restart.py`, `tests/eval_pipeline.py`, `tests/golden_dataset.csv`, `tests/test_exp001.py`, `todo.txt`, etc.
  - Untracked: `.agents/skills/langfuse/`, `APPLY_BATCH_NOTES.txt`, `APPLY_NOTES.txt`, `BENCHMARK_TRACK_A_EXECUTION.md`, `ENGINEERING_LOG.md` (root), `EXP-006-parent-child-expansion.md` (root), `RAG_suite_fix_patch/`, `data/SatcomNgpClauseRefExpV1_*`, `docs/BENCHMARK_TRACK_A_EXECUTION.md`, `docs/EVALUATION_SUITE_ADAPTERS.md`, `docs/EXP-009...`, `docs/EXP-010...`, `evaluation/benchmark/*`, `evaluation/drafts/*`, `evaluation/weaviate_eval.py`, `execution.py`, `runtime_config.py` (root), `service.py` (root), `scripts/benchmark_track_a.py`, `scripts/export_corpus_manifest.py`, `scripts/export_weaviate_manifest.py`, `scripts/weaviate_ingest.py`, `src/rag_core/artifact_publication.py|ingestion_artifacts.py|ingestion_identity.py|relationships.py`, `test_benchmark_phase1.py` (root), `test_weaviate_retriever.py` (root), and several new tests.
- **Safety decision:** All existing user changes are treated as valuable. No destructive git commands were used. No blanket staging/commit. No deletion/overwrite of experiment artifacts.

## 2. Environment / Secret Handling

- `.env` exists in repo root but was **not read** to avoid secret exposure. `.env.example` exists (modified in working tree).
- No API keys/passwords/tokens were printed or logged.

## 3. Actual Architecture (observed)

### Backend
- **FastAPI** app: `backend/main.py` (title "SATCOM NGP RAG API", v0.2.0-wp1). Endpoints: `/`, `/healthz`, `/health`, `/ingest` (token-protected, disabled by default when no token), `/metrics`, `/query`, `/ask` alias, `/dashboard` (simple HTML metrics view).
- CORS: parsed from `RAG_CORS_ORIGINS`; defaults to localhost dev origins; wildcard only if explicitly configured.
- Service composition: `src/rag_app/service.py` (`RAGService`) composes config, Chroma `DenseIndex` or Weaviate retriever, `GroundedPipeline`, Gemini generator, in-memory metrics, Langfuse tracing hook, request trace.
- Core RAG: `src/rag_core/` contains `chunker.py` (structure-aware + fixed-char + cross-ref extraction/resolution helpers, canonical clause metadata), `document.py`, `index.py` (Chroma dense index), `retrieval.py` (hybrid dense+BM25 RRF + optional Cohere rerank), `weaviate_retriever.py` (isolated Weaviate hybrid/dense/bm25 adapter), `pipeline.py` (evidence selection, EXP-003 sibling selection, abstention policy, citation/statement model), `generation.py` (Gemini/Ollama constrained generation with JSON contract + citation validation), `evaluation.py`, ingestion/relationship/artifact modules (untracked/modified additions).
- Config: `src/rag_app/config.py` defaults currently point to **Weaviate backend** (`retriever_backend=weaviate`), Gemini generation default, Snowflake Arctic embedding for Weaviate, and fixed-char 800/160 strategy; also contains Chroma settings. This is partially inconsistent with README (which describes Chroma/MiniLM production). Needs reconciliation/documentation.
- Observability: in-memory `RequestTrace` (`src/rag_app/observability.py`) and in-memory `MetricsCollector` (`src/rag_app/metrics.py`), optional Langfuse tracer module. No persistent trace store, no D1/SQLite trace persistence, no admin trace explorer API, no redaction pipeline, no 7-day retention job.

### Frontend
- **React 19 + Vite + Tailwind v4 + shadcn-style UI primitives** in `frontend/`.
- `frontend/src/App.jsx` is a single-page UI with tabs ("Query"/"Guide"), health check, query mode select, answer/citations/retrieved-chunks debug panels. No router, no public aggregate dashboard route, no admin login, no admin traces/evaluations/experiments pages, no feedback controls, no streaming UI.
- `VITE_API_BASE_URL` used for backend base.

### Data / Evaluation
- Source PDF present: `data/satcom-ngp.pdf`.
- Evaluation assets present: `evaluation/ci_golden_dataset.json`, `evaluation/baseline_metrics.json`, `evaluation/ci_eval.py` (modified), `evaluation/results/*`, `evaluation/drafts/` (includes held-out unanswerable draft set + review report), `evaluation/benchmark/*` (new suite), `evaluation/weaviate_eval.py`.
- Historical experiment artifacts: many under deleted `experiments/results/*` paths in working tree status (must not be touched/restored destructively); also new/modified docs for EXP-006/008/009/010.

### Deployment
- `render.yaml` exists (Render backend). `frontend/vercel.json` exists. Dockerfile/docker-compose exist.
- `.github/workflows/rag_eval.yml` is deleted in working tree; `.github/workflows/ci.yml` may exist (not fully audited yet). CI/deploy/rollback evidence needs verification against current requirement.

## 4. Requirement Gap Analysis (high level)

### Meets / partially meets
- FastAPI backend, React frontend, Gemini generation path, Weaviate retriever adapter, hybrid retrieval components, citation/abstention logic, fixed-char ingestion and structure-aware chunker code exist.
- Basic health/metrics/query endpoints and CORS handling exist.
- Ingest endpoint is protected by token and fail-closed.
- Some tests exist (`tests/`).

### Gaps / risks (must address)
- **Architecture drift/confusion:** README/docs still describe Chroma/MiniLM production while config defaults to Weaviate/Snowflake/Gemini. Needs explicit, evidence-based reconciliation.
- **Chunking:** structure-aware chunker exists but production default is fixed-character 800/160. Master instruction requires structure-first hierarchical parent-child clause-preserving as default target; must implement/validate safely without breaking existing index behavior.
- **Hybrid retrieval in active service:** `RAGService` currently wires Chroma hybrid retriever or Weaviate retriever separately; Weaviate path uses native Weaviate search (hybrid/dense/bm25 modes) not the local BM25+RRF pipeline. Need to make behavior explicit and benchmarked.
- **Streaming:** Gemini streaming not implemented in API.
- **Conversation:** no session-only multi-turn API/model; no session expiry.
- **Citations/evidence UI:** basic citation cards exist but not full evidence panel/traceability UX requested.
- **Observability persistence:** no SQLite/D1/Worker trace store, no redaction, no 7-day retention cleanup job/status, no historical metrics persistence.
- **Admin/auth:** no admin login, no protected admin endpoints, no role separation.
- **Public abuse protection:** no rate limiting, query-length/conversation-turn limits, concurrency limits, abuse detection, quota/cost guardrails.
- **Feedback:** no feedback endpoint/UI.
- **Frontend routing:** missing `/dashboard`, `/admin/traces`, `/admin/evaluations`, `/admin/experiments` routes.
- **Evaluation framework:** existing scripts present but need consolidation/reporting against required metrics/gates and explicit "not run/inconclusive" handling.
- **CI/CD:** workflow/deploy/rollback evidence incomplete; must not claim verification without platform evidence.
- **Re-indexing CLI:** scripts exist but need to confirm they meet controlled versioned rebuild/validation/switch requirements.

## 5. Immediate Implementation Priorities (safe, high-value)

1. Produce implementation plan and reconcile architecture/config/docs.
2. Add backend security/abuse controls: input validation, per-IP rate limiting, admin auth (env-configured password hash), session cookie, protected admin API routes.
3. Add observability storage abstraction with SQLite local default, redaction, retention cleanup command, and Cloudflare D1 Worker API client adapter (configurable).
4. Add feedback + session-aware chat API (session-only, no persistent user history beyond runtime/TTL), streaming SSE endpoint with validation-safe finalization.
5. Upgrade frontend to routed, professional UI with chat evidence panel, public aggregate dashboard, admin login and admin pages.
6. Add/adjust tests for new components and run deterministic tests.
7. Document env vars, setup, limitations, and verification evidence honestly.

## 6. Constraints / Verification Limits

- No live Gemini/Weaviate/Cloudflare/Render/Vercel credentials or deployments were verified in this audit.
- `.env` was not inspected. Existing local environment may contain secrets; no secrets will be exposed.
- Because the working tree already contains many user changes/deletions, code changes must be narrowly targeted and traceable.
