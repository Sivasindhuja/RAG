# SATCOM NGP RAG

Grounded Retrieval-Augmented Generation (RAG) application for the Indian Satellite Communication (SATCOM) New Generation Policy (NGP) PDF (`data/satcom-ngp.pdf`). The system answers policy questions with citation-backed, evidence-grounded responses and explicit abstention when evidence is insufficient.

## What the application does

- Parses the SATCOM NGP PDF into structure-aware, clause/reference-aware chunks.
- Uses Weaviate Cloud as the canonical production vector backend (`SatcomNgpClauseRefExpV1`; 107 chunks per the checked-in corpus manifest). Local Chroma remains a legacy/offline comparison path.
- Retrieves evidence using hybrid retrieval; the configured Weaviate collection uses hosted Snowflake Arctic embeddings.
- Generates grounded Gemini answers by default when Gemini is enabled/configured; extractive mode remains available. Gemini receives retrieved evidence only, citations remain app-resolved, and insufficient-evidence abstention/fallback behavior is preserved.
- Returns citations with source metadata/offsets, abstains on insufficient evidence, and exposes health/metrics/dashboard endpoints.
- Supports protected index rebuild via `POST /ingest` (disabled by default; token-protected when enabled).

## Architecture and request flow

```text
data/satcom-ngp.pdf
  -> extraction/metadata (src/rag_core/document.py)
  -> structure-aware chunking (src/rag_core/chunker.py; hierarchical_clause_reference_v1, max 1000 chars, no overlap)
  -> hosted embeddings (Snowflake/snowflake-arctic-embed-l-v2.0)
  -> Weaviate Cloud (SatcomNgpClauseRefExpV1; 107 chunks per checked-in manifest)
  -> POST /query (backend/main.py -> src/rag_app/service.py)
  -> retrieval (src/rag_core/retrieval.py: dense or hybrid dense+BM25 RRF; optional Cohere rerank when configured)
  -> evidence selection/sufficiency/abstention (src/rag_core/pipeline.py)
  -> optional Gemini generation with validation/fallback (src/rag_core/generation.py)
  -> grounded response with citations, trace/timing metadata
```

**Key modules**
- `backend/main.py` — FastAPI API endpoints.
- `src/rag_app/` — app config, service composition, schemas, prompts, metrics, Langfuse tracing.
- `src/rag_core/` — canonical document/chunking/index/retrieval/pipeline/generation/evaluation core.
- `frontend/` — Vite/React UI.
- `evaluation/` — deterministic CI evaluation harness, golden dataset, baseline metrics.
- `docs/` — engineering log, project brief, deployment/evaluation/chunking/retrieval docs.

## Repository structure

```text
.
├── backend/                  # FastAPI app
├── src/
│   ├── rag_app/              # Active application layer
│   └── rag_core/             # Active canonical RAG core
├── frontend/                 # Vite/React frontend
├── prompts/                  # Versioned prompt templates/manifest
├── data/                     # Source PDF
├── evaluation/               # CI eval harness, dataset, baselines
├── scripts/                  # Utility scripts (ingest, evaluate)
├── tests/                    # Pytest suite
├── docs/                     # Project and engineering documentation
├── .github/workflows/ci.yml  # Consolidated CI workflow
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── requirements.txt
├── requirements.runtime.txt
└── .env.example
```

## Local setup

### Prerequisites
- Python 3.11+
- Node.js 20+ (for frontend)
- A local virtual environment is recommended

### Backend

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Unix: source .venv/bin/activate
pip install -r requirements.txt -r requirements.runtime.txt
cp .env.example .env  # fill required values
uvicorn backend.main:app --reload --port 8000
```

Build/verify index if needed:

```bash
python scripts/ingest.py
```

### Frontend

```bash
cd frontend
npm ci
npm run dev
```

Set `VITE_API_BASE_URL` (default `http://localhost:8000`) for non-local backend targets.

## Environment variables

See `.env.example` for local defaults/placeholders. Key variables:

| Variable | Purpose | Default / note |
|---|---|---|
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Gemini generation (optional) | Unset disables Gemini use |
| `CO_API_KEY` / `COHERE_API_KEY` | Cohere rerank (optional) | Unset falls back to non-rerank path |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`, `LANGFUSE_ENABLED` | Langfuse tracing (optional) | No-op when not configured |
| `RAG_INGEST_TOKEN` | Protects `POST /ingest` via `X-Ingest-Token` | Unset => `/ingest` returns 403 fail-closed |
| `RAG_DEFINITION_INTENT_BOOST` | Opt-in definition-intent boost | `false` (default) |
| `RAG_CORS_ORIGINS` | Comma-separated allowed origins | Local dev defaults when unset; production must set actual frontend origin |
| `WEAVIATE_URL`, `WEAVIATE_API_KEY`, `WEAVIATE_COLLECTION` | Canonical Weaviate backend | Collection: `SatcomNgpClauseRefExpV1` |
| `RAG_CHUNK_STRATEGY`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP` | Reproducible chunking configuration | `structure_aware`, `1000`, `0` |
| `RAG_PERSIST_DIR`, `RAG_COLLECTION_NAME` | Legacy local Chroma persistence/collection | Offline comparison path; not canonical production backend |
| `RAG_RETRIEVAL_MODE`, `RAG_GENERATION_MODE`, `RAG_TOP_K` | Runtime RAG behavior | `hybrid`, `gemini`, `5` |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `TOKENIZERS_PARALLELISM` | Conservative runtime threading | `1`, `1`, `false` recommended on constrained hosts |

## Running tests and CI evaluation

```bash
# Deterministic test suite (same CI exclusion)
PYTHONPATH=. python -m pytest tests -q -k "not real_index" --maxfail=5

# CI evaluation regression gate
PYTHONPATH=. python -m evaluation.ci_eval \
  --dataset evaluation/ci_golden_dataset.json \
  --baseline evaluation/baseline_metrics.json \
  --check-regression
```

## Render backend deployment

- Canonical backend deploy target: **Render** (see `render.yaml`).
- Health check: `GET /healthz` (liveness). `GET /health` is lightweight config/status and does not trigger model/index initialization.
- Build/start are defined in `render.yaml` (Python runtime, CPU torch install, `uvicorn backend.main:app`).
- Set required env vars/secrets in Render dashboard (do not commit secrets). Set `RAG_CORS_ORIGINS` to the actual Vercel frontend origin before public frontend integration.

## Vercel frontend deployment

- Canonical frontend deploy target: **Vercel** with project root `frontend/`.
- Frontend config: `frontend/vercel.json`.
- Set `VITE_API_BASE_URL` in Vercel to the deployed Render backend URL.
- After Vercel URL is known, set Render `RAG_CORS_ORIGINS` to that exact origin.

## Known deployment limitations

- **Render Free constraints:** The selected Weaviate runtime avoids loading local SentenceTransformer/Chroma for production retrieval, but the actual Render deployment, memory profile, and end-to-end reliability still require live verification.
- **External dependency / cold starts:** Weaviate Cloud availability, quotas, network latency, and Render cold starts remain operational risks. The checked-in manifest records 107 chunks, but its stored preflight is operator-asserted rather than a current live count check.
- **Optional external services:** Gemini, Cohere rerank, and Langfuse are optional and depend on credentials/configuration; missing credentials should degrade gracefully.
- **RAG quality is evidence-based, not absolute:** deterministic CI eval/regression gates are used; see `docs/CI_EVALUATION.md`, `docs/RETRIEVAL_COMPARISON.md`, and `docs/ENGINEERING_LOG.md` for measured results and limitations.



## Canonical Weaviate backend

Weaviate Cloud is the selected production retrieval backend. The canonical collection is `SatcomNgpClauseRefExpV1`, represented by `data/SatcomNgpClauseRefExpV1_corpus_manifest.json` (107 structure-aware chunks). The app and Render defaults point to this collection. A read-only live preflight must confirm the current collection count before the expanded evaluation or deployment; no ingestion, recreation, or deletion is implied by this selection. Local Chroma remains available for legacy comparisons only. See `docs/DEPLOYMENT.md` and `docs/EVALUATION_SUITE_ADAPTERS.md` for current limitations, including the outstanding corpus-manifest offset-alignment audit.
## Documentation

- `docs/PROJECT_BRIEF.md` — project brief and implementation status.
- `docs/ENGINEERING_LOG.md` — chronological engineering decisions/investigations/fixes.
- `docs/DEPLOYMENT.md` — deployment details and constraints.
- `docs/CI_EVALUATION.md` — CI evaluation and regression gate.
- `docs/CHUNKING_EXPERIMENT.md` — chunking selection evidence.
- `docs/RETRIEVAL_COMPARISON.md` — retrieval comparison evidence.
