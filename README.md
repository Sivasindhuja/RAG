# SATCOM NGP RAG Assistant

A citation-grounded Retrieval-Augmented Generation (RAG) application that helps users explore and ask questions about India's Satellite Communication (SATCOM) New Generation Policy (NGP).

The application retrieves relevant evidence from the policy document, generates answers using Google Gemini, and provides source citations so users can verify the information. When the available evidence is insufficient, the system is designed to abstain rather than invent an answer.

## Live Application

- **Web application:** https://rag-alpha-seven.vercel.app/
- **Backend API:** https://satcom-ngp-rag-backend.onrender.com
- **Interactive API documentation:** https://satcom-ngp-rag-backend.onrender.com/docs
- **Observability service:** https://satcom-rag-observability.sindhutsundupalli.workers.dev
- **Demo video:** [Coming soon — add link]

*Deployment URLs are provided as project endpoints; deployment parity with the current repository commit has not been independently established.*

## 1. What Is This Project?

Policy documents can be lengthy and difficult to navigate. Finding a specific provision, understanding its context, and verifying an answer manually can take considerable time.

SATCOM NGP RAG addresses this problem through a document-grounded conversational interface.

Users can ask natural-language questions about the SATCOM NGP policy and receive:

- Answers grounded in the source document.
- Citations identifying relevant sections and pages.
- Supporting evidence that can be independently checked.
- Explicit abstention when sufficient supporting evidence cannot be found.
- Extractive and Gemini-based answer generation modes.

The system prioritizes evidence traceability and answer reliability over generating an answer to every question.

## 2. Corpus

The application currently operates on one fixed source document: the Indian Satellite Communication – New Generation Policy (SATCOM NGP).

The repository contains three main corpus artifacts:

| File | Purpose |
|---|---|
| `data/satcom-ngp.pdf` | Original source policy document |
| `data/SatcomNgpClauseRefExpV1_corpus_manifest.json` | Corpus manifest containing chunk and metadata information |
| `data/SatcomNgpClauseRefExpV1_relationships.json` | Clause and reference relationship graph used for context-expansion capabilities |

The corpus manifest records 102 chunks, and the relationship artifact contains 903 edges.

The current application is restricted to this policy document. It does not provide general-purpose web search or guarantee answers from sources outside the corpus.

## 3. System Architecture

### Architecture overview

```text
                  USER
                    |
                    v
           React + Vite Frontend
                  Vercel
                    |
                    | HTTP / SSE
                    v
             FastAPI Backend
                  Render
                    |
                    v
           RAG Application Layer
                    |
           +--------+---------+
           |                  |
           v                  v
      Weaviate Cloud       Google Gemini
      Dense Retrieval      Answer Generation
           |                  |
           +--------+---------+
                    |
                    v
          Evidence Selection
          and Answerability
                Checks
                    |
                    v
          Citation Resolution
             and Validation
                    |
                    v
           Grounded Response
                    |
                    v
             React Frontend

       Observability Pipeline
       Backend -> Cloudflare Worker -> D1
```

### Query processing workflow

1. **Question submission:** The user submits a natural-language question through the web interface.
2. **Retrieval:** The backend searches the indexed SATCOM NGP corpus using Weaviate.
3. **Embedding and search:** The configured embedding model is Snowflake Arctic Embed L v2.0. The deployed Weaviate search mode is dense vector retrieval.
4. **Evidence selection:** Retrieved chunks are evaluated and relevant supporting statements are selected.
5. **Answerability checks:** The system checks whether the available evidence sufficiently supports an answer. Unsupported questions can trigger explicit abstention.
6. **Answer generation:** The application supports extractive answers and Gemini-based generation.
7. **Citation validation:** Citations are resolved and validated against retrieved source evidence.
8. **Response delivery:** The answer, citations, and relevant response metadata are returned to the frontend.

### Production retrieval configuration

| Setting | Production configuration |
|---|---|
| Retrieval database | Weaviate Cloud |
| Collection | `SatcomNgpClauseRefExpV1` |
| Embedding model | `Snowflake/snowflake-arctic-embed-l-v2.0` |
| Weaviate search mode | `dense` |
| Generation mode | `gemini` |
| Gemini enabled | `true` |

The deployment also sets `RAG_RETRIEVAL_MODE=hybrid`. This is a separate application configuration setting from `WEAVIATE_SEARCH_MODE=dense`; the latter specifies the effective Weaviate search mode.

### Observability

The application includes an observability layer that records request traces, timings, retrieval details, answer status, citation-validation information, and user feedback.

Production trace storage is configured through Cloudflare D1 and a Cloudflare Worker. Local development defaults to SQLite.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Frontend | React 19, Vite, Tailwind CSS |
| Backend | Python, FastAPI |
| Retrieval database | Weaviate Cloud |
| Embedding model | Snowflake Arctic Embed L v2.0 |
| LLM | Google Gemini |
| Document processing | PyPDF |
| Observability storage | Cloudflare D1 |
| Observability API | Cloudflare Worker |
| Frontend deployment | Vercel |
| Backend deployment | Render |
| Testing | Pytest |

## 5. Getting Started

Follow these steps to download and run the project locally.

### Prerequisites

- Python 3.11+
- Node.js 20+
- npm
- Git
- Access to the configured Weaviate Cloud collection
- Gemini API key for Gemini-based generation

### Step 1: Clone the repository

```bash
git clone https://github.com/Sivasindhuja/RAG.git
cd RAG
```

### Step 2: Set up the backend

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it.

**Windows:**

```powershell
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Install the production runtime dependencies:

```bash
pip install -r requirements.weaviate.runtime.txt
```

This runtime dependency file includes FastAPI, Uvicorn, the Weaviate client, Google Generative AI, and the required supporting packages. It avoids installing the heavier local ChromaDB and sentence-transformer retrieval dependencies.

### Step 3: Configure environment variables

Create a `.env` file from the provided template.

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

**Linux/macOS:**

```bash
cp .env.example .env
```

Configure the required credentials and settings:

```env
RAG_RETRIEVER_BACKEND=weaviate

WEAVIATE_URL=your_weaviate_cluster_url
WEAVIATE_API_KEY=your_weaviate_api_key
WEAVIATE_COLLECTION=SatcomNgpClauseRefExpV1
WEAVIATE_EMBEDDING_MODEL=Snowflake/snowflake-arctic-embed-l-v2.0
WEAVIATE_SEARCH_MODE=dense

RAG_GENERATION_MODE=gemini
RAG_ALLOW_GEMINI=true
GEMINI_API_KEY=your_gemini_api_key
```

Use your own credentials. Never commit `.env` or expose API keys publicly.

Refer to `.env.example` for additional configuration options.

### Step 4: Start the backend

From the repository root:

```bash
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Backend API:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### Step 5: Set up the frontend

Open another terminal:

```bash
cd frontend
npm ci
```

The frontend defaults to `http://localhost:8000` for its backend during local development. If your backend runs at a different address, create a `.env.local` file:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

Start the frontend:

```bash
npm run dev
```

Open the application at:

`http://localhost:5173`

**Important:** A fresh installation requires access to the configured Weaviate collection and valid credentials. Gemini generation additionally requires a valid Gemini API key. Local observability uses SQLite by default; its storage backend can be configured using `OBSERVABILITY_STORE_BACKEND` and `OBSERVABILITY_SQLITE_PATH`.

### Production startup

For reference, the production backend uses Uvicorn without the development reload option and binds to the hosting platform's assigned port. Render and Docker startup commands are defined in `render.yaml` and `Dockerfile`.

## 6. Deployment

The application uses separate frontend and backend services.

| Component | Platform | Project endpoint |
|---|---|---|
| Frontend | Vercel | https://rag-alpha-seven.vercel.app/ |
| Backend | Render | https://satcom-ngp-rag-backend.onrender.com |
| Vector database | Weaviate Cloud | Configured collection |
| Observability | Cloudflare Worker + D1 | https://satcom-rag-observability.sindhutsundupalli.workers.dev |

The frontend communicates with the backend through its configured API URL. The backend connects to Weaviate for retrieval and Gemini for answer generation.

Deployment configuration is maintained in the repository, including `render.yaml`, `Dockerfile`, `frontend/vercel.json`, and `cloudflare/trace_worker/wrangler.toml`.

## 7. Documentation and Question & Answers

Detailed project documentation, decisions made and a question-and-answer reference is available here.

https://sivasindhuja.github.io/RAG/


## 8. Evaluation and Testing

The project includes a deterministic evaluation framework and automated tests to assess retrieval and answer behavior.

Evaluation metrics include:

- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)
- Evidence coverage
- Supported answer rate
- Citation support rate
- Abstention accuracy

### Evaluation datasets (explicit)

- **Verified CI gate (small, curated):** `evaluation/ci_golden_dataset.json` — 15 questions (12 answerable + 3 unanswerable). This is the deterministic regression gate used in CI. It is intentionally small and is labeled `draft_not_independently_verified` in metadata; treat it as a smoke/regression signal, not proof of broad generalization.
- **Draft coverage set (larger, evidence-backed):** `evaluation/eval_dataset_draft_50.json` — 50 questions (45 answerable + 5 unanswerable) generated from the corpus manifest with **programmatically validated evidence spans** against `data/satcom-ngp.pdf`. This set is labeled `draft_generated_needs_human_review` and should be human-reviewed before promotion to a verified quality gate.

Run the deterministic test suite:

```bash
PYTHONPATH=. python -m pytest tests -q -k "not real_index"
```

Run the CI evaluation (verified gate, deterministic extractive/dense):

```bash
RAG_RETRIEVER_BACKEND=chroma RAG_GENERATION_MODE=extractive RAG_RETRIEVAL_MODE=dense \
PYTHONPATH=. python -m evaluation.ci_eval \
  --dataset evaluation/ci_golden_dataset.json \
  --baseline evaluation/baseline_metrics.json \
  --retriever-backend chroma \
  --retrieval-modes dense \
  --generation-mode extractive \
  --k 5 \
  --check-regression
```

Run the larger draft coverage eval in batches (useful for Gemini rate limits):

```bash
# extractive/dense smoke or full run
PYTHONPATH=. python -m evaluation.ci_eval --dataset evaluation/eval_dataset_draft_50.json --out evaluation/results/draft50 --retrieval-modes dense --generation-mode extractive --retriever-backend chroma --k 5

# Gemini in rate-limited batches (example: 10 questions, 2s sleep)
PYTHONPATH=. python -m evaluation.ci_eval --dataset evaluation/eval_dataset_draft_50.json --out evaluation/results/draft50_gemini_batch1 --retrieval-modes dense --generation-mode gemini --retriever-backend weaviate --k 5 --limit 10 --offset 0 --sleep-ms 2000
```

Evaluation results depend on the dataset, configuration, and test conditions. They should not be interpreted as a guarantee of correctness for every possible question.

### Latest iteration (measured, local deterministic CI gate)

Baseline for comparison: `evaluation/baseline_metrics.json` (dense, extractive, k=5, 800/160 fixed-char Chroma index, 15-question CI gate).

Current default run (deterministic, `RAG_RETRIEVER_BACKEND=chroma`, `definition_intent_boost=false`):

| Metric | Baseline file | Current default | Change |
|---|---:|---:|---:|
| Supported answer rate | 0.5833 | 0.7500 | +16.67 pp (+28.6% relative) |
| Statement support rate | 0.2500 | 0.3784 | +12.84 pp |
| Citation support rate | 0.4828 | 0.5357 | +5.29 pp |
| Recall@5 | 0.9236 | 0.9236 | no regression |
| MRR@5 | 0.8611 | 0.8611 | no regression |
| Abstention accuracy | 1.0000 | 1.0000 | no regression |
| Invalid citations | 0 | 0 | no regression |

Measured opt-in improvement (same gate, `RAG_DEFINITION_INTENT_BOOST=true`): supported answer rate **0.8333** (+25.0 pp vs baseline, +8.33 pp vs current default), statement support **0.4595**, citation support **0.5926**, no retrieval/abstention regressions.

Changes made in this iteration:
- Fixed evaluation/config mismatch by making retriever backend explicit in CI/eval (`RAG_RETRIEVER_BACKEND=chroma` / `--retriever-backend`) so deterministic gates evaluate the intended local index.
- Added a larger evidence-backed draft evaluation dataset (`evaluation/eval_dataset_draft_50.json`, 50 questions, programmatically validated evidence spans) and eval harness batching controls (`--limit`, `--offset`, `--ids`, `--sleep-ms`) for Gemini rate-limit-safe runs.
- Added cost-metric estimation from token usage when pricing is configured (`RAG_INPUT_COST_PER_1M_TOKENS`, `RAG_OUTPUT_COST_PER_1M_TOKENS`); when pricing/usage is unavailable, cost is reported as unknown (not zero).
- Wired Langfuse tracing to runtime config (disabled by default unless enabled/configured).
- Kept definition-intent boost opt-in by default (`RAG_DEFINITION_INTENT_BOOST`) because it improves measured definition questions (e.g., Q12) but can regress some non-definition cases; enable it explicitly for measured runs.

> Note: the 15-question gate is still small. The draft 50-question set improves coverage but requires human review before being used as a verified quality gate.

## 9. Known Limitations

- **Intentional narrow scope:** The application is intentionally restricted to one corpus (`data/satcom-ngp.pdf`, SATCOM NGP). This was a deliberate choice to focus on grounded RAG quality, citations, and evaluation discipline over broad multi-document coverage.
- **Small verified evaluation set:** The verified CI regression gate currently contains only 15 questions. A larger 50-question draft set exists, but it is template-generated and still needs human review before it can be treated as a verified quality gate.
- **Answer completeness:** Some complex questions can still produce partial answers (e.g., multi-clause/procedural questions). Retrieval and evidence selection are improved but not perfect.
- **External service dependency:** Retrieval and generation depend on the availability and configuration of Weaviate Cloud and Google Gemini.
- **Generation variability:** Gemini-generated responses may vary. Evidence selection and citation validation reduce unsupported claims but do not guarantee perfect answers.
- **Cost visibility:** Token usage is recorded when the provider returns it. Estimated USD cost is computed only when pricing is configured (`RAG_INPUT_COST_PER_1M_TOKENS` / `RAG_OUTPUT_COST_PER_1M_TOKENS`); otherwise cost is reported as unknown (never silently treated as free).
- **Cold starts:** Free-tier hosting may introduce delays after periods of inactivity.
- **Production verification:** Local tests do not independently establish every production security, infrastructure, and operational behavior. Deployed URL parity with a specific commit should be verified during deployment.

## 10. Future Scope

Potential improvements include:

- Expand the corpus to support additional satellite communication policies, regulations, and related documents.
- Improve retrieval and evidence selection for questions involving multiple clauses or complex conditions.
- Expand the human-reviewed evaluation dataset and generalization testing.
- Improve citation navigation and source-document viewing.
- Enhance answer completeness while preserving evidence-based abstention.
- Introduce multilingual question support.
- Improve observability with more complete token-usage and cost reporting.
- Explore cross-document retrieval and relationship-aware context expansion.

---

**Project:** SATCOM NGP RAG Assistant  
**Repository:** https://github.com/Sivasindhuja/RAG  
**Project status:** Deployed application with ongoing quality and evaluation improvements.
