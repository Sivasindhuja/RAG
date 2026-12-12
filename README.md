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

Detailed project documentation and a question-and-answer reference will be made available here.

- **Technical documentation:** [Coming soon]
- **Architecture and implementation documentation:** [Coming soon]
- **Frequently asked questions (FAQ):** [Coming soon]
- **Project question-and-answer reference:** [Coming soon]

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

Run the deterministic test suite:

```bash
PYTHONPATH=. python -m pytest tests -q -k "not real_index"
```

Run the CI evaluation:

```bash
PYTHONPATH=. python -m evaluation.ci_eval \
  --dataset evaluation/ci_golden_dataset.json \
  --baseline evaluation/baseline_metrics.json \
  --check-regression
```

Evaluation results depend on the dataset, configuration, and test conditions. They should not be interpreted as a guarantee of correctness for every possible question.

## 9. Known Limitations

- **Limited corpus:** The current application is restricted to one SATCOM NGP policy document. It cannot reliably answer questions requiring information from other policies or external sources.
- **Answer completeness:** Question-level completeness gaps have been observed in evaluation. Retrieval and evidence selection may not identify all relevant provisions for certain complex questions.
- **External service dependency:** Retrieval and generation depend on the availability and configuration of Weaviate Cloud and Google Gemini.
- **Generation variability:** Gemini-generated responses may vary. Evidence selection and citation validation reduce unsupported claims but do not guarantee perfect answers.
- **Cost visibility:** Actual token usage and estimated generation cost may be unavailable when the model provider does not return the required usage metadata.
- **Cold starts:** Free-tier hosting may introduce delays after periods of inactivity.
- **Evaluation scope:** Automated evaluation results apply to the available datasets and test conditions; broader real-world generalization requires additional testing.
- **Production verification:** Local tests do not independently establish every production security, infrastructure, and operational behavior.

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
