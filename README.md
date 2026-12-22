# SATCOM NGP RAG Assistant

A citation-grounded RAG application for querying India's **SATCOM New Generation Policy (NGP)** PDF.  
It retrieves policy evidence, generates an answer from that evidence, returns citations, and **abstains** when support is insufficient.

**Live demo:** https://rag-alpha-seven.vercel.app/  
**Backend API:** https://satcom-ngp-rag-backend.onrender.com (`/docs`)  
**Project docs / Q&A:** https://sivasindhuja.github.io/RAG/  
**Demo video:** Coming soon.
<!-- Add a screenshot/GIF here for the first screen -->
<!-- ![SATCOM RAG demo](docs/assets/demo.gif) -->

---

## Why This Project

Policy documents are long and difficult to verify manually. For a policy Q&A system, a fluent answer is not enough — the answer must be traceable to source evidence.

This project focuses on **grounded RAG quality**: retrieval, evidence selection, citation validation, abstention, evaluation, and observability.

## What It Does

- **Input:** natural-language question about the SATCOM NGP document
- **Output:**
  - grounded answer (Gemini or extractive mode)
  - citations to source chunks/pages
  - supporting evidence/context
  - explicit abstention when evidence is insufficient
- **Scope (intentional):** one corpus only — `data/satcom-ngp.pdf`

## My Role

I built this project end-to-end:

- Defined the single-corpus scope and grounded-answer requirements
- Built the FastAPI backend and RAG pipeline (retrieval, evidence selection, answerability checks, citation validation)
- Integrated Weaviate retrieval + Gemini generation
- Designed evaluation datasets/harnesses and regression checks
- Added observability (traces, latency, retrieval/answer metadata, token/cost fields)
- Deployed frontend/backend (Vercel/Render) and wrote project documentation

---

## Architecture

```text
User
  -> React + Vite frontend (Vercel)
  -> FastAPI backend (Render)
  -> RAG pipeline
      1. Retrieve relevant chunks (Weaviate dense retrieval)
      2. Expand related chunks (parent/child context, optional)
      3. Select evidence statements
      4. Check answerability / sufficiency
      5. Generate answer (Gemini) or return extractive answer
      6. Validate citations against retrieved evidence
  -> Grounded response (answer + citations + metadata)

Observability: Backend -> Cloudflare Worker -> D1 (local: SQLite)
```

### Runtime configuration (production)
| Setting | Value |
|---|---|
| Corpus | `data/satcom-ngp.pdf` (SATCOM NGP only) |
| Retriever | Weaviate Cloud (`SatcomNgpClauseRefExpV1`) |
| Embedding model | `Snowflake/snowflake-arctic-embed-l-v2.0` |
| Weaviate search mode | `dense` |
| Generation | Gemini (`RAG_GENERATION_MODE=gemini`) |
| Frontend | Vercel |
| Backend | Render |
| Observability | Cloudflare Worker + D1 |

---

## Evaluation

This project uses evaluation as a development loop, not a one-time check.

### Datasets
- **Verified CI gate (deterministic, small):** `evaluation/ci_golden_dataset.json`  
  15 questions (12 answerable + 3 unanswerable). Used as a regression gate.
- **Draft coverage set (larger, evidence-backed):** `evaluation/eval_dataset_draft_50.json`  
  50 questions (45 answerable + 5 unanswerable) with programmatically validated evidence spans. Marked `draft_generated_needs_human_review`.
- **Gemini E2E validation run (35 questions):** used to validate real generation behavior after fixes (includes unanswerable/adversarial-style cases).

### CI gate results (deterministic, extractive/dense, Chroma, k=5)
Baseline: `evaluation/baseline_metrics.json`

| Metric | Baseline | Current default | Change |
|---|---:|---:|---:|
| Supported answer rate | 0.5833 | 0.7500 | +16.67 pp |
| Statement support rate | 0.2500 | 0.3784 | +12.84 pp |
| Citation support rate | 0.4828 | 0.5357 | +5.29 pp |
| Recall@5 | 0.9236 | 0.9236 | no regression |
| MRR@5 | 0.8611 | 0.8611 | no regression |
| Abstention accuracy (unanswerable) | 1.0000 | 1.0000 | no regression |
| Invalid citations | 0 | 0 | no regression |

**Opt-in experiment (`RAG_DEFINITION_INTENT_BOOST=true`, same gate):** supported answer rate 0.8333, statement support 0.4595, citation support 0.5926, with no retrieval/abstention regressions on the gate. Kept **opt-in** because it can regress some non-definition cases.

### Gemini E2E validation (35-question run, after fixes)
From `FINAL_RAG_QUALITY_CLOSEOUT.md` (artifact: `evaluation/results/gemini_e2e_35q_final_20261207T083725Z/`):

| Metric | Before | After |
|---|---:|---:|
| Answerable answered | 27/27 | 27/27 |
| Unanswerable abstained | 6/8 | 8/8 |
| False answers (unanswerable) | 2 | 0 |
| Gemini calls | 29 | 26 |
| Errors | 0 | 0 |

The reduction in Gemini calls happened because the guard abstained before generation on specific-fact-gap cases.

---

## Failure Stories (What Broke, How I Found It, What I Changed)

### 1) Chunking: the 1,000-character limit was an artifact, not a model limit
- **What broke:** a 1,000-character chunk limit was enforced in chunking/audit/ingest paths and blocked/flagged semantically valid chunks.
- **How I found it:** traced the limit to chunker constants/defaults, audit rules, and ingestion checks; verified model/docs constraints.
- **What I learned:** the limit was a repo/config baseline choice (EXP-001 fixed-window baseline), **not** a Weaviate text limit and **not** a Snowflake Arctic Embed L v2.0 hard limit (model supports 8,192-token context).
- **Change:** moved toward structure-aware chunking with semantic boundaries and treated size as a technical/packing concern rather than an arbitrary hard truth; kept source-text fidelity checks.
- **Why it matters:** prevented chunking rules from silently damaging evidence coverage.

### 2) Retrieval: “low precision” was partly a metric artifact, but real misses existed
- **What broke / looked wrong:** Precision@5 looked poor (0.2133) despite high recall.
- **How I found it:** ran per-question diagnosis on the 15-question benchmark.
- **What I learned:**
  - **Metric artifact:** many questions had 1 gold evidence unit and k=5, so max precision is often 0.2 by definition.
  - **Real misses:** multi-part child-clause questions (Q08/Q13) and neighbor-ranking cases (Q10) missed or ranked key evidence low.
- **Change:** preserved expansion (parent/child recovery) and used diagnosis to separate metric artifacts from actual retrieval failures.
- **Why it matters:** avoided “fixing” the wrong problem and focused on actual evidence gaps.

### 3) False abstention: guard used selected statements, not full evidence
- **What broke:** Q13 (“categories of domestic satellite communication services”) had the needed evidence assembled, but the system abstained.
- **How I found it:** reproduced the pipeline locally and inspected selected statements + guard scoring.
- **Root cause:** lexical overlap was computed against **short selected statements** only (0.4286 < 0.5), while full assembled evidence support was 0.7143; key query terms existed in parent/intro context.
- **Change:** adjusted guard logic to use selected evidence text/context more appropriately (normalization/support handling) instead of over-penalizing short statement phrasing.
- **Why it matters:** fixed a real “correct evidence, wrong refusal” failure mode.

### 4) Evidence selection picked the wrong clause (or incomplete clause)
- **What broke:**
  - **Q04** selected the intro line (“can be broadly classified as”) but missed the actual list items.
  - **Q12** selected a wrong “definition” clause (3.2, Indian satellites) instead of the asked definition (4.2, international satellite communication services).
  - **Q10** surfaced related procedure clauses but missed key 3.6.8 procedure details.
- **How I found it:** traced retrieval -> expansion -> selected statements -> final answer and manually compared against corpus chunks.
- **Change:** added minimal deterministic selection fixes (list-preservation with intro, subject-aware definition selection, procedure-conflict handling/completeness improvements).
- **Why it matters:** improved grounding/completeness without adding a heavyweight reranker blindly.

### 5) Unanswerable questions got confident but unsupported answers
- **What broke:** UNANS-P1 (exact fee amount) and UNANS-P2 (specific 5G mobile bands) passed topical lexical checks and produced unsupported answers.
- **How I found it:** 35-question Gemini E2E run + manual audit.
- **Change:** added a conservative pre-generation specific-fact sufficiency guard:
  - exact-value questions require concrete numeric/currency/unit evidence
  - specific-entity questions require distinctive anchors (e.g., `5G`/band tokens) in evidence
- **Result:** both cases abstained before Gemini generation in the final 35-question run.

---

## Observability and Production Notes

The system logs/records operational signals for debugging and monitoring:

- request traces and timings
- retrieval details and selected evidence metadata
- answer status / abstention reasons
- citation validation outcomes
- token usage (when provider returns it)
- estimated USD cost (only when pricing is configured; otherwise reported as **unknown**, not zero)

**Storage**
- Local: SQLite (`OBSERVABILITY_STORE_BACKEND=sqlite`)
- Production: Cloudflare Worker + D1

**Note:** Add a redacted trace/log screenshot or JSON snippet here for portfolio review.  
`[ADD REDACTED TRACE EXAMPLE]`

---

## Run Locally

### Prerequisites
- Python 3.11+
- Node.js 20+
- npm
- Weaviate collection access
- Gemini API key (for Gemini mode)

### 1) Clone
```bash
git clone https://github.com/Sivasindhuja/RAG.git
cd RAG
```

### 2) Backend setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.weaviate.runtime.txt
cp .env.example .env   # Windows PowerShell: Copy-Item .env.example .env
```

Set required values in `.env` (see `.env.example`), including:
- `RAG_RETRIEVER_BACKEND=weaviate`
- `WEAVIATE_URL`, `WEAVIATE_API_KEY`, `WEAVIATE_COLLECTION`
- `WEAVIATE_EMBEDDING_MODEL=Snowflake/snowflake-arctic-embed-l-v2.0`
- `RAG_GENERATION_MODE=gemini`, `RAG_ALLOW_GEMINI=true`, `GEMINI_API_KEY`

### 3) Run backend
```bash
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

### 4) Run frontend
```bash
cd frontend
npm ci
npm run dev
```

Open: `http://localhost:5173`

---

## Tests and Evaluation Commands

### Deterministic tests
```bash
PYTHONPATH=. python -m pytest tests -q -k "not real_index"
```

### CI evaluation gate (deterministic extractive/dense)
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

### Draft 50-question evaluation (batch-friendly)
```bash
PYTHONPATH=. python -m evaluation.ci_eval \
  --dataset evaluation/eval_dataset_draft_50.json \
  --out evaluation/results/draft50 \
  --retrieval-modes dense \
  --generation-mode extractive \
  --retriever-backend chroma \
  --k 5
```

---

## Repository Guide

- `src/` — core RAG logic (chunking, pipeline, retrieval/index integration)
- `backend/` — FastAPI service layer
- `frontend/` — React/Vite UI
- `evaluation/` — datasets, eval runners, baselines
- `tests/` — regression and behavior tests
- `docs/` — architecture, decisions, deployment, evaluation, observability docs
- `data/` — corpus and artifacts (manifest/relationships)
- `cloudflare/` — observability worker

## Limitations

- **Single-corpus scope:** only SATCOM NGP (by design)
- **Small verified regression gate:** 15-question CI gate is useful for regression, not broad generalization proof
- **Draft 50-question set needs human review** before promotion to verified quality gate
- **Generation completeness still imperfect:** some multi-clause answers may omit parts even when evidence is selected (observed in Gemini validation)
- **Citation validation is structural/metadata-level in places**, not full semantic claim-proof for every sentence
- **External dependencies:** Weaviate + Gemini availability/config affect runtime
- **Cost reporting is partial by design:** USD cost is “unknown” unless pricing is configured

## Next Improvements

- Human-review and promote the 50-question dataset into a verified eval gate
- Add a semantic citation-support check (carefully, with evals)
- Improve multi-clause generation completeness (without regressing grounding)
- Add redacted trace examples and a small “failure cases” gallery in docs
- Expand to additional corpora only after single-corpus quality is stable

---

## Project Status

Deployed and actively improved with an evaluation-first workflow.  
The core focus is reliable, inspectable RAG behavior over one policy corpus.
