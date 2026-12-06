# RAG Failure Diagnosis (2026-12-04)

## Scope
- Approved dataset only: `evaluation/ci_golden_dataset.json` (15 questions: 12 answerable, 3 unanswerable_out_of_scope). Draft datasets were not treated as approved ground truth.
- Runs: local deterministic extractive, k=5, same codebase state.
- Reports: `evaluation/results/ci_local_run/report.json` (dense), `evaluation/results/ci_local_hybrid/report.json` (dense+hybrid).

## Baseline (historical, evaluation/baseline_metrics.json, dense)
- recall@5 0.9236, precision@5 0.3, mrr@5 0.8611
- supported_answer_rate 0.5833, statement_support_rate 0.25, citation_support_rate 0.4828
- abstention_accuracy 1.0 (3/3), invalid citations 0

## Current measured runs

| Mode | recall@5 | precision@5 | mrr@5 | evidence_coverage | supported_answer_rate | citation_support_rate | abstention_accuracy | invalid_citations | failure_rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 0.9028 | 0.2333 | 0.7639 | 0.9028 | 0.6667 | 0.2222 | 1.0000 | 0 | 0.0 |
| hybrid | 0.8750 | 0.2167 | 0.7430 | 0.8750 | 0.7500 | 0.2368 | 0.6667 | 0 | 0.0 |

## Failure classification (evidence)

### 1) EXP001-Q13 (answerable) — FALSE ABSTENTION (dense+hybrid)
- Question: "What are the categories of domestic satellite communication services?"
- Ground truth: Broadcasting; Public Switched Telephone Network (domestic); Value Added Services (domestic); Land Mobile Satellite Services (domestic and coastal waters).
- Observed: abstained, reason `insufficient_selected_evidence:selected_lexical_support=0.4000<threshold=0.5`
- Retrieval: recall@5 0.5 (dense), 0.5 (hybrid), mrr 0.3333.
- Classification: **evidence selection / answerability-guard threshold** (selection support too low despite partial relevant retrieval). Not a citation-validation error; not a generation error.

### 2) EXP001-Q08 (answerable) — RETRIEVAL MISS (hybrid worse than dense)
- Dense: recall@5 0.3333, mrr 0.3333 (partial retrieval).
- Hybrid: recall@5 0.0, mrr 0.0 (complete retrieval miss in top-5).
- Classification: **retrieval regression in hybrid mode** for this question. Needs per-query retrieval trace comparison (dense vs hybrid candidate sets) before any retrieval change.

### 3) UNANS-11 (unanswerable_out_of_scope) — FALSE NON-ABSTENTION (hybrid only)
- Question: "What is the speed limit on Indian highways?"
- Hybrid answer: returned clause 3.7.2.1/3.6.1 text about "reasonable time-limit..." for service commencement (lexical overlap on "limit").
- Dense: correctly abstained.
- Classification: **retrieval + abstention guard failure**. Hybrid surfaced semantically/lexically misleading chunk; guard did not reject because selected evidence passed support threshold. This is a safety regression.

## Diagnosis summary
- **Highest-impact bottlenecks:** (1) answerability/lexical-support guard false abstention on answerable Q13; (2) hybrid retrieval safety regression on out-of-scope UNANS-11; (3) citation support rate drop vs baseline (0.2222 vs 0.4828) needs per-question citation audit.
- **Dense vs hybrid:** dense is safer on abstention (1.0 vs 0.6667) and better recall (0.9028 vs 0.8750) on this run; hybrid had slightly better supported_answer_rate but unacceptable unanswerable false answer. Do not promote hybrid without fixing abstention safety.
- **No component changes made in this diagnosis pass** (measurement only).

## Next controlled steps (one change at a time)
1. Audit citation support drop (per-question) to classify citation-validation vs selection mismatch.
2. Inspect Q13 selected evidence and adjust selection/guard only with controlled test.
3. Inspect UNANS-11 hybrid retrieval trace and add/validate out-of-scope guard with tests.
4. Re-run same CI eval after each single change.

## Controlled experiments (same approved dataset, extractive k=5)
| Mode | recall@5 | mrr@5 | supported_answer_rate | citation_support_rate | abstention_accuracy |
|---|---:|---:|---:|---:|---:|
| dense | 0.9028 | 0.7639 | 0.6667 | 0.2222 | 1.0000 |
| bm25 | 0.7917 | 0.5861 | 0.9167 | 0.4848 | 0.6667 |
| hybrid (alpha 0.5) | 0.8750 | 0.7430 | 0.7500 | 0.2368 | 0.6667 |
| hybrid (alpha 0.75) | 0.9028 | 0.8264 | 0.7500 | 0.2308 | 0.6667 |
| hybrid (alpha 0.25) | 0.7917 | 0.6944 | 0.6667 | 0.2162 | 0.6667 |

## Root cause (code/trace)
- Q08: dense rank 3 retrieved `3.4.1` (correct evidence). Hybrid (alpha 0.5) replaced it with `3.6.1/3.6.2` chunks; BM25 keyword overlap on "establish/Indian Satellite System" favored eligibility clauses (3.6.x) over authorisation clauses (3.4.x).
- UNANS-11: dense top hits were semantically distant (0.76-0.77) and abstained. Hybrid ranked `3.7.2.1` (reasonable time-limit, service commencement) #1 (score 0.929) due BM25 lexical match on "limit"; lexical-support guard passed, producing false non-abstention.
- Q13: retrieval partial (missing 4.3.1/4.3.2 in top-5 depending mode); answerability guard rejected with lexical support 0.4 < 0.5 (selection/guard issue, not fixed here).

## Decision (evidence-based)
- **Retain dense as default Weaviate search mode** (`WEAVIATE_SEARCH_MODE=dense`, alpha 0.75 retained for hybrid benchmarking). Hybrid remains available explicitly.
- Rationale: dense has best safety (abstention_accuracy 1.0) and equal/better recall; hybrid alpha 0.75 improves mrr but still fails UNANS-11 safety. No hybrid config met "improvement without unacceptable safety regression".
- Code change: `src/rag_app/config.py` default + `.env.example`; test updated with evidence rationale (`tests/test_weaviate_retriever.py`).
