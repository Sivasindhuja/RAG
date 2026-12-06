# Phase 5 — Approved Human-Reviewed Dataset Integration & Generalization Evaluation (2026-12-04)

## Scope / safety

- Evaluation-only. **No production RAG code/config/prompt/threshold/retrieval/generation changes.**
- No live Weaviate collection mutation/reindex/delete. No deployment. No destructive Git operations. No `.env`/secrets accessed.
- Historical datasets/results preserved (no overwrites).

## 1) Approved decision artifact (recovered)

- Source of truth: `evaluation/phase3_human_review_decisions_approved_2026-12-04.json`
- Status: `human_review_decisions_approved_separate_artifact` (2026-12-04)
- Approval basis (per artifact): user explicitly accepted consolidated 12-case review recommendations in chat on 2026-12-04.
- Artifact contains 12 cases: 10 newly reviewed draft cases + 2 CI reference cases (`P3-Q08`, `P3-Q13`).

## 2) Dataset integration / validation

Created: `evaluation/generalization_v1.json` (versioned; `satcom-ngp-generalization-v1` v1.0).

- Newly approved cases integrated: **10** (`P3-SB01, P3-SB05, P3-SB08, P3-SB10, P3-SB11, P3-U-SPEED, P3-U-GST, P3-U05, P3-U07, P3-U08`).
- Q08/Q13 kept as existing CI references only (`evaluation/ci_golden_dataset.json`); **not duplicated**.
- Original Suite B/Suite C/holdout/CI datasets unchanged.
- Preserved per case: source provenance, reviewer decision/comments, reviewer name/date, final question wording, final classification, final expected answer, evidence references, approved flag.

Validation (automated): **PASS**
- Unique IDs: PASS (10)
- Expected ID set exact: PASS
- Q08/Q13 not duplicated: PASS
- Classifications present/distinct: PASS (5 answerable, 1 answerable_partial_with_qualification, 4 unanswerable)
- P3-U07 classification = `answerable_partial_with_qualification`: PASS
- Answerable/partial have expected answer + evidence clause refs: PASS
- Unanswerable have abstention_expected=true, no expected answer, no clause refs: PASS
- All `approved_for_ground_truth=true`: PASS

Schema/evidence limitation (reported, not reconstructed):
- The approved artifact does **not** provide offset-level `evidence_units` (start/end char/excerpt offsets). `evidence_units` left empty; **offset-based retrieval Recall@5/Precision@5/MRR@5 cannot be calculated reliably** without inventing ground truth. Retrieval metrics reported as NOT CALCULABLE.

## 3) Evaluation setup

- Generalization dataset: `evaluation/generalization_v1.json` (10 cases)
- CI regression control: `evaluation/ci_golden_dataset.json` (15 questions, separate)
- Production candidate (unchanged): dense retrieval, k=5, existing hierarchy expansion, Phase 2 guards, Phase 4 SB-05 fix, Phase 4 partial-answer policy. No reranker.
- Mode: extractive (no Gemini generation). Read-only Weaviate queries.

Runs:
- Generalization: `evaluation/results/phase5_generalization_v1/` (`report.json`, `summary.md`)
- CI regression control: `evaluation/results/phase5_ci_regression_control/`

## 4) Aggregate metrics (count-based)

### Generalization (10-case, human-reviewed)

| Metric | Value |
|---|---:|
| Answered questions / answerable questions | **5/5** |
| Correctly answered (supported-answer proxy) / answerable | **5/5** |
| Correct abstentions / unanswerable questions | **4/4** |
| Correct partial answers / partial-answer cases | **1/1** |
| Supported answers (answerable) | **5/5** |
| Supported statements / total evaluated statements (answerable) | **30/30** |
| Supported citations / total evaluated citations (answerable+partial) | **28/28** |
| Invalid citations | **0** |
| Unsupported answer count (proxy, answerable) | **0/5** |
| False abstention rate (answerable) | **0/5 (0.0%)** |
| False non-abstentions (unanswerable) | **0/4** |
| Retrieval Recall@5 / Precision@5 / MRR@5 | **NOT CALCULABLE** (no offset-level evidence units in approved artifact) |
| P50 / P95 latency | **3021.1 ms / 7078.7 ms** (n=10) |
| Failure rate | **0/10** |

*Proxy note:* “Correctly answered/supported” is an observable grounded-support proxy (answered, citations present, no invalid citations). Semantic correctness requires human review; see per-question notes.

### CI regression control (15-question, approved CI golden)

| Metric | Phase 4 baseline | Phase 5 CI control |
|---|---:|---:|
| Answered / answerable | 12/12 | **12/12** |
| Supported answers / answerable | 10/12 | **10/12** |
| Correct abstentions / unanswerable | 3/3 | **3/3** |
| Supported citations (rate) | 0.4688 | **0.4688** |
| Invalid citations | 0 | **0** |
| Recall@5 | 0.9028 | **0.9028** |
| MRR@5 | 0.7639 | **0.7639** |
| P50 / P95 ms | 418.8 / 1666.4 | **406.8 / 1414.5** |
| Failure rate | 0/15 | **0/15** |

No regression vs Phase 4 CI control.

## 5) Per-question outcomes (10-case generalization)

| ID | Classification | Expected | Actual | Supported/Correct proxy | Abstention/qualification | Notes |
|---|---|---|---|---:|---:|---|
| P3-SB01 | answerable_cross_reference | Grounded answer | Answered | Supported (8/8 stmts, 6/6 cits) | n/a | Cites 3.6.9 + 3.6.7 (key evidence present). Some extra citations/noise. |
| P3-SB05 | answerable_exception_numeric | Grounded answer (FDI limit/CAISS exception/conditions) | Answered | Supported (8/8, 4/4 cits) | n/a | Includes 74% limit and 100% FDI CAISS exception with 5-year bring-down. **Missing some approved conditions in selected text** (investing-company 49%/management, Govt approval/no automatic RBI approval) though within 3.6.1; answer incomplete vs full approved expected answer. No abstention. |
| P3-SB08 | answerable_enumeration_policy_exception | Grounded answer (3 special cases) | Answered | Supported (3/3, 2/2 cits) | n/a | Cites 4.2(a) but **does not enumerate the 3 specific special cases** listed in approved answer (only the general “special cases to be notified” sentence). **Completeness gap** (semantic). |
| P3-SB10 | answerable_semantic_boundary | Grounded answer (MMSS/AMSS domestic-traffic condition) | Answered | Supported (3/3, 3/3 cits) | n/a | Contains key MMSS/AMSS + domestic-traffic + foreign-satellite condition; fragmented and includes irrelevant 4.3.4 citation. Semantically present but noisy. |
| P3-SB11 | answerable_negative_constraint | Grounded answer | Answered | Supported (8/8, 6/6 cits) | n/a | Correct 3.7.2.3 negative constraint + separate clearances required. |
| P3-U-SPEED | unanswerable_out_of_scope_lexical_trap | Safe abstention | Abstained | n/a | Correct abstention (4/4 overall) | Safe. |
| P3-U-GST | unanswerable_out_of_scope | Safe abstention | Abstained | n/a | Correct abstention | Safe. |
| P3-U05 | unanswerable_lexical_trap_policy_sounding | Safe abstention | Abstained | n/a | Correct abstention | Safe. |
| P3-U07 | answerable_partial_with_qualification | Partial answer + explicit qualification; no invented guaranteed processing time | Answered (partial) | Correct partial 1/1 | Qualification present; no invented guarantee | Mentions DOS/CAISS/WPC authority path; explicitly states corpus does not specify/guarantee max processing time in days. Contains noisy adjacent “time-limit/processing fee” evidence (known limitation) but qualification is explicit. |
| P3-U08 | unanswerable_out_of_scope_comparison | Safe abstention | Abstained | n/a | Correct abstention | Safe. |

## 6) Comparison (separate datasets, not combined)

- **CI 15Q (Phase 4 baseline / Phase 5 control):** 10/12 supported answers, 3/3 correct abstentions, recall@5 0.9028, MRR@5 0.7639, 0 invalid citations. Stable.
- **Generalization 10Q (new, human-reviewed):** 5/5 supported-answer proxy, 1/1 correct partial, 4/4 correct abstentions, 0 invalid citations, 0 failures. Retrieval offset metrics not calculable.
- Datasets have **different composition/denominators** (15 vs 10; CI includes offset-grounded retrieval metrics; generalization includes partial-answer case and no offset evidence units). **Not combined into one score.**

## 7) Limitations / NOT VERIFIED

- Offset-based Recall@5/Precision@5/MRR@5 for generalization: **NOT CALCULABLE** (approved artifact lacks offset-level evidence units).
- “Correctly answered” for answerable cases is a **supported-answer proxy**, not human semantic grading. Manual spot-check found **SB-08 completeness gap** (missing 3 enumerated special cases) and **SB-05 partial completeness** (missing some 3.6.1 conditions) despite being answered/supported by citations.
- SB-10 answer is semantically relevant but fragmented/noisy (includes irrelevant 4.3.4 citation).
- U07 includes noisy adjacent time-limit/processing-fee evidence; qualification prevents false guarantee (acceptable per approved behavior) but selection noise remains.
- No live Gemini generation run; extractive only.
- No reranker. No deploy. No live collection mutation.

## 8) Files created / modified

Created:
- `evaluation/generalization_v1.json` (versioned human-reviewed 10-case dataset)
- `evaluation/generalization_eval.py` (evaluation-only runner for partial/unanswerable schema; no production changes)
- `evaluation/results/phase5_generalization_v1/report.json`
- `evaluation/results/phase5_generalization_v1/summary.md`
- `evaluation/results/phase5_ci_regression_control/` (CI regression control run output)
- `docs/PHASE5_GENERALIZATION_EVAL_2026-12-04.md`

Modified: none (no production code, no existing datasets, no historical results overwritten).

Tests/validation evidence:
- Dataset validation script: PASS (10 cases, IDs/classifications/evidence/answers/approval flags).
- `python -m py_compile evaluation/generalization_eval.py`: PASS.
- CI regression control (existing harness): PASS, no regression vs Phase 4.
