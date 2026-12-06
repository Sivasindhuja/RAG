# Phase 4 Report — RAG Quality Fixes and Reranker Evaluation (2026-12-04)

## 0. Baseline / safety

- Repo: `C:\Users\sindh\Downloads\RAG_Weaviate_updated\RAG` (git `e8c0ebe`, dirty pre-existing + Phase 2/3/4 local changes). No destructive git ops, no broad staging, no secrets read/printed.
- No live Weaviate collection mutated/deleted/re-indexed. No `.env` read/printed.
- Baseline before Phase 4 changes: **413 passed, 1 deselected** (`pytest -q -k "not real_index"`). Approved 15Q baseline preserved at `evaluation/results/ci_phase2_dense_guarded/report.json`.
- Production defaults kept: dense retrieval, k=5, hierarchy expansion, Phase 2 guards.

## 1. SB-05 — FDI conditions / missing evidence (FIXED)

**Question (draft SB-05):** “Is the 74% foreign direct investment limit for an Indian Satellite System applicant absolute? If not, what exception and approval conditions apply?” (expected 3.6.1).

### Root cause (evidence)

Dense retrieval (k=5) retrieved correct 3.6.1 chunks at rank 1 (`3.6.1 part_0`, dist 0.2919) and rank 2 (`part_1`, 0.3828); irrelevant `ARTICLE-4 BODY` also appeared (rank 3).

Candidate scoring (real pipeline scoring, same query/candidates) showed required evidence was present but ranked below the 3-sentence selection budget:
- rank 1 score 10.098: `3.6.1 part_1` fragment (“…foreign direct investment should be brought down to the extent of 74 per cent or less.”) — relevant condition.
- rank 2 score 8.644: `3.6.1 part_0` fragment (74% cap context) — fragmented.
- rank 3 score 8.126: `ARTICLE-4 BODY part_1` DTH/broadcast licensing — **irrelevant superficial lexical overlap** (satellite/licensed/Indian).
- rank 5 score 7.545: `3.6.1 part_1` “CAISS may also consider authorizing…” — **key exception/approval condition** (dropped).
- rank 7 score 7.208: `3.6.1 part_0` “However, CAISS may license…100 per cent foreign direct investment…” with 5-year condition — **key exception** (dropped).
- rank 8 score 6.876: `3.6.1 part_0` “The Foreign Direct Investment (FDI) in such a Company shall not exceed 74 per cent.” — **core 74% limit** (dropped).

**Exact failure mechanism:** selection budget was fixed to `max_answer_sentences=3` (default). The top-3 included an irrelevant 4.2/Article-4 DTH fragment and missed the 74% limit + 100% FDI exception + 5-year/CAISS condition sentences. Selected lexical support became 0.4615 < 0.5, triggering the answerability guard (**false abstention**). The lexical threshold was not the root cause; it was a downstream symptom of incomplete/noisy selection.

### Fix (small, robust)

`src/rag_core/pipeline.py` (`_select_evidence`): for **multi-part questions** (2+ question marks, or “if not”, or exception+condition/approval/apply, or “and what/how”) increase evidence budget from default 3 to `max(maximum, 8)`. This preserves sentence boundaries/canonical offsets/metadata (no chunking changes) and does not lower the global answerability threshold.

### Result (same query, dense k=5)

- Before: abstained, sel_lex 0.4615, selected evidence missed 74%/CAISS/5-year sentences and included irrelevant 4.2.
- After: **answered**, sel_lex 0.5385. Selected evidence includes 74% limit, 100% FDI CAISS exception, 5-year bring-down condition, and CAISS foreign-company authorization condition (plus some noisy 4.2 context remains; citation points to real source).

### Regression test

`tests/test_q08_q13_regressions.py::test_sb05_multipart_fdi_question_keeps_limit_and_exception` (deterministic) reproduces the multi-part FDI question and asserts answer is not abstained and contains 74% limit, 100% FDI exception, and 5-year condition.

## 2. HOLDOUT-U07 — mixed supported/unsupported components (FIXED, conservative)

**Question:** “Which authority issues satellite authorisations, and what is the maximum processing time in days guaranteed by the policy?”

**Observation:** first component supported by corpus (e.g. 3.4.1/3.5/DOS issuance context); second unsupported (no guaranteed maximum processing time in days). Previous behavior abstained entirely.

### Policy/implementation

`src/rag_app/service.py`:
- Added conservative component split (`_split_question_components`) for explicit multi-ask questions.
- Added per-component lexical support (`_component_support`, reuses existing lexical-support + distinctive-token guard).
- When guard would abstain for low overall support but grounded statements exist and components are mixed (>=1 supported, >=1 unsupported by threshold), return **partial answer**: keep grounded supported statements/citations; append explicit qualification: “The provided corpus does not specify or guarantee: …”. No invented numbers/facts.
- Full abstention retained when no meaningful component is supported.

### Result (same query, dense k=5)

- Before: abstained (overall sel_lex 0.4), no answer.
- After: **answered (partial)**, keeps DOS authorisation evidence/citations and appends explicit qualification that corpus does not specify/guarantee “maximum processing time in days guaranteed by the policy”.
- Safety note: selected evidence still contains nearby “time-limit/processing fee” sentences (lexical overlap) but answer explicitly qualifies the unsupported requested guarantee; no number/guarantee invented.

### Tests

`tests/test_q08_q13_regressions.py`:
- `test_partial_answer_helpers_split_and_qualify`
- `test_partial_answer_component_support_distinguishes_supported_and_unsupported`

(Helper-level deterministic tests; real query manually verified. Full service integration test with fake index was attempted but not kept due brittle fake wiring; not claimed.)

## 3. Reranker investigation (BLOCKED for native Cohere on this collection)

Read-only inspection (no secrets printed):

- Weaviate version: **1.40.5** (cloud).
- Cluster modules include `reranker-cohere` (and other rerankers).
- Collection: `SatcomNgpClauseRefExpV1` (active). **`reranker_config=None`**.
- Query-time rerank attempt (`near_text` + `Rerank(prop="text", query=q)`, limit 10, read-only): **FAILED** with `WeaviateQueryError` “unknown capability: rerank”.
- No collection config changes made. Cohere API key presence in cluster env not exposed/verified.

**Conclusion:** native Weaviate Cohere reranker is **BLOCKED / NOT AVAILABLE** for the current collection configuration (module listed globally, but collection not configured and query-time rerank capability unavailable). Per instructions, no live collection mutation was performed.

**Local cross-encoder:** `sentence-transformers 3.0.1` and `cohere 6.1.0` packages installed locally; model download/runtime not verified (would require external model download / unmanaged runtime). Not executed. Reranker experiment not promoted.

## 4. Regression / approved evaluation

- Deterministic tests: **414 passed, 1 deselected, 54 warnings** (`PYTHONPATH=. python -m pytest tests -q -k "not real_index" --maxfail=10`).
- New/updated regression tests pass (6 in `tests/test_q08_q13_regressions.py`, plus SB-05 case).
- Approved 15Q eval (`evaluation/ci_golden_dataset.json`, dense, extractive, k=5): `evaluation/results/ci_phase4_dense_guarded/report.json`.

| Metric | Phase 2 baseline | Phase 4 |
|---|---:|---:|
| recall@5 | 0.9028 | 0.9028 |
| precision@5 | 0.2333 | 0.2333 |
| mrr@5 | 0.7639 | 0.7639 |
| evidence_coverage | 0.9028 | 0.9028 |
| supported_answer_rate | 0.8333 | 0.8333 |
| citation_support_rate | 0.4688 | 0.4688 |
| abstention_accuracy | 1.0 | 1.0 |
| invalid_citations | 0 | 0 |
| failure_rate | 0.0 | 0.0 |

Per-question (known): Q08 answered (recall@5 0.3333, mrr@5 0.3333, evidence assembled by expansion as before), Q13 answered (recall@5 0.5), UNANS-11 abstained. No regressions.

## 5. Decision rule / recommendation

- **SB-05:** VERIFIED fixed (root cause evidence + regression test + no threshold lowering).
- **HOLDOUT-U07:** VERIFIED conservative partial-answer behavior implemented (supported part cited + explicit unsupported-part qualification; no invented guarantee). Remaining limitation: noisy adjacent evidence can still be selected; qualification mitigates but selection could be improved later.
- **Reranker:** **BLOCKED/NOT VERIFIED for native Cohere on current collection** (capability unavailable; collection not configured). **NOT recommended for production promotion**. Keep experimental only if/when collection/config/credentials are intentionally validated in a controlled environment.
- **Production default:** retain **dense k=5 + hierarchy expansion + Phase 2 guards**.

## Files changed (this phase)

- `src/rag_core/pipeline.py` — multi-part question evidence-budget bump (SB-05 root-cause fix).
- `src/rag_app/service.py` — mixed-component partial-answerability + explicit unsupported-part qualification.
- `tests/test_q08_q13_regressions.py` — SB-05 regression + partial-answer helper tests.
- `docs/PHASE4_RAG_QUALITY_RERANKER_REPORT_2026-12-04.md` — this report.
- `evaluation/results/ci_phase4_dense_guarded/` — approved eval run (no baseline overwritten).

## Status summary

| Item | Status |
|---|---|
| SB-05 root cause identified | VERIFIED |
| SB-05 fixed + regression test | VERIFIED |
| HOLDOUT-U07 partial-answer policy implemented | VERIFIED (conservative) |
| HOLDOUT-U07 noisy evidence fully eliminated | NOT VERIFIED / remaining limitation |
| Native Cohere reranker availability on active collection | BLOCKED (unknown capability / not configured) |
| Reranker measured improvement | NOT VERIFIED / BLOCKED |
| Approved 15Q no-regression | VERIFIED |
| Full deterministic suite | VERIFIED (414 passed, 1 deselected) |
| Live deploy/Weaviate mutation/Gemini live/Cloudflare | NOT VERIFIED / out of scope |
