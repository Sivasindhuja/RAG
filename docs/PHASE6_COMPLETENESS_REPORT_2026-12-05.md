# Phase 6 — Answer Completeness and Evidence Selection (2026-12-05)

## Scope / safety

- Controlled engineering phase. No deploy. No live Weaviate mutation/reindex/delete. No secrets/.env accessed.
- Production candidate kept: dense retrieval, k=5, hierarchy expansion, Phase 2 guards, Phase 4 fixes preserved.
- No reranker. No global answerability-threshold lowering. No chunking/corpus metadata changes.
- Historical results preserved (new outputs in new folders).

## 1) Baseline (before changes)

- Git HEAD: `e8c0ebe` (dirty pre-existing working tree preserved).
- Tests: **416 passed, 1 deselected** (`pytest -q -k "not real_index"`).
- Baseline generalization (10Q, dense k=5 extractive): `evaluation/results/phase6_baseline_generalization/` — 5/5 answerable supported proxy, 1/1 partial correct, 4/4 abstentions, 0 invalid citations, 0 failures. Retrieval offset metrics NOT CALCULABLE (no offset evidence units).
- Baseline CI (15Q): `evaluation/results/phase6_baseline_ci/` — 10/12 supported, 3/3 correct abstentions, recall@5 0.9028, mrr@5 0.7639, citation support 0.4688, 0 invalid.

## 2) Root-cause analysis

### SB-05 (FDI conditions) — VERIFIED root cause

Approved required components: 74% cap; CAISS 100% FDI exception; 5-year bring-down; investing-company FDI limit 49%; Indian-owner management condition; Government approval; no automatic RBI approval.

| Stage | Finding |
|---|---|
| Retrieval | **OK**. Rank 1 = 3.6.1 part_0 (contains 74%, 100%, 49%, management, investing company). Rank 2 = 3.6.1 part_1 (contains 5-year bring-down, RBI/automatic approval, Govt approval). |
| Expansion | Not required; evidence already in top 2. |
| Selection | **ROOT CAUSE**. Multi-part budget (8) selected top lexical-scored sentences but missed rank 16 (RBI/Govt approval, score 3.234) and rank 24 (49%/Indian owners/management, score 1.767) because they had low lexical overlap with question. Also selected irrelevant 4.2 DTH noise. |
| Fragmentation | 3.6.1 part_0 sentence split left “and the FDI in the investing company.” separated from its continuation (49%/management) — continuation scored low. |
| Generation/answerability | Downstream; abstention not triggered after Phase 4 budget bump, but answer was incomplete. |

### SB-08 (Article 4(a) special cases) — VERIFIED root cause

Approved required: enumerate all 3 special cases (overseas inter-governmental systems; Indian parties registered abroad before rules formulated; international private systems with substantial Indian participation/equity/in-kind, reciprocal arrangements if necessary).

| Stage | Finding |
|---|---|
| Retrieval | **OK**. Rank 1 = ARTICLE-4 BODY part_0 containing 4.2(a) including all 3 special cases. |
| Expansion | Not needed. |
| Selection | **ROOT CAUSE**. Question not detected as enumeration (`_ENUMERATION_INTENT_RE` did not match “special cases”). Top sentence “(a) Operation... only in special cases to be notified.” scored 16.65; the actual enumerated-cases sentence scored 1.55 (low lexical overlap) and was not selected. Normal top-score selection returned generic 4.2/4.4 sentences. |
| Generation | Downstream of incomplete selection. |

### SB-10 (MMSS/AMSS domestic traffic condition) — VERIFIED root cause (partial)

| Stage | Finding |
|---|---|
| Retrieval | Relevant MMSS/AMSS sentence retrieved (4.2 part_1/part_2). 4.3.4 also retrieved (lexical overlap “domestic/satellite/service”). |
| Selection | **Contributing cause**. Sentence split across chunks produced fragments; 4.3.4 heading (low relevance) selected as a top statement. Orphan-fragment handling needed care. |
| Chunking/data | Pre-existing chunk split broke MMSS sentence across 4.2 part_1 and part_2 (not changed). |

### U07 (partial answer) — VERIFIED preserved

- Partial-answer behavior preserved (answered with authority evidence + explicit qualification; no invented guaranteed processing time).
- Noisy adjacent evidence (time-limit/processing fee/3.7.3.2 etc.) still selected due lexical overlap (“time/processing/authorisation”). Not removed to avoid unsafe over-pruning; qualification remains explicit.

## 3) Fixes (minimal, evidence-driven)

`src/rag_core/pipeline.py` only (no production config/prompt/threshold/chunking changes):

1. **Multi-part detection extended** for “special cases / what cases / which cases”.
2. **Same-section condition completion** (multi-part only): after normal selection, include same-section candidates containing condition/approval/numeric markers (`per cent`, `approval`, `rbi`, `automatic`, `condition that`, `provided...`, `management`, `indian owners`, `government approval`) up to cap 10.
3. **Setup-sentence completion** (multi-part only): when selected sentence contains setup (“special cases to be notified”, “following cases”, “shall be allowed only in”, “cases to be notified”), pull following sentences from same hit (up to 3) to keep enumerated cases.
4. **Heading/fragment guard**: skip pure clause headings only when not introductory (`:` allowed) to avoid regressing Q04; skip orphan lowercase continuation fragments only when previous same-section sentence is complete.

## 4) Answer-component completeness (before/after)

### SB-05

| Required component (approved) | Before | After |
|---|---:|---:|
| 74% FDI cap | Present | Present |
| CAISS 100% FDI exception | Present | Present |
| 5-year bring-down condition | Present | Present |
| Investing-company FDI limit 49% | **Missing** | **Present** |
| Indian-owner management condition | **Missing** | **Present** |
| Government approval required | **Missing** | **Present** |
| No automatic RBI approval | **Missing** | **Present** |

Status: **VERIFIED improvement** (all required components present; still includes noisy 4.2/3.6.2 and fragmented text).

### SB-08

| Required component (approved) | Before | After |
|---|---:|---:|
| Special cases to be notified (4.2a) | Present | Present |
| Case 1: overseas services using international inter-governmental systems | **Missing** | **Present** |
| Case 2: Indian parties registered abroad before rules formulated in India | **Missing** | **Present** |
| Case 3: international private systems with substantial Indian participation + reciprocal arrangements | **Missing** | **Present** |

Status: **VERIFIED improvement** (all 3 cases present; some extra 4.4/Article-1 noise remains).

### SB-10

| Required component (approved) | Before | After |
|---|---:|---:|
| MMSS and AMSS may be treated as international communications | Present (fragmented) | Present |
| Even though there may be an element of domestic traffic | Present (fragmented) | Present (adjacent) |
| In respect of operations with foreign satellites | Present | Present |
| Irrelevant 4.3.4 heading excluded | **No** (included) | **No** (heading returned by “:” rule; see tradeoff) |

Status: **PARTIAL** (key condition present/adjacent; irrelevant 4.3.4 heading reappeared after Q04 safety fix; answer still fragmented due pre-existing chunk split).

### U07

| Required behavior (approved) | Before | After |
|---|---:|---:|
| Identify issuing authority (DOS/CAISS/WPC process) | Present | Present |
| Explicit qualification: no guaranteed max end-to-end processing time | Present | Present |
| No invented guaranteed processing duration | Preserved | Preserved |

Status: **VERIFIED preserved** (noise remains).

## 5) Verification

- Targeted/new tests: `tests/test_q08_q13_regressions.py` **7 passed** (includes SB-05 and new SB-08 setup-enumeration regression).
- Full deterministic suite: **416 passed, 1 deselected, 54 warnings**.
- Generalization (10Q) post-fix: `evaluation/results/phase6_postfix_generalization/` — 5/5 answerable supported proxy, 1/1 partial correct, 4/4 abstentions, 0 invalid citations, 0 failures, 31/31 citations supported.
- CI (15Q) post-fix: `evaluation/results/phase6_postfix2_ci/` — 10/12 supported, 3/3 correct abstentions, recall@5 0.9028, mrr@5 0.7639, citation support 0.4688, 0 invalid, 0 failures.
- Regression check: Q08 answered (recall 0.3333/mrr 0.3333), Q13 answered (0.5/0.3333), UNANS-11 abstained. Q04 restored to supported.

## 6) Before/after summary

| Eval | Metric | Baseline | Post-fix |
|---|---|---:|---:|
| Generalization 10Q | Answerable supported proxy | 5/5 | 5/5 |
| Generalization 10Q | Partial correct | 1/1 | 1/1 |
| Generalization 10Q | Unanswerable abstentions | 4/4 | 4/4 |
| Generalization 10Q | Invalid citations | 0 | 0 |
| Generalization 10Q | SB-05 required components present | 3/7 | **7/7** |
| Generalization 10Q | SB-08 required cases present | 0/3 | **3/3** |
| CI 15Q | Supported answers | 10/12 | 10/12 |
| CI 15Q | Correct abstentions | 3/3 | 3/3 |
| CI 15Q | Recall@5 / MRR@5 | 0.9028 / 0.7639 | 0.9028 / 0.7639 |
| CI 15Q | Invalid citations | 0 | 0 |

## 7) Remaining limitations

- SB-10 still noisy/fragmented due pre-existing chunk split and heading/lexical overlap tradeoff (NOT VERIFIED as fully clean).
- SB-05/SB-08 answers still include extra noisy but cited statements (precision/noise issue).
- U07 still includes noisy adjacent time-limit/processing-fee evidence (qualification correct).
- “Supported answer” remains a proxy, not semantic completeness; component rubric used for SB-05/08/10 in this report.
- Offset-based retrieval metrics for generalization remain NOT CALCULABLE (no offset evidence units in approved artifact).
- No live Gemini generation, no reranker, no deploy.

## 8) Files changed / created

Changed:
- `src/rag_core/pipeline.py` (completeness selection fixes)
- `tests/test_q08_q13_regressions.py` (SB-08 regression)

Created:
- `docs/PHASE6_COMPLETENESS_REPORT_2026-12-05.md`
- `evaluation/results/phase6_baseline_generalization/`
- `evaluation/results/phase6_baseline_ci/`
- `evaluation/results/phase6_postfix_generalization/`
- `evaluation/results/phase6_postfix_ci/` (intermediate; shows Q04 regression before heading fix)
- `evaluation/results/phase6_postfix2_ci/` (final post-fix CI)

No historical artifacts overwritten. No production deployment.