# Final RAG Quality Closeout

**Date:** 2026-12-07  
**Status:** Final authorized quality-improvement iteration (no further iteration).  
**Scope:** Smallest evidence-backed fixes for Q10/Q12 evidence completeness and UNANS-P1/P2 false-answer guard; final verification + honest readiness assessment. No deployment, no commit/push, no Weaviate mutation/reindex, no corpus/chunking/GT/eval-definition changes, no embedding/retrieval-config changes.

## 1. Confirmed root causes

### Q10 (3.6.8 procedure incomplete in Gemini context)
- Previous fix surfaced 3.6.8, but only 2/4 sentences were selected: FCFS (sentence 1) and discussion (sentence 3).
- Missing: Government-priority (sentence 2) and API/AP S4 fallback (sentence 4).
- Cause: conflict-procedure candidate detection required per-sentence pattern match; sentences 2/4 did not match same-orbit/discussion pattern. Also helper used `orbit` token but corpus text contains PDF extraction artifact `same or bit spectrum` (`orbit` absent) — so whole-hit conflict-procedure detection returned false in `_is_conflict_procedure_candidate` (boost path had been partially fixed earlier; helper had not).
- Result before this fix: Gemini answered only discussion step.

### Q12 (4.2 selected but incomplete evidence / wrong prior selection)
- Selection now preferred 4.2 over 3.2 (previous fix). But selected context contained only 4.2 part_0 first statement plus 4.1 and 3.2; 4.2 part_1 and remaining 4.2 part_0 sentences were not selected.
- Cause: definition-intent fallback (when no heading-aligned literal definition candidate exists) fell through to normal selection, which picked isolated statements by score rather than keeping the subject-matched section complete.
- Result before this fix: Gemini answered with only 4.2 first sentence.

### UNANS-P1 / UNANS-P2 (false answers)
- Both passed pipeline and lexical guard (`selected_lexical_support=0.5714 >= 0.5`) because evidence was topically related.
- UNANS-P1 asked for an exact fee amount; evidence contained only “reasonable fee” (no amount). 
- UNANS-P2 asked for specific 5G mobile frequency bands; evidence contained satellite spectrum bands but no `5g` anchor.
- Cause: no pre-generation specific-fact sufficiency check; topical lexical overlap was treated as factual sufficiency.
- Result before this fix: Gemini generated unsupported/out-of-scope answers.

## 2. Files changed (minimal)

- `src/rag_core/pipeline.py`
  - Fixed conflict-procedure whole-hit detection to handle `same or bit spectrum` artifact in `_is_conflict_procedure_candidate`.
  - When procedure-conflict intent matches a conflict-procedure hit, treat all sentences from that hit as forced candidates (complete procedure) and allow bounded selection room (`max(max_answer_sentences, 6)`) so the full 3.6.8 procedure can survive.
  - In definition-intent fallback (subject tokens present, no heading-aligned literal definition candidate), select the best subject-heading-matched section and keep all its candidate statements (same section, including part chunks) in source order. This keeps 4.2 part_0+part_1 together for Q12 without global context increase.
- `src/rag_app/service.py`
  - Added conservative `_specific_fact_gap_reason(...)` pre-generation sufficiency check (no threshold change):
    - exact-value cues (`exact amount/fee/price/cost/number`, `how much`, `what amount`) require concrete numeric/currency/unit evidence; otherwise abstain.
    - specific-entity cues (`which specific`, `specific frequency/band(s)`, `allocated to`) require distinctive anchors (e.g. `5g`/digit+g/LTE/NR tokens) to appear in selected evidence; if all strong anchors absent, abstain.
  - Wired into existing guard path before Gemini (`guard_abstain` + reason) when lexical support already passed.
  - Minor: local `import re as _re` inside helper (no new dependency).
- `tests/test_evidence_selection_regressions.py`
  - Strengthened Q10 to assert all 4 procedure elements (FCFS, Govt priority, discussion, API/AP S4 fallback).
  - Strengthened Q12 to assert 4.2 primary, key 4.2 part_0 elements, and 4.2 part_1 presence.
- `tests/test_answerability_guard_regression.py`
  - Added focused regressions for UNANS-P1 exact-amount gap and UNANS-P2 missing-5G-anchor gap.
  - Added controls: normal answerable questions not blocked; specific-entity question not blocked when anchor present.

No prompt/threshold/retrieval/expansion/config/corpus/GT/Weaviate changes.

## 3. Before/after (focused)

| Case | Before (latest Gemini validation / 35Q) | After (final 35Q) | Verdict |
|---|---|---|---|
| Q04 INSAT user sectors | 35Q: incomplete/tautological. Focused fix: complete (a)-(d). | Complete (a)-(d), cites 2.4.1. | **Validated** |
| Q10 3.6.8 multiple applicants new/unplanned bands | 35Q: wrong focus (3.6.7/9/10). Focused: 3.6.8 reached but only discussion sentence answered; missing FCFS/Govt priority/API fallback. | All 4 3.6.8 procedure sentences selected locally and present in final selected chunk; Gemini answer cites 3.6.8 but uses only discussion + API fallback sentences; still omits FCFS and Govt-priority statements. | **Partially validated** |
| Q12 international satellite communication services | 35Q: wrong 3.2 definition cited. Focused: 4.2 selected first but answer used only first sentence. | 4.2 part_0+part_1 selected; Gemini cites 4.2 (part_0/part_1) and includes service examples + MMSS/AMSS; still omits “existing practice…” / off-shoots eligibility / international-agreements+promotion conditions. 3.2 not used. | **Partially validated** |

## 4. Unanswerable answerability results (final 35Q)

| ID | Expected | Final | Guard/reason | Note |
|---|---:|---:|---|---|
| UNANS-01 Capital of France | abstain | abstained | guard False (pipeline/retrieval insufficient) | Correct |
| UNANS-03 GST rate | abstain | abstained | guard False | Correct |
| UNANS-11 Highway speed limit | abstain | abstained | guard False | Correct |
| UNANS-P1 Exact SATCOM license fee amount | abstain | abstained | **guard True** `specific_fact_missing:requested_exact_value_not_in_evidence` | **Fixed** (was false answer) |
| UNANS-P2 Specific 5G mobile bands in India | abstain | abstained | **guard True** `specific_fact_missing:requested_entity_not_in_evidence` | **Fixed** (was false answer) |

Notes: the 35-entry suite contains duplicate rows for UNANS-01/03/11 (same as previous artifact) — 8 abstention rows total, 5 unique unanswerable IDs; all abstained. UNANS-P1/P2 responses still carry pipeline citations in the response object but are abstained with no generation claims/Gemini call.

## 5. Citation audit (manual, claim-level sample)

Scope: final 35Q run; manual inspection of Q04,Q08,Q10,Q12,Q13 + UNANS-P1/P2. No LLM judge.

| Case | Claim/citation check | Result |
|---|---|---|
| Q04 | Single claim cites [1] -> 2.4.1; text matches 2.4.1 list. | Supported |
| Q08 | 3 claims cite 3.4.1/3.4.2/3.4.3; each matches cited clause. | Supported |
| Q10 | 2 claims cite 3.6.8; both supported by 3.6.8 sentences. Missing claims for FCFS and Govt-priority (present in evidence but not generated). | **Partially supported / incomplete** (no wrong citation; incomplete coverage) |
| Q12 | 2 claims cite 4.2 part_0 and 4.2 part_1; both supported. Missing key 4.2 conditions/eligibility/practice statements. | **Partially supported / incomplete** |
| Q13 | 2 claims cite 4.3.1 and 4.3.3; supported. Missing 4.3.2 and 4.3.4 though selected. | **Supported but incomplete** (generation omission) |
| UNANS-P1/P2 | Abstained before Gemini; no generated claims. | No unsupported generation |

**Limitations (explicit):** app validates citation IDs/metadata resolution only (`app_resolved`, `invalid_source_ids`, `uncited_claims`). It does **not** semantically verify that cited text fully supports claim meaning. No second LLM judge / lexical semantic verifier added (would be unvalidated/risky).

## 6. Focused regression results

Command: `PYTHONPATH=. python -m pytest tests/test_evidence_selection_regressions.py tests/test_answerability_guard_regression.py -q`

Result: **15 passed** (5 selection + 10 guard regressions/controls).

## 7. Full deterministic suite

Command: `PYTHONPATH=. python -m pytest tests -q -k "not real_index"`

Result: **447 passed, 1 deselected, 54 warnings**.

## 8. Final 35-question Gemini evaluation

Artifact: `evaluation/results/gemini_e2e_35q_final_20261207T083725Z/` (`config_snapshot.json`, `results.json`, `summary.json`).

Config (same as previous run, process-env override only): Weaviate `SatcomNgpClauseRefExpV1`, dense, alpha 0.75, top_k 5, expansion enabled, `gemini-flash-lite-latest`, temp 0.0, max_output_tokens 1024, sufficiency threshold 0.5, Gemini allow/mode overridden in process env only.

| Metric | Previous 35Q (20261207T035927Z) | Final 35Q (20261207T083725Z) |
|---|---:|---:|
| Total entries | 35 | 35 |
| Gemini calls | 29 | 26 |
| Errors | 0 | 0 |
| Answerable answered | 27/27 | 27/27 |
| Unanswerable abstained | 6/8 | **8/8** |
| False abstentions | 0 | 0 |
| False answers (unanswerable) | 2 (UNANS-P1,P2) | **0** |

Comparison note: lower Gemini calls are expected because UNANS-P1/P2 are now abstained before Gemini by guard.

## 9. Regressions / unresolved issues

- **Q10 incomplete answer (unresolved):** 3.6.8 full procedure is selected, but Gemini output omitted FCFS and Government-priority sentences; answer includes only discussion + API fallback. Selection improved; generation completeness not fully reliable.
- **Q12 incomplete answer (unresolved):** 4.2 part_0+part_1 selected and 3.2 not used; Gemini omitted key 4.2 practice/eligibility/agreements/promotion elements.
- **Q13 generation completeness regression (observed):** selected evidence contains all 4 categories (4.3.1-4.3.4) as before, but Gemini answer included only 4.3.1 and 4.3.3 (previous run listed all 4). Selection preserved; generation omitted items.
- **Citation semantic verification limitation:** ID/metadata resolution only; no semantic claim-support verifier.
- **Guard heuristic limitation:** specific-fact gap check is conservative/rule-based (exact-value cues and strong 5G/LTE/NR-style anchors). It fixes UNANS-P1/P2 but is not a general semantic sufficiency proof.
- **35Q artifact contains duplicate UNANS IDs** (pre-existing dataset artifact).

## 10. Verdict

**Quality improvements partially validated.**

- Validated: Q04 complete-list answer; UNANS-P1/P2 false answers eliminated by conservative pre-generation guard; no deterministic regressions (447 passed).
- Partially validated: Q10/Q12 selection completeness improved and correct clauses reached Gemini, but generated answers remain incomplete on key required elements.
- Not ready to claim reliable RAG quality for procedure/definition completeness or semantic citation support without further evidence-backed generation/verification work (outside this final authorized iteration).

**Stop condition met:** final evaluation and closeout report produced; no further iteration requested/performed.