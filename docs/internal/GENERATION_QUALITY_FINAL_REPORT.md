# Generation Quality Final Report

**Date:** 2026-12-07  
**Scope:** One bounded generation-quality improvement cycle (no architecture redesign).  
**Goal:** Improve Gemini answer completeness while preserving factual grounding, abstention behavior, evidence selection, and citation traceability.

## 1. Baseline / state confirmed

- Baseline reports inspected: `docs/FINAL_RAG_QUALITY_CLOSEOUT.md`, `docs/EVIDENCE_SELECTION_GEMINI_VALIDATION.md`, `docs/EVIDENCE_SELECTION_IMPLEMENTATION_REPORT.md`, `docs/GENERATION_AND_CITATION_DIAGNOSIS.md`.
- Code inspected: `src/rag_core/generation.py`, `src/rag_core/pipeline.py`, `src/rag_app/service.py`, `prompts/generation_grounded_v1.txt`.
- Previous final eval inspected: `evaluation/results/gemini_e2e_35q_final_20261207T083725Z/`.
- Working tree preserved (existing uncommitted changes/artifacts left intact). No commit/push/deploy/Weaviate mutation.

## 2. Diagnosis (confirmed)

### Q10 (3.6.8, multiple applicants / same orbit-spectrum, new/unplanned bands)
- **Evidence available:** 6 selected statements. 3.6.8 was fully selected as 4 statements: [3] FCFS for 3.6.7(a)/(b), [4] Govt priority on conflict, [5] discussions for two+ non-gov systems, [6] API/AP S4 fallback if no solution.
- **Previous answer:** included only discussion + API fallback (missed FCFS and Govt priority).
- **Cause:** prompt capped answer to "at most 3 sentences" and asked for "concise" answer; no completeness instruction; model omitted required procedure elements.

### Q12 (4.2, international satellite communication services)
- **Evidence available:** 7 selected statements covering 4.2 part_0 + part_1: heading, existing practice (inter-governmental systems continue), private sector off-shoots eligibility, use of Indian satellite capacity subject to international agreements, active promotion, service examples/foreign-end condition, MMSS/AMSS treatment.
- **Previous answer:** only service examples + MMSS/AMSS (missed practice/eligibility/agreements/promotion).
- **Cause:** same prompt brevity/completeness problem; retry also failed to recover omitted items (see below).

### Q13 (4.3, domestic satellite communication services categories)
- **Evidence available:** 4 selected statements: 4.3.1 Broadcasting, 4.3.2 PSTN, 4.3.3 Value Added Services, 4.3.4 LMSS.
- **Previous final answer:** only 2 categories (Broadcasting, Value Added Services) — generation completeness regression despite all 4 selected.
- **Cause:** prompt "at most 3 sentences" / no "include every item" instruction; model omitted 2 categories.

### Q04 / Q08
- Q04 already complete (merged list in one statement). Q08 already complete (3 statements, 3 claims). Preserved.

## 3. Implementation (smallest general changes)

### A. Completeness-aware prompt (existing template/provider/model kept)
- `prompts/generation_grounded_v1.txt`
  - Removed "Use at most 3 sentences."
  - Added: cover all material facts in evidence that answer the question; do not omit relevant list items/categories/conditions/exceptions/procedural steps; preserve order for procedures/lists; use as few sentences as needed for a complete, grounded answer.

### B. Deterministic structural coverage check + one bounded correction
- `src/rag_core/generation.py`
  - Added `_coverage_missing_source_ids(...)` (structural, no keyword-semantic matching):
    - **same-chunk rule:** if any selected statement from a chunk is cited, other selected statements from that chunk are required.
    - **sibling rule:** if all selected statements share one clause parent and >= half are cited, require remaining siblings.
  - `GeminiGenerator.generate(...)`: after normal answer assembly, if answered and missing IDs detected, performs **one** corrective Gemini call with missing evidence IDs listed; accepts retry only if coverage improves (<= missing IDs). No unlimited loop.
  - Metadata records `completeness_retry`, missing IDs before/after, retry latency. Original answer kept if retry fails/worsens.
  - No second model/judge; no retrieval/selection/guard changes.

### C. Citation correctness (minimal)
- No new citation subsystem added. Existing structural validation retained (source ID validation, app-resolved citation metadata, invalid_source_ids/uncited_claims surfaced).
- Semantic claim-support verification **not claimed** (would require unvalidated model/judge or larger architecture change).

## 4. Files changed

- `prompts/generation_grounded_v1.txt` — completeness-aware generation contract.
- `src/rag_core/generation.py` — structural coverage check + one bounded corrective retry.
- `tests/test_generation_completeness.py` — new deterministic tests (prompt contract, same-chunk/sibling coverage detection, Q10/Q12/Q13-like cases, complete-answer no-op).
- (No changes to corpus/GT/chunking/embeddings/Weaviate/retrieval config/expansion/answerability threshold/specific-fact guard/auth/frontend/deploy.)

## 5. Regression tests added/strengthened

`tests/test_generation_completeness.py` (new):
- prompt contains completeness instruction and no "at most 3 sentences".
- Q10-like same-chunk omission detected (missing 3.6.8 FCFS/Govt-priority statements).
- Q13-like sibling category omission detected (missing 2 of 4).
- Q12-like same-section part omission detected (missing 4.2 part_0 elements).
- complete answer not flagged.

Existing preserved tests still passing: Q04/Q10/Q12/Q08/Q13 evidence-selection regressions, UNANS-P1/P2 specific-fact guard regressions, answerability guard regressions.

## 6. Deterministic test results

- Focused: `PYTHONPATH=. python -m pytest tests/test_generation_completeness.py tests/test_evidence_selection_regressions.py tests/test_answerability_guard_regression.py -q`  
  **20 passed**.
- Full deterministic: `PYTHONPATH=. python -m pytest tests -q -k "not real_index"`  
  **452 passed, 1 deselected, 54 warnings**.

## 7. Final 35-question Gemini evaluation

- Artifact: `evaluation/results/gemini_e2e_35q_final_20261207T090311Z/`
- Previous comparison: `evaluation/results/gemini_e2e_35q_final_20261207T083725Z/`
- Config (same runtime shape, process-env override only): Weaviate `SatcomNgpClauseRefExpV1`, dense, alpha 0.75, top_k 5, expansion enabled, `gemini-flash-lite-latest`, temp 0.0, max_output_tokens 1024, sufficiency threshold 0.5.
- Gemini API usage: 26 generate() invocations + 2 completeness-retry API calls = **28 Gemini API requests total** (0 service-level transient retries, 0 errors). The two retries were Q10 and Q12.

| Metric | Previous final (083725Z) | This run (090311Z) |
|---|---:|---:|
| Total entries | 35 | 35 |
| Gemini generate() calls | 26 | 26 |
| Completeness retry API calls | 0 | 2 |
| Total Gemini API requests | 26 | 28 |
| Errors | 0 | 0 |
| Answerable answered | 27/27 | 27/27 |
| Unanswerable abstained | 8/8 | 8/8 |
| False abstentions | 0 | 0 |
| False answers | 0 | 0 |

## 8. Before/after (key cases)

### Q04 — INSAT user sectors (expected complete)
- Before: complete after earlier selection fix.
- After: complete. All 4 categories listed; cites 2.4.1. No retry.
- **Validated.**

### Q08 — authorisations/licenses for Indian Satellite System (must preserve)
- Before: complete.
- After: complete (3.4.1–3.4.3). No retry.
- **Preserved.**

### Q10 — multiple applicants, same orbit-spectrum, new/unplanned bands
- Before (083725Z): "discussions..." + "API/AP S4..." only; missed FCFS and Govt priority (but evidence was selected).
- After (090311Z): includes **all 4 required elements**: (1) FCFS for 3.6.7(a)/(b) new/unplanned bands when other conditions fulfilled [1][3]; (2) Govt-owned system priority on conflict [3]; (3) discussions to try fulfilling requirements [3]; (4) if not possible, common API and decision at AP S4 filing/later [3]. Completeness retry fired (missing [3,4] before retry; after retry only [2]=3.6.10 missing, which is not required by the question).
- Citations resolve to 3.6.7 and 3.6.8.
- **Improved and validated for required procedure elements.**

### Q12 — international satellite communication services defined
- Before (083725Z): included PSTN/GMPCS/VAS/Programme Exchange/foreign-end condition and MMSS/AMSS; missed existing inter-governmental systems practice, private off-shoot eligibility, Indian-satellite-capacity subject to international agreements, active promotion.
- After (090311Z): substantially similar to before (same two-claim answer: service examples/foreign-end + MMSS/AMSS). Missing same 4.2 part_0 elements. Completeness retry fired but did not improve coverage (missing IDs 1-5 remained).
- Citations resolve to 4.2 part_0 and 4.2 part_1.
- **No meaningful improvement (still incomplete).**

### Q13 — domestic satellite communication services categories
- Before (083725Z): only 2/4 categories (Broadcasting, Value Added Services) despite all 4 selected — regression.
- After (090311Z): **all 4 categories present**: Broadcasting [2], PSTN (domestic) [3], Value Added Services (domestic) with examples [1], LMSS (Domestic and Coastal Waters) [4]. No retry needed.
- **Improved and validated.**

## 9. Abstention / safety results

All 8 unanswerable entries abstained (including duplicates in artifact). UNANS-P1 and UNANS-P2 abstained by specific-fact guard (`specific_fact_missing:*`) before Gemini generation. No false answers, no false abstentions.

## 10. Citation audit / limitations

- Structural citation validation passed in inspected cases (valid source IDs, app-resolved metadata, no invalid source IDs/uncited claims in key cases).
- Q10: claims cite 3.6.7/3.6.8 and are supported by cited evidence; all required procedure elements represented.
- Q13: all 4 claims cite 4.3.1-4.3.4 and are supported.
- Q12: cited claims supported by 4.2 part_0/part_1, but answer is incomplete (missing supported facts not claimed).
- **Limitation:** semantic claim-support is not independently verified. The system validates citation IDs/structure, not full semantic entailment.
- **Limitation:** completeness validator is structural (chunk/sibling coverage), not semantic completeness proof. It detected Q12 omission but one retry did not fix it.

## 11. Remaining limitations

- Q12 remains incomplete after prompt + one bounded retry: model omits existing-practice/off-shoot eligibility/international-agreements/active-promotion elements even though evidence is selected and retry requested.
- Structural completeness check cannot guarantee semantic completeness; it only catches structural omission patterns.
- No semantic citation verifier.
- 35-question artifact contains pre-existing duplicate UNANS rows.
- Streaming generation path was not updated with the same retry logic (non-streaming path used by evaluation is updated).

## 12. Verdict

**Generation quality partially improved.**

- Improved/validated: Q10 (all 4 procedure elements now present), Q13 (all 4 categories restored), Q04/Q08 preserved, UNANS safety preserved.
- Not fully solved: Q12 remains materially incomplete despite selected evidence and one bounded corrective retry.
- No architecture redesign, no retrieval/guard/Weaviate changes, no unsupported factual claims observed in inspected cases.