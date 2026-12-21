# Evidence Selection Implementation Report

## Scope
Targeted fixes for Q04/Q10/Q12 evidence-selection failures documented in `docs/EVIDENCE_SELECTION_DIAGNOSIS.md`. No retrieval/config/prompt/guard-threshold/corpus/Weaviate changes.

## Root causes (confirmed)
- **Q04:** 2.4.1 chunk contained full (a)-(d) list, but selected statement was only intro heading ending with `:`; list items were not preserved as the same evidence unit.
- **Q10:** 3.6.8 was retrieved/assembled but lost to 3.6.7/3.6.9/3.6.10. Conflict-procedure signal was split across sentences and PDF text had `same or bit spectrum` spacing artifact; score/ratio/cap prevented inclusion.
- **Q12:** definition-intent branch selected literal `shall be defined as` statement (3.2 Indian Satellites) over 4.2 because 4.2 is not a strict definition statement and 3.2 had lexical/definition match but wrong subject.

## Files changed
- `src/rag_core/pipeline.py` — minimal selection fixes only.
- `tests/test_evidence_selection_regressions.py` — new focused regressions.

## Fixes
### A (Q04) list preservation
- Added `_expand_list_intro_candidates()`: when a selected unit ends with `:` and same chunk has contiguous list items (`(a)`, `-`, numbered etc.), merge intro + list items into one selected evidence unit (same chunk, bounded to contiguous list).

### B (Q10) conflict-procedure survival
- In procedure-conflict boost: normalized spacing and handled `same or bit spectrum` artifact; boosted conflict-resolution clause sentences when hit is the same-orbit/applicants/first-come-first-served procedure.
- In `_select_candidates`: for procedure-conflict intent, allow conflict-procedure candidates to survive sibling ratio/cap pressure (bounded max +4, swap only for missing conflict procedure candidate). No keyword boost for unrelated questions.

### C (Q12) subject-aligned definition fallback
- Definition-intent branch: if subject tokens exist, prefer heading-aligned literal definition candidates; if none are heading-aligned, fall back to normal selection (allows 4.2 to win). Restores original heading-alignment preference (kept existing test passing).

## Before/after (pipeline replay, no Gemini)

| Q | Before (selected IDs) | After (selected IDs) |
|---|---|---|
| Q04 INSAT user sectors | 2.4.1 (intro only), 2.4.2, 2.3.1 | 2.4.1 **intro + (a)-(d) merged**, 2.4.2, 2.3.1 |
| Q10 new/unplanned bands multiple applicants | 3.6.7, 3.6.10, 3.6.9 (3.6.8 missing) | 3.6.7, 3.6.8, 3.6.8 (conflict procedure present) |
| Q12 international satcom services defined | 3.2 only | 4.2 part_0, 4.1, 3.2 (4.2 primary) |
| Q08 (regression check) | 3.4.1-3.4.3 present | 3.4.1, 3.4.2, 3.4.3 present |
| Q13 (regression check) | 4.3.1-4.3.4 present | 4.3.3, 4.3.1, 4.3.2, 4.3.4 present |

## Tests
- New: `tests/test_evidence_selection_regressions.py` — **5 passed**.
- Guard regressions: `tests/test_answerability_guard_regression.py` — **6 passed**.
- Full deterministic suite: `PYTHONPATH=. python -m pytest tests -q -k "not real_index"` — **443 passed, 1 deselected, 54 warnings**.

## Limitations / notes
- Q10 selection now includes 3.6.8 but still includes 3.6.7; answer completeness also depends on generation.
- Q12 includes 4.2 as primary evidence but normal selection also keeps related 4.1/3.2 candidates; 4.2 is present and first.
- No Gemini calls, no Weaviate mutation, no prompt/config/guard/corpus changes.
