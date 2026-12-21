# Generation and Citation Diagnosis (Read-Only)

**Date:** 2026-12-07  
**Scope:** read-only investigation. No code/tests/prompts/data/config/Weaviate changes. No Gemini calls.  
**Evidence:** `evaluation/results/gemini_e2e_35q_20261207T035927Z/` (`results.json`, `summary_corrected.json`, `report.md`, `config_snapshot.json`), source code (`src/rag_app/service.py`, `src/rag_core/generation.py`, `src/rag_core/pipeline.py`), manifest `data/SatcomNgpClauseRefExpV1_corpus_manifest.json`.

## 1. Pre-generation guard root cause (UNANS-P1, UNANS-P2)

### Observed
- **UNANS-P1** “What exact amount does the SATCOM NGP specify for the fee charged by the Department of Space for issuing an Indian Satellite System license?” — `abstained=False`, `guard_applied=False`, `pipeline=answered`, `support=0.5714`, Gemini invoked. Answer cited 3.7.2.2/3.4.1/3.7.2.1 but gave no exact amount (doc says “reasonable fee”). **False answer / unsupported for requested fact.**
- **UNANS-P2** “Which specific frequency bands are allocated to 5G mobile services in India?” — `abstained=False`, `guard_applied=False`, `pipeline=answered`, `support=0.5714`, Gemini invoked. Answer cited 3.6.7/2.5.7 generic satellite bands, not 5G mobile bands. **False answer / out-of-scope specific fact.**

### Root cause
1. **Guard evaluated but did not fire (naming confusion):** `service.py` sets `answerability_guard_applied = guard_abstain` (True only when it abstains). Guard was evaluated for all questions; it abstained in none of these cases because lexical support >= 0.5. “guard_applied=false” in results means “did not abstain”, not “not evaluated”.
2. **Lexical support is insufficient for “requested fact missing” cases:** support measures token overlap between question and selected evidence. For P1, tokens like fee/department/space/indian/satellite/license/system overlap with 3.7.2.2/3.4.1 (0.5714). For P2, bands/frequency/services/india overlap with 3.6.7/2.5.x (0.5714). Evidence is topically related but does **not** contain the requested specific fact (exact amount; 5G mobile bands).
3. **Pipeline also marked answered:** extraction selected statements from related chunks, so pipeline status was answered.
4. **No scope/specific-fact sufficiency check exists:** current guard has only lexical overlap + distinctive-token trap; it cannot distinguish “related evidence exists” from “evidence answers the exact requested fact”.

### Proposed smallest reliable design (no implementation)
- Keep existing lexical/distinctive guard as first gate.
- Add a **pre-generation evidence-sufficiency check** (rule-based, no new model call): when question asks for a specific value/entity not present in selected evidence (e.g., “exact amount/number/percentage/date/name/list of X” where X tokens absent), abstain. Implement as conservative missing-asked-entity detection over selected evidence text, not a semantic-similarity threshold.
- Add **out-of-scope/domain cue** rule: if question core entities are outside document domain and selected evidence lacks distinctive overlap beyond generic policy words, abstain. Must not reject in-scope paraphrases.
- Preserve Q08/Q13/Q B behavior by applying only after existing support passes and only for “specific missing fact / out-of-scope entity” patterns with explicit evidence absence.
- Fix telemetry naming (`answerability_guard_evaluated` vs `answerability_guard_abstained`) for clarity.

## 2. Generation failure investigation

### Q04 — “What are the broad classifications of INSAT user sectors?” (EXP001-Q04)
- **Expected:** developmental/economic/social services; commercial communication services (2.4.1 a-d).
- **Actual:** “The user sectors can be broadly classified as user sectors.” (nonsense/tautology), cited 2.4.1.
- **Retrieval:** got 2.2/2.4.1/2.4.2/2.3.1 (relevant present).
- **Selected statements (pipeline):** 2.4.1 “The user sectors can be broadly classified as:” (heading only, list items missing from statement), 2.4.2 sentence, 2.3.1 sentence.
- **Context passed to Gemini:** those 3 short statements.
- **Classification:** **Evidence-selection/extraction failure (primary) + generation failure (secondary).** Pipeline extracted heading line without the (a)-(d) list items; Gemini repeated it. Prompt was not the root cause.
- **Smallest fix:** improve statement extraction to include enumerated list items following a colon/intro heading within the same selected chunk (or select the full chunk text for such cases). Add regression for 2.4.1.

### Q10 — “What is the procedure when multiple applicants request the same orbit-spectrum in new or unplanned bands?” (EXP001-Q10)
- **Expected:** 3.6.8 first-come-first-served for 3.6.7(a)/(b), 60-day advance payment, 90-day signing; priority if not met.
- **Actual:** listed 3.6.7(a)-(e) and mentioned 3.6.10/3.6.9; missed 3.6.8 procedure. Citations 3.6.7,3.6.10,3.6.9.
- **Retrieval/assembled:** included 3.6.8 (rank4 hybrid) and 3.6.9; 3.6.8 was in assembled context.
- **Selected statements:** 3.6.7, 3.6.10, 3.6.9 — **3.6.8 missing**.
- **Classification:** **Evidence-selection failure (primary).** Pipeline selected neighboring clauses but not the clause that actually answers “procedure when multiple applicants…” (3.6.8). Generation followed selected evidence.
- **Smallest fix:** improve selection relevance for “procedure when multiple applicants…” to prefer clause containing “multiple applicants/first come first served/advance payment” when present in assembled context; or ensure 3.6.8 sibling/child is selected when 3.6.7 is selected and question asks for procedure. Needs careful minimal rule.

### Q12 — “How are international satellite communication services defined?” (EXP001-Q12)
- **Expected:** definition from 4.2 (International Satellite Communications Services).
- **Actual:** definition of “Indian Satellites” (3.2), cited 3.2.
- **Retrieval/assembled:** included 4.2 part_0 and part_1 (relevant) and 3.2.
- **Selected statements:** only 3.2.
- **Classification:** **Evidence-selection failure (primary).** Pipeline selected wrong definition clause due to semantic/lexical overlap (“satellite/defined/services”) and missed 4.2 which directly matches “international satellite communication services defined”.
- **Smallest fix:** strengthen selection by clause/heading term match for definition questions (match key noun phrase “international satellite communication services” to 4.2/section heading) or penalize mismatched definition target. Minimal heuristic, test-covered.

## 3. Citation correctness audit (29 generated answered responses)

**Method:** read-only audit using saved citations, manifest chunk existence, and manual spot-check of representative/high-risk cases (Q04,Q10,Q12,Q13,Q08,UNANS-P1,P2). No Gemini calls.

### Automated checks
- Generated answered responses audited: **29**.
- Cited chunk IDs missing from manifest: **0**.
- All cited chunk IDs exist.

### Manual claim-level spot audit (key cases)
| ID | Claims/issues | Citations exist | Support |
|---|---|---:|---|
| Q08 | 3 claims (3.4.1-3.4.3) | Yes | Supported |
| Q13 | 4 category claims | Yes | Supported |
| Q04 | 1 tautological claim | Yes (2.4.1 exists) | **Not supported as answer**; cites heading but omits required list content |
| Q10 | lists 3.6.7 a-e and mentions 3.6.10/3.6.9 | Yes | **Partially supported but wrong focus**; missing 3.6.8 procedure claim/citation |
| Q12 | defines Indian Satellites | Yes (3.2) | **Citation supports cited text but does not answer question** (wrong evidence) |
| UNANS-P1 | “reasonable fee…” claims | Yes | Text supported, but **question asks exact amount** (unsupported for requested fact) |
| UNANS-P2 | 3.6.7 generic bands | Yes | Text supported, but **not 5G bands** (unsupported for requested fact) |

### Aggregate (conservative)
- **Citation validity rate (chunk exists):** 100% on sampled/all checked IDs.
- **Claim-level citation support rate:** not fully measurable without full human annotation; spot-check shows major failures are wrong-evidence/wrong-focus rather than nonexistent citations.
- **Citation coverage:** incomplete for Q10 (missing 3.6.8) and Q04 (missing actual list items).
- **Unsupported/incorrect-answer count (high confidence):** Q04, Q10, Q12, UNANS-P1, UNANS-P2 (5).
- **Incorrect citation object count:** 0 (all exist). **Incorrect citation use:** present (Q12 cites wrong-but-real chunk; Q10 misses needed citation).

## 4. Ranked minimal-fix recommendations

1. **P1 Pre-generation specific-fact sufficiency guard (UNANS-P1/P2).** Add conservative rule: if question requests exact/specific value/entity and selected evidence contains no matching value/entity tokens/pattern, abstain. Do not use similarity threshold alone. (Risk: false abstention; needs regressions.)
2. **P1 Evidence selection for list/definition/procedure questions (Q04/Q12/Q10).** Fix statement extraction to include list items after intro colon; improve selection for definition target noun phrase and procedure clause. (Risk: context bloat/selection drift.)
3. **P2 Guard telemetry naming.** Rename/report `answerability_guard_abstained` separately from evaluated. (Low risk.)
4. **P2 Citation/answer completeness checks.** Add post-generation check for “question asks for procedure/definition/list but answer cites mismatched clause”. (Medium risk.)

## 5. Regression tests required
- UNANS-P1/P2 abstain before Gemini (no generation invoked) while Q08/Q13/Q B still answer.
- Q04 selected evidence includes 2.4.1 list items (a)-(d) or full supporting chunk text.
- Q12 selects 4.2 for “international satellite communication services defined”.
- Q10 selects/includes 3.6.8 for “multiple applicants ... new or unplanned bands”.
- Existing abstention/citation tests remain green.
- Full deterministic suite `pytest tests -q -k "not real_index"`.

## 6. Remaining uncertainties
- Full 27-answerable human correctness/completeness scoring not completed (spot-checked only).
- Q10/Q12/Q04 fixes may require pipeline selection changes; must be minimal and regression-tested.
- UNANS-P1/P2 guard design needs care to avoid blocking valid in-scope paraphrases.
- Gemini prompt may contribute to brevity, but primary failures observed were evidence selection / sufficiency.
