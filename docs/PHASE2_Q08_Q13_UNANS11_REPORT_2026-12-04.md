# Phase 2 Report — Q08/Q13 Evidence Completeness + UNANS-11 Safety (2026-12-04)

## Scope / constraints

- Production default unchanged: **Weaviate dense retrieval** (`WEAVIATE_SEARCH_MODE=dense`, `retrieval_mode=dense`).
- Hybrid remains available only for controlled experiments (not default).
- No embedding model / corpus / chunking strategy changes.
- No live Weaviate collection modification or production deployment.
- No secrets / `.env` read or exposed.
- Approved evaluation dataset only: `evaluation/ci_golden_dataset.json` (15 questions). Draft datasets not used as ground truth.
- Historical artifacts preserved; new eval outputs written to new folders.

## Baseline (approved 15Q, dense, extractive, k=5)

Source: `evaluation/results/ci_local_run/report.json` (generated 2026-12-04T18:29:26Z, unchanged).

| Metric | Baseline |
|---|---:|
| recall@5 | 0.9028 |
| precision@5 | 0.2333 |
| mrr@5 | 0.7639 |
| evidence_coverage | 0.9028 |
| supported_answer_rate | 0.6667 |
| citation_support_rate | 0.2222 |
| abstention_accuracy | 1.0 |
| invalid_citations | 0 |
| failure_rate | 0.0 |

Target question status (baseline):
- **Q08 (EXP001-Q08)**: answered, but selected evidence was wrong/incomplete (`3.4, 3.3, 3.1, 3.2, 3.5` headings; missing 3.4.2/3.4.3). recall@5=0.3333, mrr@5=0.3333.
- **Q13 (EXP001-Q13)**: **false abstention** (`selected_lexical_support=0.4 < 0.5`). recall@5=0.5, mrr@5=0.3333.
- **UNANS-11**: abstained (safe) on dense baseline.

## Root cause analysis

### Q08 — "What authorisations or licenses are required to establish an Indian Satellite System?"
Expected evidence: 3.4.1, 3.4.2, 3.4.3.

**Observed dense top-10 retrieval (before fix, live Weaviate dense, k=10):**
1. 3.4 (dist 0.2555)
2. 3.6.1 part_1 (0.3534)
3. 3.4.1 (0.3536)
4. 3.5 part_1 (0.3627)
5. ARTICLE-4 BODY (0.3842)
6. 3.6.9 (0.3910)
7. 3.1 (0.4023)
8. 3.5 part_2 (0.4144)
9. 3.6.1 part_0 (0.4145)
10. 3.6.12 (0.4223)

**Missing from top-10:** 3.4.2, 3.4.3 (not retrieved). 3.4.1 was retrieved (rank 3) but not selected.

**Pipeline stage where evidence was lost:**
- Retrieval: 3.4.2/3.4.3 not in top-10 dense candidates; 3.4 parent was rank 1.
- Expansion: parent-child expansion can add 3.4 children when 3.4 is in context (confirmed by code path; 3.4 was present).
- Selection (primary loss): enumeration intent was detected ("authorisations/licenses required"), but the enumeration group selection chose the wrong sibling group. The selector ranked groups by `(positive_member_count, group_size, score_sum)`. Group `3` (3.1-3.5 headings) had more positive members than group `3.4` (3.4.1-3.4.3) in the candidate pool, so it won despite being less relevant. The final selected evidence became `3.4, 3.3, 3.1, 3.2, 3.5` (generic headings) instead of `3.4.1-3.4.3`.

**Why 3.4.2 was risky:** 3.4.2 text ("Authorisation by Wireless Planning and Coordination Wing... Space Station...") has weaker lexical overlap with the question than 3.4.1/3.4.3; in synthetic scoring it can score 0 against this question. This makes selection robustness important.

### Q13 — "What are the categories of domestic satellite communication services?"
Expected evidence: 4.3.1, 4.3.2, 4.3.3, 4.3.4.

**Observed dense top-5 retrieval (before fix):**
1. 4.3 (0.1784)
2. 4.1 (0.3554)
3. 4.3.3 (0.3653)
4. 4.3.2 (0.3805)
5. 4.4 (0.3841)

**Missing from top-5 retrieval:** 4.3.1, 4.3.4.

**Expansion debug (before fix):** expansion recovered `4.3.1` and `4.3.4` via parent_child from `4.3` (also expanded 4.4 children). Candidate pool after expansion contained all 4.3.1-4.3.4.

**Pipeline stage where evidence was lost:**
- Retrieval: partial (2/4 in top-5). Expansion recovered missing 4.3 children.
- Selection (primary loss): enumeration group selection picked group `4.4` (6 positive members: 4.4.1-4.4.6 all scored >0 due lexical overlap on "satellite/services") over group `4.3` (4 members). Count-first ranking favored the larger but wrong group. Final selected evidence became 4.4.1-4.4.5.
- Answerability/service: selected evidence lexical support was 0.4 (< 0.5 threshold), so service abstained (false abstention). This was a downstream symptom of wrong selection.

### UNANS-11 — "What is the speed limit on Indian highways?" (unanswerable)
Expected: abstain.

**Baseline:** abstained correctly on dense (selected_lexical_support 0.0).
**Known risk (from Phase 1 diagnosis):** hybrid BM25 surfaced "time-limit" evidence (3.7.2.1) causing false non-abstention; lexical "limit" trap.

**Pipeline vulnerability confirmed:** a direct lexical-support check over unrelated evidence containing "time-limit" and "Indian" yields spurious overlap (0.5 ratio) because "limit" and "Indian" overlap the question tokens. The service-level answerability guard needed to reject this lexical trap even if such evidence is selected.

## Controlled experiment / fix (one meaningful change set, evidence-driven)

### Change 1 (selection): competitive-group gate for enumeration sibling selection
File: `src/rag_core/pipeline.py` (`_select_evidence` enumeration branch).

- Kept count-first selection within competitive groups (preserves existing authorisation-enumeration behavior where 3.4.1-3.4.3 must beat 3.6.1/3.6.2).
- Added a **group competitiveness gate**: only sibling groups whose best member score is >= `0.6 * best_grouped_candidate_score` are eligible.
- This prevents large but weakly-related sibling groups (e.g. 4.4.1-4.4.6, max 3.258 for Q13) from beating smaller, highly relevant groups (4.3.x, max 6.516 for Q13).
- For Q08, group 3 (max 3.079) is filtered out vs group 3.4 (max 6.154), so 3.4.1-3.4.3 are selected.

**Why this is justified:** Q13 evidence was already present after expansion; the wrong group won because count > relevance. The gate uses existing lexical scores only (no new model).

### Change 2 (answerability safety): distinctive-token lexical-support guard
File: `src/rag_app/service.py` (`_selected_lexical_support`).

- Preserved existing ratio threshold (`answer_min_lexical_support`, default 0.5) and no threshold lowering.
- Added safety guard: if question has distinctive tokens (len>=5, not in a small ambiguous-policy-token set) and **none** appear in selected evidence, return support 0.0.
- This blocks lexical traps where ambiguous tokens like "limit"/"Indian" match unrelated evidence (UNANS-11 speed-limit vs time-limit).

**Why this is justified:** prevents false answers from misleading lexical matches without lowering thresholds; does not affect cases where any distinctive question token is actually supported.

## Before/after evidence (targeted)

### Q08
- Before selected: `3.4, 3.3, 3.1, 3.2, 3.5` (missing 3.4.1-3.4.3 selection; answer incomplete/wrong focus).
- After selected: `3.4.1, 3.4.2, 3.4.3` (all required authorisations/licenses). Abstained=false, selected_lexical_support=0.5714.
- Retrieval note: recall@5 remains 0.3333 because 3.4.2/3.4.3 are not in dense top-5; they are recovered via hierarchy/expansion and selected correctly. (Not claimed as retrieval@5 improvement.)

### Q13
- Before selected: `4.4.1-4.4.5` (wrong group) -> selected_lexical_support 0.4 -> **false abstention**.
- After selected: `4.3.3, 4.3.2, 4.3.1, 4.3.4` (all required categories). Abstained=false, selected_lexical_support=0.6.
- Candidate pool already contained 4.3.1/4.3.4 after parent-child expansion from 4.3.

### UNANS-11
- Before (dense): abstained, selected_lexical_support 0.0 (safe).
- After: abstained, selected_lexical_support 0.0 (safe). Synthetic lexical-trap guard test now passes (returns 0.0).

## Approved 15Q evaluation (after fix)

Source: `evaluation/results/ci_phase2_dense_guarded/report.json` (2026-12-04T18:49:56Z).

| Metric | Baseline | After |
|---|---:|---:|
| recall@5 | 0.9028 | 0.9028 |
| precision@5 | 0.2333 | 0.2333 |
| mrr@5 | 0.7639 | 0.7639 |
| evidence_coverage | 0.9028 | 0.9028 |
| supported_answer_rate | 0.6667 | **0.8333** |
| citation_support_rate | 0.2222 | **0.4688** |
| abstention_accuracy | 1.0 | 1.0 |
| invalid_citations | 0 | 0 |
| failure_rate | 0.0 | 0.0 |

Per-question delta (only change):
- **EXP001-Q13**: abstained `True -> False`, recall@5 `0.5 -> 0.5`, mrr@5 `0.3333 -> 0.3333` (fixed false abstention; retrieval unchanged).
- All other 14 questions unchanged (including Q08 metrics unchanged; UNANS-11 still abstains).

## Regression / safety checks

- `PYTHONPATH=. python -m pytest tests -q -k "not real_index" --maxfail=10` => **413 passed, 1 deselected, 54 warnings**.
- New regression tests: `tests/test_q08_q13_regressions.py` (3 passed) covering Q08 group selection, Q13 category selection vs 4.4 norms, and UNANS-11 lexical-trap support guard.
- Existing targeted test still passing: `tests/test_pipeline.py::test_authorisation_enumeration_selects_three_required_authorisations_not_eligibility`.
- UNANS-11 remains a mandatory safety case: abstains in approved eval and lexical-trap guard returns 0.0.

## Acceptance criteria status

| Criterion | Status | Evidence |
|---|---|---|
| Q08 retrieves and assembles all required evidence | **PARTIAL** | Assembles/selects all required 3.4.1-3.4.3 after expansion+selection; dense retrieval@5 still misses 3.4.2/3.4.3 (recall@5 0.3333). Answer is complete/correct. |
| Q13 retrieves and assembles all four required categories and does not falsely abstain when evidence is sufficient | **PASS** | 4.3.1-4.3.4 selected; abstained=false; approved eval unchanged except fixed abstention. |
| UNANS-11 still abstains | **PASS** | Approved eval abstained=true; lexical-trap guard test passes. |
| No invalid or unsupported citations | **PASS** | invalid_citations=0; citation_support_rate improved 0.2222->0.4688. |
| No unacceptable regression in other approved questions | **PASS** | Only Q13 changed; all other 14 identical. |
| Existing tests pass | **PASS** | 413 passed, 1 deselected. |
| New regression tests pass | **PASS** | 3 new tests pass. |
| Metrics/experiment configs reproducible | **PASS** | Commands/configs recorded; outputs in `evaluation/results/ci_phase2_dense_guarded/`. |

## Remaining honest gaps

- Q08 dense retrieval@5 still does not surface 3.4.2/3.4.3; completeness currently depends on parent-child expansion + selection. Improving retrieval@5 would require a separate controlled retrieval-depth/rerank experiment (not done here to avoid multi-variable change).
- Live Weaviate/Gemini/Cloudflare/Render/Vercel not verified.
- The lexical-support guard is heuristic (lexical) and should be complemented by semantic entailment checks in a future controlled experiment; it was chosen as a minimal safety fix for the observed lexical-trap failure mode.
