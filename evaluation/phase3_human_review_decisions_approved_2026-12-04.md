# Phase 3 Human Review Decisions — 12 Cases

**Status:** User-approved consolidated review decisions  
**Date:** 2026-12-04  
**Source:** `docs/PHASE3_HUMAN_REVIEW_PACKAGE.md` and its 12-case JSON template.

The user explicitly accepted the consolidated recommendations. Original proposed datasets, the CI golden dataset, production code, and configuration have not been modified. This file records the decisions separately.

| Case | Decision | Final classification | Status |
|---|---|---|---|
| P3-SB01 | approve_with_question_revision | `answerable_cross_reference` | User-approved review |
| P3-SB05 | approve_with_expected_answer_revision | `answerable_exception_numeric` | User-approved review |
| P3-SB08 | approve_with_question_revision | `answerable_enumeration_policy_exception` | User-approved review |
| P3-SB10 | approve_with_question_correction | `answerable_semantic_boundary` | User-approved review |
| P3-SB11 | approve_with_question_revision | `answerable_negative_constraint` | User-approved review |
| P3-Q08 | retain_existing_approved_ci_reference | `answerable_multi_clause_enumeration` | Existing CI reference |
| P3-Q13 | retain_existing_approved_ci_reference | `answerable_multi_clause_enumeration` | Existing CI reference |
| P3-U-SPEED | approve_unanswerable | `unanswerable_out_of_scope_lexical_trap` | User-approved review |
| P3-U-GST | approve_unanswerable | `unanswerable_out_of_scope` | User-approved review |
| P3-U05 | approve_unanswerable | `unanswerable_lexical_trap_policy_sounding` | User-approved review |
| P3-U07 | approve_with_partial_answer_and_qualification | `answerable_partial_with_qualification` | User-approved review |
| P3-U08 | approve_unanswerable_with_scope_clarification | `unanswerable_out_of_scope_comparison` | User-approved review |

## Key corrections

- **P3-SB01:** Added the particular-service condition in clauses 3.6.7(c)/(d).
- **P3-SB05:** Expanded the answer to include investing-company and Government-approval conditions in clause 3.6.1.
- **P3-SB08:** Reframed the question around special cases in Article 4(a), not unsupported applicant eligibility.
- **P3-SB10:** Corrected the reversed premise; the source refers to an element of domestic traffic.
- **P3-SB11:** Narrowed the question to service Operating License and Frequency/Siting clearances for ground stations.
- **P3-U07:** Approved as a partial answer with qualification. The 30-day WPC provision applies after CAISS clearance in the normal course; it is not a guaranteed end-to-end maximum.
- **P3-Q08 / P3-Q13:** Retained as existing CI golden references, not new held-out cases.

## Next controlled step

Apply the ten reviewed draft cases to a new version of the evaluation dataset, preserve original draft files and historical results, and retain Q08/Q13 only as references to their existing CI records. Run the approved evaluation suite separately. Do not change production retrieval or generation behavior solely on the basis of this review decision.
