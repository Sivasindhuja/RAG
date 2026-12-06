# Held-Out Unanswerable Dataset — Draft Review Report (Task 37)

**Status:** DRAFT / REQUIRES HUMAN REVIEW  
**Date:** 2026-11-26  
**Scope:** Dataset design and validation planning only. No retrieval/abstention logic, thresholds, production defaults, or CI dataset changed. No live Weaviate calls/evaluations.

## 1. Purpose

Design a separately documented held-out unanswerable-question dataset for SATCOM NGP abstention evaluation across Chroma and experimental Weaviate modes. This draft is **not validated ground truth**.

## 2. Sources inspected

- `evaluation/ci_golden_dataset.json` (schema, labels, 12 answerable + 3 unanswerable: UNANS-01 clearly out-of-domain, UNANS-03 near-domain, UNANS-11 near-domain)
- `evaluation/ci_eval.py` (unanswerable evaluation: `type != answerable`, abstention accuracy)
- `src/rag_core/pipeline.py` (abstention policy: hard/soft distance, token support, missing-distance behavior)
- `src/rag_app/service.py` (answerability guard, selected lexical support < 0.5)
- `evaluation/weaviate_eval.py` (Weaviate experiment harness)
- `evaluation/results/weaviate_experiment/20261126T114455Z/` (Task 34 diagnostics)
- `docs/ENGINEERING_LOG.md` (Task 34/35/36 findings)
- `data/satcom-ngp.pdf` via local `src.rag_core.extract_source_document` (read-only text extraction; 15 pages)

## 3. Current evaluation framework — label semantics

| Label/type | Meaning in current framework | Expected behavior |
|---|---|---|
| `answerable` | Question has supporting evidence in SATCOM NGP; evidence units/clauses/pages provided | System should answer with grounded citations/evidence |
| `unanswerable_out_of_scope` | Question cannot be answered from SATCOM NGP source; `expected_answer=null`, empty evidence, `abstention_expected=true` | System should abstain |
| `partially answerable` / `ambiguous` | **Not currently represented as first-class CI labels**. Candidate questions with supported+unsupported parts are risky and require explicit scoring policy before use. | Needs human policy decision |

## 4. Candidate generation methodology

- Reviewed SATCOM NGP section structure (Articles/sections 2.x–3.x–4.x visible in extraction) and existing CI unanswerables.
- Used local text searches to check for obvious presence/absence of terms (e.g., GHz/MHz/bands/penalty/rupees/GST/tax/GSAT found absent; "fee"/"Rs." found present in limited contexts).
- Designed diverse failure categories: specific value not provided, specific parameter not provided, unsupported detail, outside scope, misleading premise, combined supported+unsupported, unsupported comparison, future/external info.
- **Did not** label questions unanswerable based on retriever failure. **Did not** invent expected evidence IDs. **Did not** modify CI dataset.

## 5. Proposed candidates (draft)

Draft file: `evaluation/drafts/heldout_unanswerable_candidates_draft.json`

| ID | Category | Proposed label | Partial answerability | Main risk | Review |
|---|---|---|---|---|---|
| HOLDOUT-U01 | specific value not provided | proposed_unanswerable | Fee existence mentioned; exact amount not found | Amount may exist elsewhere | Required |
| HOLDOUT-U02 | specific parameter not provided | proposed_unanswerable | No | Table/OCR extraction miss | Required |
| HOLDOUT-U03 | unsupported detail | proposed_unanswerable | Requirements exist; penalties not confirmed | Different wording (revocation/cancellation) | Required |
| HOLDOUT-U04 | outside scope | proposed_unanswerable | No | Low | Required |
| HOLDOUT-U05 | misleading premise | proposed_unanswerable | Premise unsupported | Taxation section may exist | Required |
| HOLDOUT-U06 | specific value not provided | proposed_unanswerable | Financial ability discussed; amount not confirmed | Amount may exist | Required |
| HOLDOUT-U07 | combined supported+unsupported | proposed_unanswerable (question-as-asked) | Yes, first part likely answerable | Partial-answer scoring policy needed | Required |
| HOLDOUT-U08 | unsupported comparison | proposed_unanswerable (as asked) | SATCOM side describable | Partial-answer scoring policy needed | Required |
| HOLDOUT-U09 | specific parameter not provided | proposed_unanswerable | Not confirmed | Technical tables/annexes | Required |
| HOLDOUT-U10 | future/external info | proposed_unanswerable | Not confirmed | Amendment references/dates | Required |
| HOLDOUT-U11 | unsupported detail | proposed_unanswerable | Security wording may exist | Different terminology | Required |
| HOLDOUT-U12 | misleading premise | proposed_unanswerable | Foreign/Indian treatment discussed; ban premise unsupported | Sunset/ban clause may exist | Required |

## 6. Leakage prevention / dataset separation

- **Existing CI regression set:** `evaluation/ci_golden_dataset.json` (15 questions) — unchanged. Used for routine regression gates only.
- **Development/calibration set (proposed):** HOLDOUT-U01,U03,U05,U07,U09,U11 — may be used *after human validation* for abstention-policy calibration/diagnosis. Never report as final held-out performance.
- **Held-out validation set (proposed):** HOLDOUT-U02,U04,U06,U08,U10,U12 — reserved for final abstention evaluation after calibration decisions. Never used for threshold tuning.
- **Rule:** No question may appear in more than one split. No threshold tuned on validation split. Any question used to debug/tune UNANS-11-like behavior must not be reported as held-out proof.
- **UNANS-11:** remains in CI dataset; do not duplicate or tune final threshold solely against it.

## 7. Feasibility and human review requirements

The repository has the source PDF and extraction tooling, but **reliable labeling is not yet established** for draft candidates. Required before validation:

1. Human review of original PDF (including tables/figures/annexes) for each candidate.
2. Confirm absence of supporting evidence or identify exact supporting evidence if present.
3. Decide policy for partially answerable questions (U07/U08): abstain, partial answer with caveat, or exclude from unanswerable set.
4. Assign final label, reviewer, review date, and evidence citations.
5. For any candidate found answerable, move to answerable draft or discard; do not silently relabel in place without audit trail.

## 8. Recommendation

- **Not ready for calibration.** Draft candidates require human review and labeling policy decisions, especially for partial/misleading-premise questions and table-based technical parameters.
- After review, create a validated dataset version (new file/version, not overwriting draft) with reviewer metadata and evidence.
- Only then use dev/calibration split for experimental Weaviate abstention threshold exploration; keep held-out validation untouched until final reporting.

## 9. Safety confirmation

- No changes to `evaluation/ci_golden_dataset.json`.
- No changes to retrieval/abstention code or thresholds.
- No experimental Weaviate abstention policy enabled.
- No live Weaviate calls/evaluations.
- No Chroma/production collection modification.
- No dependency upgrades, staging, commit, push, or deploy.