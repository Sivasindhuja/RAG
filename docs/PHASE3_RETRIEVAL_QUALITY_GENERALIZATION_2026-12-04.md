# Phase 3 Report — Retrieval Quality and Generalization (2026-12-04)

## Scope / constraints

- Dense Weaviate retrieval remains the **production default** (unchanged).
- Phase 2 changes retained: sibling-group competitive gate (`src/rag_core/pipeline.py`) and distinctive-token lexical-support guard (`src/rag_app/service.py`).
- No embedding/corpus/chunking changes. No live Weaviate collection modification. No secrets/.env access. No deploys. No destructive git ops.
- Historical baselines/artifacts preserved; Phase 3 outputs written to new files/folders.

## Objective A — Q08 retrieval-depth investigation

**Question (approved):** “What authorisations or licenses are required to establish an Indian Satellite System?” (EXP001-Q08)  
**Expected evidence:** 3.4.1, 3.4.2, 3.4.3.

### Controlled depth probe (dense, read-only retrieval, same question)

| Depth | Found clauses (of 3.4.1-3.4.3) | Notes |
|---:|---|---|
| k=5 | 3.4.1 only (1/3) | 3.4 parent rank 1 (dist 0.2555); 3.4.1 rank 3 (0.3536); 3.4.2/3.4.3 absent |
| k=10 | 3.4.1 only (1/3) | 3.4.2/3.4.3 still absent |
| k=20 | 3.4.1, 3.4.3 (2/3) | 3.4.3 appears at rank 13 (0.4262); **3.4.2 still absent even at depth 20** |

**Hierarchy-aware expansion (current behavior, k=5 seed):** recovered `3.4.2` and `3.4.3` via `parent_child` expansion from `3.4` (rank 1). Expansion also pulled 3.3 (previous_next), 3.1/3.2/3.5 (sibling) — some noise, but required children were recovered. **Expansion reached 3/3 completeness; depth 20 reached only 2/3.**

### Dense depth eval (approved 15Q, extractive, same dataset/config except k)

Sources: `evaluation/results/ci_phase2_dense_guarded/report.json` (k=5), `evaluation/results/ci_phase3_dense_k10/report.json`, `evaluation/results/ci_phase3_dense_k20/report.json`.

| Config | recall@k | precision@k | mrr@k | evidence_coverage | supported_answer_rate | citation_support_rate | abstention_accuracy | invalid_citations | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense k=5 (baseline, Phase 2) | 0.9028 | 0.2333 | 0.7639 | 0.9028 | **0.8333** | **0.4688** | 1.0 | 0 | 431.7 | 1694.1 |
| dense k=10 | 0.9236 | 0.1250 | 0.7639 | 0.9236 | 0.7500 | 0.3235 | 1.0 | 0 | 617.7 | 2744.3 |
| dense k=20 | 0.9722 | 0.0708 | 0.7639 | 0.9722 | 0.7500 | 0.3125 | 1.0 | 0 | 610.7 | 1972.9 |

Per-target-question effect:

| Q | k=5 | k=10 | k=20 |
|---|---|---|---|
| Q08 (EXP001-Q08) | answered, recall@5 0.3333, evidence assembled via expansion | answered, recall@10 0.3333 | **abstained**, recall@20 0.6667 (3.4.3 found, 3.4.2 still missing) |
| Q13 (EXP001-Q13) | answered, recall@5 0.5 | **abstained**, recall@10 0.75 | **abstained**, recall@20 1.0 |
| UNANS-11 | abstained (safe) | abstained (safe) | abstained (safe) |

### Interpretation

- **Deeper retrieval is not better here.** It improves recall@k but harms precision, supported-answer rate, citation support rate, and latency; it also introduces false abstentions (Q13 at k=10; Q08+Q13 at k=20).
- **Q08 completeness is a retrieval + structure problem, not just depth.** 3.4.2 was not surfaced even at k=20; only hierarchy-aware parent->child expansion recovered all three required clauses.
- **Hierarchy-aware expansion is more reliable than depth for this case** (3/3 vs 2/3 at k=20) with lower context/noise cost.
- Production default remains **dense k=5 + hierarchy-aware expansion**.

## Objective B — Generalization (provisional, non-approved)

### Proposed human-review evaluation set

Created: `evaluation/drafts/phase3_proposed_human_review_set.json` (status `proposed_needs_human_review`, not approved ground truth).

Coverage (12 cases): direct/cross-reference answerable (SB-01), exception/numeric (SB-05), enumeration/policy exception (SB-08), semantic boundary (SB-10), negative constraint (SB-11), multi-clause enumeration approved references (Q08/Q13), out-of-scope lexical traps (speed limit, GST restaurant), policy-sounding lexical trap (HOLDOUT-U05), partial-evidence trap requiring human decision (HOLDOUT-U07), out-of-scope comparison (HOLDOUT-U08).

Provenance preserved to draft source files; no new evidence invented. Human review required before approval/use as benchmark.

### Provisional probe (dense k=5, extractive, read-only)

Source: `evaluation/results/phase3_generalization_probe.json` (provisional; not approved ground truth).

| Case | Category | Result | Notes |
|---|---|---|---|
| SB-01 | answerable cross-reference | answered (sel_lex 0.75) | Selected 3.6.9 + 3.6.7 evidence; matches expected clauses. |
| SB-05 | answerable exception/numeric (FDI 74%) | **abstained** (sel_lex 0.4615) | False abstention / evidence-selection weakness. 3.6.1 part_0 retrieved rank 1; selected fragments missed key 74%/CAISS sentence; irrelevant 4.2 included. Not caused by distinctive-token guard (guard did not zero). |
| SB-08 | answerable enumeration/policy exception | answered (0.5556) | Selected 4.2(a)/(b) clauses. |
| SB-10 | answerable semantic boundary | answered (0.5455) | Selected 4.1/4.1.1-related evidence. |
| SB-11 | answerable negative constraint | answered (0.5714) | Selected 3.7.2.3 “does not imply granting of service Operating License”. |
| HOLDOUT-U05 | unanswerable lexical trap (GST %) | abstained (0.0) | Safe. |
| HOLDOUT-U07 | partial-evidence trap | abstained (0.2) | Conservative abstention. First subpart partly supported by policy (3.4.1/3.5 retrieved) but second subpart unsupported; human decision needed on preferred behavior (partial answer + qualified abstention vs full abstain). |
| SUITE-C speed limit | unanswerable out-of-scope | abstained (0.0) | Safe. |
| SUITE-C GST restaurant | unanswerable out-of-scope | abstained (0.0) | Safe. |
| HOLDOUT-U08 | unanswerable comparison | abstained (0.0) | Safe. |

### Generalization findings

- **Distinctive-token guard:** no false rejection observed in this probe; lexical traps/out-of-scope cases abstained safely. SB-05 abstention was not caused by the guard.
- **Sibling-group competitive gate:** no incorrect sibling-group selection observed in probed cases; Q08/Q13 regressions remain fixed.
- **Risk found:** SB-05 false abstention (answerable) due borderline lexical support / fragment selection over 3.6.1. This is a generalization gap for numeric/exception questions with long evidence chunks.
- **Partial-evidence policy gap:** HOLDOUT-U07 needs human product decision (conservative full abstention vs partial answer with explicit unsupported-part abstention).

## Objective C — Production decision

**Decision: keep dense retrieval as production default.** Keep k=5 + hierarchy-aware expansion + Phase 2 selection/lexical-safety guards.

Rationale:
- Meets safety constraints: abstention_accuracy 1.0 on approved 15Q; UNANS-11 safe; no invalid citations.
- Best supported/citation quality among tested depth configs (k=5).
- Deeper retrieval (k=10/20) improved recall@k but regressed supported answer rate, citation support, latency, and introduced false abstentions.
- Q08 requires hierarchy-aware expansion; increasing depth alone does not solve missing 3.4.2.

**Not promoted:** k=10/k=20 dense defaults; hybrid default (prior evidence showed UNANS-11 lexical-trap risk).

## Failure analysis / regressions

- No regressions on approved 15Q from Phase 2 fix (baseline preserved).
- Depth experiments show regressions when k increased (Q13 at k=10; Q08/Q13 at k=20) — treated as rejected configuration changes, not promoted.
- Generalization probe surfaced SB-05 false abstention (provisional, draft case). Not fixed in this phase to avoid unapproved threshold/selection tuning.

## Acceptance/status

| Item | Status |
|---|---|
| Q08 depth 5/10/20 investigated | PASS |
| Missing-clause depth analysis | PASS (3.4.2 absent through k=20) |
| Expansion vs depth comparison | PASS (expansion recovers 3/3; k=20 recovers 2/3) |
| Reranking investigated | NOT RUN (no reranker enabled in current stack; would be a separate controlled change) |
| Proposed human-review eval set | PASS (draft/proposed, not approved) |
| Phase 2 fixes tested against reviewed/provisional cases | PASS (provisional probe) |
| Production default kept dense | PASS |

## Artifacts

- Report: `docs/PHASE3_RETRIEVAL_QUALITY_GENERALIZATION_2026-12-04.md`
- Depth evals: `evaluation/results/ci_phase3_dense_k10/`, `evaluation/results/ci_phase3_dense_k20/`
- Generalization probe: `evaluation/results/phase3_generalization_probe.json`
- Proposed review set: `evaluation/drafts/phase3_proposed_human_review_set.json`
- Preserved: all prior reports/results/baselines.

## Honest gaps

- Q08 still not fully retrievable by dense top-k alone (3.4.2 absent through k=20); depends on structure expansion.
- SB-05-style numeric/exception false abstention needs a controlled fix (selection/lexical normalization) with human-reviewed acceptance.
- HOLDOUT-U07 expected behavior requires human product decision.
- Reranker not evaluated (not present/enabled). Live Weaviate/Gemini/Cloudflare/Render/Vercel not verified.
