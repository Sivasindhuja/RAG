# EXP-006 --- Weaviate parent-to-child context expansion

**Run ID:** `weaviate-suite-a-parent-child-001`\
**Timestamp (UTC):** 2026-12-01T12:59:52.538119Z\
**Suite:** `exp001_primary_v1` v1 (15 answerable questions, 20 evidence
units)\
**Backend / collection:** Weaviate / `SatcomNgpClauseRefExpV1`\
**Retrieval:** hybrid, alpha 0.5, top-k 5\
**Generation:** deterministic extractive; no Gemini, Cohere reranker, or
Langfuse calls\
**Snapshot assurance:** `operator_asserted` (not live-verified)\
**Git state in report:** commit
`e8c0ebedc7097447a29b8a562605d61e68d77df2`, dirty tree

## 1. Purpose

Test whether enabling relationship-aware context expansion, including
parent-to-child traversal, supplies missing sibling/child clauses to the
answer pipeline without changing the initial Weaviate top-five retrieval
configuration.

## 2. Execution outcome

-   Preflight passed with zero errors and zero warnings.
-   All 15 answerable questions completed; zero failed requests.
-   Runtime mismatch count: 0.
-   The benchmark command completed without printing the earlier
    Weaviate connection cleanup warning.
-   The report records expansion as enabled.

The absence of a cleanup warning in this run is encouraging, but one
successful run does not establish that cleanup is reliable under
repeated or exceptional execution.

## 3. Aggregate results

  Metric                           Baseline-002       EXP-006
  ------------------------------ -------------- -------------
  Recall@5                               0.9000        0.9000
  Precision@5                            0.2133        0.2133
  MRR@5                                  0.7944        0.7944
  nDCG@5                                 0.8114        0.8114
  Hit Rate@5                             0.9333        0.9333
  Citation precision                     0.3111        0.3111
  Citation recall                        0.7667        0.7667
  Extractive statement support           0.3111        0.3111
  Mean latency                           872 ms     965.08 ms
  P50 latency                            488 ms     508.75 ms
  P95 latency                          2,312 ms   2,645.56 ms

Latency differences versus baseline-002: mean +10.67%, P50 +4.25%, P95
+14.43%.

**Interpretation:** The retrieval metrics above are calculated over the
original `retrieved_top_k` set. They do not include expanded chunks.
Therefore unchanged Recall@5/Precision@5/MRR/nDCG does not mean
expansion had no effect; it means this report does not measure
expanded-context coverage as a separate retrieval metric. Grounding
aggregates also did not improve in this run.

## 4. Focused question analysis

### Q07 --- Definition of an Indian Satellite

-   Required evidence clause 3.2 was present in the initial top five at
    rank 3.
-   The extractive answer instead selected clauses 3.1 and 2.1.
-   Expansion did not correct the evidence-selection error.

**Finding:** This is primarily a selection/ranking problem after
retrieval, not a missing-parent-child retrieval problem.

### Q08 --- Authorisations/licenses for an Indian Satellite System

-   Initial retrieval included parent clause 3.4 and clauses 3.6.1,
    3.6.2, among others.
-   Expansion fetched clauses 3.4.1, 3.4.2 and 3.4.3 from parent clause
    3.4.
-   The final answer cited the parent 3.4 plus 3.6.1 and 3.6.2, rather
    than using the three expanded child clauses to explain the
    authorisations.

**Finding:** Parent-to-child graph traversal works for this case, but
answer selection does not reliably use the newly assembled evidence.

### Q10 --- Multiple applicants for orbit-spectrum in new/unplanned bands

-   Clause 3.6.8 was in the initial top five at rank 4.
-   The answer cited 3.6.7 and 3.6.10 but omitted 3.6.8.
-   Expansion added neighbouring clauses, but did not repair the
    selection error.

**Finding:** The relevant evidence was already retrieved. The main
failure is evidence selection and answer construction.

### Q13 --- Categories of domestic satellite communication services

-   Parent clause 4.3 was in the initial top five.
-   Expansion fetched all four child clauses 4.3.1--4.3.4.
-   The final answer cited only 4.3.3 and 4.3.4, omitting 4.3.1 and
    4.3.2.
-   Retrieval Recall@5 remained 0.5 because the top-five metric excludes
    expanded chunks.

**Finding:** This is the clearest demonstration that expansion
successfully assembles the missing child evidence but the answer
selector does not turn the complete evidence set into a complete answer.

## 5. Important provenance limitation --- still unresolved

The report still records:

-   `chunking.strategy = fixed_character`
-   `chunk_size = 800`
-   `chunk_overlap = 160`

However, retrieved object metadata reports
`chunking_strategy = structure_aware` and
`chunking_version = hierarchical_clause_reference_v1`.

The report's `chunking_provenance` also says
`configured_or_passed_not_verified_from_collection_metadata`, with empty
observed strategy/version counts. Thus the run's chunking provenance is
**not verified**. The earlier intended provenance correction has not
been demonstrated by this report and must not be marked complete.

Do not interpret `runtime_mismatch_count = 0` as proof of correct
historical chunking provenance: the compared runtime configuration is
internally consistent with the configured values, while collection-level
observed provenance remains unknown.

## 6. Snapshot limitation

Snapshot assurance is `operator_asserted`; `live_verification` is null.
The manifest records 107 chunks and a snapshot hash, but this run does
not independently prove that the live collection still contains
precisely that snapshot.

## 7. Decision

**Do not promote this configuration as a proven answer-quality
improvement yet.**

Retain parent-to-child expansion as a promising context-assembly
capability for further controlled testing, but do not claim that it
improves answer quality from this experiment. The aggregate grounding
metrics are unchanged, and Q07/Q08/Q10/Q13 show that evidence selection
remains the bottleneck.

## 8. Next engineering work

1.  **Add expanded-context evaluation.** Record initial-top-k evidence
    coverage separately from post-expansion evidence coverage,
    expanded-context precision, and evidence provenance. Do not silently
    redefine Recall@5.
2.  **Fix evidence selection.** Ensure the selector considers the
    assembled evidence set and ranks evidence against question intent,
    clause hierarchy, and required evidence coverage. Add regression
    tests for Q07, Q08, Q10 and Q13.
3.  **Improve answer completeness.** For list/category questions,
    require coverage of all supported sibling clauses before generating
    the answer; cite each item to its source clause.
4.  **Resolve chunking provenance.** Derive observed strategy/version
    counts from Weaviate object metadata or the exported manifest. If
    unavailable, report the value as unknown rather than substituting
    `.env` configuration.
5.  **Repeat cleanup verification.** Run repeated and exception-path
    lifecycle tests; only then close the live connection-warning issue.
6.  **Add live snapshot verification.** Implement a read-only
    verification path or retain the explicit `operator_asserted`
    limitation.

## 9. Reproducibility

Command used:

``` powershell
python scripts/benchmark_track_a.py --backend weaviate --collection SatcomNgpClauseRefExpV1 --manifest-path evaluation/results/weaviate_corpus_manifest.json --report-out evaluation/results/benchmark/weaviate_suite_a_parent_child_001 --run-id weaviate-suite-a-parent-child-001 --snapshot-assurance operator_asserted --operator-assertion "Manifest exported from live Weaviate collection SatcomNgpClauseRefExpV1; 107 chunks verified." --retrieval-mode hybrid --generation-mode extractive --top-k 5 --hybrid-alpha 0.5 --execute
```

Source report:
`evaluation/results/benchmark/weaviate_suite_a_parent_child_001/report.json`.
