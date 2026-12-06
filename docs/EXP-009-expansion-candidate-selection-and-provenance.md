# EXP-009 — Expansion candidate selection and corpus provenance integrity

**Date:** 2026-12-01  
**Status:** Code-level correction implemented; offline regression tests pass. Live Weaviate validation pending. No quality improvement is claimed yet.

## 1. Motivation

The EXP-006 Suite A report showed that relationship expansion fetched parent-child clauses, but answer/citation metrics did not improve. Inspection of the uploaded source identified a concrete integration defect: `RAGService` appended expanded chunks after the initial retrieval hits, while `GroundedPipeline._extractive_answer` truncated the candidate pool to `max_answer_chunks` before scoring. With the default top-five retrieval and `max_answer_chunks=5`, every appended expansion chunk was excluded from evidence selection. Expansion therefore performed network fetches and appeared in diagnostics but could not contribute to the extractive answer.

A separate exporter defect also remained: `export_weaviate_chunk_manifest` accepted the current application chunking config and wrote it into the manifest, even though Weaviate objects stored `chunking_strategy` and `chunking_version`. This could misrepresent the history of an already-ingested collection.

## 2. Changes

### 2.1 Expansion-aware candidate pool

- Preserve the configured `max_answer_chunks` cap for primary retrieval candidates.
- Additionally include chunks appended beyond that cap only when their metadata contains the service-assigned `expansion_reason` marker.
- Keep ordinary unmarked chunks beyond the primary cap excluded, preserving legacy caller behavior.
- Continue selecting/citing only chunks that actually contribute selected answer statements.

This is a narrowly scoped integration correction. It does not change retrieval ranking, embeddings, top-K, expansion graph traversal, answer-unit scoring, or the production default selection flags.

### 2.2 Separate expanded-context metrics

Added `compute_expanded_context_metrics` and Suite A per-question reporting for:
- initial retrieval evidence coverage;
- expanded-only evidence coverage;
- assembled-context evidence coverage;
- additional evidence IDs covered by expansion;
- relevant and missing-manifest chunk diagnostics.

Canonical Recall@K remains based only on initial top-K retrieval. Expanded-context metrics are diagnostic and do not redefine retrieval metrics.

### 2.3 Weaviate chunking provenance

The exporter now derives homogeneous chunking values from stored object properties:
- `chunking_strategy`;
- `chunking_version`;
- `chunk_size` and `chunk_overlap` only if those properties are actually present.

It records observed value counts and per-field metadata coverage. Mixed values are represented as unknown in the singular `chunking_config` fields and labelled `mixed_observed_from_weaviate_object_metadata`. Missing values remain `null` and are labelled `not_stored_in_weaviate_object_metadata`. The `chunking_config` argument is intentionally ignored for Weaviate exports; current `.env` values are not evidence of historical ingestion settings.

The current Weaviate ingestion schema stores strategy and version but does not define chunk-size/overlap properties. Those values will therefore remain unknown for existing objects unless separately persisted in a future ingestion schema. Runtime consistency checks now compare the observed Weaviate strategy but do not block on size/overlap values that the collection schema never stored; Chroma checks retain their size/overlap comparisons. A missing Weaviate strategy remains unknown and blocks benchmark execution.

## 3. Verification

Offline tests run in the working environment:

- `tests/test_pipeline.py`: **31 passed**.
- Targeted Weaviate manifest/runtime provenance and expanded-context metrics tests: **7 passed**.
- Additional focused selector/citation tests: **8 passed** in the initial focused run; the full pipeline test file includes these tests.
- `python -m compileall -q src evaluation scripts tests`: passed.

New regression tests prove:
1. a relationship-expanded chunk beyond the primary candidate cap can be selected and cited;
2. an unmarked chunk beyond that cap remains excluded;
3. mixed stored chunking metadata is reported as mixed, not silently flattened;
4. absent stored chunking metadata remains unknown despite a configured fallback argument;
5. expanded-only evidence coverage is reported separately from initial Recall@K.

## 4. Limitations and live validation required

- No live Weaviate connection was made in this environment.
- The exporter must be rerun against `SatcomNgpClauseRefExpV1` to establish actual observed metadata coverage and counts.
- Suite A must be rerun with the same dataset, collection, top-K and retrieval settings to determine whether Q08/Q13 answer/citation completeness improves after expanded chunks become eligible candidates.
- Q07 and Q10 still require separate evidence-selection analysis. The existing definition-intent boost, cross-reference selection and associated-heading selection remain opt-in candidates; none is promoted by this change.
- EXP-006's previous unchanged answer metrics should be interpreted in light of this discovered candidate-pool truncation defect. The prior run demonstrated that expansion fetched related chunks, but did not demonstrate that those chunks were considered by the answer selector.

## 5. Decision

Accept the code correction and diagnostic metrics as an implementation fix, not as a measured answer-quality improvement. Keep all existing selection feature flags and production defaults unchanged until a live controlled Weaviate run provides per-question evidence.

## 6. Reproduction commands

```powershell
python -m pytest -q tests/test_pipeline.py --disable-warnings
python -m pytest -q tests/test_benchmark_phase1.py -k "weaviate_manifest_export or expanded_context_metrics or weaviate_runtime_chunking or runtime_chunking_provenance or runtime_comparison_does_not_require" --disable-warnings
python -m compileall -q src evaluation scripts tests
```

Live validation after the updated project is applied:

```powershell
python scripts/export_weaviate_manifest.py --collection SatcomNgpClauseRefExpV1 --output evaluation/results/weaviate_corpus_manifest.json
python scripts/benchmark_track_a.py --backend weaviate --collection SatcomNgpClauseRefExpV1 --manifest-path evaluation/results/weaviate_corpus_manifest.json --report-out evaluation/results/benchmark/weaviate_suite_a_exp009 --run-id weaviate-suite-a-exp009 --snapshot-assurance operator_asserted --operator-assertion "Manifest freshly exported from live Weaviate collection SatcomNgpClauseRefExpV1; inspect exported object metadata coverage before asserting ingestion provenance." --retrieval-mode hybrid --generation-mode extractive --top-k 5 --hybrid-alpha 0.5 --execute
```
