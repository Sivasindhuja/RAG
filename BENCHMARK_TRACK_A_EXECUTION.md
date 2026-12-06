# Suite A Track A Benchmark Execution Guide (Preflight + Controlled Run)

## Status
**Execution is blocked pending explicit approval.** This guide documents the supported preflight and execution path; do not run the benchmark without approval.

## Scope
- Suite: `exp001_primary_v1` (15 answerable questions, 20 verified canonical evidence units)
- Track: **A_deterministic / extractive-only**
- Backends: `chroma` or `weaviate` (separate runs, same protocol)

## Required inputs
1. **Source PDF**: `data/satcom-ngp.pdf` (local). Used for evidence mapping via `extract_source_document()` and `load_suite_a(document=...)`.
2. **Corpus manifest** (mandatory): validated JSON manifest for the exact backend/collection snapshot.
3. **Snapshot assurance**: `operator_asserted` or `verified_live`. `unverified` blocks execution.
4. **Run config**: backend, collection, retrieval mode, top_k, generation mode=`extractive`, reranker/tracing/external calls disabled.

## Snapshot assurance limitation (important)
A static manifest **cannot prove** a live database currently contains that snapshot. Collection name or chunk count alone is **not** proof.

- `operator_asserted`: operator provides explicit assertion text confirming the manifest represents the corpus used by the run. Recorded with timestamp, manifest hash, snapshot ID, collection.
- `verified_live`: only when a supported read-only live verification result is provided (`ok=true` and checked snapshot/hash/collection). This preflight does **not** connect to databases.
- `unverified`: **blocks execution**.

## Track A restrictions (preflight-enforced)
- `generation_mode` must be `extractive`.
- Gemini/external model calls disabled.
- Cohere reranking disabled (`hybrid_rerank` / reranker not allowed).
- Langfuse/external tracing/export disabled.
- Retrieval mode: `dense` or `hybrid` only.

Preflight fails with structured error codes; failure prevents service construction and benchmark execution.

## Preflight command (offline validation; does not execute benchmark)
```bash
PYTHONPATH=. python scripts/benchmark_track_a.py \
  --pdf-path data/satcom-ngp.pdf \
  --manifest-path <manifest.json> \
  --backend chroma \
  --collection satcom_ngp_production_fixed_char_800_160 \
  --report-out evaluation/results/benchmark/<run-id> \
  --run-id <run-id> \
  --top-k 5 \
  --retrieval-mode hybrid \
  --generation-mode extractive \
  --snapshot-assurance operator_asserted \
  --operator-assertion "I confirm this manifest represents the corpus used for this run." \
  --preflight-only
```

Preflight writes `preflight.json` in the report output directory.

## Actual execution command (REQUIRES SEPARATE APPROVAL — DO NOT RUN NOW)
```bash
PYTHONPATH=. python scripts/benchmark_track_a.py \
  ...same args... \
  --execute
```

`--execute` runs only after preflight passes. Do not run without explicit approval.

## Report outputs and provenance
Output directory contains `preflight.json` and, if executed, `report.json`, `summary.json`, `per_question.json`, `manifest.json`.

Reports record: run config, backend/collection, embedding/chunking config (verified vs configured where known), manifest snapshot/hash/assurance, dataset/PDF hashes, metric definition version, per-question outcomes/errors, metric numerators/denominators/applicable/non-applicable counts, failure counts, latency aggregation policy/counts, git revision (if available), and limitations.

## Metric policy (Phase 2.2+)
- Retrieval/grounding macros: successful applicable answerable questions only.
- Failed rows excluded from success-only denominators but counted in Failure Rate.
- False Abstention Rate: successful answerable only; failed answerable reported separately.
- nDCG `N_rel==0`: `applicable=False`, reason `no_relevant_chunks_in_corpus`.
- Latency percentiles: linear interpolation `(n-1)*p` over successful observations; failed/missing excluded and counted.

## Runtime configuration consistency (Phase 2.5)
- **Resolution**: Before execution, the CLI resolves `AppConfig.from_env()` and builds a safe runtime snapshot (no secrets). It enforces Track A restrictions and preflight/runtime equality **before** constructing `RAGService`.
- **Compared execution-critical fields**: backend, collection, embedding model, retrieval mode, top_k, chunking strategy/size/overlap, generation mode, Gemini/external-model flags, reranker/Cohere flags, Langfuse/external tracing flags. Hybrid alpha is compared when applicable (Weaviate hybrid). Dense/BM25/RRF compared when declared for Chroma. Rerank model/candidate_k compared when reranker is enabled.
- **Unknown handling**: Unknown/null execution-critical fields block execution (`runtime_unknown_critical_fields`). No defaults are inferred.
- **Mismatch behavior**: Any mismatch blocks execution with `RuntimeConfigMismatchError` (`runtime_config_mismatch` / `runtime_unknown_critical_fields` / Track A runtime codes). Diagnostics include field names and safe expected/actual values only; secrets are redacted.
- **Provenance**: Reports include approved preflight config, resolved runtime config snapshots (pre/post service construction), comparison results, mismatch count (must be zero for execution), manifest assurance/hash/snapshot, dataset/PDF hashes, metric definition version, timestamp, and software revision when available. Values are labeled/configured as configured/verified/unknown as appropriate; requested config is not labeled verified unless checked.

## Export the local Chroma manifest

The repository may contain manifests for other backends/collections. Do not use a
Weaviate manifest to benchmark Chroma. Export a fresh manifest from the exact
local collection first (read-only database access):

```bash
PYTHONPATH=. python scripts/export_corpus_manifest.py \
  --persist-dir chroma_db_production \
  --collection satcom_ngp_production_fixed_char_800_160 \
  --output evaluation/results/chroma_corpus_manifest.json \
  --include-text
```

The embedding model and chunking configuration in the export are recorded from
runtime configuration and are explicitly labeled configured, not independently
verified from Chroma metadata. Check that the exported collection name and chunk
count are the expected ones before using the manifest for a benchmark.

## Weaviate chunking provenance and service cleanup (2026-12-01)

### Chunking provenance rule
For a Weaviate benchmark, chunking describes the **existing indexed objects**.
It must be read from the corpus manifest exported from Weaviate object metadata,
not copied from the current `.env` / `AppConfig` ingestion defaults. The current
application configuration may have changed since ingestion and is not historical
evidence.

The runtime snapshot now follows this rule:

- `chunking.strategy`, `chunking.chunk_size`, and `chunking.chunk_overlap` are
  sourced from the preflight corpus manifest for Weaviate.
- `chunking_provenance.source` identifies whether the values were observed in
  object metadata. The observed strategy/version counts and observed size/overlap
  values are retained alongside the snapshot.
- If no manifest is supplied, Weaviate chunking fields are `null` and provenance
  is `not_available_manifest_required`; current environment settings are not
  substituted.
- If the exporter has to use a configured fallback because object metadata does
  not contain chunking fields, the manifest labels that provenance as
  `configured_fallback_not_verified_from_weaviate_object_metadata`. Such values
  must not be described as verified ingestion facts.

This prevents the previous misleading report combination in which runtime
configuration showed `fixed_character / 800 / 160` while the Weaviate objects
identified a structure-aware hierarchical clause-reference strategy.

### Service/client cleanup
`execute_track_a` now places all work after service construction—including service
identity checks and post-construction runtime validation—inside a `try/finally`.
The `finally` calls `service.close()` on both successful and exceptional paths.
`RAGService.close()` is idempotent and closes its owned Weaviate retriever/client
and flushes the tracing client. The retriever itself closes only clients it owns.

The code-level cleanup tests pass. The earlier live run emitted a Weaviate SDK
`ResourceWarning` for an unclosed connection/socket. This sandbox cannot reproduce
the user's live Weaviate Cloud session, so that warning is **not yet declared
resolved**. Re-run the same live benchmark after updating the project; confirm
that no `ResourceWarning` appears. If it persists, capture the complete warning
and inspect SDK/client ownership at the exact call site before changing lifecycle
ownership or adding a second close.

### Verification performed in the working copy

```bash
python -m pytest -q tests/test_benchmark_phase1.py -k "weaviate_runtime_chunking or phase26_execute_track_a_uses_same_config_object_identity or phase26_execute_track_a_mismatch_blocks_service_and_runner" --disable-warnings
python -m pytest -q tests/test_weaviate_retriever.py -k "rag_service_close_closes_owned_weaviate_retriever" --disable-warnings
python -m compileall -q evaluation/benchmark/runtime_config.py evaluation/benchmark/execution.py
```

Results: 4 benchmark/provenance/lifecycle tests passed; 1 retriever cleanup test
passed; compile check passed. A broader run currently stops at a legacy Chroma test
because `chromadb` is not installed in this isolated environment. Chroma is not
the active benchmark backend; no Chroma metrics or optimization work is part of
this Weaviate milestone.


## Relationship-aware parent-to-child expansion experiment

The Weaviate collection stores hierarchical clauses. The relationship graph
represents `parent_child` edges in the child-to-parent direction. A query can
retrieve a parent clause (for example, `3.4`) while the answer-bearing details
are in its children (`3.4.1`–`3.4.3`). The previous expansion path skipped
`parent_child` edges entirely and therefore could not recover those child clauses.

The expansion path now also traverses incoming `parent_child` edges from a
retrieved parent to its children. These candidates are considered before sibling
and previous/next expansion, retain explicit provenance (`direction=parent_to_child`),
and remain subject to `RAG_EXPANSION_MAX_EXTRA_CHUNKS`. This is opt-in and does not
change the current baseline until explicitly enabled.

For a controlled Weaviate experiment, configure the local `.env` as follows:

```env
RAG_ENABLE_CONTEXT_EXPANSION=true
RAG_RELATIONSHIP_GRAPH_PATH=data/SatcomNgpClauseRefExpV1_relationships.json
RAG_EXPANSION_MAX_EXTRA_CHUNKS=8
```

Do not change the retrieval alpha, top-k, generation mode, or collection in the
same experiment. Compare the resulting per-question evidence/citation metrics
against the no-expansion baseline. In particular inspect Q08 (required licenses,
clauses 3.4.1–3.4.3), Q10 (multiple applicants/orbit-spectrum, clause 3.6.8),
and Q13 (domestic service categories, clauses 4.3.1–4.3.4). A successful expansion
unit test does not establish a live retrieval improvement; the Weaviate run must
confirm the fetched child objects exist and are used by evidence selection.

## Suite A baseline failure diagnosis (2026-12-01)

The uploaded `weaviate-suite-a-baseline-002` report was checked against
`tests/fixtures/exp001/exp001_ground_truth.json` and the report's raw retrieved
objects. The failures are not all the same kind:

| Question | Ground-truth evidence | What baseline did | Diagnosis |
|---|---|---|---|
| Q07: Indian Satellite definition | Clause 3.2 | Correct clause 3.2 was retrieved at rank 3, but extractive output cited clauses 3.1 and 2.1 | Retrieval found the evidence; evidence selection/citation selection failed |
| Q08: authorisations/licenses | Clauses 3.4.1, 3.4.2, 3.4.3 | Parent 3.4 was rank 1; answer instead selected 3.6.1 and 3.6.2 | Parent-to-child expansion gap plus weak evidence selection |
| Q10: multiple applicants for same orbit-spectrum | Clause 3.6.8 | Correct clause 3.6.8 was retrieved at rank 4, but citations selected 3.6.7, 3.6.10, and 3.6.9 | Retrieval found the evidence; answer selection/citation selection failed |
| Q13: domestic service categories | Clauses 4.3.1–4.3.4 | Parent 4.3 plus only children 4.3.3 and 4.3.4 were in top five | Hierarchical expansion should recover the missing child clauses; answer still needs completeness checks |

This diagnosis changes the optimization order. First run the controlled
parent-to-child expansion experiment for Q08/Q13. Separately investigate the
extractive evidence selector and citation binding for Q07/Q10; simply increasing
retrieval top-k would not explain why already-retrieved correct chunks were not
cited. Do not tune hybrid alpha or embeddings until these distinct failure modes
are measured independently.
