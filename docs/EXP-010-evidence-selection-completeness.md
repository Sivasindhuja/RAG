# EXP-010 — Intent-aware evidence selection and answer completeness

**Date:** 2026-12-01  
**Status:** Implemented locally; offline regression tests pass; live Weaviate evaluation pending.  
**Scope:** Extractive answer selection only. Retrieval configuration, Weaviate collection, embeddings, hybrid alpha, top-K, expansion graph, and benchmark ground truth are unchanged.

## Motivation

EXP-009 showed that the assembled context could contain the relevant evidence while the extractive selector still chose adjacent or incomplete material. The four diagnostic cases were:

- Q07: the definition in §3.2 was present, but introductory §3.1 material was also selected.
- Q08: the answer selected eligibility/credential clauses (§§3.6.1–3.6.2) instead of listing the three authorisations in §§3.4.1–3.4.3.
- Q10: the conflict procedure in §3.6.8 was present but could lose to adjacent allocation cases.
- Q13: the answer selected only three of the four sibling categories in §§4.3.1–4.3.4.

## Changes

1. **Definition requests:** explicit definition questions now prefer a verbatim definition statement, with a subject-aligned governing heading. This is a selection rule and does not add source text or synthesize a definition.
2. **Enumerations:** explicit category/type/list and required-authorisation questions now select a coherent numbered sibling group from the retrieved/expanded context. Zero lexical-overlap siblings may be retained only when they belong to a group that has at least one positively relevant member. This permits complete numbered lists without using benchmark labels or hard-coded question IDs.
3. **Conflict procedures:** a narrowly scoped score bonus applies when the question concerns a procedure/conflict among applicants for the same orbit-spectrum and a candidate itself describes multiple applicants requesting the same orbit spectrum. This distinguishes the conflict procedure from neighbouring planned-band or advance-invitation cases.
4. **Citations:** existing behavior remains: citations are emitted only for chunks contributing selected verbatim statements, and source offsets are retained.

## Regression coverage

Added tests for Q07-style definition selection, Q08-style three-item authorisation selection, Q10-style same-orbit-spectrum conflict selection, and Q13-style four-category completeness. Existing selector and citation tests remain passing.

## Verification

- `python -m pytest -q tests/test_pipeline.py --disable-warnings`: **35 passed**.
- `python -m pytest -q tests/test_pipeline.py tests/test_benchmark_phase1.py -k 'not chroma_manifest_export_and_hash and not b7_manifest_missing_required_fields_reported and not phase19_identical_exports_same_snapshot_and_hash' --disable-warnings`: **114 passed, 3 deselected**. The three deselected tests require the unavailable legacy `chromadb` dependency; no Chroma evaluation was run.
- `python -m compileall -q src evaluation scripts tests`: passed.

## Limitations / decision

This is not yet a quality promotion. The offline tests validate deterministic selection behavior on controlled evidence chunks, not the live Weaviate runtime. Run the unchanged Suite A benchmark against the same live collection and compare Q07/Q08/Q10/Q13 selected sections, answer coverage, citation precision/recall, statement support, and latency. Preserve canonical Recall@5 and the EXP-009 report as the comparator. If any regression appears outside these four cases, review before promotion.
