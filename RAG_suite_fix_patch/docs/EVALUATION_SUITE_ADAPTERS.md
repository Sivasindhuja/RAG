# Evaluation suite adapters and execution status

## Purpose

The benchmark inputs have different schemas and answerability semantics. They
must be loaded through separate adapters and scored with metrics appropriate to
their purpose. The source JSON files remain unchanged.

## Current adapters

| Suite | Dataset | Items | Purpose | Verification |
|---|---|---:|---|---|
| A | EXP-001 CSV + ground truth | 15 | Answerable retrieval/grounding baseline | Verified fixture; requires source-PDF mapping |
| B-answerable | `evaluation/drafts/suite_b_edge_case_answerable_draft_v4.json` | 15 | Cross-reference and multi-evidence retrieval/grounding | Source spans checked against the corpus PDF; independent human review pending |
| C-unanswerable | `evaluation/drafts/suite_c_unanswerable_draft_v1.json` | 5 | Abstention behavior, stratified by out-of-domain, adjacent-domain, missing-value, and unsupported-detail cases | Source reviewed; independent human review pending |
| Legacy B | CI golden unanswerable subset | 5 by default | Backward-compatible diagnostic abstention set | Draft |

`load_suite_b_answerable` retains `start_char`/`end_char` and
`start_offset`/`end_offset` as separate fields. `validate_suite_b_answerable_source`
checks that page-relative offsets map to global offsets in the canonical
concatenated pypdf text and that every exact excerpt matches its source slice.
The v4 audit corrected 13 global-offset spans; all 23 evidence excerpts now
match the supplied PDF exactly. The PDF SHA-256 is recorded in the dataset and
source-audit artifact. SB-05's expected answer was expanded to include the
indirect-investment proviso and Government-approval qualification in clause
3.6.1. See `evaluation/drafts/suite_b_edge_case_answerable_draft_v4_source_audit.json`.

Suite C records the reason each item is unanswerable. In particular, UNANS-P1
is an in-domain missing-value case: clause 3.7.2.2 mentions a reasonable fee
but does not state an amount. UNANS-P2 asks for a 5G allocation absent from the
corpus, although the document discusses spectrum coordination generally. See
`evaluation/drafts/suite_c_unanswerable_draft_v1_source_audit.json`.

## Canonical Weaviate collection and metric prerequisite

The selected collection is `SatcomNgpClauseRefExpV1` (107 structure-aware
chunks). The checked-in manifest's global offsets are not yet consistently
aligned with its page-relative metadata/source text: 46/107 starts match the
page-derived offsets, while 61 differ by -2, -1, or +1 characters; 66/107
chunks exactly match their recorded global source slice. See
`evaluation/drafts/weaviate_clause_ref_v1_source_offset_alignment_audit.json`.
The Suite B gold spans are now correct against the canonical PDF, but this
collection-level discrepancy must be reconciled or explicitly accounted for
before treating offset-overlap retrieval/citation metrics as definitive. No
live Weaviate objects or collection data were modified.

`load_suite_c_unanswerable` enforces that every question expects abstention,
has no expected answer, and has no evidence units. Its category labels are
preserved.

## Runners

- `run_suite_a_deterministic`: Suite A retrieval/grounding metrics.
- `run_suite_b_answerable_deterministic`: Suite B answerable retrieval,
  citation, and extractive-support metrics. nDCG is unavailable unless a
  verified corpus manifest is supplied; this diagnostic runner currently
  records that limitation explicitly.
- `run_suite_c_abstention`: Suite C abstention-only metrics. It does not
  contribute retrieval metrics.

Suite B and C remain diagnostic while their source datasets are drafts.
Source-span correctness is now checked automatically for Suite B, but neither
suite has received independent human annotation review. They must not be used
as frozen CI quality gates until that review is complete.

## Local Chroma manifest

Use `scripts/export_corpus_manifest.py` to export the exact local Chroma
collection before running Suite A. Do not reuse the included Weaviate manifest
for a Chroma run. The export is read-only with respect to the Chroma database.
The embedding model and chunking settings are recorded from configuration and
are labeled as configured rather than independently verified from collection
metadata.
