# Evaluation suite adapters and execution status

## Purpose

The benchmark inputs have different schemas and answerability semantics. They
must be loaded through separate adapters and scored with metrics appropriate to
their purpose. The source JSON files remain unchanged.

## Current adapters

| Suite | Dataset | Items | Purpose | Verification |
|---|---|---:|---|---|
| A | EXP-001 CSV + ground truth | 15 | Answerable retrieval/grounding baseline | Verified fixture; requires source-PDF mapping |
| B-answerable | `evaluation/drafts/suite_b_edge_case_answerable_draft_v4.json` | 15 | Cross-reference and multi-evidence retrieval/grounding | Draft; not independently verified |
| C-unanswerable | `evaluation/drafts/suite_c_unanswerable_draft_v1.json` | 5 | Abstention behavior | Draft; not independently verified |
| Legacy B | CI golden unanswerable subset | 5 by default | Backward-compatible diagnostic abstention set | Draft |

`load_suite_b_answerable` retains `start_char`/`end_char` and
`start_offset`/`end_offset` as separate fields. It does not infer or rewrite
coordinate systems. The 23 required evidence units are validated for source,
page, clause, excerpt, ID, and valid global offsets.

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

Suite B and C remain diagnostic while their source datasets are drafts. They
must not be used as frozen CI quality gates until independently reviewed.

## Local Chroma manifest

Use `scripts/export_corpus_manifest.py` to export the exact local Chroma
collection before running Suite A. Do not reuse the included Weaviate manifest
for a Chroma run. The export is read-only with respect to the Chroma database.
The embedding model and chunking settings are recorded from configuration and
are labeled as configured rather than independently verified from collection
metadata.
