# SATCOM NGP RAG evaluation-suite correction patch

This archive contains only the files changed during the source-grounding/evaluation-suite audit. It does not contain `.env`, API keys, the full repository, or the source PDF.

## Apply
1. Back up your current working tree.
2. Extract this archive into the repository root, preserving folder paths and allowing these listed files to be replaced.
3. Review the diff before staging; do not use `git add .` because the repository already contains unrelated dirty/untracked work.
4. Run `python -m pytest -q tests/test_config.py tests/test_benchmark_suite_adapters.py`.

## Changes
- Corrected all 23 Suite B evidence spans against `SourceDocument.text`; 13 global start/end pairs changed.
- Expanded SB-05 expected answer to preserve all material FDI qualifications in clause 3.6.1.
- Added a source validator and source-audit reports for Suites B and C.
- Refined Suite C question strata and recorded the corpus-based reason for abstention.
- Selected `SatcomNgpClauseRefExpV1` as the app/Render default and aligned chunking defaults with its structure-aware manifest.
- Updated README/deployment/evaluation documentation.
- Added an audit of existing Weaviate manifest offsets. The audit found unresolved source-offset discrepancies; no live Weaviate objects or collection data were modified.

## Validation
- Targeted tests: 24 passed.
- A broader evaluation test selection: 104 passed, 5 failed due missing local optional dependencies (`chromadb`); those failures were not caused by the suite changes.
- A Weaviate retriever test selection: 68 passed, 5 failed due missing optional dependencies and one environment-sensitive import assertion.
- Suite A source validation: 15 questions / 20 evidence units, zero validation errors.
- Suite B source validation: 15 questions / 23 evidence units, zero validation errors.
- Suite C: 5 unanswerable questions; remains draft pending independent human review.
