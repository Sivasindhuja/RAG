# Chunk Integrity Audit — SatcomNgpClauseRefExpV1

**Date:** 2026-12-07  
**Scope:** Read-only offline audit of corpus manifest + PDF comparison. **Live Weaviate collection was NOT queried.**  
**No mutations performed. No credentials exposed.**

## Phase 1 — Schema/ingestion inspection (repo-verified)

**Ingestion implementation:** `scripts/weaviate_ingest.py`
- Builds chunks from `data/satcom-ngp.pdf` using `StructureAwareChunker` (when strategy is structure-aware) or `FixedCharacterChunker`.
- Safety: refuses if audit fails; default no delete; destructive recreate requires explicit flags.
- Stores properties via `src/rag_core/index.py::chunk_to_metadata` + text.

**Configured Weaviate properties (from ingest script):** `chunk_id` (text, tokenization field), `text` (text), `section` (text, filterable+searchable), `source` (text), `page` (int), `start_page` (int), `end_page` (int), `start_offset` (int), `end_offset` (int), `section_title` (text), `section_path` (text[]), `section_level` (int), `parent_id` (text), `parent_section` (text), `subclause_ids` (text[]), `definition_phrases` (text[]), `cross_references` (text[]), `content_type` (text), `clause_number` (text), `title` (text), `normalized_reference` (text), `kind` (text), `anchor_ids` (text[]), `relation_types` (text[]), `resolved_target_ids` (text[]), `resolved_target_sections` (text[]), `source_file` (text), `chunk_strategy` (text), `parser_version` (text), plus legacy/experimental fields. Vectorizer: `text2vec_weaviate` Snowflake arctic-embed-l-v2.0 (manual vectorization off in client).

**Manifest (repo):** `data/SatcomNgpClauseRefExpV1_corpus_manifest.json` (schema v1.0.0). Fields per chunk: `chunk_id, source, text, text_hash, start_offset, end_offset, start_page, end_page, chunk_sequence, section, heading, article, metadata`. Manifest metadata includes `chunking_config`: `structure_aware`, `max_chars=1000`, `overlap=0`, `version=hierarchical_clause_reference_v1`; `embedding_model=Snowflake/snowflake-arctic-embed-l-v2.0`; `chunk_count=107`.

**Live schema verification (2026-12-07, read-only):** VERIFIED. Collection `SatcomNgpClauseRefExpV1` exists; 41 properties. Includes `chunk_id,text,section,source,page,start_page,end_page,start_offset,end_offset,section_title,section_path,section_level,parent_id,parent_section,subclause_ids,definition_phrases,cross_references,content_type,clause_number,title,normalized_reference,kind,anchor_ids,relation_types,resolved_target_ids,resolved_target_sections,source_file,chunk_strategy,parser_version` etc. (Full schema exported locally to `data/observability/weaviate_audit/schema.json`, not committed.)

## Phase 2 — Read-only export (EXECUTED, read-only)

**Script:** `scripts/weaviate_readonly_audit.py` (read-only). Uses `collection.iterator(include_vector=False)` and `collection.config.get()` only. No create/update/delete/reindex. Loaded `.env` safely (no secret printing).
- Exports (local, uncommitted): `data/observability/weaviate_audit/schema.json`, `objects_full.json` (full text), `objects_summary.csv`, `comparison_report.json`.

**Result summary:**
```json
{
  "collection": "SatcomNgpClauseRefExpV1",
  "weaviate_object_count": 107,
  "manifest_chunk_count": 107,
  "missing_in_weaviate": 0,
  "unexpected_in_weaviate": 0,
  "duplicate_chunk_ids_in_weaviate": 0,
  "text_mismatches": 0,
  "metadata_mismatches": 0
}
```

## Phase 3 — Manifest vs PDF / corpus comparison (offline, verified)

| Check | Result | Evidence |
|---|---|---|
| Manifest chunk count | 107 | manifest `chunk_count=107` |
| Sections represented | 90 section IDs | manifest sections |
| Articles represented | 4 | ARTICLE-1..4 |
| Text matches PDF slice (`doc.text[start:end] == chunk.text`) | 0 mismatches / 107 | offline comparison |
| Uncovered significant PDF ranges | 0 | full-text coverage scan (non-whitespace) |
| Manifest vs live Weaviate objects | 0 missing / 0 unexpected / 0 duplicates | live read-only export comparison |
| Duplicate IDs / unexpected objects in Weaviate | None | live comparison |

## Phase 4 — Structural chunk integrity audit (offline manifest/PDF)

**Checks performed on all 107 manifest chunks:** exact offset/text match to PDF, coverage gaps, list-cue boundary heuristic, manual inspection of flagged sections.

| Finding | Severity | Status | Evidence |
|---|---|---|---|
| Intro ends with list cue but list items in separate child chunks (answer-unit split) | **High** | CONFIRMED | `satcom-ngp::ARTICLE-3::3.4::off11661` (sec 3.4, p5, 11661-11796) ends with “These are:” and contains no 3.4.1/3.4.2/3.4.3 bodies; children exist as `...::3.4.1::off11800`, `...::3.4.2::off12338`, `...::3.4.3::off12565`. |
| Intro ends with list cue but categories in separate child chunks | **High** | CONFIRMED | `satcom-ngp::ARTICLE-4::4.3::off31512` (sec 4.3, p13, 31512-31773) ends with “categorised as follows:” only; children `4.3.1..4.3.4` exist (`off31777`,`off32168`,`off32452`,`off32783`). |
| Intro/list cue split across same-section parts (adjacent) | **Medium** | CONFIRMED | `satcom-ngp::ARTICLE-2::2.2::part_2::off2968` (sec 2.2, p2, 2968-3314) ends with “are:”; list items (a)-(d) are in adjacent `...::2.2::part_3::off3317` (3317-4191). Same section, but split boundary. |
| Mid-sentence boundary | Not detected by heuristic | NOT FULLY VERIFIED | manual review still needed; no automated sentence parser proof |
| Mid-paragraph boundary | Not detected by heuristic | NOT FULLY VERIFIED | manual review needed |
| Split nested lists | Suspected possible in long clauses | NOT VERIFIED | requires clause-by-clause review |
| Tables split across chunks | NOT VERIFIED | no table-specific detector |
| Duplicate/overlapping text | NOT VERIFIED in Weaviate; manifest chunks are non-overlapping by offsets | PARTIAL |
| Incorrect page/offset mappings (manifest vs PDF) | None found | CONFIRMED (manifest/PDF) |
| Source text missing from corpus | No significant uncovered ranges | CONFIRMED (manifest/PDF) |

**Parent/child relationships (live verified):**
- All 9 expected 3.4/4.3 objects present in live collection: `3.4, 3.4.1, 3.4.2, 3.4.3, 4.3, 4.3.1, 4.3.2, 4.3.3, 4.3.4` (all FOUND with expected offsets/pages/text lengths).
- Live `parent_id` values are article-level (`ARTICLE-3` / `ARTICLE-4`), not clause-level parent (e.g. 3.4.1 parent_id is ARTICLE-3, not 3.4). `parent_section` is null. Therefore clause-level hierarchy is NOT encoded in Weaviate object fields.
- Clause-level parent-child edges exist in `data/SatcomNgpClauseRefExpV1_relationships.json` (3.4->3.4.1/2/3, 4.3->4.3.1/2/3/4). Expansion must rely on relationship graph or manifest fallback (code fix applied in service; see master audit).

## Phase 5 — PDF comparison

- Original PDF `data/satcom-ngp.pdf` used as authoritative source.
- All 107 manifest chunks match exact PDF text slices (by offsets). No extraction/normalization mismatch detected at manifest level.
- OCR/extraction quality issues visible in text (spacing artifacts like “Co mmunications”, “Signa tory”) but these are source-extraction artifacts present consistently in PDF-extracted text and manifest; not chunk-boundary corruption. Severity: Low/Medium (quality), not a missing-text defect.

## Confirmed defects vs suspected

**Confirmed defects (evidence-backed):**
1. RC-001 class: answer-bearing enumerated children separated from intro parent chunks (3.4, 4.3) causing incomplete evidence selection when only parent retrieved. (High)
2. 2.2 part_2/part_3 list cue split (Medium).

**Suspected / not fully verified:** other list/definition/procedure splits not flagged by simple heuristic; live Weaviate parity; sentence/paragraph boundary quality across all 107 chunks.

## Sections requiring manual review
- 2.2 (part split)
- 3.4 / 3.4.1-3.4.3 (confirmed)
- 4.3 / 4.3.1-4.3.4 (confirmed)
- Any clause containing “following:”, “as follows:”, “These are:”, nested enumerations, or cross-article references (scan recommended).

## Overall conclusion

- **Manifest/PDF integrity:** PASS for text/offset coverage (107/107 exact match, no uncovered significant ranges).
- **Structural answer-unit completeness:** **FAIL (confirmed for 3.4, 4.3; warning for 2.2).** Parent intro chunks can be retrieved without child list items; this is a systemic evidence-completeness risk.
- **Live Weaviate parity:** PASS (read-only). 107/107 objects match manifest by chunk_id/text/metadata; no missing/unexpected/duplicates.
- **Clause-level parent metadata in Weaviate:** NOT PRESENT (parent_id is article-level only). This is a confirmed metadata limitation; graph/manifest fallback is required for parent->child expansion.

## Artifacts

- Read-only export script: `scripts/weaviate_readonly_audit.py` (executed read-only).
- Local exports (uncommitted, ignored dir): `data/observability/weaviate_audit/schema.json`, `objects_full.json`, `objects_summary.csv`, `comparison_report.json`.
- This report: `docs/CHUNK_INTEGRITY_AUDIT.md`.
