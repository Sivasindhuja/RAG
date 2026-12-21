# CHUNK_SIZE_LIMIT_INVESTIGATION

**Date:** 2026-12-07  
**Scope:** Read-only investigation. No code/tests/manifests/config/Weaviate changed.

## Executive answer

**The 1,000-character limit is NOT a Weaviate requirement and NOT a Snowflake Arctic Embed L v2.0 hard input limit.** It is primarily a **chunker/config/validation choice** in this repository (fixed-window baseline from EXP-001 and a soft technical limit in the structure-aware chunker), with one ingestion guard that currently treats oversized chunks as audit failures.

## 1) Where is the 1,000-character limit originally defined?

| Location | Line(s) | What it defines | Confirmed |
|---|---:|---|---|
| `src/rag_core/chunker.py` | 38 | `MAX_CHUNK_CHARS = 1000` constant | Fact (code) |
| `src/rag_core/chunker.py` | 1331-1360 | `FixedCharacterChunker` docstring says "1000-character windows..." and default `chunk_size: int = MAX_CHUNK_CHARS` | Fact (code) |
| `src/rag_core/chunker.py` | 1129-1136 | `StructureAwareChunker` docstring: `max_chars` is optional technical soft limit (e.g. embedding model limit), default `None` | Fact (code) |

Related but different default:
- `src/rag_app/config.py` line 180: `chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "800"))` (default 800, not 1000). Line 181 overlap 160. Line 182 strategy fixed_character.

## 2) Which components consume or enforce it?

| Component | Line(s) | Behavior | Type |
|---|---:|---|---|
| `src/rag_core/chunker.py` `FixedCharacterChunker` | 1333-1343, 1354-1365 | Uses `chunk_size` default 1000 and validates overlap < chunk_size | Chunker config/default |
| `src/rag_core/chunker.py` `StructureAwareChunker.chunk()` | 1180-1193 | If `max_chars` set and clause len > max_chars, tries safe split; if no safe boundary, keeps whole and sets `split_reason="no_safe_boundary_keep_whole"` | Soft limit (not hard truncation) |
| `src/rag_core/chunker.py` split/pack helpers | 754-913 | Uses `max_chars` as packing target | Chunker split logic |
| `src/rag_core/chunker.py` `audit_source_coverage()` | 1046-1088 | Marks chunks > `max_chars` as `oversized_chunks` and adds issue `"one or more chunks exceed the configured maximum size"` when `max_chars` is not None | Validation rule |
| `scripts/weaviate_ingest.py` | 57-74, 167-169 | Builds chunks with config chunk_size; runs audit; `raise SystemExit` if audit not ok | Ingestion enforcement (fails on audit issue) |
| `tests/test_clause_chunking_regression.py` | 34,45,63,83,104,112-120 | Uses `max_chars` in tests; includes case "Single paragraph longer than 1000 chars never hard-split..." | Test expectation (soft-limit semantics) |
| `tests/test_chunking_semantic_boundaries.py` | 9 | Uses `StructureAwareChunker(max_chars=1000)` | Test config choice |
| `src/rag_core/index.py` | 132 | `*1000.0` is milliseconds conversion only | Not a chunk limit |

No 1000-char limit found in `src/rag_core/document.py`.

## 3) Unit of measurement

**Characters (`len(text)` in Python), not tokens and not bytes.** Evidence: chunker compares `len(content)`/`len(part_text)` to `max_chars` (`chunker.py` lines 894, 1046, 1180). Fixed chunker also advances by character offsets.

## 4) Snowflake Arctic Embed L v2.0 actual input limit

**Confirmed (official model card/docs):**
- Hugging Face model card `Snowflake/snowflake-arctic-embed-l-v2.0` states: "Long Context Support: ... context window of up to 8192..." and example code uses `max_length=8192`.
- Model card discussion confirms 512 was erroneous example; maintainers clarified 8192 context for l-v2.0 (based on BGE-M3-retromae/XLM-R long-context variant). "Both models handle 8192..." (lukemerrick).
- Snowflake blog (Dec 4, 2024): "Both sizes support a context length of up to 8,192 tokens."
- MTEB/model metadata: Max Tokens 8,192.

**Measurement unit:** tokens (tokenizer sequence length), not characters.

**Implication for 1,000 chars:** 1,000 characters is far below an 8,192-token window in normal text. 1,200–1,500 chars is also typically far below 8,192 tokens (roughly ~300-500 tokens depending on text; exact count requires tokenizer). **Assumption:** SATCOM policy chunks at 1,500 chars will not hit 8,192-token limit; verify with tokenizer if ever near long-context sizes.

## 5) Weaviate corresponding object-text size restriction

**Confirmed from Weaviate docs:** `text` property type has no documented 1,000-char max in the data type/property reference; docs focus on tokenization/indexing behavior. `blob` docs explicitly say "There is no max file size limit" (different type). Property names have max length constraints (not property text values). Tokenize endpoint (preview) has 10,000-char request limit for that endpoint only, not object storage.
**Conclusion:** No evidence of a Weaviate `text` property limit equivalent to 1,000 chars. Practical limits are request/batch/resource related and model/vectorizer limits.

## 6) Why was 1,000 chosen? Experimental evidence?

**Confirmed by repo evidence:** 1,000 chars / 200 overlap is the EXP-001 fixed-character baseline (chunker docstring line 1331-1343: "Reproduces the accepted EXP-001 configuration: 1000-character windows with 200-character overlap (step 800)").
**Assumption / limited evidence:** appears to be an experimental baseline heuristic for fixed-window retrieval, not a model-capacity requirement. No evidence found in code that 1000 was derived from Arctic token limit. Config default later diverged to 800 (`config.py` line 180), indicating this is configurable policy, not a hard platform limit.

## 7) What happens if a chunk is 1,200–1,500 characters?

**Current code behavior (confirmed):**
- StructureAwareChunker: if `max_chars` is set and content exceeds it, tries safe split; if split yields parts, emits parts; if no safe boundary, keeps whole (`chunker.py` 1180-1193). Parts can still exceed `max_chars` (observed in regenerated corpus: 1345/1186/1158/1372-char parts with `split_reason=safe_structural_boundary_due_to_technical_limit`).
- `audit_source_coverage()` flags any `len(chunk.text) > max_chars` as oversized and adds audit issue (line 1046-1088).
- `scripts/weaviate_ingest.py` exits on any audit issue (line 73-74). So ingestion currently blocks.
- Embedding/model: no evidence of failure at 1,200–1,500 chars for Arctic v2.0 8k-token context.

## 8) Would increasing the limit affect embedding truncation, retrieval quality, latency, memory or indexing?

**Facts:**
- 8,192 token model limit means 1.5k chars is unlikely to truncate.
- Larger chunks can change retrieval granularity (more context per chunk, fewer chunks, possibly lower precision / different recall) — quality impact is empirical.

**Assumptions (needs measurement):**
- Slightly higher embedding latency/memory per chunk possible but small at this size.
- Index/object count decreases (102 vs 107 in our regenerated local test) or stays similar depending on splits.
- Retrieval quality impact must be evaluated by approved evals; do not assume better/worse.

## 9) Safest configuration for our structured SATCOM NGP document

**Recommendation:** **Increase/remove the arbitrary 1,000-character hard audit failure in favor of model-aware validation**, while keeping a **soft target**.

Specifically (investigation recommendation, not implemented):
1. Keep structure-aware semantic boundaries as primary rule (already in code).
2. Treat `max_chars` as a soft packing target (e.g. 1000-1600 chars) rather than hard fail, or set to a model-aware ceiling (well below 8k tokens; e.g. token-based check or conservative char ceiling like 4000 chars) for safety.
3. Change audit/ingest so "oversized but safely split/unsplittable by semantic rule" is a warning/metadata, not a hard blocker, unless a true model/token limit is exceeded.
4. Keep exact source offsets/text fidelity checks as hard failures.
5. For Arctic L v2.0, token limit is 8,192; a 1,200-1,500 char clause is safe.

**Why:** Current hard 1000-char audit blocks semantically valid chunks (4 observed) and forced/still allows mid-size clause parts that are already over 1000 but were produced by splitter; the real model limit is much larger.

## Ownership / justification

- **Owner:** repository chunker/audit/ingest logic (`src/rag_core/chunker.py`, `scripts/weaviate_ingest.py`) and config defaults (`src/rag_app/config.py`).
- **Justification:** historical fixed-window baseline (EXP-001) and conservative technical soft limit. **Not technically justified as a model/Weaviate hard limit for Arctic Embed L v2.0.**

## External references

- Snowflake Arctic Embed L v2.0 model card: https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0 (8192 context / max_length example)
- Model discussion (8192 confirmation): https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0/discussions/3
- Snowflake blog: https://www.snowflake.com/en/blog/engineering/snowflake-arctic-embed-2-multilingual/ ("Both sizes support a context length of up to 8,192 tokens")
- MTEB/model metadata: https://huggingface.co/spaces/mteb/leaderboard (model page shows Max Tokens 8,192)
- Weaviate text data type docs: https://docs.weaviate.io/weaviate/config-refs/datatypes
- Weaviate indexing/config refs: https://docs.weaviate.io/weaviate/config-refs/indexing/inverted-index
