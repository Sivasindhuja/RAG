# RAG Retrieval and Generation Diagnostic Audit

**Date:** 2026-12-07  
**Mode:** Read-only diagnostic (no code/config/data/Weaviate/prompt/ground-truth changes)  
**Corpus:** canonical 102-chunk manifest + 102-chunk relationship graph + live Weaviate `SatcomNgpClauseRefExpV1` (102 objects)

## 1. Current configuration and corpus/index status

### Active runtime config (code defaults / env key presence only; no secrets printed)
| Setting | Value (evidence) |
|---|---|
| Retrieval backend | `weaviate` (`src/rag_app/config.py` default; `.env` has `RAG_RETRIEVER_BACKEND` key set) |
| Weaviate collection | `SatcomNgpClauseRefExpV1` (`.env` has `WEAVIATE_COLLECTION` key set; live collection confirmed) |
| Search mode default | `dense` (`config.py` `weaviate_search_mode="dense"`; no `WEAVIATE_SEARCH_MODE` in `.env`) |
| Hybrid alpha default | `0.75` (`config.py`; no `WEAVIATE_ALPHA` in `.env`) |
| Top-k | `5` (`config.py`) |
| Embedding model | `Snowflake/snowflake-arctic-embed-l-v2.0` (`config.py`/ingest) |
| Generation model | `gemini-flash-lite-latest` (`config.py`) |
| Sufficiency threshold | `0.5` (`config.py` `gemini_sufficiency_threshold`) |
| Gemini enabled | `True` default |

### Corpus/index synchronization
- Canonical manifest: `data/SatcomNgpClauseRefExpV1_corpus_manifest.json` = **102** chunks (schema-compatible; hash recomputed).
- Old 107 manifest backup: `data/SatcomNgpClauseRefExpV1_corpus_manifest_107_backup.json`.
- Relationship graph: `data/SatcomNgpClauseRefExpV1_relationships.json` = 102 IDs referenced by edges; 0 missing/unexpected vs manifest.
- Live Weaviate: 102 objects, 0 missing/unexpected/duplicate IDs, exact text parity, 102 vectors dim 1024, vectorizer `text2vec-weaviate` / `Snowflake/snowflake-arctic-embed-l-v2.0` (verified during replacement; no mutation this audit).
- **Synchronized: YES** (manifest 102 == graph 102 == Weaviate 102).

### Local vs Render
- `render.yaml`: `WEAVIATE_COLLECTION=SatcomNgpClauseRefExpV1`, `WEAVIATE_SEARCH_MODE=dense` (matches intended). 
- Local `.env` sets backend/collection keys only (no mode/alpha/threshold). No code-level discrepancy found. Deployed Render runtime/logs not inspected.

## 2. Retrieval relevance investigation (exp001_primary_v1, 15 questions)

**Evidence:** deterministic Suite A benchmark `data/observability/chunk_fix/benchmark_102_hybrid75/report.json` (read-only, extractive, Weaviate, hybrid alpha 0.75 resolved by harness, top_k=5). Per-question from report `per_question`/`raw_response`.

### Per-question summary

| QID | Recall@5 | Precision@5 | MRR@5 | nDCG@5 | Hit@5 | Relevant flags (1-5) | Covered | Missing |
|---|---:|---:|---:|---:|---:|---|---|---|
| Q01 | 1.0 | 0.2 | 0.5 | 0.6309 | 1.0 | [0,1,0,0,0] | Q01-E01 | - |
| Q02 | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 | [1,0,0,0,0] | Q02-E01 | - |
| Q03 | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 | [1,0,0,0,0] | Q03-E01 | - |
| Q04 | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 | [1,0,0,0,0] | Q04-E01 | - |
| Q05 | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 | [1,0,0,0,0] | Q05-E01 | - |
| Q06 | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 | [1,0,0,0,0] | Q06-E01 | - |
| Q07 | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 | [1,0,0,0,0] | Q07-E01 | - |
| Q08 | 0.3333 | 0.2 | 0.2 | 0.1815 | 1.0 | [0,0,0,0,1] | Q08-E02 | Q08-E01,E03 |
| Q09 | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 | [1,0,0,0,0] | Q09-E01 | - |
| Q10 | 1.0 | 0.2 | 0.25 | 0.4307 | 1.0 | [0,0,0,1,0] | Q10-E01 | - |
| Q11 | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 | [1,0,0,0,0] | Q11-E01 | - |
| Q12 | 1.0 | 0.4 | 1.0 | 0.9197 | 1.0 | [1,0,0,1,0] | Q12-E01,E02 | - |
| Q13 | 0.25 | 0.2 | 0.2 | 0.151 | 1.0 | [0,0,0,0,1] | Q13-E04 | Q13-E01-03 |
| Q14 | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 | [1,0,0,0,0] | Q14-E01 | - |
| Q15 | 1.0 | 0.2 | 1.0 | 1.0 | 1.0 | [1,0,0,0,0] | Q15-E01 | - |

### Aggregate metrics (actual denominators from report)
- Recall@5 = **0.905553** (13.5833/15)
- Precision@5 = **0.213333** (3.2/15)
- MRR@5 = **0.8100** (12.15/15)
- nDCG@5 = **0.82092** (12.3138/15)
- Hit rate@5 = **1.0** (15/15)
- Evidence coverage = **0.905553** (= recall under current evidence-unit overlap definition; report states this identity)
- Failure rate = **0.0** (0/15)

### Why precision is low despite strong recall
1. **Metric/denominator effect (primary, confirmed):** most questions have 1 gold evidence unit and k=5; 1 relevant / 5 retrieved = 0.2. Q12 has 2 gold units => 0.4. Flags show single relevant hit in most rows.
2. **Ranking misses for some queries (confirmed):** Q01 relevant at rank 2, Q10 rank 4, Q08 rank 5, Q13 rank 5 (hit but low MRR).
3. **Multi-evidence recall gaps (confirmed):** Q08 missing 2/3 units; Q13 missing 3/4 units. These are retrieval breadth failures for multi-part evidence.
4. **Dense vs lexical contribution unavailable:** raw responses expose only `retrieval_scores.weaviate_score` (hybrid aggregate), no separate dense/BM25 component. Cannot attribute Q08/Q10/Q13 to dense/lexical/fusion with available traces.
5. **Expansion adds related but non-gold chunks (observed, Q B):** adds siblings/cross-refs (e.g. 4.2, 2.2) useful for context but not gold-labeled.

**Not concluded:** whether dense-only would rank Q08/Q10/Q13 better (no controlled dense-vs-hybrid component trace captured).

## 3. Answerability guard investigation (Q A/B)

### Guard logic (code evidence)
- `src/rag_app/service.py` `_selected_lexical_support()` (~L84-132): token overlap ratio `|q ∩ s| / |q|` where `s` is tokens from **selected grounded statement texts only** (`stmt.text`), not full chunk text. Uses `content_tokens()` (`src/rag_core/pipeline.py` ~L231): lowercase `[a-z0-9]+`, len>=3, stopwords removed.
- Distinctive-token safety rule: if distinctive query tokens (len>=5, not in `_AMBIGUOUS_SUPPORT_TOKENS`) exist and none appear in selected evidence -> 0.0.
- Guard (`service.py` ~L792-805): when pipeline `ANSWERED` but `selected_support < gemini_sufficiency_threshold` (0.5), abstains with `insufficient_selected_evidence:selected_lexical_support=...`.

### Q A — "What authorisations or licenses are required to establish an Indian Satellite System?"
- Retrieved: `3.4::off11661`, `3.6.1 part_0`, `ARTICLE-4::BODY part_1`, `3.4.1::off11800`, `3.5 part_0`.
- Expansion: added `3.4.2`, `3.4.3` (parent_child) + related continuations/siblings.
- Assembled included complete 3.4 + 3.4.1-3.4.3.
- Gemini answer: enumerated 3.4.1-3.4.3 with citations [1]-[3] to correct chunks. **Complete/supported.**

### Q B — "What are the different categories of domestic satellite communication services in India?"
- Retrieved: `4.1`, `4.3::off31512`, `ARTICLE-4::BODY part_0`, `3.2`, `2.2 part_0`.
- Expansion: added `4.3.1-4.3.4` (parent_child), BODY part_1, 2.2 part_1, 4.2 parts.
- Assembled included 4.3 + 4.3.1-4.3.4 (**all required present; no retrieval/expansion loss**).
- Pipeline selected statements (read-only reproduction via `RAGService.pipeline.answer_from_hits`): 4 short statements
  - 4.3.1 "Broadcasting (moving images (TV) a nd associated sound; and audio (radio))" — overlap `[]`
  - 4.3.2 "Public Switched Telephone Network (domestic)" — overlap `[domestic]`
  - 4.3.3 "Value Added Services (domestic) ..." — overlap `[domestic, services]`
  - 4.3.4 "Land Mobile Satellite Services (Domestic and Coastal Waters):" — overlap `[domestic, satellite, services]`
- Query tokens: `[categories, communication, different, domestic, india, satellite, services]` (7).
- Selected-statement overlap: `[domestic, satellite, services]` = 3/7 = **0.4286** (matches runtime). Missing: `[categories, different, communication, india]`.
- Full assembled-context token support was **0.7143** (includes missing terms in other chunks), but guard used selected-statement support.
- 4.3 intro chunk (contains "different categories") was retrieved/assembled but not selected as a grounded statement.
- Guard result: `answerability_guard_applied=True`, reason `insufficient_selected_evidence:selected_lexical_support=0.4286<threshold=0.5`; answer replaced by abstention. Citations still included 4.3.1-4.3.4.

### Root cause (CONFIRMED)
**False abstention:** guard scores literal token overlap against **short selected statement texts** (not full selected evidence/chunk text). Query terms "categories/different/communication/india" are absent from the short child titles but present/relevant in assembled evidence (4.3 intro/context). No synonym/inflection/domain equivalence handling in `content_tokens/_selected_lexical_support`.

### Same-failure risk
Any query whose key terms appear in parent/intro or full evidence but not in short pipeline-selected statements can be falsely abstained. Exhaustive list not measured.

## 4. Generation-quality investigation

- **Q A:** evidence complete; Gemini invoked; answer complete; citations correct; no unsupported claims.
- **Q B:** evidence complete in assembled context and pipeline selected relevant 4.3.1-4.3.4 statements/citations; Gemini normal answer blocked by answerability guard (guard false abstention). Not a retrieval failure, not a generation hallucination.
- No broad Gemini eval run. Only 2 regression traces + read-only pipeline reproduction.

## 5. Ranked evidence-supported issues

1. **P1 CONFIRMED — Answerability guard false abstention.** Guard uses selected statement texts only; literal overlap misses valid context terms. (Q B)
2. **P2 PARTIALLY CONFIRMED — Multi-evidence retrieval misses/ranking drops.** Q08 recall 0.333, Q13 0.25; Q10 MRR 0.25. Component cause unknown.
3. **P3 CONFIRMED METRIC ARTIFACT — Low precision@5 under sparse gold + k=5.** Not by itself retrieval failure.
4. **P4 OBSERVED — Expansion adds related non-gold chunks.** May dilute context/guard signals.

## 6. Recommended smallest corrective action (no implementation)
1. **P1:** Evaluate support against full text of selected evidence chunks (or union of statement+source chunk text) before abstaining; keep threshold unchanged initially. Add Q B regression + true-abstention regressions.
2. **P2:** Instrument hybrid component scores (dense/lexical) per hit; run read-only dense-vs-hybrid on Q08/Q10/Q13.
3. **P3:** No code change; report hit/recall/MRR/evidence coverage alongside precision.
4. **P4:** No change now; reassess after P1.

## 7. Tests/verification for future fix
- Unit: support calculation returns >=0.5 (or passes guard) for Q B when 4.3.1-4.3.4 selected and 4.3 intro present/selected context.
- Regression: Q B Gemini path does not abstain; citations include 4.3.1-4.3.4.
- Negative: true no-evidence questions still abstain.
- `pytest tests -q -k "not real_index"`.

## 8. Limitations
- No Render live logs/env values inspected.
- No dense/lexical per-component scores in Weaviate hybrid traces.
- No separate ci_golden/generalization Gemini runs (cost/quota).
- Benchmark metrics run in harness-resolved hybrid alpha 0.75 (app default dense) — mode noted.
- No code/tests/data changed.
