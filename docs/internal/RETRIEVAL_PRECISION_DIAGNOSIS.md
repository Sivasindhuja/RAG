# Retrieval Precision Diagnosis (Read-Only)

**Date:** 2026-12-07  
**Scope:** read-only investigation. No code/config/data/Weaviate/prompts/ground-truth changes.  
**Baseline:** 102-chunk corpus, `SatcomNgpClauseRefExpV1`, Snowflake Arctic Embed L v2.0, hybrid alpha 0.75, top-k 5, exp001_primary_v1 (15Q). Recall@5 0.9056, Precision@5 0.2133, MRR@5 0.8100, nDCG@5 0.8209, Hit@5 1.0. Sources: `docs/RAG_DIAGNOSTIC_AUDIT.md`, `data/observability/chunk_fix/benchmark_102_hybrid75/report.json`.

## 1. Metric calculation and denominator explanation

**Source:** `evaluation/benchmark/metrics.py` `compute_retrieval_metrics_for_question()`.

- **Precision@5** = `sum(padded_flags[:5]) / 5` (fixed denominator 5). A retrieved chunk is relevant if it overlaps any evidence unit by same `source` + offset-range overlap (`start < ev_end and ev_start < end`) (`_overlaps_any_evidence`). Dedupe by `chunk_id` first; denominator remains K.
- **Recall@5** = `covered_evidence_ids / required_evidence_ids` (evidence-unit coverage).
- **MRR@5** = `1/rank` of first relevant retrieved chunk.
- **nDCG@5** requires corpus-level relevance judgments (`corpus_relevance` from manifest); otherwise unavailable.
- **Hit rate@5** = any relevant chunk in top 5.
- **Evidence coverage** is identical to Recall@K under current definition (report `identity_notes`).

**Ground truth:** `tests/fixtures/exp001/exp001_questions.csv` + `tests/fixtures/exp001/exp001_ground_truth.json` (20 evidence entries). Required units per question: Q01-07,09-12,14-15 = 1; Q08 = 3; Q13 = 4.

**Denominator effect (confirmed):** with 1 required evidence unit and k=5, max precision when found is 0.2 (1/5). 13/15 questions have 1 unit; Q12 returns 2 relevant chunks overlapping same unit => 0.4. Aggregate 3.2/15 = 0.2133. Low precision is largely structural (sparse labels + fixed k), not by itself proof of 4 junk chunks.

**What is evaluated:** initial retrieval top-k chunks (benchmark runner). Service parent-child expansion is separate; it can recover evidence for generation but is not credited by this retrieval-precision metric.

## 2. Per-question analysis

| Q | Required | Covered | Missing | Prec | Recall | MRR | Flags (1-5) |
|---|---:|---:|---:|---:|---:|---:|---|
| Q01 preferential treatment | 1 | 1 | - | 0.2 | 1.0 | 0.5 | [0,1,0,0,0] |
| Q02 digital connectivity/VSAT | 1 | 1 | - | 0.2 | 1.0 | 1.0 | [1,0,0,0,0] |
| Q03 CUG definition/size | 1 | 1 | - | 0.2 | 1.0 | 1.0 | [1,0,0,0,0] |
| Q04 Permitted Services incl. GMPCS | 1 | 1 | - | 0.2 | 1.0 | 1.0 | [1,0,0,0,0] |
| Q05 NTN/GMPCS control/monitoring | 1 | 1 | - | 0.2 | 1.0 | 1.0 | [1,0,0,0,0] |
| Q06 proliferation of satellite systems | 1 | 1 | - | 0.2 | 1.0 | 1.0 | [1,0,0,0,0] |
| Q07 services via Indian/foreign satellites | 1 | 1 | - | 0.2 | 1.0 | 1.0 | [1,0,0,0,0] |
| Q08 auth/licenses establish Indian Satellite System | 3 | 1 | E02,E03 | 0.2 | 0.333 | 0.2 | [0,0,0,0,1] |
| Q09 NETC application roles | 1 | 1 | - | 0.2 | 1.0 | 1.0 | [1,0,0,0,0] |
| Q10 same orbit-spectrum new/unplanned bands | 1 | 1 | - | 0.2 | 1.0 | 0.25 | [0,0,0,1,0] |
| Q11 NLD/ILD through authorized gateway | 1 | 1 | - | 0.2 | 1.0 | 1.0 | [1,0,0,0,0] |
| Q12 user terminal/earth station registration | 1 | 1 | - | 0.4 | 1.0 | 1.0 | [1,0,0,1,0] |
| Q13 categories of domestic satcom services | 4 | 1 | E01-03 | 0.2 | 0.25 | 0.2 | [0,0,0,0,1] |
| Q14 DTH broadcasting/services through Indian satellites | 1 | 1 | - | 0.2 | 1.0 | 1.0 | [1,0,0,0,0] |
| Q15 protection of existing services | 1 | 1 | - | 0.2 | 1.0 | 1.0 | [1,0,0,0,0] |

### Q08 (focus)
- GT: 3.4.1 (E01), 3.4.2 (E02), 3.4.3 (E03).
- Hybrid top-5: 3.4 (rank1), 3.6.1 part_0 (2), 3.5 part_0 (3), ARTICLE-4 BODY part_1 (4), 3.4.1 (5, relevant).
- Dense: 3.4, 3.6.1 part_0, ARTICLE-4 BODY part_1, 3.4.1, 3.5 part_0. BM25: 3.4, 3.6.2, 3.6.1 part_0, 3.5 part_0, 3.7.4.6.
- Missing in all initial top-5: 3.4.2, 3.4.3. 3.4.1 ranked low (4/5).
- Expansion recovers 3.4.2/3.4.3 from parent 3.4 (confirmed by prior smoke).
- Actual relevance: 3.4 parent is directly relevant intro (unlabeled, metric artifact). 3.6.1/3.5 related authorization context (borderline). ARTICLE-4 BODY part_1 weak/off-article.

### Q10 (focus)
- GT: 3.6.8 (E01).
- Hybrid top-5: 3.6.7 (1), 3.6.10 (2), 3.7.1.6 (3), 3.6.8 (4, relevant), 3.6.9 (5).
- Dense: 3.6.7, 3.6.10, 3.7.1.6, 3.6.8, 4.4.4. BM25: 3.6.7, 3.6.10, 3.7.1.6, 3.6.9, 2.6.4.
- Missing/low: 3.6.8 rank 4 in dense/hybrid; absent from BM25 top-5.
- Actual relevance: 3.6.7 is directly related precondition (same orbit-spectrum / first-come-first-served context) but not the asked procedure; unlabeled. 3.6.9/3.6.10 adjacent procedure siblings (related). 3.7.1.6/2.6.4 weaker.

### Q13 (focus)
- GT: 4.3.1 (E01), 4.3.2 (E02), 4.3.3 (E03), 4.3.4 (E04).
- Hybrid top-5: 4.3 (1), 4.1 (2), 4.2 part_1 (3), 4.4 (4), 4.3.4 (5, relevant).
- Dense: 4.1, 4.3, 4.2 part_1, 4.4, 4.3.3. BM25: 4.3, 4.1, 4.3.4, 4.4, 4.2 part_0.
- Missing in all initial top-5: 4.3.1,4.3.2; 4.3.3 only dense rank5; 4.3.4 only BM25/hybrid.
- Expansion recovers 4.3.1-4.3.4 from 4.3 parent (confirmed by smoke/runtime repro).
- Actual relevance: 4.3 parent intro is answer-framing and highly relevant (unlabeled, metric artifact). 4.1/4.2/4.4 are sibling service categories (same article/topic) but not the domestic categories asked for — borderline false positives.

## 3. False-positive / false-negative / metric-artifact breakdown

### A. Genuine/near false positives (weak relevance)
- Q08: ARTICLE-4 BODY part_1 (wrong article/general).
- Q10: 3.7.1.6 (different coordination case), 2.6.4 (BM25 lexical noise).
- Q13: 4.1/4.2/4.4 (sibling categories, topic-near but not asked-for set).

### B. Genuine false negatives (relevant missing/low in initial top-5)
- Q08: 3.4.2, 3.4.3 missing; 3.4.1 low.
- Q10: 3.6.8 low (rank4) / missing in BM25.
- Q13: 4.3.1,4.3.2 missing; 4.3.3/4.3.4 low.

### C. Metric artifacts (relevant/context but unlabeled)
- Q08: 3.4 parent intro.
- Q10: 3.6.7 precondition clause.
- Q13: 4.3 parent intro.
- Q12: 2 chunks overlap same GT unit => precision 0.4 (valid by metric, shows chunk-level behavior).

### Origin by mechanism
- **Dense:** favors semantically central parent/neighbor clauses; misses specific child clauses.
- **BM25:** favors lexical overlap but misses key targets (3.6.8, 3.4.1) and adds noise (2.6.4).
- **Hybrid (alpha 0.75):** mostly follows dense; no per-component scores exposed in traces.
- **Query terminology:** Q10 terms match 3.6.7; Q13 matches 4.3 intro better than child titles.
- **Chunk structure:** parent intros central; child details short/specific.
- **Expansion:** recovers Q08/Q13 children (mitigates B in service path).
- **Ground truth:** sparse, omits parent context; no credit for expansion recovery.

**Systemic vs specific:** precision denominator artifact is systemic. Real misses are specific to multi-part child-clause questions (Q08,Q13) and procedural-neighbor ranking (Q10).

## 4. Ranked minimal-fix recommendations (no implementation)

| Rank | Issue | Evidence | Smallest fix | Benefit | Risk | Verification |
|---:|---|---|---|---|---|---|
| 1 | Sparse-GT/k=5 precision artifact | 13/15 single-unit questions; 3.2/15 | No runtime change. Report Recall/MRR/Hit/EvidenceCoverage; treat precision with denominator note. Any GT update only via governed manual review. | Correct interpretation | GT governance risk | preserve old results; diff GT if ever changed |
| 2 | Multi-evidence child clauses missing from initial top-5 (Q08,Q13) | 3.4.2/3.4.3, 4.3.1-4.3.2 absent all modes; expansion recovers | Keep/verify expansion before selection (already present). Add measurement for post-expansion evidence coverage. | better completeness | context bloat | Q08/Q13 expansion regressions; benchmark |
| 3 | Procedural neighbor outranks target (Q10) | 3.6.7/3.6.10/3.7.1.6 above 3.6.8 | Instrument dense/BM25 component scores; run controlled dense-vs-hybrid comparison for Q10 class. No alpha/top-k change now. | MRR gain potential | ranking regressions | per-question benchmark comparison |
| 4 | BM25/topic-neighbor noise (Q13 4.1/4.2/4.4, Q10 2.6.4) | mode traces | No change now; revisit only with component-score evidence. | small precision gain | recall loss | benchmark |

## 5. Test and verification plan
- Baseline preserved: `data/observability/chunk_fix/benchmark_102_hybrid75/report.json`.
- For any future GT change: manual evidence verification, diff review, rerun benchmark, keep old/new separate.
- For ranking/expansion changes: run exp001 + ci_golden + generalization; compare Q08/Q10/Q13 per-question.
- Add post-expansion evidence-coverage measurement (no scoring change).

## 6. Unresolved uncertainties
- No per-component dense/BM25 scores exposed in Weaviate response metadata; mode-separated top-5 used as proxy.
- Whether parent intro clauses should be labeled relevant is evaluation-policy decision (not taken).
- Benchmark does not credit service-path expansion recovery; generation-path completeness may be better than retrieval-only precision suggests.
