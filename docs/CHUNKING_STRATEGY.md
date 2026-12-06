# Chunking strategy analysis (SatCom-NGP)

## Document structure

The policy PDF (~15 pages) is **not** flat prose:

- **Articles** (`ARTICLE-1`, `ARTICLE-2`, …) define major policy areas.
- **Numbered clauses** (`3.4.2`, `3.5`, …) are legally meaningful units.
- **ALL-CAPS headings** mark responsibilities and definitions.
- **Acronyms** (GMPCS, INSAT, CAISS, WPC) must stay with their defining clause.

## Options considered

| Strategy | Pros | Cons | Fit |
|----------|------|------|-----|
| Fixed-size recursive split | Simple, fast | Splits mid-clause; hurts recall on cross-sentence facts | Baseline only |
| Page-level chunks | Stable page citations | Pages are long; mixed topics per page | Weak |
| Semantic chunking (embedding breakpoints) | Adapts to “topic” shifts | Expensive index build; unstable on legal lists | Overkill for 15 pages |
| **Structure-aware + parent–child** | Respects articles/clauses; small children for search, large parents for LLM | Needs domain-specific regex | **Chosen** |

## Decision

**Structure-aware parent–child retrieval** (small-to-big):

1. **Parents** = splits on `ARTICLE-N`, numbered sections, and major headers (with merge/split size guards).
2. **Children** = recursive splits *within* each parent for dense retrieval.
3. At query time: retrieve children → dedupe to parent context for generation.

This matches how regulators read the document and keeps acronyms attached to definitions.

## Validation

Historical ablation scripts and legacy golden datasets were removed during Task 16 cleanup. For current validation, use the deterministic CI evaluation and regression gate:

```bash
python -m evaluation.ci_eval --dataset evaluation/ci_golden_dataset.json --baseline evaluation/baseline_metrics.json --check-regression
```

**Note:** Structure-aware chunking remains available in `src/rag_core/chunker.py`; the selected production default is fixed-character 800/160 as documented in `docs/CHUNKING_EXPERIMENT.md` and `docs/PROJECT_BRIEF.md`.
