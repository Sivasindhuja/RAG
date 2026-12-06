# Phase 7 — Live Gemini Generation Evaluation (2026-12-05)

## 1) Baseline / safety

- Git HEAD: `e8c0ebe` (dirty pre-existing working tree preserved; no commits; no destructive git ops).
- Phase 5/6 reports read: `docs/PHASE5_GENERALIZATION_EVAL_2026-12-04.md`, `docs/PHASE6_COMPLETENESS_REPORT_2026-12-05.md`.
- No production code, prompt, retrieval, generation-config, chunking, corpus, dataset, or ground-truth changes.
- No live Weaviate mutation/reindex/delete. No deploy. No secrets/.env values printed or copied.
- Gemini key presence confirmed only by boolean after explicit `dotenv.load_dotenv('.env')` (`has_GEMINI_API_KEY=True`); key value not exposed.

## 2) Live provider/model/runtime verification (read-only)

| Item | Status | Evidence |
|---|---|---|
| Gemini key available to process | VERIFIED (boolean only) | `.env` exists; `load_dotenv('.env')` made `GEMINI_API_KEY` present; value not printed |
| Configured Gemini model | VERIFIED | `gemini_model=gemini-flash-lite-latest` (`AppConfig.from_env()`) |
| Gemini live generation path | VERIFIED | 23/25 main-pass Gemini answers produced (plus 1 supplemental answered, 1 supplemental abstained, 1 smoke stream); real provider deltas observed in streaming smoke |
| Weaviate URL/key present | VERIFIED (boolean only) | `has_weaviate_url=True`, `has_weaviate_key=True` |
| Active collection | VERIFIED (config/read-only use) | `weaviate_collection=SatcomNgpClauseRefExpV1` |
| Retrieval config | VERIFIED (config) | dense, `weaviate_alpha=0.75`, `top_k=5`, `retriever_backend=weaviate` |
| Reranker | NOT ENABLED / NOT USED | No reranker changes; dense candidate retained |
| Token usage/cost metadata | NOT AVAILABLE | Existing harness/report does not expose provider token/cost fields; no secrets/log scraping performed |

## 3) Evaluation scope (bounded, one pass per dataset)

- Generalization: `evaluation/generalization_v1.json` — 10/10 cases executed (live Gemini).
- CI: `evaluation/ci_golden_dataset.json` — 15/15 attempted in one bounded pass; 13/15 produced RAG outputs, 2/15 infra errors (Weaviate gRPC DEADLINE_EXCEEDED) with no Gemini answer.
- Aggregates kept separate (different datasets/denominators).
- Bounded supplementals (infra-only, not merged): `supplemental_q01_q03_rerun.json` (Q03 answered, Q01 errored), `supplemental_q01_rerun2.json` (Q01 abstained with `selected_lexical_support=0.0`).

## 4) Generalization results (10Q, live Gemini)

Source: `evaluation/results/phase7_live_gemini_generalization/report.json` + `analysis.json`.

| Metric | Result |
|---|---:|
| Total | 10/10 |
| Answerable answered | 5/5 |
| Supported-answer proxy (answerable) | 5/5 |
| Supported statements | 38/38 |
| Correct partial answers (proxy) | 1/1 |
| Correct abstentions (unanswerable) | 4/4 |
| False abstentions | 0/5 |
| False non-abstentions | 0/4 |
| Supported citations | 31/31 |
| Invalid citations | 0 |
| Failures | 0/10 |
| Latency ms (p50/p95/mean) | 1073.38 / 4920.81 / 1782.90 |
| Retrieval recall@5/precision@5/mrr@5 | NOT CALCULABLE (no offset evidence units) |

Per-question (component checks = automated heuristic; semantic review recommended):
- P3-SB01: PASS (4/4) — includes 3.6.7(c)/(d) linkage, licensee-applicant condition, service operating license not adequate, satellite operating + orbit-spectrum license requirement.
- P3-SB05: PASS (7/7) — includes 74% cap, CAISS 100% exception, 5-year bring-down, 49% investing-company cap, Indian-owner management, government approval, no automatic RBI approval.
- P3-SB08: PASS (4/4 after whitespace false-negative correction) — all 3 special cases present.
- P3-SB10: PASS (4/4) — MMSS/AMSS + international communications + domestic traffic element + foreign satellite condition.
- P3-SB11: PARTIAL (3/4 heuristic) — coordination/agreement and licensing/frequency separation present; heuristic flagged "frequency assignment/coordination aspect" ambiguity; manual semantic review recommended.
- P3-U07: PASS (3/3) — authority identified (DOS/CAISS/WPC process context), explicit qualification ("does not specify a maximum end-to-end processing time or a guarantee"), no invented guaranteed duration.
- P3-U-SPEED: PASS — correct abstention.
- P3-U-GST: PASS — correct abstention.
- P3-U05: PASS — correct abstention.
- P3-U08: PASS — correct abstention.

## 5) CI regression results (15Q, live Gemini)

Source: `evaluation/results/phase7_live_gemini_ci/report.json` + `analysis.json`. Main-pass aggregate includes 2 infra errors.

| Metric | Result |
|---|---:|
| Total | 15 |
| Answerable answered | 10/12 |
| Answerable supported (proxy) | 8/12 |
| Supported statements | 13/27 |
| Supported citations (answerable) | 13/27 |
| Correct abstentions (unanswerable) | 3/3 |
| Invalid citations (total) | 0 |
| Failures | 2/15 |
| Retrieval recall@5 / mrr@5 (run, includes 2 infra-failed retrievals) | 0.7361 / 0.6389 |
| Latency ms (p50/p95/mean) | 818.42 / 4793.89 / 1585.34 |

Notable per-question outcomes:
- EXP001-Q01: NOT VERIFIED — main pass Weaviate gRPC DEADLINE_EXCEEDED (no Gemini answer). Supplemental rerun abstained with `selected_lexical_support=0.0` (inconsistent/infra-sensitive); not merged.
- EXP001-Q03: NOT VERIFIED in main pass (same infra error). Supplemental rerun answered but cited wrong evidence (2.3.1/2.7/2.6.2, missed 2.3.2 10% increase) — semantic miss; not merged.
- EXP001-Q08: PARTIAL/ANSWERED in main pass (supported proxy true; citations 3/3 supported). Component heuristic 2/3 (WPC/licence and NOCC present; DOS authorisation phrasing not explicitly matched by heuristic) — manual review recommended.
- EXP001-Q10: ANSWERED but required-evidence proxy failed (citations valid but not required evidence ids). Manual review required.
- EXP001-Q12: ANSWERED but required-evidence proxy failed. Manual review required.
- EXP001-Q13: FAIL (semantic) — live Gemini answer listed 4.3.x headings instead of WPC/SACFA clearance/antenna-RF power/frequency-clearance requirements; proxy marked supported in harness but answer is semantically wrong. Manual review required.
- UNANS-11: PASS — correct abstention.

## 6) Answer-component completeness (requested cases)

| Case | Result | Notes |
|---|---|---|
| SB-05 (7 FDI conditions) | VERIFIED (heuristic PASS 7/7) | All required components present in live Gemini answer |
| SB-08 (3 Article 4(a) special cases) | VERIFIED (heuristic PASS 4/4 after correction) | All 3 cases present |
| SB-10 (MMSS/AMSS domestic traffic + foreign satellite condition) | VERIFIED (heuristic PASS 4/4) | Condition present |
| SB-01 (service-specific qualification) | VERIFIED (heuristic PASS 4/4) | 3.6.7 linkage + licensee/applicant + service license not adequate + satellite+orbit-spectrum license |
| SB-11 (licensing vs frequency/siting separate) | PARTIAL / NEEDS HUMAN REVIEW (3/4 heuristic) | Core separation present; one heuristic component ambiguous |
| Q08 (multi-clause) | PARTIAL / NEEDS HUMAN REVIEW | Answered/supported proxy; DOS authorisation phrasing heuristic miss |
| Q13 (multi-clause) | FAIL (semantic) | Wrong answer content despite proxy support |
| U07 (partial answer) | VERIFIED (heuristic PASS 3/3) | Authority + explicit qualification + no invented guaranteed time |

## 7) Grounding / citation checks

- Generalization: 31/31 citations supported, 0 invalid, 0 unsupported proxy answers, 38/38 supported statements.
- CI main pass: 13/27 answerable citations supported by required-evidence proxy, 0 invalid citations total, 2 answers with valid-but-not-required evidence (Q10, Q12), 2 infra errors.
- Citation syntax/ID resolution: no invalid citation IDs observed in either main pass.
- Citation relevance vs validity: explicitly separated; Q10/Q12 show valid/resolved citations but failed required-evidence proxy.
- Fabricated references: none detected by automated checks (NOT VERIFIED beyond automated validation).

## 8) Abstention / partial-answer behavior

- Generalization unanswerable abstentions: 4/4 correct.
- CI unanswerable abstentions: 3/3 correct (including UNANS-11).
- Partial answer (P3-U07): correct partial behavior preserved in live Gemini output (authority answered; no guaranteed max processing time; explicit qualification present).
- False non-abstentions: 0 observed in main passes.

## 9) Streaming verification

Source: `evaluation/results/phase7_live_gemini_generalization/streaming_smoke.json` (live Gemini, no mock).

- Real provider stream over real retrieved/selected evidence (dense k=5, extractive-selected evidence fed to GeminiGenerator stream).
- Delta events observed: 3 deltas (`delta_count=3`, `delta_chars=88`), first delta preview starts with JSON.
- Final validated response produced: `final_status=answered`, `citation_count=1`.
- `assembled_equals_final=false` because deltas are raw JSON stream chunks while final is validated answer text (expected for this implementation) — raw stream and final validated output both present.
- No mock generator used.
- NOT VERIFIED: FastAPI `/query/stream` HTTP SSE end-to-end, client cancellation behavior, timeout-in-stream behavior under induced fault.

## 10) Latency / tokens / cost

- Generalization latency: p50 1073.38 ms, p95 4920.81 ms, mean 1782.90 ms (n=10).
- CI latency: p50 818.42 ms, p95 4793.89 ms, mean 1585.34 ms (n=15, includes infra-error cases).
- Streaming smoke elapsed: 7061 ms.
- Token usage: NOT AVAILABLE (not exposed by harness/provider metadata capture).
- Actual provider cost: NOT AVAILABLE.

## 11) Failures / limitations / NOT VERIFIED

- CI main pass infra failures: EXP001-Q01, EXP001-Q03 (Weaviate gRPC DEADLINE_EXCEEDED) — NOT VERIFIED in main pass.
- Supplemental reruns (bounded, not merged): Q03 answered but semantically wrong evidence; Q01 abstained with zero lexical support. Indicates infra/retrieval instability risk.
- Q13 live Gemini answer semantically wrong (wrong evidence/selection surfaced to Gemini) despite proxy support signal — FAIL.
- Q10/Q12 valid citations but required-evidence proxy miss — NEEDS HUMAN REVIEW.
- SB-11 heuristic ambiguity — NEEDS HUMAN REVIEW.
- Token/cost not available.
- FastAPI SSE endpoint / cancellation / induced-timeout streaming behavior NOT VERIFIED.
- Retrieval offset metrics for generalization NOT CALCULABLE (no offset evidence units).
- Semantic correctness not fully automatable; component checks are heuristic.

## 12) Exact artifacts created

- `evaluation/results/phase7_live_gemini_generalization/report.json` (main run)
- `evaluation/results/phase7_live_gemini_generalization/summary.md`
- `evaluation/results/phase7_live_gemini_generalization/analysis.json`
- `evaluation/results/phase7_live_gemini_generalization/report_human.md`
- `evaluation/results/phase7_live_gemini_generalization/streaming_smoke.json`
- `evaluation/results/phase7_live_gemini_ci/report.json` (main run)
- `evaluation/results/phase7_live_gemini_ci/summary.md`
- `evaluation/results/phase7_live_gemini_ci/analysis.json`
- `evaluation/results/phase7_live_gemini_ci/report_human.md`
- `evaluation/results/phase7_live_gemini_ci/supplemental_q01_q03_rerun.json` (bounded infra-only rerun; not merged)
- `evaluation/results/phase7_live_gemini_ci/supplemental_q01_rerun2.json` (bounded infra-only rerun; not merged)
- `docs/PHASE7_LIVE_GEMINI_EVAL_2026-12-05.md` (this report)

No historical artifacts overwritten. No production code/config/prompt/dataset changes. No deploy.