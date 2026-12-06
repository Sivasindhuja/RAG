# Phase 8 — Critical Quality and Reliability Remediation (2026-12-06)

## Baseline / safety

- Git HEAD: `e8c0ebe` (dirty pre-existing working tree preserved; no destructive git ops).
- Read: `docs/PROJECT_COMPLETION_TRACKER.md/.json`, Phase 7/6/5/4/2 reports and Phase 7 per-question artifacts.
- No secrets/.env values exposed. No live Weaviate mutation/reindex/delete. No deploy. No dataset/ground-truth/prompt/threshold weakening. No reranker/embedding/chunking/DB redesign.
- Phase 7 results preserved as live baseline (`evaluation/results/phase7_live_gemini_*`).

## Workstream 1 — Q13 semantic failure

**Result: RECLASSIFIED (false positive). No code fix needed.**

- Phase 7 tracker flagged EXP001-Q13 as semantic FAIL due to WPC/SACFA/antenna/RF-power/frequency-clearance rubric. That rubric was wrong for Q13.
- Actual Q13 (CI dataset): “What are the categories of domestic satellite communication services?” GT: Broadcasting; PSTN (domestic); VAS (domestic); LMSS (domestic and coastal waters). Relevant clauses 4.3.1–4.3.4.
- Phase 7 live Gemini answer (`evaluation/results/phase7_live_gemini_ci/report.json`, EXP001-Q13) correctly listed 4.3.1–4.3.4 with supported citations (4/4 statements supported, 4/4 citations supported, answer_supported=true). Semantically matches GT.
- Root cause of tracker error: wrong heuristic rubric applied to EXP001-Q13 in Phase 7 analysis. Corrected in tracker with evidence.

## Workstream 2 — Q01/Q03 Weaviate reliability

**Result: RESOLVED in bounded verification (smallest demonstrated fix).**

### Root cause
- Phase 7 main pass: EXP001-Q01/EXP001-Q03 failed with Weaviate gRPC `DEADLINE_EXCEEDED` during connection/init (no Gemini answer). Error indicated gRPC health check deadline.
- Code evidence: `WeaviateRetrieverConfig` / `AppConfig` default `init_timeout_s=2.0` was too tight for cloud gRPC init; query timeout 30s was fine.
- External/runtime component exists (Weaviate Cloud gRPC), but config default was demonstrably insufficient.

### Fix (one primary attempt, bounded)
- `src/rag_core/weaviate_retriever.py`: default init timeout `2.0 -> 10.0` (bounded/configurable). Added 1 bounded retry for transient connection/init errors only (`deadline_exceeded/timeout/unavailable/connection reset`), `sleep(1.0)`, no retry for non-transient errors, no duplicate generation.
- `src/rag_app/config.py`: default `weaviate_init_timeout_s` `2.0 -> 10.0`.
- `tests/test_weaviate_retriever.py`: updated default assertions to 10.0; added `test_weaviate_connect_retries_once_on_transient_init_deadline`.

### Bounded verification
- Targeted: `pytest tests/test_weaviate_retriever.py -q` => **50 passed**.
- Full deterministic: `pytest tests -q -k "not real_index" --maxfail=10` => **418 passed, 1 deselected**.
- Live bounded affected-case check (`evaluation/results/phase8_remediation/q01_q03_verification.json`): Q01 answered (correct preferential-treatment answer, citations) and Q03 answered (ICC/2.3.2, citations). No gRPC deadline failures.
- Phase 8 CI main pass: 15/15 completed, **failure_rate 0.0**, recall@5 0.9028 mrr@5 0.7639 (restored).

## Workstream 3 — Semantic review (Q10/Q12/SB-11/Q08)

| Case | Semantic result | Evidence | Fix |
|---|---|---|---|
| Q08 (EXP001-Q08) | PASS | Answer matches GT: 3.4.1 DOS authorisation, 3.4.2 WPC, 3.4.3 operating licences; citations supported. Prior 2/3 was heuristic miss. | None |
| Q10 (EXP001-Q10) | FAIL (confirmed) | Asked for procedure when multiple applicants request same orbit-spectrum in new/unplanned bands. GT requires 3.6.8 first-come-first-served / govt priority / discussions / common API. Actual answer selected 3.6.7 categories + 3.6.10 + 3.6.9 (wrong evidence). Extractive path shows same wrong selection. | Not fixed (bounded; retrieval/selection root cause; risky to patch without regression) |
| Q12 (EXP001-Q12) | FAIL (confirmed) | Asked for definition of international satellite communication services. GT requires 4.2 international communications (PSTN/GMPCS/VAS/Programme Exchange, one end foreign country; MMSS/AMSS). Actual answer returned “Indian Satellites” definition (wrong evidence). | Not fixed (bounded) |
| SB-11 (P3-SB11) | PASS | Answer contains required components: Space Station Operating License does not imply service Operating License or Frequency/Siting clearances for ground stations; must be obtained separately. Extra noise present but core supported. | None |

No dataset/ground-truth changes. No heuristic-only failures treated as semantic defects.

## Workstream 4 — Regression evaluation (separate, bounded)

Phase 7 baseline preserved. Phase 8 runs:

| Eval | Answered/answerable | Supported/answerable | Partial | Abstentions | Invalid citations | Failures | Recall@5 | MRR@5 | P50/P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 7 Generalization (10Q) | 5/5 | 5/5 | 1/1 | 4/4 | 0 | 0/10 | N/A | N/A | 1073.38/4920.81 |
| **Phase 8 Generalization (10Q)** | 5/5 | 5/5 | 1/1 | 4/4 | 0 | 0/10 | N/A | N/A | (see report.json) |
| Phase 7 CI (15Q, main pass) | 10/12 | 8/12 | n/a | 3/3 | 0 | 2/15 infra | 0.7361* | 0.6389* | 818.42/4793.89 |
| **Phase 8 CI (15Q)** | 12/12 | 10/12 | n/a | 3/3 | 0 | 0/15 | 0.9028 | 0.7639 | 406.03/1610.20 |

\* Phase 7 CI retrieval metrics were degraded by 2 infra-failed retrievals (Q01/Q03). Phase 8 restored normal retrieval.

Token/cost: NOT AVAILABLE (not captured by harness/provider metadata).

## Workstream 5 — Tracker update

Updated `docs/PROJECT_COMPLETION_TRACKER.md` and `docs/PROJECT_COMPLETION_TRACKER.json` with evidence.
- R1.1 Q13: PASS (false positive corrected).
- R1.2 Q01/Q03: PASS (bounded fix + verification).
- R1.3 Q10: FAIL (confirmed semantic defect).
- R1.4 Q12: FAIL (confirmed semantic defect).
- R1.5 SB-11: PASS semantic review.
- R1.6 Q08: PASS semantic review.
- R1 remains FAIL overall (Q10/Q12). R8 remains NOT VERIFIED.

## Files changed

- `src/rag_core/weaviate_retriever.py` — bounded init-timeout default + 1 transient connect retry.
- `src/rag_app/config.py` — init-timeout default aligned.
- `tests/test_weaviate_retriever.py` — updated default expectations; added transient-retry test.
- `docs/PROJECT_COMPLETION_TRACKER.md` / `.json` — evidence-based status updates.
- `docs/PHASE8_CRITICAL_REMEDIATION_REPORT.md` — this report.

## Exact artifacts

- `evaluation/results/phase8_remediation/q01_q03_verification.json`
- `evaluation/results/phase8_live_gemini_generalization/report.json`
- `evaluation/results/phase8_live_gemini_generalization/summary.md`
- `evaluation/results/phase8_live_gemini_ci/report.json`
- `evaluation/results/phase8_live_gemini_ci/summary.md`
- `docs/PROJECT_COMPLETION_TRACKER.md`
- `docs/PROJECT_COMPLETION_TRACKER.json`
- `docs/PHASE8_CRITICAL_REMEDIATION_REPORT.md`

## Remaining release blockers / decision

- **Not ready for final acceptance.** Q10 and Q12 are confirmed semantic/retrieval-selection defects (wrong evidence selected). R1 and R8 remain blocking.
- Q01/Q03 infra issue resolved in bounded run (but Weaviate remains an external dependency).
- Still NOT VERIFIED: FastAPI HTTP SSE end-to-end, mid-stream cancellation, timeout/provider-error handling under actual app execution, token/cost capture, deployment smoke.

**Stop condition met:** bounded remediation completed; unresolved confirmed defects documented with evidence. No further looping. Owner decision needed on Q10/Q12 (accept as limitation vs authorize separate bounded retrieval/selection defect phase).