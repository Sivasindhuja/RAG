# Post-Deployment Audit and Remediation Tracker

**Document:** `docs/POST_DEPLOYMENT_AUDIT_AND_REMEDIATION.md`  
**Created:** 2026-12-07 (repo-local documentation task)  
**Repository:** `C:\Users\sindh\Downloads\RAG_Weaviate_updated\RAG` (GitHub: https://github.com/Sivasindhuja/RAG)  
**Scope:** Documentation-only audit/tracker. **No application code, tests, datasets, env vars, deployment, or Weaviate data were changed.**  
**Purpose:** Single source of truth for post-deployment issues, evidence, and bounded remediation workflow.

## Status legend
- **Status:** Open / Investigating / Blocked / Fixed / Verified
- **Priority:** Critical / High / Medium / Low
- **Evidence class:** `repo-verified` (inspected in repository), `user-reported` (deployment/live observation supplied by user), `not-verified`

## Progress table (master)

| ID | Priority | Status | Title |
|---|---|---|---|
| SEC-001 | Critical | Open | Weaviate API key exposed in screenshot; rotation/replacement not verified |
| SEC-002 | High | Open | Production authz/admin enforcement only partially verified |
| CFG-001 | High | Open | Render runtime config/health retrieval-mode/index-status discrepancy |
| CFG-002 | Medium | Open | CORS `/query/stream` failure root cause/final config not fully evidenced |
| RAG-001 | High | Open | Live answer incomplete: Indian Satellite System authorisations (Section 3.4 list missing) |
| RAG-002 | High | Open | Live abstention: domestic satellite communication service categories (Section 4.3 categories missing) |
| OBS-001 | High | Open | Generation attempt error (1/2) with request not recorded as failed |
| OBS-002 | Medium | Open | Token/cost metrics null (`usage_unavailable`) |
| OBS-003 | Medium | Open | Observability trace persistence / D1 production not verified |
| PERF-001 | Medium | Open | High retrieval/total latency (initial 2-request smoke only) |
| DEP-001 | Medium | Open | D1/Worker production persistence not verified |
| DEP-002 | Medium | Open | Production rollback procedure not verified |
| EVAL-001 | High | Open | Full deployed controlled evaluation not run |
| DOC-001 | Low | Open | Deployment/limitation documentation needs post-deploy update |

---

## 1. Repository inspection (repo-verified)

Inspected (read-only): `README.md`, `PROJECT_CONTEXT.md`, `docs/PROJECT_COMPLETION_TRACKER.md`, `docs/FINAL_PROJECT_ACCEPTANCE_SCORECARD.md`, `docs/PHASE10B_FINAL_ACCEPTANCE_REPORT.md`, `docs/PORTFOLIO_DEPLOYMENT_REPORT.md`, `docs/DEPLOYMENT.md`, `docs/RUN_LOCAL.md`, `docs/CI_EVALUATION.md`, `render.yaml`, `frontend/vercel.json`, `.env.example`, `backend/main.py`, `src/rag_app/service.py`, `src/rag_app/config.py`, `src/rag_core/pipeline.py`, `src/rag_core/weaviate_retriever.py`, `frontend/src/App.jsx`, tests related to selected-evidence guard/auth/streaming.

Current git state observed during this task: `main...origin/main`, HEAD `9df5183` (clean app snapshot commit; local untracked `data/observability/` exists but is not tracked).

## 2. Current deployment (mixed evidence)

| Item | Value | Evidence class | Notes |
|---|---|---|---|
| GitHub repository | https://github.com/Sivasindhuja/RAG | repo-verified / user-reported | `git remote -v` shows origin fetch/push. |
| Branch | `main` | repo-verified | `git status -sb` at inspection. |
| Deployed commit | **NOT VERIFIED** | not-verified | User stated deployment completed; no Render/Vercel deployment metadata captured in repo. Need Render/Vercel dashboard or deploy log evidence. |
| Backend (Render) | `https://satcom-ngp-rag-backend.onrender.com` (service name reported as `satcom-ngp-rag-backend`) | user-reported | Service name matches `render.yaml` (`satcom-ngp-rag-backend`). |
| Frontend (Vercel) | `https://rag-alpha-seven.vercel.app` | user-reported | No Vercel project metadata in repo. |
| Backend health endpoint observations | User-reported earlier `/health`: `default_mode: gemini`, `retrieval_mode: hybrid`, `retriever_backend: weaviate`, `collection_name: SatcomNgpClauseRefExpV1`, `index_available: false`, `index_status: unknown`, `index_initialized: false`, `gemini_configured: true` | user-reported | Needs fresh verification against live `/health` and startup logs. |
| Frontend build/deployment status | **NOT VERIFIED** | not-verified | User reports deployed; no live build log captured here. |
| Frontend→backend live communication | Partially verified by user report | user-reported | User: CORS initially failed on `/query/stream`; after origin config update, tested chat requests succeeded. No HAR/screenshot/log artifact in repo. |

## 3. Live RAG failures (user-reported production observations)

### Issue A — Indian Satellite System authorisations (RAG-001)

**Question (exact):** "What authorisations or licenses are required to establish an Indian Satellite System?"

**Observed response (user-reported):** Assistant says three authorisations/licenses are required but does not enumerate them.

**Evidence retrieved (user-reported):** Section 3.4 — Licenses Required; Section 3.5 — Responsible Authority for Issue of Licenses; Article 4 material concerning foreign satellite services. Section 3.4 chunk ends after introducing the three authorisations and does not include the actual list.

**Expected behaviour:** Answer should enumerate the actual authorisations/licenses required to establish an Indian Satellite System, grounded in Section 3.4 (and related sections only if needed), with citations. If evidence is incomplete, system should qualify/abstain rather than give a partial unqualified answer.

**Actual behaviour:** Partial answer: states there are three authorisations/licenses but does not list them.

**Why insufficient (suspected, unconfirmed):** Retrieved top evidence included Section 3.4 but the selected chunk appears to stop at the lead-in sentence; list items may be in adjacent/child chunks not retrieved or not selected. Generation may also have summarized without forcing list extraction.

**Relevant components to investigate:** `src/rag_core/weaviate_retriever.py` retrieval; `src/rag_app/service.py` expansion/selection (`_expand_weaviate_hits`, evidence selection, selected lexical support guard); `src/rag_core/pipeline.py` extractive selection; chunking/index content for Section 3.4 in Weaviate (`SatcomNgpClauseRefExpV1`); prompt/generation constraints in `src/rag_core/generation.py` / `src/rag_app/prompts.py`.

**Acceptance criteria:** On the deployed system, the same question returns a grounded answer that enumerates the authorisations/licenses actually listed in source Section 3.4 (verified against `data/satcom-ngp.pdf`), with citations to the correct section/chunk(s); no invented items; no unsupported partial claim presented as complete.

**Important:** Do **not** invent the three authorisations. The actual list must be verified against the source PDF before acceptance.

### Issue B — Domestic satellite communication services (RAG-002)

**Question (exact):** "What are the different categories of domestic satellite communication services in India?"

**Observed response (user-reported):** Assistant abstained.

**Abstention reason (user-reported):** `insufficient_selected_evidence:selected_lexical_support=0.4286<threshold=0.5`

**Evidence retrieved (user-reported):** Section 4.3 — Domestic Communication Services Classification; Section 4.1 — Service Classification. Section 4.3 chunk contains the introduction to the classification but not the actual categories.

**Expected behaviour:** Answer should list the categories of domestic satellite communication services in India as stated in Section 4.3, grounded with citations; or explicitly qualify if only partial evidence is available.

**Actual behaviour:** Abstained despite retrieving relevant section heading/intro.

**Why insufficient (suspected, unconfirmed):** Relevant parent/intro chunk retrieved but category-detail chunks (likely child/list chunks) not selected/retrieved; selected lexical support fell below guard threshold (0.5). This is an evidence-completeness/selection problem, not a reason to lower threshold.

**Relevant components to investigate:** same as RAG-001 plus selection guard in `src/rag_app/service.py` (`selected_lexical_support`, `gemini_sufficiency_threshold`), Weaviate chunk boundaries for 4.3, expansion rules for parent-to-child clauses.

**Acceptance criteria:** Same question returns grounded answer listing the categories actually present in Section 4.3 (verified against source PDF) with citations; or a clearly qualified partial answer only if source evidence is genuinely partial. No threshold weakening. No invented categories.

**Independence note:** RAG-001 and RAG-002 must be investigated independently. Do not automatically equate them with historical Q10/Q12.

## 4. Operational dashboard findings (user-reported snapshot)

Snapshot (2 requests; initial smoke test only, **not** a performance benchmark):

| Metric | Value |
|---|---:|
| Requests total | 2 |
| Answered | 1 |
| Abstentions | 1 |
| Failures | 0 |
| Generation attempts | 2 |
| Generation errors | 1 |
| Citation coverage | 100% |
| Total P50 / P95 | 8480.602 ms / 15441.828 ms |
| Retrieval P50 / P95 | 5410.809 ms / 9610.792 ms |
| Selection+extractive P50 | 1.419 ms |
| Gemini generation | 6136.749 ms |
| Token/cost metrics | null (usage data unavailable) |

Investigation items (open):
- Why one generation attempt errored (provider timeout/error? empty generation? exception path?) while no request recorded as failed.
- Where failure/success accounting is incremented (`src/rag_app/metrics.py`, service exception handling).
- Retrieval latency composition: embedding generation, Weaviate network/query, retries/init timeout, expansion fetches, cold start.
- Whether token/cost reporting works (Gemini response usage metadata capture in `src/rag_core/generation.py`/service); why unavailable.
- Whether observability traces are persisted (SQLite local vs D1/Worker production path).

## 5. Runtime configuration discrepancies (user-reported + repo-verified code paths)

User-reported earlier `/health`: `default_mode=gemini`, `retrieval_mode=hybrid`, `retriever_backend=weaviate`, `collection_name=SatcomNgpClauseRefExpV1`, `index_available=false`, `index_status=unknown`, `index_initialized=false`, `gemini_configured=true`. User also reported Render env screenshot showed dense retrieval settings.

**Repo-verified code facts:**
- `render.yaml` sets `RAG_RETRIEVAL_MODE=hybrid` and `WEAVIATE_SEARCH_MODE=dense` (both present) and `WEAVIATE_COLLECTION=SatcomNgpClauseRefExpV1`.
- `src/rag_app/config.py` loads `RAG_RETRIEVAL_MODE` default `hybrid` and `WEAVIATE_SEARCH_MODE` default `dense`.
- `src/rag_app/service.py.health()` returns `default_mode=self.config.default_generation_mode` and `retrieval_mode=self.config.retrieval_mode` (the Chroma/general retrieval_mode field), **not** `weaviate_search_mode`. For Weaviate backend it hardcodes `index_available=false`, `index_status=unknown`, `index_initialized=false`.
- `src/rag_app/service.py._retrieve()` for Weaviate uses `_parse_weaviate_mode(retrieval_mode, default_mode=config.weaviate_search_mode)`; effective Weaviate mode depends on request/default path and config.

**Status:** Configuration/effective-runtime discrepancy **NOT VERIFIED as harmful** but requires fresh verification. Do not change config until source understood.

## 6. Security and deployment verification

| Item | Status | Evidence |
|---|---|---|
| Weaviate API key exposed in earlier env screenshot | Open (Critical) | user-reported. **No key recorded here.** |
| Key rotation and Render replacement confirmed | NOT VERIFIED | needs owner confirmation/audit trail (no secrets). |
| Admin auth partial | Partial | repo: auth endpoints exist; tests exist (`tests/test_api_security.py`, `tests/test_security_observability.py`). user-reported: unauthenticated `/admin/me` returned 401 (expected). |
| Production authorization enforcement | NOT VERIFIED | only unauth `/admin/me` observed. |
| CORS `/query/stream` | Partially verified by user report | initial failure then success after origin update; final Render `RAG_CORS_ORIGINS` value not verified. Repo: CORS uses `RAG_CORS_ORIGINS` env (`backend/main.py`). |
| D1 persistence | NOT VERIFIED | repo has Cloudflare worker/schema; production binding/use not verified. |
| Production rollback | NOT VERIFIED | `docs/DEPLOYMENT.md` has notes; no live rollback drill. |
| Langfuse | user-reported disabled in earlier health response | repo config supports Langfuse env vars; render.yaml sets disabled by default. |

## 7. Historical RAG evaluation status (preserved; not production)

**Repo-verified historical records:** `docs/PROJECT_COMPLETION_TRACKER.md`, `docs/FINAL_PROJECT_ACCEPTANCE_SCORECARD.md`, `docs/PHASE10B_FINAL_ACCEPTANCE_REPORT.md`, phase reports.

Previously recorded dense retrieval metrics (historical): Recall@5 0.9028, Precision@5 0.2333, MRR@5 0.7639, Supported answer rate after fixes 0.8333, Citation support rate after fixes 0.4688, Abstention accuracy 1.0.

Approved evaluation datasets (repo-verified present): `evaluation/ci_golden_dataset.json` (15 questions), `evaluation/generalization_v1.json` (10 cases).

Historical Phase 8B: Q10/Q12 remained unresolved after bounded remediation; ineffective changes reverted; 418 tests passed, 1 deselected at that stage. Later run recorded 413 passed, 1 deselected (user-supplied historical note); **latest repo-verified run in this session:** `pytest tests -q -k "not real_index"` => 418 passed, 1 deselected, 54 warnings (2026-12-07, local).

Prior decision preserved: do not reopen broad retrieval optimization or speculative tuning phase.

**Production gap:** live deployed system still needs its own controlled evaluation; historical results do not certify deployment.

## 8. Prioritized issue tracker

### Security blockers

#### SEC-001 — Weaviate API key exposed in screenshot; rotation/replacement not verified
- Priority: Critical | Status: Open
- Evidence: user-reported screenshot exposure (no secret recorded). Repo uses `WEAVIATE_API_KEY` env (`src/rag_app/config.py`, `render.yaml`).
- Expected: exposed key rotated in Weaviate; new key stored only in Render secrets; old key invalidated; no key in repo/logs/docs.
- Actual: exposure reported; rotation/replacement not verified.
- Suspected component: secret management/process (not code). Unconfirmed whether key still active.
- Investigation: owner rotates key in Weaviate; update Render env; restart/redeploy; confirm old key fails; audit repo/logs for leaks.
- Acceptance: owner confirms rotation+replacement completed; health/query works with new key; no secret in git history/docs.

#### SEC-002 — Production authz/admin enforcement only partially verified
- Priority: High | Status: Open
- Evidence: repo tests for auth/redaction exist; user-reported unauthenticated `/admin/me` returned 401.
- Expected: all admin endpoints require valid authenticated/authorized admin session; public endpoints expose aggregate-only data; cookies/CSRF/session settings safe in production.
- Actual: only unauth `/admin/me` spot-checked.
- Suspected component: `backend/main.py`, `src/rag_app/auth.py` (unconfirmed gap).
- Investigation: verify `/admin/login`, `/admin/logout`, `/admin/me` auth, `/admin/traces`, `/api/metrics/public`, cookie flags, CORS credentials, CSRF/session behavior on deployed domain.
- Acceptance: evidence (HTTP transcript/screenshots) shows unauth blocked, auth required, no sensitive trace leakage.

### Runtime configuration and Weaviate initialization

#### CFG-001 — Render runtime config/health retrieval-mode/index-status discrepancy
- Priority: High | Status: Open
- Evidence: user-reported health showed `retrieval_mode: hybrid`, `index_available/index_status/index_initialized false/unknown/false`; screenshot showed dense. Repo: `render.yaml` has both `RAG_RETRIEVAL_MODE=hybrid` and `WEAVIATE_SEARCH_MODE=dense`; health returns `config.retrieval_mode` (not weaviate_search_mode) and hardcodes Weaviate index status unknown (`service.py`).
- Expected: health clearly reports effective Weaviate backend mode and meaningful Weaviate readiness/status; deployed env matches intended dense config.
- Actual: ambiguous/misleading health fields.
- Suspected component: `src/rag_app/service.py.health()`, `config.py`, Render env values (unconfirmed).
- Investigation: call live `/health`; inspect Render env vars; compare effective retrieval path; decide whether to expose `weaviate_search_mode`/Weaviate connectivity status (code change only in later authorized fix).
- Acceptance: fresh health + code/docs agree on effective mode; Weaviate readiness semantics documented/tested.

#### CFG-002 — CORS `/query/stream` initial failure; final config unverified
- Priority: Medium | Status: Open
- Evidence: user-reported initial CORS failure on `/query/stream`, later success after origin update. Repo: CORS uses `RAG_CORS_ORIGINS`; frontend uses `credentials: include` and SSE POST.
- Expected: deployed backend allows exact Vercel origin for POST/SSE/credentials; no wildcard.
- Actual: previously failed then reportedly fixed; final state not evidenced.
- Suspected component: Render `RAG_CORS_ORIGINS` env / CORS middleware.
- Investigation: verify preflight and POST `/query/stream` response headers from deployed origin.
- Acceptance: captured header evidence for allowed origin, credentials, and SSE response.

### RAG answer correctness and evidence completeness

#### RAG-001 — Indian Satellite System authorisations answer incomplete
- Priority: High | Status: Open (see Section 3 Issue A for full details).
- Evidence: user-reported live case.
- Expected/Actual/Acceptance: see Section 3.
- Suspected component (unconfirmed): Section 3.4 chunk split/list not retrieved or selected; generation summarization.
- Investigation: reproduce on deployed API with debug; inspect retrieved/selected chunks for 3.4.x; verify source PDF list; trace selection/expansion; apply one bounded fix.
- Verification evidence: API transcript, selected chunk IDs, source-PDF citation check, targeted tests.

#### RAG-002 — Domestic satellite communication services abstention
- Priority: High | Status: Open (see Section 3 Issue B for full details).
- Evidence: user-reported live case; abstention reason string from selection guard.
- Expected/Actual/Acceptance: see Section 3.
- Suspected component (unconfirmed): 4.3 category detail chunks missing from selected evidence; lexical-support guard rejects partial intro.
- Investigation: reproduce with debug; inspect 4.3 child chunks/expansion; verify source PDF categories; bounded fix without threshold weakening.
- Verification evidence: API transcript, selected chunk IDs, source-PDF citation check, targeted tests.

### Observability and generation errors

#### OBS-001 — Generation attempt errored but request not recorded as failed
- Priority: High | Status: Open
- Evidence: user-reported metrics: generation attempts 2, generation errors 1, failures 0, answered 1, abstentions 1.
- Expected: metrics distinguish provider/generation error from abstention/failure consistently; no silent error masking.
- Actual: apparent generation error without failed request count.
- Suspected component: `src/rag_app/service.py`/`metrics.py` accounting path (unconfirmed).
- Investigation: inspect metric increment points; reproduce with forced provider error; check trace status.
- Acceptance: deterministic test + live evidence showing correct counters.

#### OBS-002 — Token/cost metrics null
- Priority: Medium | Status: Open
- Evidence: user-reported null usage/cost; repo historically noted cost unavailable.
- Expected: token usage captured when provider returns metadata; cost shown only when computable/configured, else explicit unavailable.
- Actual: null because usage data unavailable.
- Suspected component: Gemini response usage extraction / metrics aggregation.
- Investigation: inspect generation response metadata; confirm Langfuse/metrics fields.
- Acceptance: tokens populated when available or explicitly marked unavailable with reason.

#### OBS-003 — Trace persistence not verified in production
- Priority: Medium | Status: Open
- Evidence: D1/Langfuse config exists; production not verified.
- Expected: traces persisted/redacted per configured backend; admin can inspect authorized traces.
- Actual: not verified.
- Suspected component: `src/rag_app/trace_store.py`, Cloudflare worker/binding, Langfuse.
- Investigation: run authenticated admin trace check; confirm D1 row written/redacted.
- Acceptance: production trace evidence with redaction confirmed.

### Retrieval and response latency

#### PERF-001 — High retrieval/total latency (initial smoke only)
- Priority: Medium | Status: Open
- Evidence: user-reported 2-request snapshot (P50 total 8.48s, retrieval 5.41s).
- Expected: acceptable latency for demo; breakdown known.
- Actual: high latency, but sample is only 2 requests.
- Suspected component: Weaviate network/init, embedding model, Gemini latency, cold start (unconfirmed).
- Investigation: collect larger sample; separate cold/warm; instrument stage timings.
- Acceptance: measured breakdown with >=20 requests or explicit limitation documented.

### Production persistence

#### DEP-001 — D1/Worker production persistence not verified
- Priority: Medium | Status: Open
- Evidence: repo has `cloudflare/trace_worker/*`; not deployed/verified.
- Expected: configured D1 persistence works or is explicitly disabled.
- Actual: not verified.
- Acceptance: live write/read evidence or documented disabled state.

### Full deployed evaluation

#### EVAL-001 — Full deployed controlled evaluation not run
- Priority: High | Status: Open
- Evidence: only 2 live smoke requests reported; no deployed-run artifact.
- Expected: bounded controlled evaluation on deployed backend using approved datasets and live smoke cases.
- Actual: not run.
- Acceptance: saved artifacts under `evaluation/results/post_deploy_*` with method/commit/URL metadata.

### Documentation and release verification

#### DEP-002 — Production rollback procedure not verified
- Priority: Medium | Status: Open
- Evidence: deployment docs exist; no drill.
- Acceptance: documented and evidenced rollback steps for Render/Vercel.

#### DOC-001 — Post-deploy docs/update needed
- Priority: Low | Status: Open
- Evidence: this tracker created; portfolio report predates live deploy evidence.
- Acceptance: docs updated with verified deployed facts/limitations after fixes.

## 9. Project completion criteria R1–R9 (preserved)

Source preserved from `docs/PROJECT_COMPLETION_TRACKER.md` / `.json` (v2026-12-06f) and scorecard. No criteria dropped or silently rewritten.

| Criterion | Original requirement (preserved) | Current known status | Evidence | Remaining work | Verified completion requires |
|---|---|---|---|---|---|
| R1 RAG quality | Live Gemini RAG answers are complete, grounded, citation-correct, and safely abstain/qualify on approved datasets; no semantic correctness regressions on known critical cases. | FAIL / RELEASE-BLOCKING (historical) + new live issues Open (RAG-001/002). | `PROJECT_COMPLETION_TRACKER.md`, Phase 7/8/8B reports, user-reported live cases A/B. | Resolve/owner-accept Q10/Q12; investigate RAG-001/002 independently; run bounded deployed eval. | Approved dataset evidence + live case fixes verified against source PDF + no regressions. |
| R2 Chunking integrity | Chunking preserves policy evidence boundaries needed for retrieval/citation; no known chunking defect causes release-blocking answer errors. | NOT VERIFIED. | `CHUNKING_STRATEGY.md`, Phase 6 report, tracker. | Investigate RAG-001/002 for chunk boundary cause; corpus audit only if evidenced. | Evidence showing relevant sections/lists retrievable and cited; no boundary-caused blocker. |
| R3 Functional correctness | Core API/UI flows, retrieval modes, citation rendering, and error handling work as designed; deterministic tests pass. | PARTIAL/NOT VERIFIED. | local tests/build pass (418/1 deselected, frontend build pass); live chat partially reported. | Verify deployed SSE/chat/cancel/error flows; fix observed issues. | Deployed smoke + tests + issue-specific verification artifacts. |
| R4 Observability | Requests expose actionable traces/metadata for debugging (retrieval, selection, generation, errors, latency); token/cost visible when provider supports. | NOT VERIFIED / PARTIAL. | metrics snapshot reported; code has trace/metrics; D1/Langfuse not verified. | Resolve OBS-001/002/003; verify traces. | Deployed trace/metrics evidence with correct counters and redaction. |
| R5 Security | No secrets exposed; safe config handling; no unsafe data mutation; access patterns respect constraints. | NOT VERIFIED / PARTIAL (risk). | auth tests/code; key exposure reported; admin partial check. | SEC-001/002, CORS/cookie/CSRF verification. | Key rotated, admin/abuse checks evidenced, no secret leaks. |
| R6 Deployment | Frontend/backend deployment paths are verified on target platforms with production config and no regressions. | NOT VERIFIED (deployment exists but not fully verified). | user-reported URLs; render/vercel configs; no deploy logs in repo. | Verify Render/Vercel settings, health, CORS, rollback, smoke. | Live deployment checklist with evidence and rollback plan. |
| R7 Documentation | Core docs reflect actual behavior, setup, evaluation, limitations, and release evidence. | NOT VERIFIED. | docs exist; this tracker added post-audit. | Update after verified fixes/deploy facts. | Docs match verified behavior and limitations. |
| R8 Evidence | All release claims are backed by reproducible artifacts/tests/evals with clear pass/fail/not-verified status. | NOT VERIFIED / RELEASE-BLOCKING (historical). | tracker/scorecard/reports; missing deployed evidence. | Produce artifacts for open issues and deployed eval. | All claims linked to artifacts; no unverified PASS. |
| R9 UI/UX | Responsive, accessible, understandable UI for chat, citations, abstention, errors, and admin/metrics flows. | PARTIAL / NOT VERIFIED. | prior local smoke; live UI not independently audited. | Verify deployed UI on desktop/mobile; citation/abstention/error states. | Screenshots/recorded checks for key flows. |

## 10. Remediation workflow (working agreement)

- Resolve one issue at a time.
- Investigate root cause before changing code.
- Make one primary fix.
- Allow at most one corrective attempt.
- Run targeted tests and the relevant deterministic test suite.
- Perform bounded live verification.
- Preserve historical evaluation artifacts.
- Never weaken tests, change ground truth, or manipulate metrics to obtain a passing result.
- No speculative architecture redesign.
- No destructive Git operations or history rewriting.
- Never expose secrets.
- No live Weaviate mutation or deployment without explicit authorization.
- If an issue cannot be resolved within the bounded attempt, document it as blocked, externally dependent, or an accepted limitation.

**Objective:** credible, demonstrable AI engineering portfolio project — not an unsupported claim of production readiness.

## 11. Constraints / audit note

This task was documentation-only. No backend/frontend code, env vars, deployment, Weaviate index, tests, or evaluation datasets were modified. No commit/push performed.

## 12. Unverified items needing evidence

- Deployed commit SHA / Render & Vercel deploy logs.
- Fresh live `/health` response and Render env values (secret values not needed).
- Reproduction traces for RAG-001/RAG-002 (request IDs, retrieved/selected chunk IDs, answers).
- Source-PDF verification of Section 3.4 authorisation list and Section 4.3 categories.
- Generation-error stack trace / request trace for OBS-001.
- D1/Langfuse trace persistence evidence.
- Admin authz full check on production.
- Weaviate key rotation confirmation (owner action).
- Rollback drill evidence.
- Controlled deployed evaluation artifacts.

---

# Next Engineering Workstreams — Evidence Completeness and Grounded Generation

**Status:** Planning only (documentation). No implementation authorized. No code/tests/datasets/env/Weaviate/deploy changes made.

## Workstream status table

| ID | Workstream | Priority | Status | Depends on | Primary deliverable |
|---|---|---:|---|---|---|
| WS-001 | Inspect actual Weaviate chunks (RAG-001/RAG-002 evidence) | Critical | Open | None (read-only access to collection) | Chunk inspection report with IDs/text/metadata/boundaries |
| WS-002 | Trace PDF extraction and Markdown feasibility | High | Open | WS-001 findings inform target sections | Feasibility report + mapping schema proposal |
| WS-003 | Trace end-to-end evidence flow | High | Open | WS-001, WS-002 inputs | Evidence-lineage trace for representative questions |
| WS-004 | Design complete evidence retrieval | High | Open | WS-001, WS-003 | Concrete design proposal (no implementation) |
| WS-005 | Design grounded generation and sufficiency gate | High | Open | WS-001, WS-003, WS-004 evidence contract | Prompt/pipeline design proposal + evaluation plan |
| WS-006 | Design evidence-completeness evaluation | High | Open | WS-001/003/004/005 define metrics/cases | Metric definitions + targeted case plan |

## Recommended execution order (investigate before architecture changes)

| Order | Workstream | Priority | Why first |
|---:|---|---|---|
| 1 | WS-001 Inspect actual Weaviate chunks | Critical | Establishes ground truth for RAG-001/RAG-002 (missing vs split vs not retrieved). |
| 2 | WS-002 PDF extraction / Markdown feasibility | High | Determines whether source representation causes boundary loss. |
| 3 | WS-003 End-to-end evidence flow trace | High | Locates where evidence is dropped/reordered/ignored. |
| 4 | WS-004 Complete evidence retrieval design | High | Design must be based on observed failure mode, not speculation. |
| 5 | WS-005 Grounded generation + sufficiency gate | High | Generation contract depends on evidence contract/completeness signals. |
| 6 | WS-006 Evidence-completeness evaluation | High | Measures the four stages separately before/after any future fix. |

## Dependencies

- WS-001 -> WS-002/WS-003/WS-004/WS-005/WS-006 (all depend on actual chunk evidence).
- WS-002 -> WS-003 (source representation affects lineage) and informs WS-004.
- WS-003 -> WS-004/WS-005 (flow trace identifies stage responsible).
- WS-004 -> WS-005/WS-006 (evidence contract/sufficiency inputs).
- WS-005 -> WS-006 (claim-support/abstention metrics).
- All implementation workstreams remain blocked until investigation evidence is recorded and explicit implementation authorization is given.

## Workstream 1 (WS-001): Inspect actual Weaviate chunks

**Problem (user-reported):** RAG-001: Section 3.4 introduces three required authorisations but actual list absent from retrieved evidence. RAG-002: Section 4.3 introduces domestic communication service classifications but actual categories absent from retrieved evidence.

**Repo-verified context:** active collection name in config/render is `SatcomNgpClauseRefExpV1` (`render.yaml`, `.env.example`, config). Retriever is `src/rag_core/weaviate_retriever.py` (Weaviate v4, vector/hybrid/bm25). Ingestion script `scripts/weaviate_ingest.py` builds chunks via `FixedCharacterChunker` default (800/160) or structure-aware; stores metadata via `chunk_to_metadata`; creates collection with manual vectorizer and properties (`chunk_id,text,section,source,page,start_page,end_page,start_offset,end_offset,section_title,...`). Service expands Weaviate hits using relationship graph (`_expand_weaviate_hits`, parent-child/cross-reference/sibling/prev-next).

**Investigation questions (required):**
1. Collection properties/vector config/object counts/metadata for `SatcomNgpClauseRefExpV1`.
2. All objects for Section 3.4 and Section 4.3 (by section/clause metadata and text scan as needed).
3. Parent/child relationships and ordering within each section.
4. Chunk text, boundaries, source page numbers, source offsets, clause identifiers.
5. Does complete 3.4 list exist? complete 4.3 categories? split across chunks? chunk ends before enumerated list? next chunk contains list?
6. Are parent chunks complete? child chunks cut through sentences/lists/clauses? duplicates/overlaps? page-boundary splits?
7. Is content present in original PDF but absent from stored collection? does stored representation match latest approved corpus?

**Method (read-only only):** use Weaviate read queries/fetch by collection; export inspection artifact to local file with secrets redacted. No delete/update/reindex/recreate. If live access unavailable, record blocker and provide safe inspection procedure (read-only script/queries).

**Deliverables:** `docs/` inspection report (or timestamped artifact) containing actual chunk text, chunk IDs, parent-child relationships, page/clause metadata, ordering, boundary problems, and per-item presence/missing/split status for 3.4 and 4.3.

**Acceptance criteria:** Can establish exactly where 3.4 and 4.3 content exists in current index and whether lost/split/ignored.

## Workstream 2 (WS-002): PDF extraction / Markdown feasibility

**Problem:** PDF extraction may break words/spaces/chars/paragraphs/lists/headings/tables/enumerations, affecting chunking/retrieval.

**Repo-verified context:** source PDF `data/satcom-ngp.pdf`; current extraction/chunking in `src/rag_core/document.py`/`chunker.py` (fixed-character default; structure-aware available). Ingestion currently uses extracted document + chunker (`scripts/weaviate_ingest.py`).

**Investigation questions (required):** Markdown preservation of Articles/Sections/subsections/numbered clauses/lists/tables vs current pipeline; preserve original PDF page number for every block and map back to exact source PDF page; retain clause IDs/section hierarchy/source offsets/document hashes; represent multi-page spans; preserve cross-references; allow Markdown ingestion while citations still point exclusively to original PDF.

**Proposed direction (investigate, not adopt):** original PDF remains authoritative; structured Markdown as intermediate processing artifact with page/clause metadata comments/fields. User-facing citations must show original PDF filename, original PDF page number, section/clause identifier, appropriate source evidence. Markdown never citation authority.

**Deliverables:** feasibility comparison report; proposed Markdown schema mapping to PDF pages/offsets/clauses; validation plan (no silent drops).

**Acceptance criteria:** extraction compared against original PDF; page mappings preserved/validated; section/list structures intact; no source info silently dropped; citations still resolve to original PDF; ingestion pipeline comparable via controlled experiments. No assumption Markdown is superior.

## Workstream 3 (WS-003): End-to-end evidence flow trace

**Problem:** Need to know where evidence is lost between PDF and final response.

**Required trace (for at least one representative question, include RAG-001/RAG-002 once evidence available):** Original PDF -> Extraction/Markdown representation -> Structural parsing -> Chunk creation -> Weaviate storage -> Candidate retrieval -> Parent/sibling/cross-reference expansion -> Evidence selection -> Evidence sufficiency validation -> Gemini generation -> Citation validation -> Final response.

**Per-stage record:** information in/out, metadata preserved, dropped info, reordering, irrelevant context introduced.

**Repo-verified components to trace:** `src/rag_core/document.py`, `chunker.py`, `index.py`, `scripts/weaviate_ingest.py`, `src/rag_core/weaviate_retriever.py`, `src/rag_app/service.py` (`_retrieve`, `_expand_weaviate_hits`, selection guard), `src/rag_core/pipeline.py`, `src/rag_core/generation.py`, `prompts/generation_grounded_v1.txt`, API/stream response formatting.

**Deliverables:** evidence-lineage trace document/diagram (text) showing chunk IDs -> selected evidence IDs -> cited claims -> PDF pages/clauses.

**Acceptance criteria:** a final answer can be traced back to original PDF pages/clauses; drop/reorder/irrelevant-context points identified.

## Workstream 4 (WS-004): Design retrieval for complete evidence

**Problem:** semantic relevance can miss required list items/continuations (RAG-001/RAG-002 pattern).

**Design objective:** retrieve minimum sufficient evidence set containing all information necessary to answer; avoid incomplete evidence and excessive irrelevant context.

**Investigation areas (required):**
- A. Structure-aware retrieval (Article/Section/Subsection/Clause/Paragraph/Enumerated item) without blindly returning whole articles.
- B. Parent-child retrieval/expansion: relevant child -> parent when needed; sibling clauses when answer spans them; preserve enumerated list order; expand only when evidence incomplete.
- C. Answer-unit completeness: intro+numbered list, question+table, clause+subclauses, definition+conditions, multi-paragraph procedure, cross-reference statement. High similarity != sufficient.
- D. Cross-reference resolution: controlled retrieval of referenced clauses, no unrelated expansion.
- E. Evidence completeness validation: detect incomplete enumerated list, missing continuation, unresolved cross-reference, missing table row/condition, intro-only statement.
- F. Evidence selection review: existing lexical-support guard/0.5 threshold (`src/rag_app/service.py`, `gemini_sufficiency_threshold`). Consider semantic+lexical+structural+completeness+requested-part coverage. Do not simply lower threshold.

**Deliverables:** concrete design proposal (interfaces/stages/metadata/decision rules), evaluated conceptually against approved datasets before implementation.

**Acceptance criteria:** explains complete evidence assembly; no unjustified irrelevant chunks; ordering preserved; metadata survives expansion; can identify insufficient/incomplete evidence; evaluated against existing approved datasets before implementation. No broad retrieval-optimization phase.

## Workstream 5 (WS-005): Grounded generation and sufficiency gate

**Problem:** RAG-001 showed related evidence but answer did not enumerate the three authorisations.

**Repo-verified prompt/pipeline context:** `prompts/generation_grounded_v1.txt` (grounded_json_v1) requires JSON claims with evidence IDs, no outside knowledge, `{"sentences":[]}` when insufficient; `src/rag_core/generation.py` enforces JSON/ID contract; `src/rag_app/service.py` applies selected-lexical-support guard and partial-answer qualification.

**Investigation questions:** inspect actual production prompt/generation pipeline for conflicting instructions, ambiguous grounding, missing abstention instructions, unclear citation rules, missing evidence completeness checks, and whether extracted evidence is distinguishable from contextual evidence.

**Design contract (required):** answer only from supplied policy evidence; evidence is only factual authority; every substantive claim supported by evidence; no inferred missing list items/conditions; intro statement not assumed complete; incomplete list/procedure/classification not presented as complete; insufficient evidence => explicit abstention; related evidence not presented as direct evidence; every citation supports attached statement; preserve distinctions/qualifications; no general model knowledge for missing policy details; partial answers must distinguish supported vs unsupported portions.

**Sufficiency gate:** investigate separate pre-generation evidence sufficiency assessment; compare prompt-only grounding vs evidence sufficiency checks vs combined.

**Deliverables:** prompt/pipeline design proposal; sufficiency-gate design; regression/eval plan.

**Acceptance criteria:** no fabricated missing list items; incomplete evidence => abstention or clearly qualified partial answer; every factual statement has supporting evidence; citations support claims; existing correct answers do not regress; existing abstention behaviour remains reliable.

## Workstream 6 (WS-006): Evidence-completeness evaluation

**Problem:** Recall@5/Precision@5/MRR@5 do not measure whether all information necessary to answer was retrieved.

**Metrics to define precisely before implementation:** answer-unit recall, required-clause coverage, list completeness, evidence sufficiency accuracy, citation-to-claim support, unsupported claim rate, correct abstention rate, irrelevant context ratio.

**Targeted cases:** Section 3.4, Section 4.3, multi-clause questions, enumerated-list questions, distant cross-reference questions, table/condition questions, unanswerable questions. Use existing approved datasets without altering ground truth (`evaluation/ci_golden_dataset.json`, `evaluation/generalization_v1.json`); additional cases added separately with documented expected evidence and human-reviewed answers.

**Deliverables:** metric spec, case template, evaluation plan mapped to WS-001..WS-005.

**Acceptance criteria:** can distinguish (1) finding correct section, (2) retrieving complete answer evidence, (3) selecting sufficient evidence, (4) generating correct answer. No single retrieval metric reported as proof all four work.

## 8. Working constraints (carried forward)

- One issue at a time.
- Investigate before implementation.
- One primary fix and at most one corrective attempt.
- No speculative architecture redesign.
- No threshold changes merely to improve answer rates.
- No metric manipulation.
- No weakening of tests.
- No changes to approved ground truth.
- No live Weaviate mutation without explicit authorization.
- No deployment without explicit authorization.
- Preserve historical experiment results.
- Record unresolved problems honestly.

Implementation is **not authorized** by this planning update.


---

# Final RAG Quality Investigation (2026-12-07) — Evidence-Based

**Scope:** Offline/local evidence tracing (repo code + `data/satcom-ngp.pdf` + corpus manifest/relationship graph + config + historical reports). No production mutation, no deploy, no Weaviate mutation, no secrets exposed. Live production traces/logs/Weaviate objects were NOT directly inspected (no credentials used; read-only live access not performed).

## A. Confirmed root causes (evidence)

### RC-001 — CONFIRMED ROOT CAUSE: Parent intro clause separated from answer-bearing child list clauses (structure-aware chunking) + child clauses not present in selected evidence
- **Observed failures:** RAG-001 (3.4 authorisations incomplete answer) and RAG-002 (4.3 categories abstention `selected_lexical_support=0.4286<threshold=0.5`).
- **Source evidence (PDF/extracted text, verified):** `data/satcom-ngp.pdf` extraction contains 3.4 intro and full 3.4.1/3.4.2/3.4.3 bodies; contains 4.3 intro and full 4.3.1–4.3.4 categories.
- **Indexed corpus evidence (`data/SatcomNgpClauseRefExpV1_corpus_manifest.json`):**
  - `satcom-ngp::ARTICLE-3::3.4::off11661` (3.4, p5, 11661-11796, 135 chars) = intro only: “three distinct authorisations/licenses will be required. These are:”.
  - Children exist as separate chunks: 3.4.1 off11800-12334, 3.4.2 off12338-12561, 3.4.3 off12565-13085 (all contain the actual authorisations).
  - `satcom-ngp::ARTICLE-4::4.3::off31512` (4.3, p13, 31512-31773) = intro only: “categorised as follows:”.
  - Children exist: 4.3.1 off31777, 4.3.2 off32168, 4.3.3 off32452, 4.3.4 off32783.
- **Mechanism:** Questions semantically match the intro parent chunk; if only parent is selected, evidence lacks the enumerated answer units. RAG-001: answerable but incomplete (intro says “three…” but no list items) — matches guard passing because intro overlaps question tokens. RAG-002: abstained because selected evidence lacked category-name tokens (low lexical support 0.4286) — matches observed reason.
- **Pipeline behavior proof (offline):** with parent+children supplied to `GroundedPipeline.answer_from_hits`, pipeline selected 3.4.1-3.4.3 for RAG-001 and 4.3.1-4.3.4 for RAG-002 (correct). Therefore selection can work when children are present.
- **Expansion behavior proof (offline):** `_expand_weaviate_hits` with graph loaded returns 3.4.1-3.4.3 as `parent_child` expansions for 3.4 parent. Relationship graph `data/SatcomNgpClauseRefExpV1_relationships.json` contains parent_child edges for 3.4->3.4.1/2/3 and 4.3->4.3.1/2/3/4.
- **Why production still failed (confirmed contributing / unresolved boundary):** children were not present in final selected evidence in production. Possible causes (not all provable without prod traces): relationship graph missing/misresolved at runtime, chunk ID mismatch between deployed collection and graph/manifest, expansion disabled by env, or expansion not applied to deployed code path. **Insufficient production evidence to pick one single deployment cause.**

### RC-002 — CONFIRMED CONTRIBUTING CAUSE: Expansion depended on relationship graph file only; no fallback when graph unavailable/mismatched
- **Code:** `src/rag_app/service.py::_expand_weaviate_hits` returned `missing_relationship_graph` when graph/adj missing.
- **Impact:** any environment/config/ID mismatch that prevents graph loading disables parent-child recovery, reproducing RC-001 symptom class.
- **Correction implemented (bounded):** added manifest-based direct-child fallback (`_manifest_child_lookup`) using section-prefix matching when graph missing or no parent-child candidates found. Read-only local manifest; no retrieval/threshold/model changes.
- **Regression test:** `tests/test_expansion_manifest_fallback.py` (passes) simulates missing graph and confirms 3.4.1-3.4.3 are expanded.

## B. Not-a-cause / ruled out (for RAG-001/002)

- **NOT A CAUSE: source PDF missing the required information.** PDF extraction contains 3.4.1-3.4.3 and 4.3.1-4.3.4.
- **NOT A CAUSE: corpus missing child chunks.** Manifest contains all required child chunks.
- **NOT A CAUSE: pipeline cannot select children when provided.** Offline pipeline selected correct children.
- **NOT A CAUSE (for this specific case): abstention threshold set too low.** RAG-002 abstention was triggered by genuinely insufficient selected evidence (intro only); lowering threshold would be unsafe.

## C. Unresolved (insufficient evidence)

- **UNRESOLVED:** exact deployed Weaviate object IDs/schema for 3.4/4.3 (live read-only inspection not performed). Needed: read-only query of `SatcomNgpClauseRefExpV1` for sections 3.4/4.3 and production debug traces.
- **UNRESOLVED:** whether production expansion ran and why children absent in deployed run (no production trace). Needed: request debug trace showing `context_expansion` and `selected_evidence_ids`.
- **UNRESOLVED:** OBS-001 generation error root cause (no trace/stack). Needed: trace/log for failing request.
- **UNRESOLVED:** full historical per-question metric recomputation. Evaluation result artifacts (`evaluation/results/*`) were not present in git tree; historical phase reports were removed in clean snapshot commit but preserved in commit `1dab53b`. Metrics below are from master tracker/phase reports (user-provided/historical) and not re-computed here.

## D. Historical metrics (as recorded; not re-computed this run)

| Metric | EXP-001 | Dense (earlier) | Hybrid (earlier) | Guarded dense |
|---|---:|---:|---:|---:|
| Recall@5 | 0.8889 | 0.9028 | 0.8750 | 0.9028 |
| Precision@5 | 0.2533 | 0.2333 | 0.2167 | 0.2333 |
| MRR@5 | 0.7944 | 0.7639 | 0.7430 | 0.7639 |
| Evidence coverage | — | 0.9028 | 0.8750 | — |
| Supported answer rate | — | 0.6667 | 0.75 | 0.8333 |
| Citation support rate | — | 0.2222 | 0.2368 | 0.4688 |
| Abstention accuracy | — | 1.0 | 0.6667 | 1.0 |

**Interpretation (evidence-limited):** citation/support improvements in guarded dense likely came from guard/selection behavior (historical reports), but RAG-001/002 show remaining evidence-completeness failure class: correct section retrieved, required child list units not selected. Hybrid was not promoted historically due regressions (abstention accuracy drop to 0.6667, lower recall/MRR) — preserved.

## E. Fix applied (bounded)

- **File:** `src/rag_app/service.py`
- **Change:** add `_manifest_child_lookup()` fallback and use it in `_expand_weaviate_hits()` when graph missing or no parent-child expansion found. No threshold/model/retrieval-mode/top-k/embedding changes.
- **Tests:** `tests/test_expansion_manifest_fallback.py` added (1 passed). Existing targeted tests pass (`34 passed, 1 deselected` for API/q08q13/streaming subset; 9 passed for security/observability subset).
- **Not run:** full Gemini+Weaviate offline eval (no secrets/live services used), production verification.

## F. Remaining limitations / next bounded step

- Deploy/config changes not performed. Production may still run old commit; this fix is local/uncommitted.
- Need read-only production trace for RAG-001/RAG-002 after deploying fix (separately authorized) to confirm children selected.
- RAG-001/002 targeted regression should be added to approved eval workflow as separate human-reviewed cases (no ground-truth changes to existing approved datasets).
- OBS-001, SEC-001, CFG-001 remain open.
