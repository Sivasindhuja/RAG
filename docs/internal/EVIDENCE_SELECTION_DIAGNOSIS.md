# Evidence Selection Diagnosis (Read-Only)

**Date:** 2026-12-07  
**Scope:** read-only investigation. No code/prompt/dataset/ground-truth/config/Weaviate changes. No Gemini calls.  
**Evidence:** `evaluation/results/gemini_e2e_35q_20261207T035927Z/results.json`, local pipeline replay (no Gemini) via `RAGService.pipeline.answer_from_hits()`, `src/rag_core/pipeline.py`, `src/rag_app/service.py` git diff vs HEAD.

## 1. Complete evidence-selection path (traced)

`src/rag_app/service.py` query flow:
1. Retrieve (`_retrieve` -> Weaviate, top_k=5).
2. Expand (`_expand_weaviate_hits`) when backend is Weaviate; appends expanded chunks to `context_hits`.
3. **Selection/extractive grounding:** `grounded = self.pipeline.answer_from_hits(question, context_hits)` (`service.py` ~selection stage). This produces `grounded.statements/citations`.
4. Guard computes lexical support over selected statements (+ selected chunk texts after current fix) and may abstain.
5. Gemini generation uses selected evidence (when allowed).

`src/rag_core/pipeline.py` `answer_from_hits()`:
- Builds candidates from retrieved/assembled hits (statement extraction/splitting into sentence/candidate units with scores).
- Applies procedural conflict boost (`_PROCEDURE_CONFLICT_INTENT_RE`): +4 for candidates containing same orbit-spectrum and (two or more/applicants/conflict).
- Applies cross-reference selection (opt-in; default off in config).
- Filters zero-overlap candidates except enumeration intent.
- Sorts by score/rank/position; calls `_select_candidates()`.
- `_select_candidates()` has special branches: **definition intent** (`_STRICT_DEFINITION_INTENT_RE`) returns best definition-matching statement; **enumeration intent** (`_ENUMERATION_INTENT_RE`) selects coherent sibling group; multi-part increases max.

## 2. Relation to previous answerability-guard fix

**Compared:** working tree vs HEAD (`git diff -- src/rag_app/service.py`; `src/rag_core/pipeline.py` unchanged).

Guard fix changed only:
- `_norm_token()` added.
- `_selected_lexical_support()` accepts optional `evidence_texts` and uses normalized overlap.
- `_component_support()` passes `evidence_texts`.
- Query guard call computes `selected_evidence_texts` from selected IDs and passes to support.

No changes to `pipeline.py`, retrieval, expansion, candidate scoring, selection, prompts, or chunking.

**Conclusion:** **A. Changed only the generation/abstention decision path.** It does not influence evidence selection. Selection happens before guard; guard consumes selected statements and does not feed back into pipeline.

The 35q run was executed after the guard fix, but observed Q04/Q10/Q12 selection failures are pipeline-selection behaviors (reproducible by pipeline replay) independent of guard.

## 3. Failure diagnoses

### Q04 — “What are the broad classifications of INSAT user sectors?”
- **Expected:** 2.4.1 (a)-(d) Telecommunications, Broadcasting, Education and developmental communications, Security Communications for Defence Ministry/Services.
- **Retrieved/assembled:** includes `2.4.1` and `2.4.2` (confirmed in results).
- **Actual selected statements (pipeline replay):** `2.4.1` “The user sectors can be broadly classified as:” ; `2.4.2`; `2.3.1`.
- **Chunk reality:** `2.4.1` text contains full list (a)-(d) in same chunk.
- **Root cause (confirmed):** statement extraction/selection granularity. The intro heading is selected as a candidate sentence; the (a)-(d) list lines are not preserved as the same selected answer unit. The list items have weak lexical overlap with “INSAT user sectors broad classifications” and are not attached to the intro heading.
- **Responsible area:** pipeline candidate extraction / sentence splitting + selection in `src/rag_core/pipeline.py` (answer_from_hits candidate build and `_select_candidates` enumeration handling). Not guard.

### Q10 — “What is the procedure when multiple applicants request the same orbit-spectrum in new or unplanned bands?”
- **Expected:** 3.6.8 (first-come-first-served for 3.6.7(a)/(b), 60-day advance payment, 90-day signing; priority rules).
- **Retrieved/assembled:** includes 3.6.8 (rank 4 hybrid) plus 3.6.7/3.6.9/3.6.10.
- **Actual selected statements:** 3.6.7, 3.6.10, 3.6.9. **3.6.8 missing.**
- **Chunk reality:** 3.6.8 explicitly contains “For 3.6.7(a) and 3.6.7(b)... first come first served... If two or more ... applicants ... same orbit spectrum...”.
- **Root cause (confirmed):** selection scored/ranked 3.6.7 higher (contains many query tokens: new/unplanned/planned bands/orbit-spectrum) and selected related siblings 3.6.10/3.6.9. Although 3.6.8 matches procedure-conflict intent, it lost to neighboring clauses. The procedure-conflict boost exists but was insufficient relative to 3.6.7’s lexical score / selection grouping.
- **Responsible area:** `pipeline.py` candidate scoring + conflict boost (+4) + `_select_candidates` (no procedure-clause preference for “multiple applicants…” question). Not guard.

### Q12 — “How are international satellite communication services defined?”
- **Expected:** 4.2 International Communication Services definition/description.
- **Retrieved/assembled:** includes 4.2 part_0 and part_1 (and 3.2).
- **Actual selected statement:** 3.2 “Indian Satellites shall be defined as...”.
- **Chunk reality:** 3.2 is an explicit “shall be defined as” definition for Indian Satellites. 4.2 describes international communication services but does not use “defined as”.
- **Root cause (confirmed):** definition-intent branch (`_select_candidates`, `pipeline.py` ~996+) triggers on “defined” and selects candidates matching `_STRICT_DEFINITION_STATEMENT_RE` / definition heading alignment. It picks 3.2 as a strong literal definition statement, while 4.2 is not recognized as a definition statement despite matching the queried subject.
- **Responsible area:** `pipeline.py` definition-intent selection heuristics (`_STRICT_DEFINITION_INTENT_RE`, `_STRICT_DEFINITION_STATEMENT_RE`, heading/subject alignment). Not guard.

## 4. Minimal fix recommendations (ranked, no implementation)

1. **Q04 (P1): preserve list block with intro heading.** When a selected statement ends with “:” or introduces an enumeration and the same chunk contains immediate list items `(a)-(d)/bullets`, include the contiguous list lines as the same evidence unit (or merge statement block). Keep selection deterministic; no model call.
2. **Q12 (P1): subject-aware definition selection.** In definition-intent branch, require/strongly weight subject-token alignment between question subject (“international satellite communication services”) and candidate clause/heading/section; do not return unrelated “defined as” clause solely because it is a definition.
3. **Q10 (P1): procedure-conflict relevance.** For questions containing multiple-applicants/conflict/same orbit-spectrum/new-unplanned bands, boost/select 3.6.8-like clause when present in candidates (stronger than +4 or explicit rule tied to “multiple applicants” + same orbit spectrum). Keep bounded.
4. **Telemetry (P2):** clarify `answerability_guard_applied` naming.

## 5. Regression test plan

- Q04: pipeline selection for INSAT user sectors includes 2.4.1 and its (a)-(d) items / full list content.
- Q10: selection includes 3.6.8 when retrieved/assembled for new/unplanned-band multiple-applicant question.
- Q12: selection includes 4.2 (not 3.2 alone) for international satellite communication services definition.
- Q08/Q13: unchanged expansion/selection still includes 3.4.1-3.4.3 and 4.3.1-4.3.4.
- UNANS-P1/P2: remain blocked/abstained after future guard fix (separate issue).
- `pytest tests -q -k "not real_index"`.

## 6. Constraints/notes
- No Gemini calls made. No code/prompt/data/Weaviate changes.
- Guard fix did not alter selection; evidence in 35q run supports that selection failed before/independently of abstention decision.
