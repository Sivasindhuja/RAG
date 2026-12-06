# Phase 8B — Q10/Q12 Targeted Retrieval and Evidence Selection Remediation (2026-12-06)

## Authorization / scope

- Authorized: one bounded remediation effort for Q10 and Q12 only.
- No general retrieval optimization. No embedding/chunking redesign. No reranker. No dataset/ground-truth changes. No prompt rewrite. No Weaviate mutation. No deploy. No secrets exposed.

## Baseline

- HEAD `e8c0ebe` (dirty worktree preserved). Phase 8 fixes preserved (Weaviate init-timeout+retry, tracker updates). Phase 7/8 eval artifacts preserved.
- Deterministic suite before/after: **418 passed, 1 deselected** (`pytest tests -q -k "not real_index"`).

## Q10 — Investigation (traced)

Question: "What is the procedure when multiple applicants request the same orbit-spectrum in new or unplanned bands?"  
GT: 3.6.8 (first come first served; govt priority on conflict; discussions; unresolved -> common API; decision at AP S4 filing stage or later).

| Stage | Evidence |
|---|---|
| Retrieval (dense k=10) | 3.6.7 rank 1 (0.4555), **3.6.8 rank 2 (0.4948, retrieved)**, 3.7.1.6 rank 3, 3.6.10 rank 4, 3.6.9 rank 5, 3.6.11 rank 6. Relevant 3.6.8 is retrieved. |
| Expansion | Added 3.6.6/3.6.1/3.6.2/3.6.3/3.6.4/3.6.5/3.6.11 siblings; 3.6.8 already present. |
| Selection | Selected 3.6.7 category list, 3.6.10, 3.6.9 (or 3.7.1.6) — 3.6.8 missing. |
| Final extractive answer | Wrong (3.6.7/3.6.10/3.6.9 context; no 3.6.8 procedure). Same wrong evidence pattern as Phase 7 Gemini. |

**Root cause (confirmed): selection/lexical-overlap mismatch.** 3.6.7 contains "(a) for new orbit-spectrum as per requirements (b) in the unplanned bands..." which heavily overlaps question tokens (score 14.52). 3.6.8 contains the actual procedure but key sentences have near-zero lexical overlap: "shall be done on a first come first served basis" (0.0), "conflict, Government owned system shall have priority" (0.0), "common API... decision on choice at AP S4 filing" (0.0). The one overlapping 3.6.8 sentence ("discussions with the Applicants... same or bit spectrum", 4.321) was not enough. Existing procedure-conflict boost did not match because OCR text is "same or bit spectrum" (space-split) not "same orbit spectrum".

## Q12 — Investigation (traced)

Question: "How are international satellite communication services defined?"  
GT: 4.2 international communications (PSTN, GMPCS, VAS, Programme Exchange; one end in foreign country; MMSS/AMSS may be treated as international).

| Stage | Evidence |
|---|---|
| Retrieval (dense k=10) | **4.2 part_1 rank 1 (0.359, retrieved)**, 4.1 rank 2, 4.2 part_2 rank 3, **3.2 "DEFINITION OF INDIAN SATELLITES" rank 4 (0.4982)**, 4.2 part_0 rank 6. Relevant 4.2 retrieved at rank 1. |
| Expansion | Added 4.2 part_0, 4.3, 4.4, 3.1/3.3/3.4/3.5 etc. |
| Selection | Selected only 3.2 Indian Satellites definition. |
| Final extractive answer | Wrong (defines Indian Satellites, not international satellite communication services). Same wrong evidence pattern as Phase 7 Gemini. |

**Root cause (confirmed): definition-intent/subject-mismatch in selection.** Query triggers definition intent ("How are..."). 3.2 sentence "Indian Satellites shall be defined as..." has definitional marker + lexical overlap ("satellite/services/defined") and raw score 6.145 plus definition boost; heading alignment only 1 (weak match on "satellite"). Correct 4.2 part_1 ("The International Communications Services will include PSTN, GMPCS..." ) has def marker and alignment 3 but base score 3.759; 4.2 heading sentence has no def marker. The wrong-subject definition outranks the asked subject.

## Shared root cause?

**No.** Both are selection-stage defects after correct retrieval, but different mechanisms:
- Q10: procedural answer sentences have near-zero lexical overlap to question; OCR spacing breaks existing heuristic.
- Q12: wrong definition candidate wins via definition-intent boost with weak subject alignment.

## Fix attempts (bounded)

### Attempt 1 (primary)
- Q12: gated definition base boost when heading-subject alignment known but <2 (intended to remove boost from 3.2). 
- Q10: added procedure/conflict intent boost for "first come first served / conflict / priority / common advanced publication / discussions..." when query asks procedure+multiple applicants/orbit-spectrum conflict.
- Q10: fixed existing same-orbit regex to tolerate OCR "same or bit spectrum".

### Attempt 2 (corrective)
- Q12: changed weak-alignment handling to penalty (-5.0). 
- Q10: increased procedure marker boost to +6.0.

### Result
- **Q10:** still selected 3.6.7 + 3.6.8 discussion + 3.7.1.6 (missing first-come-first-served, priority, common API sentences). Relevant 3.6.8 partially selected but answer incomplete for acceptance.
- **Q12:** still selected 3.2 "Indian Satellites" definition. No improvement.
- Targeted extractive verification failed for both acceptance criteria.
- **Pipeline changes reverted** (`src/rag_core/pipeline.py` restored to pre-8B state) to avoid leaving ineffective scoring changes.

## Tests

- Full deterministic suite after revert: **418 passed, 1 deselected, 54 warnings**.

## Final regression

Not run. Per instructions, final regression runs only after successful targeted verification; targeted verification failed.

## Stop condition / status

- Bounded attempts exhausted (1 primary + 1 corrective). Both defects unresolved.
- **Q10: RELEASE-BLOCKING (unresolved).**
- **Q12: RELEASE-BLOCKING (unresolved).**
- No further retrieval optimization attempted.

## Artifacts

- `docs/PHASE8B_Q10_Q12_REMEDIATION_REPORT.md` (this report)
- Updated `docs/PROJECT_COMPLETION_TRACKER.md`
- Updated `docs/PROJECT_COMPLETION_TRACKER.json`

No new evaluation artifacts created (targeted verification failed; no final regression run). No code changes remain from Phase 8B (pipeline reverted).