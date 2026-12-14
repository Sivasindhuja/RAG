# Human review — 50-question draft evaluation dataset (SATCOM NGP)

**Reviewer:** User (human review)  
**Date recorded:** 2026-12-14  
**Reviewed artifact:** `evaluation/eval_dataset_draft_50.json` (`satcom_ngp_draft_eval_v1`, draft v1)  
**Source checked against:** `data/satcom-ngp.pdf` (SATCOM NGP policy, 15-page PDF)

## Overall verdict

**Conditionally approved as a draft. Not approved as the final 50-question golden evaluation dataset yet.**

- The draft is a good starting point, but many questions are template-generated from section headings (`"what does section X state?"`). This can overestimate RAG quality by rewarding section-number retrieval/text repetition rather than policy understanding.
- Most questions point to real sections in the PDF; the main issue is question design/scope and coverage, not fabricated evidence.
- Evidence-span programmatic validation confirms the referenced text exists at the recorded location. It does **not** prove question quality, evidence sufficiency, or expected-answer completeness.

## Summary

| Item | Value |
|---|---:|
| Answerable questions | 45 |
| Unanswerable questions | 5 |
| Total | 50 |
| Dataset approval status | Needs revision |

## 45 answerable questions — review decisions

Status meanings: **Keep** = clear/meaningful; **Revise** = relevant but reword/scope; **Replace/Split** = too broad/redundant/unsuitable as single item.

### Article 2 — Use of INSAT capacity by non-governmental parties
- DRAFT-001 **Revise** — section 2.1 contains two distinct policy directions; ask for both.
- DRAFT-002 **Keep** — commercial-sector baseline and for-profit requirement.
- DRAFT-003 **Keep** — who determines INSAT policies and framework.
- DRAFT-004 **Keep** — four broad user-sector classifications.
- DRAFT-005 **Keep** — why education and security communications are treated separately.
- DRAFT-006 **Revise** — include existing allocation practice for DOT/Doordarshan/AIR and meaning of planned capacity.
- DRAFT-007 **Keep** — ICC earmarking for authorised non-governmental users.
- DRAFT-008 **Keep** — ICC discretion to evolve procedures.
- DRAFT-009 **Keep** — broadcasting use relationship to Broadcast Bill/Act.
- DRAFT-010 **Keep** — telecom existing arrangements and ICC review authority.
- DRAFT-011 **Keep** — responsibility for obtaining service licences in territory.
- DRAFT-012 **Keep** — operating/frequency-siting licence requirement.
- DRAFT-013 **Keep** — existing allocation practice for education/development/security.
- DRAFT-014 **Keep** — organisation carrying out INSAT space-segment commercial activities.
- DRAFT-015 **Revise** — long clause; ask specifically how capacity is allocated when demand exceeds availability (auction/good-faith/FCFS etc.).
- DRAFT-016 **Keep** — international compliance conditions for operations from outside India.
- DRAFT-017 **Keep** — formal lease agreement and what it must cover.

### Article 3 — Establishment and operation of Indian satellite systems
- DRAFT-018 **Keep** — policy framework for authorising Indian satellite systems.
- DRAFT-019 **Keep** — definition of Indian Satellites.
- DRAFT-020 **Keep** — administrative responsibility of Department of Space.
- DRAFT-021 **Revise** — three distinct authorisations listed; ask for all three.
- DRAFT-022 **Keep** — WPC authorisation and ITU Radio Regulations.
- DRAFT-023 **Keep** — service operating licences and applicable sector regulations.
- DRAFT-024 **Split/Replace** — section 3.6 intro is too broad as a single question.
- DRAFT-025 **Revise** — includes Indian registration, FDI/NRI/OCB conditions, possible exceptions/approvals, foreign-company systems registration; do not expect only first sentence.
- DRAFT-026 **Keep** — technical/financial/legal credentials.
- DRAFT-027 **Keep** — compliance with relevant international treaties.
- DRAFT-028 **Keep** — SCC location requirement and CAISS exception.
- DRAFT-029 **Keep** — SCC outside India requirement and two-year maximum.
- DRAFT-030 **Keep** — WPC/MOC regulatory control in event of interference.
- DRAFT-031 **Revise** — five categories of orbit-spectrum authorisation; ask to identify them.
- DRAFT-032 **Keep** — strong compound procedural question (priority, discussions, common API filing, AP S4/coordination timing).
- DRAFT-033 **Revise** — which applicant can be considered and what additional licences are needed.
- DRAFT-034 **Keep** — ICC process for making orbit-spectrum available to non-governmental applicants.
- DRAFT-035 **Keep** — preference when conflicting demands cannot be resolved technically.
- DRAFT-036 **Keep** — compatibility with existing/planned Indian satellite systems.
- DRAFT-037 **Keep** — who bears procedural/ITU filing costs.
- DRAFT-038 **Replace** — section 3.7 intro generic; replace with meaningful procedure question.
- DRAFT-039 **Revise** — ask what information applicant must submit to CAISS (not what heading says).
- DRAFT-040 **Keep** — three management-information requirements.
- DRAFT-041 **Keep** — financial capability and business-plan requirements.
- DRAFT-042 **Keep** — orbit-spectrum requirements, alternatives, API data, interference analysis.
- DRAFT-043 **Revise** — multiple stages; ask for CAISS Secretariat processing responsibilities and post-approval steps.
- DRAFT-044 **Keep** — licensing fee.
- DRAFT-045 **Keep** — Space Station Operating Licence does not imply service/frequency clearances.

## 5 unanswerable questions — review

All 5 **kept** as suitable abstention tests.

| ID | Verdict | Reason |
|---|---|---|
| DRAFT-UNANS-01 | Keep | PDF discusses INSAT capacity allocation/possible auctions but gives no current Ka-band spectrum reserve price. |
| DRAFT-UNANS-02 | Keep | Document discusses Indian authorisation/ITU procedures, not US FCC licensing requirements. |
| DRAFT-UNANS-03 | Keep | PDF asks applicants to provide spacecraft launch-vehicle info but does not identify GSAT launch vehicle; requirement does not answer the fact. |
| DRAFT-UNANS-04 | Keep | No GST rate specified. |
| DRAFT-UNANS-05 | Keep | No Starlink pricing information. |

## Coverage gaps to add

Missing/underrepresented areas identified in review:
- Article 1: operations from Indian soil and preferential treatment for Indian satellites.
- Section 2.2: factors leading to specific norms.
- Section 2.6.3: making INSAT capacity available to foreign parties.
- Section 2.7: additional INSAT capacity for new/expanded service.
- Section 3.4.1: Department of Space authorisation.
- Section 3.5: responsible authority and CAISS committee.
- Sections 3.7.2.4–3.7.2.6: post-API information, coordination/registration, risk of unsuccessful coordination.
- Article 4: foreign satellite usage, service classification, domestic service requirements.

## Recommended dataset actions

1. Keep the five unanswerable questions.
2. Retain most answerable questions.
3. Rewrite DRAFT-001, 006, 015, 021, 025, 031, 033, 039, 043.
4. Replace/split DRAFT-024 and replace DRAFT-038.
5. Add questions from missing articles/sections (especially Articles 1 and 4).
6. Review expected answers and evidence units manually (not only offsets).
7. Preserve draft as `draft_v1`; create a separate reviewed/approved version after human approval.

## Validation required before “golden/verified”

For each question:
- **Evidence integrity:** recorded text exactly matches PDF at specified location.
- **Evidence relevance:** text actually supports the question/expected answer.
- **Answer completeness:** expected answer includes important conditions, exceptions, and steps.

## Follow-up artifact

A programmatic reviewed candidate was generated from this review: `evaluation/eval_dataset_reviewed_candidate_v1.json` (with `evaluation/eval_dataset_reviewed_candidate_v1_review.csv`). It incorporates the rewrites/additions above and passes programmatic evidence-span validation, but it still requires human approval before promotion to a verified golden dataset.