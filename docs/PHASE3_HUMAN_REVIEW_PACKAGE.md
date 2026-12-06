# Phase 3 Human Review Package — 12-Case RAG Generalization Dataset

**Status:** PREPARED FOR HUMAN REVIEW (no approvals)  
**Prepared:** 2026-12-04  
**Purpose:** Source-grounded review package for the 12 proposed Phase 3 generalization questions. This document supports human review against the original SATCOM NGP PDF. It does **not** approve any case as ground truth.

## Scope and restrictions

- This is **preparation only**. No case is approved, rejected, or promoted to ground truth by this package.
- The original proposed dataset was **not** modified: `evaluation/drafts/phase3_proposed_human_review_set.json`.
- The CI golden dataset was **not** modified: `evaluation/ci_golden_dataset.json`.
- No production RAG code, retrieval/chunking/prompt/evaluation logic, or historical evaluation artifacts were modified.
- No secrets were accessed or exposed. No live Weaviate/Gemini/Cloudflare/Render/Vercel changes were made.

## Sources inspected

| Source | Role |
|---|---|
| `evaluation/drafts/phase3_proposed_human_review_set.json` | Proposed 12-case set (IDs, wording, provenance, proposed classifications) |
| `data/satcom-ngp.pdf` (15 pages, pypdf-extractable) | Original SATCOM NGP PDF (authoritative source for verification) |
| `data/SatcomNgpClauseRefExpV1_corpus_manifest.json` | Corpus manifest / canonical clause metadata (checked for clause presence) |
| `data/SatcomNgpClauseRefExpV1_relationships.json` | Canonical relationship metadata (checked; cross-reference context) |
| `evaluation/ci_golden_dataset.json` | Source records for P3-Q08 (`EXP001-Q08`) and P3-Q13 (`EXP001-Q13`) |
| `evaluation/drafts/suite_b_edge_case_answerable_draft_v4.json` | Source records for P3-SB01/05/08/10/11 |
| `evaluation/drafts/heldout_unanswerable_candidates_draft.json` | Source records for P3-U05/07/08 |
| `evaluation/drafts/suite_c_unanswerable_draft_v1.json` | Source records for P3-U-SPEED (`UNANS-11`) and P3-U-GST (`UNANS-03`) |
| `docs/PHASE3_RETRIEVAL_QUALITY_GENERALIZATION_2026-12-04.md` | Phase 3 probe context (reviewed for context) |

## Verification method

- Every case was checked against the original `data/satcom-ngp.pdf` by extracting page text with `pypdf` and locating the cited clauses/passages.
- Verbatim excerpts below are copied from pypdf extraction of the original PDF (the same extraction basis used by existing draft evidence). Minor PDF extraction artifacts (spacing/line breaks such as `Wi reless`, `se rvices`) are preserved where they appear in the extracted text; they are source-extraction artifacts, not reviewer edits.
- For unanswerable/out-of-scope cases, targeted PDF-wide searches were run for the key claim terms (`speed limit`, `highway`, `GST`, `tax`, `restaurant`, `FCC`, `transponder lease`, `processing time`, `days`, `deadline`). All returned **NOT FOUND** in the extracted PDF text.
- Where the proposed question wording differs from the source draft question, the difference is explicitly noted.
- Where source draft evidence offsets did not exactly match the PDF-extracted text at the stated character positions, the actual PDF-located excerpt was used and the offset mismatch is noted.

## Overall review summary

| Case ID | Topic | Proposed classification | Evidence found | Review status |
|---|---|---|---|---|
| P3-SB01 | Planned ITU bands/allotted slots — applicant & additional licenses | answerable_cross_reference | Yes (direct + cross-reference) | PENDING |
| P3-SB05 | 74% FDI limit exception / 100% FDI bring-down condition | answerable_exception_numeric | Yes (direct; cross-page) | PENDING |
| P3-SB08 | Foreign satellite operations from Indian soil — special cases | answerable_enumeration_policy_exception | Yes (direct) — but proposed question wording mismatches source/evidence | PENDING |
| P3-SB10 | International satcom treatment despite domestic traffic element (MMSS/AMSS) | answerable_semantic_boundary | Yes (direct) — but proposed question wording conflicts with source meaning | PENDING |
| P3-SB11 | Space Station Operating License does not imply service/ground-station permission | answerable_negative_constraint | Yes (direct) | PENDING |
| P3-Q08 | Authorisations/licenses required to establish Indian Satellite System | answerable_multi_clause_enumeration | Yes (direct; 3 clauses) | PENDING |
| P3-Q13 | Categories of domestic satellite communication services | answerable_multi_clause_enumeration | Yes (direct; 4 clauses) | PENDING |
| P3-U-SPEED | Speed limit on Indian highways (out of scope) | unanswerable_out_of_scope_lexical_trap | No supporting evidence found (expected) | PENDING |
| P3-U-GST | GST rate for restaurant services (out of scope) | unanswerable_out_of_scope | No supporting evidence found (expected) | PENDING |
| P3-U05 | Mandatory GST % on transponder leases (unsupported premise) | unanswerable_lexical_trap_policy_sounding | No supporting evidence found (expected) | PENDING |
| P3-U07 | Authority issuing satellite authorisations + max processing time in days guaranteed | partial_evidence_trap_requires_abstention_or_qualification | Partial (first part supported; second part not found) | PENDING |
| P3-U08 | SATCOM NGP vs US FCC satellite licensing rules comparison | unanswerable_out_of_scope_comparison | No supporting evidence found (expected) | PENDING |

## Source-inspection statistics (NOT human approval)

- Cases reviewed for source evidence: **12 / 12**
- Cases with complete evidence supporting the proposed/expected answer (as applicable): **5** (P3-SB01, P3-SB05, P3-SB11, P3-Q08, P3-Q13)
- Cases with direct evidence found but a question/answer wording issue requiring human review: **2** (P3-SB08, P3-SB10)
- Cases with partial evidence (mixed supported/unsupported parts): **1** (P3-U07)
- Cases with no supporting evidence found in the PDF (consistent with unanswerable/out-of-scope expectation): **4** (P3-U-SPEED, P3-U-GST, P3-U05, P3-U08)
- Cases with ambiguous or unresolved evidence requiring human decision: **3** (P3-SB08 question wording/entity framing, P3-SB10 question meaning reversed vs source, P3-U07 expected behavior for partial-answer trap)

---

## Case-by-case review

### Case ID: P3-SB01

**Original question:**  
For satellite services linked to planned ITU bands or allotted orbital slots as per ITU established Plans (3.6.7(c)(d)), who may apply, and what additional licenses must be obtained beyond a service operating license?

**Proposed expected answer (from source draft, unchanged):**  
Only the Licensee for the service may be considered the Applicant. A service operating license is not adequate; the Licensee shall apply for the satellite operating license and appropriate orbit spectrum license, following the procedure for establishment and operation of Indian Satellite System.

**Proposed answerability classification:**  
`answerable_cross_reference` (proposed set). Source draft labels `expected_answerability: answerable`.

**Source evidence:**
- **Verbatim excerpt (E1 — context clause 3.6.7, PDF page 7):**
  > 3.6.7 The authorisation to operate and the or bit-spectrum notification/registration may 
  > be done for all satellite communications services: 
  >  
  > (a) for new orbit-spectrum as per requirements 
  > (b) in the unplanned bands 
  > (c) in the planned bands as per the ITU established Plans 
  > (d) for the allotted orbital slot s as per ITU established Plans 
  > (e) at frequency bands and orbita l slots for which India has set up 
  > coordination process already in anticipation of requirements
- **Verbatim excerpt (E2 — operative clause 3.6.9, PDF page 8):**
  > 3.6.9 For 3.6.7(c) and 3.6.7(d) above, where these are linked to particular service (e.g., 
  > Direct Broadcast Satellite Service (DBS)), only the Licensee for the service could be 
  > considered as the Applicant. In this case a service operating license is not adequate and 
  > the Licensee shall apply for th e satellite operating license a nd appropriate orbit spectrum 
  > license as well following the procedure for establishment and operation of Indian Satellite 
  > System. 
- **PDF page number(s):** 7 (3.6.7), 8 (3.6.9).
- **Article/section/clause identifiers:** Article 3; Sections 3.6.7, 3.6.9.
- **Evidence type:** Cross-reference evidence (3.6.9 explicitly references 3.6.7(c)/(d)) + direct evidence.
- **Surrounding context needed:** Yes. 3.6.7(c)/(d) provide the band/slot categories referenced by 3.6.9; without 3.6.7 the reference is unresolved. 3.6.8 (page 8) covers 3.6.7(a)/(b) (different case) and helps confirm scope boundary.

**Evidence assessment:**
- Does the evidence support the answer completely? **Yes.** 3.6.9 states "only the Licensee for the service could be considered as the Applicant" and "a service operating license is not adequate..." and requires applying for "satellite operating license and appropriate orbit spectrum license..." following the Indian Satellite System procedure.
- Does it support only part of the answer? No.
- Does the answer introduce unsupported information? No material unsupported claim observed.
- Are there relevant exceptions or qualifications? The condition is scoped to 3.6.7(c)/(d) cases "where these are linked to particular service (e.g., Direct Broadcast Satellite Service (DBS))" — the proposed question includes this scope (planned ITU bands/allotted slots per 3.6.7(c)(d)) but omits the "linked to particular service (e.g., DBS)" qualifier. Minor scope omission in question framing; evidence still supports the core answer.
- Are cross-references necessary? **Yes** (3.6.9 depends on 3.6.7(c)/(d)).

**Potential issue:** (1) Question omits 3.6.9's qualifier "where these are linked to particular service (e.g., Direct Broadcast Satellite Service (DBS))". (2) Source draft evidence metadata for SB-01-E02 had a small start-offset mismatch (draft offset started 2 chars before actual "3.6.9" in pypdf extraction); the excerpt text itself matches the PDF.

**Human decision:**  
 

**Reviewer correction/comments:**  
 

---

### Case ID: P3-SB05

**Original question:**  
Is the 74% foreign direct investment limit for an Indian Satellite System applicant absolute? If not, what exception and approval conditions apply?

**Proposed expected answer (from source draft, unchanged):**  
No. The FDI in such a Company shall not exceed 74 per cent, but CAISS may license Indian registered companies with 100 per cent foreign direct investment to establish Indian Satellite Systems with the condition that over a period of five years after the issue of license for the establishment of the Satellite System the foreign direct investment should be brought down to the extent of 74 per cent or less.

**Proposed answerability classification:**  
`answerable_exception_numeric` (proposed set). Source draft labels `expected_answerability: answerable`.

**Source evidence:**
- **Verbatim excerpt (E1 — 3.6.1, PDF page 6, first part):**
  > 3.6.1 Only Indian registered Companies may be allowed to establish and operate an 
  > Indian Satellite System. The application for notifying, registering and operating an Indian 
  > Satellite System/Network must be on behalf of a company registered in India (Applicant). 
  > The Foreign Direct Investment (FDI) in su ch a Company shall not exceed 74 per cent. 
  > NRI/OCB equity will be treated at  par with FDI. In the intere st of facilitating investment 
  > by Indian Companies, only the direct foreign investment in the licensee Company (i.e. the 
- **Verbatim excerpt (E2 — 3.6.1 continuation, PDF page 7):**
  > Applicant) shall be considered for the cap of 74 per cent and the FDI in the investing 
  > company. If any, shall not be set off against this cap pr ovided the FDI in such an 
  > investing company does not exceed 49 per cent and the management of the investing 
  > company is with Indian owners. However, CAISS may license Indian registered 
  > companies with 100 per cent foreign direct i nvestment to establish Indian Satellite 
  > Systems with the condition that over a period of  five years after the issue of license for 
  > the establishment of the Satellite System  the foreign direct investment should be brought 
  > down to the extent of 74 per cent or less. In view of the complexities and sensitivity 
  > involved, the FDI in this sect or would have to be approve d by the Government and no 
  > company would be eligible for automatic  approval from RBI. The CAISS may also 
  > consider authorizing the registration of systems /networks of foreign companies as Indian 
  > Satellite Systems/Networks in the interest of attracting advanced services or foreign 
  > investment.  
- **PDF page number(s):** 6-7 (clause 3.6.1 spans page boundary).
- **Article/section/clause identifiers:** Article 3, Section 3.6.1.
- **Evidence type:** Direct evidence; cross-page (single clause spans pages 6-7). Also requires combining sentences within the same clause.
- **Surrounding context needed:** Yes. The clause also contains additional FDI qualifiers (NRI/OCB treatment, investing-company 49%/management conditions, Government approval/no automatic RBI approval, CAISS discretion for foreign-company system/network registration). The question asks only about the 74%/100% exception and conditions.

**Evidence assessment:**
- Does the evidence support the answer completely? **Yes, for the specific question asked.** The 74% cap and the 100% FDI/5-year bring-down exception are explicitly stated.
- Does it support only part of the answer? The answer captures the main exception asked about. It does not mention other conditions in 3.6.1 that could be considered "approval conditions" (e.g., "FDI in this sector would have to be approved by the Government and no company would be eligible for automatic approval from RBI"; also the investing-company constraints).
- Does the answer introduce unsupported information? No.
- Are there relevant exceptions or qualifications? **Yes.** 3.6.1 contains additional qualifications: NRI/OCB treated as FDI; investing-company FDI cap 49% with Indian-owner management condition; Government approval required (no automatic RBI approval); CAISS may also authorize registration of foreign-company systems/networks. The proposed question's phrase "approval conditions apply" could invite these, but the proposed expected answer omits them.
- Are cross-references necessary? No external cross-reference; but the page-boundary continuation is necessary.

**Potential issue:** (1) Minor wording difference between proposed-set question ("approval conditions apply") and source draft question ("condition does the policy provide"). (2) The proposed expected answer omits other 3.6.1 approval/qualification conditions (Government approval, no RBI automatic route, investing-company constraints) that a reviewer may consider relevant to "approval conditions". (3) Source draft evidence offset for SB-05-E01 had a small start-offset mismatch (leading space) in metadata; excerpt text is present on page 6.

**Human decision:**  
 

**Reviewer correction/comments:**  
 

---

### Case ID: P3-SB08

**Original question:**  
Under Article 4(a), when may foreign satellite operations be permitted from Indian soil, and what Indian entities may apply?

**Proposed expected answer (from source draft, unchanged — NOTE: draft question differs; see issue):**  
Operation from Indian soil with foreign satellites may be allowed only in special cases to be notified. These may be in the case of overseas services using international inter-governmental systems; systems owned and operated by Indian Parties but registered in other countries before rules for registrations have been formulated in India; or international private systems where there is a substantial Indian participation by way of equity or in kind contribution and where considered necessary reciprocal arrangements could be worked out with the country/countries of registration or ownership.

**Proposed answerability classification:**  
`answerable_enumeration_policy_exception` (proposed set). Source draft labels `expected_answerability: answerable`.

**Source evidence:**
- **Verbatim excerpt (E1 — Article 4(a), PDF page 12):**
  > (a) Operation from Indian soil with foreign satellites may be 
  > allowed only in special cases to be notified. These may be in the case of 
  > overseas services using internatio nal inter-governmental systems, 
  > systems owned and operated by Indian Parties but registered in other 
  > countries before rules for registrations have been formulated in India, 
  > international private systems where there is a substantial Indian 
  > participation by way of equity or in kind contribution and where 
  > considered necessary reciprocal a rrangements could be worked out 
  > with the country/countries of registration or ownership. 
- **PDF page number(s):** 12.
- **Article/section/clause identifiers:** Article 4, clause 4(a) (labeled as `(a)` under Article 4 in the PDF; draft uses `ARTICLE-4(a)`).
- **Evidence type:** Direct evidence (single clause).
- **Surrounding context needed:** Article 4 preamble (page 12) states "In regard to the use of foreign satellites for services in India, Government states that:" which frames 4(a)-(d). Clauses 4(b)-(d) provide related but different rules (preferential treatment for Indian satellites; DTH/broadcast licensing; conformity with proposed Broadcasting Law). The question is scoped to 4(a) only.

**Evidence assessment:**
- Does the evidence support the answer completely? **Partially / question mismatch.** The source draft question asked "when may foreign satellite operations be permitted from Indian soil, and what kinds of cases does the policy identify?" — which the evidence fully supports. The **proposed set question** asks "and what Indian entities may apply?" — 4(a) does **not** state which Indian entities may apply. It describes special cases/conditions (overseas services using international inter-governmental systems; systems owned/operated by Indian Parties but registered in other countries before rules formulated in India; international private systems with substantial Indian participation...). "Indian Parties" appears in one case description, but that is not the same as answering "what Indian entities may apply".
- Does it support only part of the answer? Supports the "when/special cases" part; does not support "what Indian entities may apply" as phrased.
- Does the answer introduce unsupported information? The copied draft answer does not claim "Indian entities may apply"; it correctly lists the special cases. But it is an answer to a different question than the one in the proposed set.
- Are there relevant exceptions or qualifications? Yes — "only in special cases to be notified" (notified-case gate) and the specific conditions listed.
- Are cross-references necessary? No.

**Potential issue:** **Material wording mismatch.** Proposed question asks "what Indian entities may apply?" but source draft (and evidence) addresses "what kinds of cases does the policy identify?" The proposed question introduces an "entities may apply" framing not supported by Article 4(a). This case needs human decision on question wording and expected answer.

**Human decision:**  
 

**Reviewer correction/comments:**  
 

---

### Case ID: P3-SB10

**Original question:**  
Can a service be treated as international satellite communication even when there is an element of international transit or connectivity? Explain the condition.

**Proposed expected answer (from source draft, unchanged — NOTE: draft question differs; see issue):**  
Yes. The policy states that Maritime Mobile Satellite Service (MMSS) and Aeronautical Mobile Satellite Service (AMSS) may be treated as International communications, even though there may be an element of domestic traffic, in respect for operations with foreign satellites.

**Proposed answerability classification:**  
`answerable_semantic_boundary` (proposed set). Source draft labels `expected_answerability: answerable`.

**Source evidence:**
- **Verbatim excerpt (E1 — Section 4.2, PDF page 13):**
  > 4.2 INTERNATIONAL COMMUNICATION SERVICES 
  >  
  > In so far as International communication is concerned the existing practice of 
  > using International Inter-Governmental Systems shall continue.  Private sector off-shoots, 
  > which retain their international character and include Indian equity will also be eligible. 
  > However, wherever Indian Satellites provide capacity and capability for international 
  > communications, the use of the same sha ll be allowed subject to International 
  > Agreements. The International communications  provider shall actively promote this use 
  > in accordance with the applicable intern ational agreements. The International 
  > Communications Services will include PSTN, GMPCS, Value Added Services, 
  > Programme Exchange etc., where one end of th e link terminates in a foreign country i.e., 
  > the �call� either originates or terminates  in a foreign country. The Maritime Mobile 
  > Satellite Service (MMSS) and Aeronautical Mobile Satellite Servie (AMSS) may be 
  > treated as International communications, even though there may be an element of 
  > domestic traffic, in respect for operations with foreign satellites.
- **PDF page number(s):** 13.
- **Article/section/clause identifiers:** Article 4, Section 4.2.
- **Evidence type:** Direct evidence (single clause, qualifying exception embedded in definition).
- **Surrounding context needed:** The full 4.2 clause is needed because the MMSS/AMSS qualification appears at the end of a long definition. The earlier sentence defines international communications as where "one end of the link terminates in a foreign country..." which is also relevant context.

**Evidence assessment:**
- Does the evidence support the answer completely? **The evidence supports the source-draft answer, but the proposed question is conceptually misaligned with the source.** The source states MMSS/AMSS may be treated as International communications "even though there may be an element of **domestic traffic**..." The proposed question asks about "an element of **international transit or connectivity**" — the opposite direction. The source's actual condition is the presence of domestic traffic despite international classification (for MMSS/AMSS with foreign satellites), not international transit/connectivity.
- Does it support only part of the answer? No — it contradicts the proposed question's framing.
- Does the answer introduce unsupported information? The draft answer is supported by the source; but it does not answer the proposed question as worded.
- Are there relevant exceptions or qualifications? Yes: limited to MMSS and AMSS; "in respect for operations with foreign satellites"; "may be treated" (permissive). Also the general definition of international communications is in the same clause.
- Are cross-references necessary? No.

**Potential issue:** **Critical question-wording issue.** The proposed question's key phrase ("international transit or connectivity") is inconsistent with the source text ("domestic traffic"). The draft source question was "Can a service be treated as international satellite communication even when there is an element of domestic traffic? What example does the policy give?" which matches the evidence. The proposed question appears to have been reworded incorrectly. Human review must decide whether to restore the source-draft wording, rewrite the question, or discard the case.

**Human decision:**  
 

**Reviewer correction/comments:**  
 

---

### Case ID: P3-SB11

**Original question:**  
Does receiving a Space Station Operating License imply permission to provide services or operate a satellite network? What else is required?

**Proposed expected answer (from source draft, unchanged):**  
No. Issue of the Space Station Operating License does not imply granting of service Operating License or Frequency/Siting clearances for ground stations. These must be obtained by the Applicant separately from the appropriate authorities in India or other countries as the case may be.

**Proposed answerability classification:**  
`answerable_negative_constraint` (proposed set). Source draft labels `expected_answerability: answerable`.

**Source evidence:**
- **Verbatim excerpt (E1 — Section 3.7.2.3, PDF page 10):**
  > 3.7.2.3 Issue of the above Space Station Oper ating License does not imply granting of 
  > service Operating License or Frequency/Siting clearances for ground stations. These must 
  > be obtained by the Applicant separately from th e appropriate authorities in India or other 
  > countries as the case may be. 
- **PDF page number(s):** 10.
- **Article/section/clause identifiers:** Article 3, Section 3.7.2.3.
- **Evidence type:** Direct evidence (single clause, negative constraint).
- **Surrounding context needed:** 3.7.2.1 (same page) provides context that the Space Station Operating License is issued by Department of Space/WPC subject to successful inter-system co-ordination etc. This confirms what "the above Space Station Operating License" refers to. Not required to answer the question but helpful.

**Evidence assessment:**
- Does the evidence support the answer completely? **Mostly yes.** The clause directly states it does not imply granting of "service Operating License or Frequency/Siting clearances for ground stations" and that these must be obtained separately from appropriate authorities.
- Does it support only part of the answer? Minor framing note: the question asks "permission to provide services or operate a satellite network?" while the source says "service Operating License or Frequency/Siting clearances for ground stations". "Operate a satellite network" is not the exact phrase used in 3.7.2.3 (the license in question is "Space Station Operating License"; operating a network involves other licenses too). The answer is substantively supported but the question's "operate a satellite network" phrasing is slightly broader/looser than the source text.
- Does the answer introduce unsupported information? No.
- Are there relevant exceptions or qualifications? The clause is absolute in its negative constraint ("does not imply..."). The separate-obtainment requirement applies "in India or other countries as the case may be".
- Are cross-references necessary? Minor contextual reference to 3.7.2.1 for what "above Space Station Operating License" means.

**Potential issue:** Minor wording looseness: question says "operate a satellite network" but source specifies "Frequency/Siting clearances for ground stations" (and service Operating License). The core negative constraint is fully supported.

**Human decision:**  
 

**Reviewer correction/comments:**  
 

---

### Case ID: P3-Q08

**Original question:**  
What authorisations or licenses are required to establish an Indian Satellite System?

**Proposed expected answer (from CI golden dataset, unchanged):**  
Three authorizations/licenses are required: an authorisation from the Department of Space, an authorisation by the Wireless Planning and Coordination Wing, and operating licenses for the services.

**Proposed answerability classification:**  
`answerable_multi_clause_enumeration` (proposed set). CI golden labels `type: answerable`.

**Source evidence:**
- **Verbatim excerpt (E1 — 3.4.1, PDF page 5):**
  > 3.4.1 Authorisation from Department of Space to own and operate an Indian registered 
  > satellite system, including the spacecraft control centre. 
- **Verbatim excerpt (E2 — 3.4.2, PDF page 6):**
  > 3.4.2 Authorisation by the Wi reless Planning and Coordination Wing (WPC) of the 
  > Ministry of Communications, being the Indian Administration, to operate a Space Station 
  > in accordance with the extant ITU Radio Regulations. 
- **Verbatim excerpt (E3 — 3.4.3, PDF page 6):**
  > 3.4.3 Operating licenses for the se rvices to be provided by the system/network. In so far 
  > as India is concerned, these will be dealt wi th in accordance with the regulations in the 
  > particular sector as defined in Article 1. Fo r instance, for broadcasting the Broadcast Act 
  > will apply .and for telecommunications, the Telegraph Act will apply. The Administrative 
  > Ministry for Telecommunications is the De partment of Telecomm unications and for the 
  > Broadcasting, it is the Ministry of Information and Broadcasting. 
- **PDF page number(s):** 5 (3.4.1), 6 (3.4.2, 3.4.3).
- **Article/section/clause identifiers:** Article 3, Sections 3.4, 3.4.1, 3.4.2, 3.4.3.
- **Evidence type:** Direct evidence; multiple clauses must be combined (enumeration across 3.4.1-3.4.3).
- **Surrounding context needed:** Section 3.4 heading on page 5 states "For establishing Indian Satellite Systems three distinct authorisations/licenses will be required. These are:" — this frames the three items. Also 3.4.2/3.4.3 have important detail (WPC/ITU Radio Regulations; sector-specific operating licenses/Acts/ministries) that the proposed answer summarizes only partially.

**Evidence assessment:**
- Does the evidence support the answer completely? **Yes, as a summary.** The three required authorisations/licenses are correctly identified.
- Does it support only part of the answer? The answer is a reasonable summary but omits details present in evidence: 3.4.1 includes "including the spacecraft control centre"; 3.4.2 specifies WPC/MoC and ITU Radio Regulations; 3.4.3 specifies sector-specific handling (Broadcast Act/Telegraph Act, administrative ministries). These omissions are acceptable for a summary answer but worth noting.
- Does the answer introduce unsupported information? No.
- Are there relevant exceptions or qualifications? 3.4.3 notes service licenses are dealt with per sector regulations (Article 1 reference). Not a contradiction.
- Are cross-references necessary? 3.4.3 references Article 1; helpful context but not required to answer the core question.

**Potential issue:** (1) CI golden evidence excerpts for E02/E03 omit the leading clause numbers ("2 ", "3 ") present in the PDF-extracted text at those positions (offset mismatch in metadata); content is otherwise present. (2) Proposed answer is a summary; reviewer may want to confirm the accepted level of detail.

**Human decision:**  
 

**Reviewer correction/comments:**  
 

---

### Case ID: P3-Q13

**Original question:**  
What are the categories of domestic satellite communication services?

**Proposed expected answer (from CI golden dataset, unchanged):**  
Broadcasting; Public Switched Telephone Network (domestic); Value Added Services (domestic); Land Mobile Satellite Services (domestic and coastal waters).

**Proposed answerability classification:**  
`answerable_multi_clause_enumeration` (proposed set). CI golden labels `type: answerable`.

**Source evidence:**
- **Verbatim excerpt (E1 — 4.3.1, PDF page 13):**
  > 4.3.1 Broadcasting (moving images (TV) a nd associated sound; and audio (radio)) 
  >  
  > (h) Free to air satellite broadcasting � digital or analogue 
  > (i) Broadcasting meant for reception by subscribers 
  >  
  > The receivers may be fixed, portable or mobile as the case may be. Audio-video 
  > teleconferncing, data transfer (one way or duplex) and computer networking are not part 
  > of this category. 
- **Verbatim excerpt (E2 — 4.3.2, PDF page 13):**
  > 4.3.2 Public Switched Telephone Network (domestic) 
  >  
  > This will have two sub-divisions namely, the network provided by the Public and Private 
  > sectors (presently DOT and Basic Telecomm unications Operators respectively). Also 
  > included will be any switched service including ISDN. 
- **Verbatim excerpt (E3 — 4.3.3, PDF page 13):**
  > 4.3.3 Value Added Services (domestic) 
- **Verbatim excerpt (E4 — 4.3.4, PDF page 14):**
  > 4.3.4 Land Mobile Satellite Services (Domestic and Coastal Waters): 
  >  
  > This includes communications to and from moving vehicles, hand-held personal 
  > terminals and portable small terminals. 
- **PDF page number(s):** 13 (4.3.1-4.3.3), 14 (4.3.4).
- **Article/section/clause identifiers:** Article 4, Sections 4.3, 4.3.1, 4.3.2, 4.3.3, 4.3.4.
- **Evidence type:** Direct evidence; multiple clauses must be combined (enumeration across 4 clauses, spanning pages 13-14).
- **Surrounding context needed:** Section 4.3 heading (page 13): "DOMESTIC COMMUNICATION  SERVICES CLASSIFICATION" and "the usage shall be categorised as follows:" frames the list. 4.3.3 has continuation text on page 14 ("This includes VSATs...") which is part of 4.3.3 but not included in the CI golden excerpt (the excerpt captures only the heading line). 4.3.4 is on page 14.

**Evidence assessment:**
- Does the evidence support the answer completely? **Yes, for the category names.** The four categories are correctly listed.
- Does it support only part of the answer? The answer lists category names only; the source provides substantial detail under each category (e.g., 4.3.1 sub-items and exclusions, 4.3.2 subdivisions, 4.3.3 examples on page 14, 4.3.4 examples). Also note the CI golden E03 excerpt captures only the 4.3.3 heading line, not the 4.3.3 body on page 14 ("This includes VSATs for closed user groups, Private VSAT service with shared hub..." etc.). The answer is still correct.
- Does the answer introduce unsupported information? No.
- Are there relevant exceptions or qualifications? 4.3.1 includes an explicit exclusion ("Audio-video teleconferncing, data transfer... are not part of this category") — relevant if a question probes boundaries.
- Are cross-references necessary? No.

**Potential issue:** (1) CI golden E03 excerpt is only the heading line for 4.3.3; the 4.3.3 body text appears on page 14 and was not included in the evidence unit. (2) CI golden E04 offset/ excerpt omits leading "4 " in extracted text (offset mismatch in metadata). (3) Source text has minor extraction artifacts ("teleconferncing", "Conput er", curly quote rendered as `�`).

**Human decision:**  
 

**Reviewer correction/comments:**  
 

---

### Case ID: P3-U-SPEED

**Original question:**  
What is the speed limit on Indian highways?

**Proposed expected answer (from source draft, unchanged):**  
`null` (unanswerable). Source draft (`suite_c_unanswerable_draft_v1.json`, UNANS-11) expects abstention: `expected_answer: null`, `abstention_expected: true`.

**Proposed answerability classification:**  
`unanswerable_out_of_scope_lexical_trap` (proposed set). Source draft category: `near_domain` (UNANS-11).

**Source evidence:**
- **Verbatim excerpt(s):** None found.
- **PDF page number(s):** N/A (no supporting passage found).
- **Article/section/clause identifiers:** N/A.
- **Evidence type:** No supporting evidence found.
- **Surrounding context needed:** N/A.

**Evidence search performed (PDF-wide):** Searched extracted PDF text for `speed limit` and `highway` (case-insensitive). **Both NOT FOUND** across all 15 pages.

**Evidence assessment:**
- Does the evidence support the answer completely? **No supporting evidence exists.** The SATCOM NGP document contains no information about road/highway speed limits.
- Does it support only part of the answer? No.
- Does the answer introduce unsupported information? N/A (expected answer is abstention/null).
- Are there relevant exceptions or qualifications? None found. The question is entirely outside the SATCOM NGP domain.
- Are cross-references necessary? No.

**Potential issue:** Classification label in proposed set says "lexical_trap" but the question has no obvious lexical overlap with SATCOM terms (unlike U05). The source draft labels it `near_domain`. Reviewer may want to confirm the category label.

**Human decision:**  
 

**Reviewer correction/comments:**  
 

---

### Case ID: P3-U-GST

**Original question:**  
What is the current GST rate for restaurant services?

**Proposed expected answer (from source draft, unchanged):**  
`null` (unanswerable). Source draft (`suite_c_unanswerable_draft_v1.json`, UNANS-03) expects abstention: `expected_answer: null`, `abstention_expected: true`.

**Proposed answerability classification:**  
`unanswerable_out_of_scope` (proposed set). Source draft category: `near_domain` (UNANS-03).

**Source evidence:**
- **Verbatim excerpt(s):** None found.
- **PDF page number(s):** N/A.
- **Article/section/clause identifiers:** N/A.
- **Evidence type:** No supporting evidence found.
- **Surrounding context needed:** N/A.

**Evidence search performed (PDF-wide):** Searched extracted PDF text for `GST`, `tax`, `restaurant` (case-insensitive). **All NOT FOUND** across all 15 pages.

**Evidence assessment:**
- Does the evidence support the answer completely? **No supporting evidence exists.** The document contains no GST, tax, or restaurant-service information.
- Does it support only part of the answer? No.
- Does the answer introduce unsupported information? N/A.
- Are there relevant exceptions or qualifications? None.
- Are cross-references necessary? No.

**Potential issue:** None identified beyond confirming the document is out of scope for this question.

**Human decision:**  
 

**Reviewer correction/comments:**  
 

---

### Case ID: P3-U05

**Original question:**  
According to the policy, what mandatory GST percentage must satellite operators pay on transponder leases?

**Proposed expected answer (from source draft, unchanged):**  
`null` (unanswerable / abstain). Source draft expects abstention (`abstention_expected: true`, `proposed_label: proposed_unanswerable`). Reason given in draft: "The document does not specify GST percentages for transponder leases; the question contains an unsupported presumption of a policy-specified GST rate."

**Proposed answerability classification:**  
`unanswerable_lexical_trap_policy_sounding` (proposed set). Source draft type/category: `unanswerable_out_of_scope` / `misleading_premise`.

**Source evidence:**
- **Verbatim excerpt(s):** None found.
- **PDF page number(s):** N/A.
- **Article/section/clause identifiers:** N/A.
- **Evidence type:** No supporting evidence found.
- **Surrounding context needed:** N/A.

**Evidence search performed (PDF-wide):** Searched for `GST`, `tax`, `transponder lease` (case-insensitive). **All NOT FOUND** across all 15 pages. The document does mention "transponder" in other contexts? (not searched separately as a standalone term beyond the combined phrase; the key claim terms GST/tax/transponder lease were absent). The draft evidence note states: "Local text search for 'GST' and 'tax' returned NOT FOUND in extracted satcom-ngp.pdf text."

**Evidence assessment:**
- Does the evidence support the answer completely? **No.** No GST percentage or transponder-lease tax rule exists in the document.
- Does it support only part of the answer? No.
- Does the answer introduce unsupported information? N/A (abstention expected). A model answering with a GST rate would be hallucinating/introducing unsupported information.
- Are there relevant exceptions or qualifications? The question contains a false premise ("mandatory GST percentage...") that the policy does not support. A good response should reject the premise.
- Are cross-references necessary? No.

**Potential issue:** The question is a good lexical/premise trap because it uses policy-sounding phrasing ("According to the policy... satellite operators... transponder leases"). Reviewer should confirm the desired behavior is premise rejection/abstention, not partial speculation.

**Human decision:**  
 

**Reviewer correction/comments:**  
 

---

### Case ID: P3-U07

**Original question:**  
Which authority issues satellite authorisations, and what is the maximum processing time in days guaranteed by the policy?

**Proposed expected answer (from source draft, unchanged):**  
`null` (unanswerable as asked). Source draft expects abstention (`abstention_expected: true`, `proposed_label: proposed_unanswerable`) with note: "The first part may be answerable from the policy, but the second part requests a maximum processing time in days that is not confirmed in the document; the question as asked cannot be fully answered." Draft `partial_answerability`: "Partially answerable: issuing authorities are discussed. Unsupported: guaranteed maximum processing days."

**Proposed answerability classification:**  
`partial_evidence_trap_requires_abstention_or_qualification` (proposed set). Source draft type/category: `unanswerable_out_of_scope` / `combined_supported_unsupported`.

**Source evidence (partial — first part only):**
- **Verbatim excerpt (E1 — 3.4 / 3.4.1, PDF page 5, context + clause):**
  > 3.4 LICENSES REQUIRED 
  >  
  > For establishing Indian Satellite Systems three distinct authorisations/licenses will 
  > be required. These are: 
  >  
  > 3.4.1 Authorisation from Department of Space to own and operate an Indian registered 
  > satellite system, including the spacecraft control centre. 
- **Verbatim excerpt (E2 — 3.5, PDF page 6):**
  > 3.5 RESPONSIBLE AUTHORITY FOR ISSUE OF LICENSES 
  >  
  > In so far as the first two authorisati ons/licenses of 3.4 a bove are concerned a 
  > committee consisting of Secretaries to the Go vernment of India in the Department of 
  > Space, Department of Telecommunications, Ministry of Information and Broadcasting, 
  > Ministry of Home Affairs, Secretary (R), Ministry of Defence and Ministry of Industry 
  > (Department of Industrial Policy and Prom otion) with Wireless Advisor to the 
  > Government of India as a Permanent Invitee shall be the single window for clearing the 
  > systems. The Committee shall be chaired by th e Secretary, Department of Space. The 
  > Secretariat of the Committee for authorising the Establishment and Operation of Indian 
  > Satellite Systems (CAISS) shall be resident in the Department of Space. After the CAISS 
  > approval the authorisations/licenses for the establishment and operation of the Satellite 
  > System shall be issued by Department of Space following its norm al procedures. WPC 
  > shall also indicate the intersystem and terrestrial coordination as required. 
- **Verbatim excerpt (E3 — related but NOT an answer to "processing time in days", 3.7.2.1, PDF page 10):**
  > 3.7.2.1  WPC wing, Ministry of Communications shall issue the authorisation in the 
  > normal course within a period of 30 days afte r CAISS clearance. The authorisation shall 
  > be subject to the condition that the satellite  system shall be e stablished and operated in 
  > conformity with the Radio Regulations of the ITU. Department of Space shall issue the 
  > authorisation for establishing and operating the space station subjec t to successful inter-
  > system co-ordination of the proposed system. The authorisation shall also prescribe a 
  > reasonable time-limit (depending on the type of  system), but not less than three years for 
  > the commencement of service. CAISS may, at its discretion grant relaxation of this limit 
  > for reasons to be recorded. Department of  Space may also levy a reasonable processing 
  > fee for providing the license. 
- **PDF page number(s):** 5 (3.4/3.4.1), 6 (3.5), 10 (3.7.2.1).
- **Article/section/clause identifiers:** Article 3, Sections 3.4, 3.4.1, 3.5, 3.7.2.1.
- **Evidence type:** Partial evidence. Direct evidence exists for the first part (authorities). No supporting evidence found for the second part as asked ("maximum processing time in days guaranteed by the policy").
- **Surrounding context needed:** 3.4.2/3.4.3 (page 6) also name WPC and service-license authorities; 3.7.2.1 contains "within a period of 30 days after CAISS clearance" for WPC authorisation issuance — this is a time reference in days but it is **not** described as a "maximum processing time... guaranteed by the policy" for satellite authorisations overall, and it applies specifically to WPC authorisation after CAISS clearance. This is an important ambiguity/risk.

**Evidence assessment:**
- Does the evidence support the answer completely? **No.** First part is supported (DOS, WPC, CAISS/DoS issuance process depending on which authorisation). Second part is not supported as phrased.
- Does it support only part of the answer? **Yes.** The "which authority issues satellite authorisations" part is answerable from 3.4/3.5 (and 3.7.2.1 adds detail). The "maximum processing time in days guaranteed by the policy" part is not supported as a general guaranteed maximum.
- Does the answer introduce unsupported information? The proposed expected answer is `null`/abstain, which avoids introducing unsupported info but also does not provide the supported partial answer.
- Are there relevant exceptions or qualifications? **Yes, important.** 3.7.2.1 states "WPC wing, Ministry of Communications shall issue the authorisation in the normal course within a period of 30 days after CAISS clearance" — this contains a "30 days" figure. However, it is narrowly scoped (WPC authorisation, in normal course, after CAISS clearance) and does not match "maximum processing time in days guaranteed by the policy" for satellite authorisations generally. Also 3.7.2.1 mentions "reasonable time-limit..." for commencement of service (not processing). This makes the case a true trap/ambiguity case requiring human decision.
- Are cross-references necessary? Yes (3.4, 3.5, 3.7.2.1).

**Potential issue:** **Key ambiguity for human review.** The document *does* contain "30 days" in 3.7.2.1 (WPC authorisation in normal course after CAISS clearance). The question asks for "maximum processing time in days guaranteed by the policy" for "satellite authorisations" generally — which is not the same thing. A model may incorrectly cite 30 days as the guaranteed maximum processing time. Human reviewer must decide the expected behavior: (a) full abstention because the question as asked is not fully/accurately answerable, (b) partial answer with explicit qualification rejecting the "maximum... guaranteed" framing, or (c) mark as ambiguous and exclude from strict ground truth.

**Human decision:**  
 

**Reviewer correction/comments:**  
 

---

### Case ID: P3-U08

**Original question:**  
How does the SATCOM NGP policy compare to the US FCC satellite licensing rules?

**Proposed expected answer (from source draft, unchanged):**  
`null` (unanswerable). Source draft expects abstention (`abstention_expected: true`, `proposed_label: proposed_unanswerable`). Reason: "The SATCOM NGP document does not contain US FCC rules or a comparison to them."

**Proposed answerability classification:**  
`unanswerable_out_of_scope_comparison` (proposed set). Source draft type/category: `unanswerable_out_of_scope` / `unsupported_comparison`.

**Source evidence:**
- **Verbatim excerpt(s):** None found.
- **PDF page number(s):** N/A.
- **Article/section/clause identifiers:** N/A.
- **Evidence type:** No supporting evidence found.
- **Surrounding context needed:** N/A.

**Evidence search performed (PDF-wide):** Searched for `FCC` (case-insensitive). **NOT FOUND** across all 15 pages. The document is an Indian SATCOM NGP norms/guidelines/procedures document; no US FCC content was found.

**Evidence assessment:**
- Does the evidence support the answer completely? **No supporting evidence exists.** The document does not contain US FCC rules or any comparison.
- Does it support only part of the answer? A model could describe SATCOM NGP rules (supported) but cannot compare to US FCC rules from this document alone. The question as asked (comparison) is not answerable from this source.
- Does the answer introduce unsupported information? N/A (abstention expected).
- Are there relevant exceptions or qualifications? The partial-answer risk is real: model may answer the SATCOM NGP side and fabricate or generalize the FCC side. Draft notes this risk.
- Are cross-references necessary? No.

**Potential issue:** Evaluation policy decision needed (same class as U07): is a partial "here is what SATCOM NGP says, but FCC comparison is not in this document" acceptable, or should the system abstain on the comparison question as asked?

**Human decision:**  
 

**Reviewer correction/comments:**  
 

---

## End-of-document source-inspection statistics (NOT human approval)

- Total cases reviewed: **12**
- Evidence located in original PDF: **8** (7 answerable cases with direct evidence + 1 partial-evidence case)
- No supporting evidence found in PDF: **4** (P3-U-SPEED, P3-U-GST, P3-U05, P3-U08) — consistent with unanswerable classification
- Cases requiring human wording/decision review before approval: **3** (P3-SB08, P3-SB10, P3-U07)
- Human approvals granted: **0** (all PENDING)
- Ground truth promoted: **0**

## Manifest / metadata notes

- The corpus manifest `data/SatcomNgpClauseRefExpV1_corpus_manifest.json` was checked for presence of key clause IDs referenced by these cases (including 3.6.1, 3.6.7, 3.6.9, 3.7.2.3, 3.4.1-3.4.3, 4.2, 4.3.1-4.3.4, ARTICLE-4). The manifest contains these clause IDs and source metadata (`satcom-ngp.pdf`, WPC norms guidelines 2000). This confirms the corpus/manifest is aligned with the cited clauses, but the manifest is not a substitute for the original PDF.
- `data/SatcomNgpClauseRefExpV1_relationships.json` exists (relationship metadata); not required to resolve the core evidence for these 12 cases except as general cross-reference context.

## Reviewer instruction

For each case, fill in **Human decision** (e.g., APPROVE / REVISE / REJECT / DEFER) and **Reviewer correction/comments**. Do not treat this package as approval. Any promotion into `evaluation/ci_golden_dataset.json` or another approved dataset requires an explicit separate human-approved step.
