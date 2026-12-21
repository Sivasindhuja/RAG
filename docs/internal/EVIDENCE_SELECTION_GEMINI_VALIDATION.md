# Evidence Selection Gemini Validation (Focused)

## Scope
- Validation-only run after evidence-selection fixes in `src/rag_core/pipeline.py`.
- Questions: EXP001-Q04, EXP001-Q10, EXP001-Q12 (exactly 3).
- No source/prompt/threshold/retrieval/expansion/guard/dataset/corpus/Weaviate changes.

## Runtime config (from captured snapshot)
- `timestamp_utc`: `20261207T080343Z`
- `runtime_override`: `RAG_ALLOW_GEMINI=true,RAG_DEFAULT_GENERATION_MODE=gemini (process env only; no source changes)`
- `retriever_backend`: `weaviate`
- `weaviate_collection`: `SatcomNgpClauseRefExpV1`
- `weaviate_search_mode`: `dense`
- `weaviate_alpha`: `0.75`
- `top_k`: `5`
- `gemini_model`: `gemini-flash-lite-latest`
- `gemini_temperature`: `0.0`
- `gemini_max_output_tokens`: `1024`
- `default_generation_mode`: `extractive`
- `allow_gemini`: `True`
- `enable_context_expansion`: `True`
- `sufficiency_threshold`: `0.5`
- `weaviate_embedding_model`: `Snowflake/snowflake-arctic-embed-l-v2.0`
- `expansion_max_hops`: `1`
- `expansion_max_extra_chunks`: `8`
- `sibling_score_ratio`: `0.5`

Config matches previous 35Q run on key fields (collection=`SatcomNgpClauseRefExpV1`, dense, alpha=0.75, top_k=5, model=`gemini-flash-lite-latest`, temp=0.0, max_output_tokens=1024, expansion enabled, sufficiency_threshold=0.5). Runtime override applied via process env only (same as previous run).

## Call count / errors
- Gemini calls: **3**
- Gemini call errors: **0**
- Bounded transient retries: none needed (0 errors).

## EXP001-Q04

**Question:** What are the broad classifications of INSAT user sectors?

### Before (35Q run)
- Abstained: `False` guard=`False`
- Answer: The user sectors can be broadly classified as user sectors. [1]
- Citations: `[('satcom-ngp::ARTICLE-2::2.4.1::off4734', '2.4.1')]`
- Retrieved: `['satcom-ngp::ARTICLE-2::2.2::part_1::off2846', 'satcom-ngp::ARTICLE-2::2.2::part_0::off1932', 'satcom-ngp::ARTICLE-2::2.4.1::off4734', 'satcom-ngp::ARTICLE-2::2.4.2::off4941', 'satcom-ngp::ARTICLE-2::2.3.1::off4230']`
- Assembled: `['satcom-ngp::ARTICLE-2::2.2::part_1::off2846', 'satcom-ngp::ARTICLE-2::2.2::part_0::off1932', 'satcom-ngp::ARTICLE-2::2.4.1::off4734', 'satcom-ngp::ARTICLE-2::2.4.2::off4941', 'satcom-ngp::ARTICLE-2::2.3.1::off4230', 'satcom-ngp::ARTICLE-2::2.3::off4197', 'satcom-ngp::ARTICLE-2::2.1::off1526', 'satcom-ngp::ARTICLE-2::2.4::off4699', 'satcom-ngp::ARTICLE-2::2.5::off5396', 'satcom-ngp::ARTICLE-2::2.6::off7302', 'satcom-ngp::ARTICLE-2::2.7::off9378', 'satcom-ngp::ARTICLE-2::2.3.2::off4506']`

### After (focused run)
- Status: `answered` abstained=`False`
- Answer: The user sectors can be broadly classified as Telecommunications, Broadcasting, Education and developmental communications, and Security Communications for Defence Ministry/Services. [1]
- Gemini-proposed source IDs (claims): `[[1]]`
- App-resolved citations: `[('[1]', 'satcom-ngp::ARTICLE-2::2.4.1::off4734', '2.4.1', '2.4.1 The user sectors can be broadly classified as:')]`
- Citation validation: `{'app_resolved': True, 'invalid_source_ids': [], 'uncited_claims': 0, 'errors': []}`

### Retrieved (rank, chunk_id, distance)
- 1. `satcom-ngp::ARTICLE-2::2.2::part_1::off2846` distance=`0.3765096068382263`
- 2. `satcom-ngp::ARTICLE-2::2.2::part_0::off1932` distance=`0.4270280599594116`
- 3. `satcom-ngp::ARTICLE-2::2.4.1::off4734` distance=`0.43342530727386475`
- 4. `satcom-ngp::ARTICLE-2::2.4.2::off4941` distance=`0.4843529462814331`
- 5. `satcom-ngp::ARTICLE-2::2.3.1::off4230` distance=`0.5018572807312012`

### Expansion added
- enabled=`True` expanded_count=`7` max_extra=`8`
- `satcom-ngp::ARTICLE-2::2.3::off4197` reason=`previous_next` source=`satcom-ngp::ARTICLE-2::2.2::part_1::off2846`
- `satcom-ngp::ARTICLE-2::2.1::off1526` reason=`sibling` source=`satcom-ngp::ARTICLE-2::2.2::part_1::off2846`
- `satcom-ngp::ARTICLE-2::2.4::off4699` reason=`sibling` source=`satcom-ngp::ARTICLE-2::2.2::part_1::off2846`
- `satcom-ngp::ARTICLE-2::2.5::off5396` reason=`sibling` source=`satcom-ngp::ARTICLE-2::2.2::part_1::off2846`
- `satcom-ngp::ARTICLE-2::2.6::off7302` reason=`sibling` source=`satcom-ngp::ARTICLE-2::2.2::part_1::off2846`
- `satcom-ngp::ARTICLE-2::2.7::off9378` reason=`sibling` source=`satcom-ngp::ARTICLE-2::2.2::part_1::off2846`
- `satcom-ngp::ARTICLE-2::2.3.2::off4506` reason=`previous_next` source=`satcom-ngp::ARTICLE-2::2.3.1::off4230`

### Assembled before selection
- `satcom-ngp::ARTICLE-2::2.2::part_1::off2846`
- `satcom-ngp::ARTICLE-2::2.2::part_0::off1932`
- `satcom-ngp::ARTICLE-2::2.4.1::off4734`
- `satcom-ngp::ARTICLE-2::2.4.2::off4941`
- `satcom-ngp::ARTICLE-2::2.3.1::off4230`
- `satcom-ngp::ARTICLE-2::2.3::off4197`
- `satcom-ngp::ARTICLE-2::2.1::off1526`
- `satcom-ngp::ARTICLE-2::2.4::off4699`
- `satcom-ngp::ARTICLE-2::2.5::off5396`
- `satcom-ngp::ARTICLE-2::2.6::off7302`
- `satcom-ngp::ARTICLE-2::2.7::off9378`
- `satcom-ngp::ARTICLE-2::2.3.2::off4506`

### Final selected evidence (IDs + complete text as passed to Gemini)
- `satcom-ngp::ARTICLE-2::2.4.1::off4734` (prompt evidence id 1)
```text
2.4.1 The user sectors can be broadly classified as: 
 
(a) Telecommunications 
(b) Broadcasting 
(c) Education and developmental communications 
(d) Security Communications for Defence Ministry/Services
```
- `satcom-ngp::ARTICLE-2::2.4.2::off4941` (prompt evidence id 2)
```text
The financial arra ngements for INSAT system also may be different in the 
case of these sectors.
```
- `satcom-ngp::ARTICLE-2::2.3.1::off4230` (prompt evidence id 3)
```text
2.3.1 As a baseline making the INSAT capacity  available to the Commercial Sector 
should be based on sound business lines, i.e.., this activity should be on a ‘for profit’ 
basis and at the same time consistent with the Government policies in the concerned user 
sectors.
```

### Exact evidence context supplied to Gemini
```text
You are a careful policy analyst for the ISRO SATCOM NGP document.
Prompt version: grounded_json_v1

Task: answer the question using ONLY the evidence items below. Do not use outside knowledge, general world knowledge, or assumptions about policy not stated in the evidence.

Return valid JSON only with exactly this shape:
{"sentences": [{"text": "...", "sources": [1]}]}

Rules:
- Use only evidence IDs from 1 to 3. Do not invent IDs.
- Every sentence must be a factual claim supported by the cited evidence ID(s). Cite every evidence ID that supports the sentence.
- Do not include page numbers, section numbers, clause labels, chunk IDs, or source metadata in your text.
- Do not include background, interpretation, or facts not explicitly present in the cited evidence.
- Do not repeat claims. Use at most 3 sentences.
- If the evidence is insufficient or does not answer the question, return {"sentences": []}.
- Preserve the policy meaning; do not paraphrase into a different claim.

Evidence:
[1] 2.4.1 The user sectors can be broadly classified as: 
 
(a) Telecommunications 
(b) Broadcasting 
(c) Education and developmental communications 
(d) Security Communications for Defence Ministry/Services
[2] The financial arra ngements for INSAT system also may be different in the 
case of these sectors.
[3] 2.3.1 As a baseline making the INSAT capacity  available to the Commercial Sector 
should be based on sound business lines, i.e.., this activity should be on a ‘for profit’ 
basis and at the same time consistent with the Government policies in the concerned user 
sectors.

Question: What are the broad classifications of INSAT user sectors?

```

### Manual assessment
- **Correctness:** Correct. Lists all four user sectors matching 2.4.1.
- **Completeness:** Complete for the question (a)-(d) all present: Telecommunications; Broadcasting; Education and developmental communications; Security Communications for Defence Ministry/Services.
- **Addresses question:** Yes.
- **Unsupported statements:** None observed.
- **Citation relevance:** `[1]` resolves to `2.4.1` (correct). Gemini cited source [1] only; app resolved correctly.
- **Required evidence reached Gemini:** Yes. Selected statement 1 contains full 2.4.1 intro + all four items.
- **Verdict:** **Validated**.

## EXP001-Q10

**Question:** What is the procedure when multiple applicants request the same orbit-spectrum in new or unplanned bands?

### Before (35Q run)
- Abstained: `False` guard=`False`
- Answer: (a) for new orbit-spectrum as per requirements 
(b) in the unplanned bands 
(c) in the planned bands as per the ITU established Plans 
(d) for the allotted orbital slot s as per ITU established Plans 
(e) at frequency bands and orbita l slots for which India has set up 
coordination process already in anticipation of requirements 
 7 [1] 3.6.10 For 3.6.7(e) above, INSAT Coordination Committee (ICC), through its Secretariat 
resident in DOS, shall announce its intention to make the orbit spectrum available for 
non-governmental applicants and invite ap plications giving a fixed closing date. [2] In this case a service operating license is not adequate and 
the Licensee shall apply for th e satellite operating license a nd appropriate orbit spectrum 
license as well following the procedure for establishment and operation of Indian Satellite 
System. [3]
- Citations: `[('satcom-ngp::ARTICLE-3::3.6.7::off17315', '3.6.7'), ('satcom-ngp::ARTICLE-3::3.6.10::off18994', '3.6.10'), ('satcom-ngp::ARTICLE-3::3.6.9::off18525', '3.6.9')]`
- Retrieved: `['satcom-ngp::ARTICLE-3::3.6.7::off17315', 'satcom-ngp::ARTICLE-3::3.6.10::off18994', 'satcom-ngp::ARTICLE-3::3.7.1.6::off21662', 'satcom-ngp::ARTICLE-3::3.6.8::off17796', 'satcom-ngp::ARTICLE-4::4.4.4::off34494']`
- Assembled: `['satcom-ngp::ARTICLE-3::3.6.7::off17315', 'satcom-ngp::ARTICLE-3::3.6.10::off18994', 'satcom-ngp::ARTICLE-3::3.7.1.6::off21662', 'satcom-ngp::ARTICLE-3::3.6.8::off17796', 'satcom-ngp::ARTICLE-4::4.4.4::off34494', 'satcom-ngp::ARTICLE-3::3.6.6::off17190', 'satcom-ngp::ARTICLE-3::3.6.1::part_0::off14391', 'satcom-ngp::ARTICLE-3::3.6.1::part_1::off15577', 'satcom-ngp::ARTICLE-3::3.6.2::off15983', 'satcom-ngp::ARTICLE-3::3.6.3::off16262', 'satcom-ngp::ARTICLE-3::3.6.4::off16429', 'satcom-ngp::ARTICLE-3::3.6.5::off16813', 'satcom-ngp::ARTICLE-3::3.6.9::off18525']`

### After (focused run)
- Status: `answered` abstained=`False`
- Answer: In case two or more non-governmental systems ask for the same orbit spectrum, the Administration shall hold discussions with the Applicants and try to fulfill all the requirements. [2]
- Gemini-proposed source IDs (claims): `[[3]]`
- App-resolved citations: `[('[2]', 'satcom-ngp::ARTICLE-3::3.6.8::off17796', '3.6.8', '3.6.8 For 3.6.7(a) and 3.6.7(b) other conditions being fulfilled, authorisation and')]`
- Citation validation: `{'app_resolved': True, 'invalid_source_ids': [], 'uncited_claims': 0, 'errors': []}`

### Retrieved (rank, chunk_id, distance)
- 1. `satcom-ngp::ARTICLE-3::3.6.7::off17315` distance=`0.4316927194595337`
- 2. `satcom-ngp::ARTICLE-3::3.6.10::off18994` distance=`0.5057151317596436`
- 3. `satcom-ngp::ARTICLE-3::3.7.1.6::off21662` distance=`0.5360576510429382`
- 4. `satcom-ngp::ARTICLE-3::3.6.8::off17796` distance=`0.5372855067253113`
- 5. `satcom-ngp::ARTICLE-4::4.4.4::off34494` distance=`0.5630607008934021`

### Expansion added
- enabled=`True` expanded_count=`8` max_extra=`8`
- `satcom-ngp::ARTICLE-3::3.6.6::off17190` reason=`previous_next` source=`satcom-ngp::ARTICLE-3::3.6.7::off17315`
- `satcom-ngp::ARTICLE-3::3.6.1::part_0::off14391` reason=`sibling` source=`satcom-ngp::ARTICLE-3::3.6.7::off17315`
- `satcom-ngp::ARTICLE-3::3.6.1::part_1::off15577` reason=`sibling` source=`satcom-ngp::ARTICLE-3::3.6.7::off17315`
- `satcom-ngp::ARTICLE-3::3.6.2::off15983` reason=`sibling` source=`satcom-ngp::ARTICLE-3::3.6.7::off17315`
- `satcom-ngp::ARTICLE-3::3.6.3::off16262` reason=`sibling` source=`satcom-ngp::ARTICLE-3::3.6.7::off17315`
- `satcom-ngp::ARTICLE-3::3.6.4::off16429` reason=`sibling` source=`satcom-ngp::ARTICLE-3::3.6.7::off17315`
- `satcom-ngp::ARTICLE-3::3.6.5::off16813` reason=`sibling` source=`satcom-ngp::ARTICLE-3::3.6.7::off17315`
- `satcom-ngp::ARTICLE-3::3.6.9::off18525` reason=`sibling` source=`satcom-ngp::ARTICLE-3::3.6.7::off17315`

### Assembled before selection
- `satcom-ngp::ARTICLE-3::3.6.7::off17315`
- `satcom-ngp::ARTICLE-3::3.6.10::off18994`
- `satcom-ngp::ARTICLE-3::3.7.1.6::off21662`
- `satcom-ngp::ARTICLE-3::3.6.8::off17796`
- `satcom-ngp::ARTICLE-4::4.4.4::off34494`
- `satcom-ngp::ARTICLE-3::3.6.6::off17190`
- `satcom-ngp::ARTICLE-3::3.6.1::part_0::off14391`
- `satcom-ngp::ARTICLE-3::3.6.1::part_1::off15577`
- `satcom-ngp::ARTICLE-3::3.6.2::off15983`
- `satcom-ngp::ARTICLE-3::3.6.3::off16262`
- `satcom-ngp::ARTICLE-3::3.6.4::off16429`
- `satcom-ngp::ARTICLE-3::3.6.5::off16813`
- `satcom-ngp::ARTICLE-3::3.6.9::off18525`

### Final selected evidence (IDs + complete text as passed to Gemini)
- `satcom-ngp::ARTICLE-3::3.6.7::off17315` (prompt evidence id 1)
```text
(a) for new orbit-spectrum as per requirements 
(b) in the unplanned bands 
(c) in the planned bands as per the ITU established Plans 
(d) for the allotted orbital slot s as per ITU established Plans 
(e) at frequency bands and orbita l slots for which India has set up 
coordination process already in anticipation of requirements 
 7
```
- `satcom-ngp::ARTICLE-3::3.6.8::off17796` (prompt evidence id 2)
```text
3.6.8 For 3.6.7(a) and 3.6.7(b) other conditions  being fulfilled, authorisation and 
notification/co-ordination/registration shall be done on a first come first served basis.
```
- `satcom-ngp::ARTICLE-3::3.6.8::off17796` (prompt evidence id 3)
```text
In case two or more 
non-governmental systems ask for the same or bit spectrum the Administration shall hold 
discussions with the Applicants and try to fulfill all the requirements.
```

### Exact evidence context supplied to Gemini
```text
You are a careful policy analyst for the ISRO SATCOM NGP document.
Prompt version: grounded_json_v1

Task: answer the question using ONLY the evidence items below. Do not use outside knowledge, general world knowledge, or assumptions about policy not stated in the evidence.

Return valid JSON only with exactly this shape:
{"sentences": [{"text": "...", "sources": [1]}]}

Rules:
- Use only evidence IDs from 1 to 3. Do not invent IDs.
- Every sentence must be a factual claim supported by the cited evidence ID(s). Cite every evidence ID that supports the sentence.
- Do not include page numbers, section numbers, clause labels, chunk IDs, or source metadata in your text.
- Do not include background, interpretation, or facts not explicitly present in the cited evidence.
- Do not repeat claims. Use at most 3 sentences.
- If the evidence is insufficient or does not answer the question, return {"sentences": []}.
- Preserve the policy meaning; do not paraphrase into a different claim.

Evidence:
[1] (a) for new orbit-spectrum as per requirements 
(b) in the unplanned bands 
(c) in the planned bands as per the ITU established Plans 
(d) for the allotted orbital slot s as per ITU established Plans 
(e) at frequency bands and orbita l slots for which India has set up 
coordination process already in anticipation of requirements 
 7
[2] 3.6.8 For 3.6.7(a) and 3.6.7(b) other conditions  being fulfilled, authorisation and 
notification/co-ordination/registration shall be done on a first come first served basis.
[3] In case two or more 
non-governmental systems ask for the same or bit spectrum the Administration shall hold 
discussions with the Applicants and try to fulfill all the requirements.

Question: What is the procedure when multiple applicants request the same orbit-spectrum in new or unplanned bands?

```

### Manual assessment
- **Correctness:** Partially correct but incomplete/misleading as a procedure answer. It states only the discussion step when applicants conflict for same orbit spectrum.
- **Completeness:** Missing key required procedure elements from 3.6.8: (1) for 3.6.7(a)/(b) other conditions fulfilled, authorisation/notification/co-ordination/registration shall be done on first-come-first-served basis; (2) in case of conflict Government owned system shall have priority; (4) if no solution possible, Administration may file common API and take decision at AP S4 filing stage (Appendix 3 ITU RR) or later depending on coordination progress.
- **Addresses question:** Only partially. Question asks for procedure when multiple applicants request same orbit-spectrum in new or unplanned bands; answer gives one sub-step (discussion) but omits FCFS basis and fallback decision mechanism.
- **Unsupported statements:** No fabricated facts, but omission is material.
- **Citation relevance:** Citation resolves to 3.6.8 (relevant chunk) but supports only the cited sentence, not the full procedure asked for.
- **Effect of including 3.6.7 alongside 3.6.8:** 3.6.7 was included in selected context but Gemini did not use it; no unsupported content caused by 3.6.7 inclusion. The main issue is selection incompleteness: only 2 of 4 3.6.8 sentences were selected (sentence 2 priority and sentence 4 API fallback missing).
- **Required evidence reached Gemini:** Partially. 3.6.8 chunk reached Gemini, but only sentences 1 and 3 of 3.6.8 were selected; sentence 4 (API/AP S4 fallback) and sentence 2 (Govt priority) did not reach Gemini.
- **Verdict:** **Partially validated** (selection fix surfaced 3.6.8; answer still incomplete because selection did not include full 3.6.8 procedure and Gemini used only one sub-step).

## EXP001-Q12

**Question:** How are international satellite communication services defined?

### Before (35Q run)
- Abstained: `False` guard=`False`
- Answer: “Indian Satellites” shall be defined as  the satellites which are part of a 
satellite network or system which are informed, Co-ordinated, Registered and 
Notified by the Indian Administration following the International 
Telecommunications Union (ITU) Radio Regu lations (RR) and for the actions of 
which Government of India shall be intern ationally responsible. [1]
- Citations: `[('satcom-ngp::ARTICLE-3::3.2::off10800', '3.2')]`
- Retrieved: `['satcom-ngp::ARTICLE-4::4.2::part_0::off30381', 'satcom-ngp::ARTICLE-4::4.2::part_1::off31255', 'satcom-ngp::ARTICLE-4::4.1::off30178', 'satcom-ngp::ARTICLE-3::3.2::off10800', 'satcom-ngp::ARTICLE-2::2.2::part_0::off1932']`
- Assembled: `['satcom-ngp::ARTICLE-4::4.2::part_0::off30381', 'satcom-ngp::ARTICLE-4::4.2::part_1::off31255', 'satcom-ngp::ARTICLE-4::4.1::off30178', 'satcom-ngp::ARTICLE-3::3.2::off10800', 'satcom-ngp::ARTICLE-2::2.2::part_0::off1932', 'satcom-ngp::ARTICLE-2::2.2::part_1::off2846', 'satcom-ngp::ARTICLE-4::4.3::off31512', 'satcom-ngp::ARTICLE-4::4.4::off32975', 'satcom-ngp::ARTICLE-4::BODY::part_1::off29715', 'satcom-ngp::ARTICLE-3::3.1::off10312', 'satcom-ngp::ARTICLE-3::3.3::off11290', 'satcom-ngp::ARTICLE-3::3.4::off11661', 'satcom-ngp::ARTICLE-3::3.5::part_0::off13089']`

### After (focused run)
- Status: `answered` abstained=`False`
- Answer: The existing practice of using International Inter-Governmental Systems shall continue in so far as International communication is concerned. [1]
- Gemini-proposed source IDs (claims): `[[1]]`
- App-resolved citations: `[('[1]', 'satcom-ngp::ARTICLE-4::4.2::part_0::off30381', '4.2', '4.2 INTERNATIONAL COMMUNICATION SERVICES')]`
- Citation validation: `{'app_resolved': True, 'invalid_source_ids': [], 'uncited_claims': 0, 'errors': []}`

### Retrieved (rank, chunk_id, distance)
- 1. `satcom-ngp::ARTICLE-4::4.2::part_0::off30381` distance=`0.3794599771499634`
- 2. `satcom-ngp::ARTICLE-4::4.2::part_1::off31255` distance=`0.3876764178276062`
- 3. `satcom-ngp::ARTICLE-4::4.1::off30178` distance=`0.4105581045150757`
- 4. `satcom-ngp::ARTICLE-3::3.2::off10800` distance=`0.48190736770629883`
- 5. `satcom-ngp::ARTICLE-2::2.2::part_0::off1932` distance=`0.486289918422699`

### Expansion added
- enabled=`True` expanded_count=`8` max_extra=`8`
- `satcom-ngp::ARTICLE-2::2.2::part_1::off2846` reason=`explicit_cross_reference` source=`satcom-ngp::ARTICLE-2::2.2::part_0::off1932`
- `satcom-ngp::ARTICLE-4::4.3::off31512` reason=`sibling` source=`satcom-ngp::ARTICLE-4::4.2::part_0::off30381`
- `satcom-ngp::ARTICLE-4::4.4::off32975` reason=`sibling` source=`satcom-ngp::ARTICLE-4::4.2::part_0::off30381`
- `satcom-ngp::ARTICLE-4::BODY::part_1::off29715` reason=`previous_next` source=`satcom-ngp::ARTICLE-4::4.1::off30178`
- `satcom-ngp::ARTICLE-3::3.1::off10312` reason=`previous_next` source=`satcom-ngp::ARTICLE-3::3.2::off10800`
- `satcom-ngp::ARTICLE-3::3.3::off11290` reason=`previous_next` source=`satcom-ngp::ARTICLE-3::3.2::off10800`
- `satcom-ngp::ARTICLE-3::3.4::off11661` reason=`sibling` source=`satcom-ngp::ARTICLE-3::3.2::off10800`
- `satcom-ngp::ARTICLE-3::3.5::part_0::off13089` reason=`sibling` source=`satcom-ngp::ARTICLE-3::3.2::off10800`

### Assembled before selection
- `satcom-ngp::ARTICLE-4::4.2::part_0::off30381`
- `satcom-ngp::ARTICLE-4::4.2::part_1::off31255`
- `satcom-ngp::ARTICLE-4::4.1::off30178`
- `satcom-ngp::ARTICLE-3::3.2::off10800`
- `satcom-ngp::ARTICLE-2::2.2::part_0::off1932`
- `satcom-ngp::ARTICLE-2::2.2::part_1::off2846`
- `satcom-ngp::ARTICLE-4::4.3::off31512`
- `satcom-ngp::ARTICLE-4::4.4::off32975`
- `satcom-ngp::ARTICLE-4::BODY::part_1::off29715`
- `satcom-ngp::ARTICLE-3::3.1::off10312`
- `satcom-ngp::ARTICLE-3::3.3::off11290`
- `satcom-ngp::ARTICLE-3::3.4::off11661`
- `satcom-ngp::ARTICLE-3::3.5::part_0::off13089`

### Final selected evidence (IDs + complete text as passed to Gemini)
- `satcom-ngp::ARTICLE-4::4.2::part_0::off30381` (prompt evidence id 1)
```text
In so far as International communication is concerned the existing practice of 
using International Inter-Governmental Systems shall continue.
```
- `satcom-ngp::ARTICLE-4::4.1::off30178` (prompt evidence id 2)
```text
The Satellite Communication Services could be broadly classified as
```
- `satcom-ngp::ARTICLE-3::3.2::off10800` (prompt evidence id 3)
```text
“Indian Satellites” shall be defined as  the satellites which are part of a 
satellite network or system which are informed, Co-ordinated, Registered and 
Notified by the Indian Administration following the International 
Telecommunications Union (ITU) Radio Regu lations (RR) and for the actions of 
which Government of India shall be intern ationally responsible.
```

### Exact evidence context supplied to Gemini
```text
You are a careful policy analyst for the ISRO SATCOM NGP document.
Prompt version: grounded_json_v1

Task: answer the question using ONLY the evidence items below. Do not use outside knowledge, general world knowledge, or assumptions about policy not stated in the evidence.

Return valid JSON only with exactly this shape:
{"sentences": [{"text": "...", "sources": [1]}]}

Rules:
- Use only evidence IDs from 1 to 3. Do not invent IDs.
- Every sentence must be a factual claim supported by the cited evidence ID(s). Cite every evidence ID that supports the sentence.
- Do not include page numbers, section numbers, clause labels, chunk IDs, or source metadata in your text.
- Do not include background, interpretation, or facts not explicitly present in the cited evidence.
- Do not repeat claims. Use at most 3 sentences.
- If the evidence is insufficient or does not answer the question, return {"sentences": []}.
- Preserve the policy meaning; do not paraphrase into a different claim.

Evidence:
[1] In so far as International communication is concerned the existing practice of 
using International Inter-Governmental Systems shall continue.
[2] The Satellite Communication Services could be broadly classified as
[3] “Indian Satellites” shall be defined as  the satellites which are part of a 
satellite network or system which are informed, Co-ordinated, Registered and 
Notified by the Indian Administration following the International 
Telecommunications Union (ITU) Radio Regu lations (RR) and for the actions of 
which Government of India shall be intern ationally responsible.

Question: How are international satellite communication services defined?

```

### Manual assessment
- **Correctness:** Narrowly grounded to 4.2 first sentence but not a good/complete definition answer. It omits most defining/descriptive content of 4.2.
- **Completeness:** Missing 4.2 elements: private sector off-shoots retaining international character and including Indian equity eligible; where Indian satellites provide capacity/capability for international communications use allowed subject to International Agreements; provider shall actively promote use per applicable international agreements; services include PSTN, GMPCS, Value Added Services, Programme Exchange etc. where one end terminates in foreign country. Also 4.2 part_1 (MMSS/AMSS treated as international communications even if element of domestic traffic, for operations with foreign satellites) was retrieved but not selected.
- **Addresses question:** Weakly. Repeats practice statement but does not clearly answer how international satellite communication services are defined/described in 4.2.
- **Unsupported statements:** None fabricated.
- **Citation relevance:** `[1]` resolves to 4.2 (correct clause) — better than previous 3.2. But citation supports only the partial answer.
- **Required evidence reached Gemini:** Partially. 4.2 part_0 reached Gemini and was selected first (fix validated vs 3.2). 4.2 part_1 did not reach selected context. Even within part_0, Gemini used only the first sentence.
- **Verdict:** **Partially validated** (selection now prefers relevant 4.2 over unrelated 3.2; generation still incomplete for the definition question).

## Overall
- EXP001-Q04: **Validated**.
- EXP001-Q10: **Partially validated**.
- EXP001-Q12: **Partially validated**.
- No code/prompt/config/data changes made. No Weaviate mutations. No full 35Q rerun.

## Artifacts
- `evaluation/results/focused_gemini_q04_q10_q12_20261207T080343Z/config_snapshot.json`
- `evaluation/results/focused_gemini_q04_q10_q12_20261207T080343Z/results.json`
- `evaluation/results/focused_gemini_q04_q10_q12_20261207T080343Z/summary.json`
- `docs/EVIDENCE_SELECTION_GEMINI_VALIDATION.md` (this report)