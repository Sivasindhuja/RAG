# Semantic Boundary Audit — SatcomNgpClauseRefExpV1

**Date:** 2026-12-07  
**Scope:** Read-only semantic boundary audit of all 107 manifest chunks against extracted PDF text (`data/satcom-ngp.pdf`).  
**Method:** Inspected every chunk start/end plus surrounding PDF context (before/after) using source-offset mapping; verified flagged cases against extracted PDF text. No chunking/manifest/Weaviate/app changes.

## Overall verdict

**PARTIAL PASS (with confirmed critical semantic-boundary risks).** All 107 chunks are present and text/offsets match the PDF. Most clause chunks are semantically coherent. However, there are **2 critical** answer-unit splits where an intro clause is separated from its enumerated child clauses (3.4, 4.3), plus **7 moderate** boundary findings (list splits and mid-word/mid-sentence continuations). Existing graph/expansion can compensate for some parent-child cases only when expansion is executed and IDs align.

## Inspection coverage

- Total chunks reviewed: **107/107** (all accounted for).
- Inputs inspected: `data/satcom-ngp.pdf`, `data/SatcomNgpClauseRefExpV1_corpus_manifest.json`, `data/SatcomNgpClauseRefExpV1_relationships.json`, `docs/CHUNK_INTEGRITY_AUDIT.md`.
- Live Weaviate parity was previously verified read-only (107/107 match).

## Findings (verified)

| Severity | Chunk ID | Section | Pages | Boundary | Problem | PDF/context evidence | Graph/expansion compensation | Recommendation |
|---|---|---|---|---|---|---|---|---|
| Critical | `satcom-ngp::ARTICLE-3::3.4::off11661` | 3.4 | 5-5 | end | Intro states "three distinct authorisations/licenses will be required. These are:" but contains none of 3.4.1-3.4.3 bodies. | PDF shows 3.4.1/3.4.2/3.4.3 immediately follow (offs 11800/12338/12565). Children exist as separate chunks. | Graph has parent_child 3.4->3.4.1/2/3 (verified). Service expansion can fetch children if graph/IDs match; manifest fallback added in code. Live Weaviate has no clause-level parent_id. | Keep structure only with guaranteed expansion+selection of child list items on list-intro cues; add regression for 3.4. |
| Critical | `satcom-ngp::ARTICLE-4::4.3::off31512` | 4.3 | 13-13 | end | Intro states "usage shall be categorised as follows:" but contains none of 4.3.1-4.3.4 categories. | PDF has 4.3.1-4.3.4 immediately after intro (offs 31777/32168/32452/32783). | Graph has parent_child 4.3->4.3.1-4. Same compensation caveat. | Same as 3.4; add regression for 4.3. |
| Moderate | `satcom-ngp::ARTICLE-2::2.2::part_2::off2968` | 2.2 | 2-2 | end | List intro "... are:" separated from items (a)-(g) in part_3. | part_2 ends "specific norms... are:"; part_3 starts "(a) The formation of Prasar Bharati...". | Adjacent same-section part_3; previous_next/sibling may help but not guaranteed. | Merge or ensure sibling-next inclusion for list-intro chunks. |
| Moderate | `satcom-ngp::ARTICLE-4::BODY::part_0::off28343` | None (ART-4 BODY) | 12-12 | end | Policy list split between (b) and (c). | part_0 ends with item (b) preferential treatment; part_1 starts at "(c) Satellite broadcasting...". | Adjacent BODY parts may be retrieved separately. | Prefer boundary at list end or include adjacency. |
| Moderate | `satcom-ngp::ARTICLE-2::2.2::part_1::off1968` | 2.2 | 1-2 | end/start | Mid-word split: "Uni" / "ts," (Several Pub lic Sector Units). | PDF context shows continuation across boundary. | Adjacent part_2 may be fetched, but broken token harms matching. | Rechunk at sentence/word boundary. |
| Moderate | `satcom-ngp::ARTICLE-3::3.5::part_1::off13140` | 3.5 | 6-6 | end/start | Mid-word split: "coo" / "rdination" (terrestrial coordination). | Continuation forms "coordination". | part_2 adjacent. | Rechunk at word boundary. |
| Moderate | `satcom-ngp::ARTICLE-3::3.6.1::part_0::off14391` | 3.6.1 | 6-7 | end/start | Mid-word split: "per" / "iod" (period of five years). | Continuation forms "period". | part_1 adjacent. | Rechunk at word boundary. |
| Moderate | `satcom-ngp::ARTICLE-3::3.7.2.1::part_0::off22004` | 3.7.2.1 | 9-10 | end/start | Mid-word split: "au" / "thorisation". | Continuation forms "authorisation". | part_1 adjacent. | Rechunk at word boundary. |
| Moderate | `satcom-ngp::ARTICLE-4::4.2::part_1::off30425` | 4.2 | 13-13 | end/start | Mid-sentence split: "an" / "element of domestic traffic...". | Sentence continues across part boundary. | part_2 adjacent. | Rechunk at sentence boundary. |

## Summary counts

- Critical findings: **2** (3.4 intro separated from 3.4.1-3.4.3; 4.3 intro separated from 4.3.1-4.3.4)
- Moderate findings: **7** (mid-word/mid-sentence continuation splits and list-continuation splits identified by boundary inspection)
- Acceptable/no semantic-boundary finding: **98**
- Total chunks accounted for: **107**

## Per-chunk accounting (all 107)

| # | Chunk ID | Section | Pages | Status | Severity | Note |
|---:|---|---|---|---|---|---|
| 0 | `satcom-ngp::PREAMBLE::BODY::off2` | None | 1-1 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 1 | `satcom-ngp::ARTICLE-1::BODY::part_0::off177` | None | 1-1 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 2 | `satcom-ngp::ARTICLE-1::BODY::part_1::off340` | None | 1-1 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 3 | `satcom-ngp::ARTICLE-1::BODY::part_2::off1340` | None | 1-1 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 4 | `satcom-ngp::ARTICLE-2::BODY::off1417` | None | 1-1 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 5 | `satcom-ngp::ARTICLE-2::2.1::off1526` | 2.1 | 1-1 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 6 | `satcom-ngp::ARTICLE-2::2.2::part_0::off1932` | 2.2 | 1-1 | Acceptable | - | Heading-only/short title chunk; body in adjacent related chunk(s). |
| 7 | `satcom-ngp::ARTICLE-2::2.2::part_1::off1968` | 2.2 | 1-2 | Finding | Moderate | Mid-word boundary: ends 'Uni' continues 'ts,' in next chunk (extraction/page-wrap split). |
| 8 | `satcom-ngp::ARTICLE-2::2.2::part_2::off2968` | 2.2 | 2-2 | Finding | Moderate | List intro separated from (a)-(g) items in adjacent part_3. |
| 9 | `satcom-ngp::ARTICLE-2::2.2::part_3::off3317` | 2.2 | 2-2 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 10 | `satcom-ngp::ARTICLE-2::2.3::off4197` | 2.3 | 2-2 | Acceptable | - | Heading-only/short title chunk; body in adjacent related chunk(s). |
| 11 | `satcom-ngp::ARTICLE-2::2.3.1::off4230` | 2.3.1 | 2-2 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 12 | `satcom-ngp::ARTICLE-2::2.3.2::off4506` | 2.3.2 | 2-2 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 13 | `satcom-ngp::ARTICLE-2::2.4::off4699` | 2.4 | 3-3 | Acceptable | - | Heading-only/short title chunk; body in adjacent related chunk(s). |
| 14 | `satcom-ngp::ARTICLE-2::2.4.1::off4734` | 2.4.1 | 3-3 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 15 | `satcom-ngp::ARTICLE-2::2.4.2::off4941` | 2.4.2 | 3-3 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 16 | `satcom-ngp::ARTICLE-2::2.5::off5396` | 2.5 | 3-3 | Acceptable | - | Heading-only/short title chunk; body in adjacent related chunk(s). |
| 17 | `satcom-ngp::ARTICLE-2::2.5.1::off5432` | 2.5.1 | 3-3 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 18 | `satcom-ngp::ARTICLE-2::2.5.2::off5837` | 2.5.2 | 3-3 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 19 | `satcom-ngp::ARTICLE-2::2.5.3::off6050` | 2.5.3 | 3-3 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 20 | `satcom-ngp::ARTICLE-2::2.5.4::off6256` | 2.5.4 | 3-3 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 21 | `satcom-ngp::ARTICLE-2::2.5.5::off6433` | 2.5.5 | 3-3 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 22 | `satcom-ngp::ARTICLE-2::2.5.6::off6647` | 2.5.6 | 3-3 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 23 | `satcom-ngp::ARTICLE-2::2.5.7::off6865` | 2.5.7 | 4-4 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 24 | `satcom-ngp::ARTICLE-2::2.5.8::off7059` | 2.5.8 | 4-4 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 25 | `satcom-ngp::ARTICLE-2::2.6::off7302` | 2.6 | 4-4 | Acceptable | - | Heading-only/short title chunk; body in adjacent related chunk(s). |
| 26 | `satcom-ngp::ARTICLE-2::2.6.1::off7349` | 2.6.1 | 4-4 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 27 | `satcom-ngp::ARTICLE-2::2.6.2::off7673` | 2.6.2 | 4-4 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 28 | `satcom-ngp::ARTICLE-2::2.6.3::off8502` | 2.6.3 | 4-4 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 29 | `satcom-ngp::ARTICLE-2::2.6.4::off8612` | 2.6.4 | 4-4 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 30 | `satcom-ngp::ARTICLE-2::2.6.5::off8918` | 2.6.5 | 4-4 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 31 | `satcom-ngp::ARTICLE-2::2.7::off9378` | 2.7 | 4-5 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 32 | `satcom-ngp::ARTICLE-3::BODY::off10197` | None | 5-5 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 33 | `satcom-ngp::ARTICLE-3::3.1::off10312` | 3.1 | 5-5 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 34 | `satcom-ngp::ARTICLE-3::3.2::off10800` | 3.2 | 5-5 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 35 | `satcom-ngp::ARTICLE-3::3.3::off11290` | 3.3 | 5-5 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 36 | `satcom-ngp::ARTICLE-3::3.4::off11661` | 3.4 | 5-5 | Finding | Critical | List intro separated from child clauses 3.4.1-3.4.3 (actual authorisations). |
| 37 | `satcom-ngp::ARTICLE-3::3.4.1::off11800` | 3.4.1 | 5-6 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 38 | `satcom-ngp::ARTICLE-3::3.4.2::off12338` | 3.4.2 | 6-6 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 39 | `satcom-ngp::ARTICLE-3::3.4.3::off12565` | 3.4.3 | 6-6 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 40 | `satcom-ngp::ARTICLE-3::3.5::part_0::off13089` | 3.5 | 6-6 | Acceptable | - | Heading-only/short title chunk; body in adjacent related chunk(s). |
| 41 | `satcom-ngp::ARTICLE-3::3.5::part_1::off13140` | 3.5 | 6-6 | Finding | Moderate | Mid-word boundary: ends 'coo' continues 'rdination' in next chunk (extraction/page-wrap split). |
| 42 | `satcom-ngp::ARTICLE-3::3.5::part_2::off14140` | 3.5 | 6-6 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 43 | `satcom-ngp::ARTICLE-3::3.6::off14168` | 3.6 | 6-6 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 44 | `satcom-ngp::ARTICLE-3::3.6.1::part_0::off14391` | 3.6.1 | 6-7 | Finding | Moderate | Mid-word boundary: ends 'per' continues 'iod' in next chunk (extraction/page-wrap split). |
| 45 | `satcom-ngp::ARTICLE-3::3.6.1::part_1::off15391` | 3.6.1 | 7-7 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 46 | `satcom-ngp::ARTICLE-3::3.6.2::off15983` | 3.6.2 | 7-7 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 47 | `satcom-ngp::ARTICLE-3::3.6.3::off16262` | 3.6.3 | 7-7 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 48 | `satcom-ngp::ARTICLE-3::3.6.4::off16429` | 3.6.4 | 7-7 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 49 | `satcom-ngp::ARTICLE-3::3.6.5::off16813` | 3.6.5 | 7-7 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 50 | `satcom-ngp::ARTICLE-3::3.6.6::off17190` | 3.6.6 | 7-7 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 51 | `satcom-ngp::ARTICLE-3::3.6.7::off17315` | 3.6.7 | 7-7 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 52 | `satcom-ngp::ARTICLE-3::3.6.8::off17796` | 3.6.8 | 8-8 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 53 | `satcom-ngp::ARTICLE-3::3.6.9::off18525` | 3.6.9 | 8-8 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 54 | `satcom-ngp::ARTICLE-3::3.6.10::off18994` | 3.6.10 | 8-8 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 55 | `satcom-ngp::ARTICLE-3::3.6.11::off19346` | 3.6.11 | 8-8 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 56 | `satcom-ngp::ARTICLE-3::3.6.12::off19644` | 3.6.12 | 8-8 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 57 | `satcom-ngp::ARTICLE-3::3.6.13::off19942` | 3.6.13 | 8-8 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 58 | `satcom-ngp::ARTICLE-3::3.7::off20187` | 3.7 | 8-8 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 59 | `satcom-ngp::ARTICLE-3::3.7.1::off20403` | 3.7.1 | 9-9 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 60 | `satcom-ngp::ARTICLE-3::3.7.1.2::off20955` | 3.7.1.2 | 9-9 | Acceptable | - | Heading-only/short title chunk; body in adjacent related chunk(s). |
| 61 | `satcom-ngp::ARTICLE-3::3.7.1.3::off21018` | 3.7.1.3 | 9-9 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 62 | `satcom-ngp::ARTICLE-3::3.7.1.4::off21232` | 3.7.1.4 | 9-9 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 63 | `satcom-ngp::ARTICLE-3::3.7.1.5::off21326` | 3.7.1.5 | 9-9 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 64 | `satcom-ngp::ARTICLE-3::3.7.1.6::off21662` | 3.7.1.6 | 9-9 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 65 | `satcom-ngp::ARTICLE-3::3.7.2::off21964` | 3.7.2 | 9-9 | Acceptable | - | Heading-only/short title chunk; body in adjacent related chunk(s). |
| 66 | `satcom-ngp::ARTICLE-3::3.7.2.1::part_0::off22004` | 3.7.2.1 | 9-10 | Finding | Moderate | Mid-word boundary: ends 'au' continues 'thorisation' in next chunk (extraction/page-wrap split). |
| 67 | `satcom-ngp::ARTICLE-3::3.7.2.1::part_1::off23004` | 3.7.2.1 | 10-10 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 68 | `satcom-ngp::ARTICLE-3::3.7.2.2::off23345` | 3.7.2.2 | 10-10 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 69 | `satcom-ngp::ARTICLE-3::3.7.2.3::off23487` | 3.7.2.3 | 10-10 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 70 | `satcom-ngp::ARTICLE-3::3.7.2.4::off23791` | 3.7.2.4 | 10-10 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 71 | `satcom-ngp::ARTICLE-3::3.7.2.5::off24035` | 3.7.2.5 | 10-10 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 72 | `satcom-ngp::ARTICLE-3::3.7.2.6::off24458` | 3.7.2.6 | 10-10 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 73 | `satcom-ngp::ARTICLE-3::3.7.3::off24702` | 3.7.3 | 10-10 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 74 | `satcom-ngp::ARTICLE-3::3.7.3.1::off24795` | 3.7.3.1 | 10-10 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 75 | `satcom-ngp::ARTICLE-3::3.7.3.2::off25006` | 3.7.3.2 | 10-10 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 76 | `satcom-ngp::ARTICLE-3::3.7.3.3::off25700` | 3.7.3.3 | 11-11 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 77 | `satcom-ngp::ARTICLE-3::3.7.3.4::off25799` | 3.7.3.4 | 11-11 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 78 | `satcom-ngp::ARTICLE-3::3.7.3.5::off25914` | 3.7.3.5 | 11-11 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 79 | `satcom-ngp::ARTICLE-3::3.7.4::off26027` | 3.7.4 | 11-11 | Acceptable | - | Heading-only/short title chunk; body in adjacent related chunk(s). |
| 80 | `satcom-ngp::ARTICLE-3::3.7.4.1::off26077` | 3.7.4.1 | 11-11 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 81 | `satcom-ngp::ARTICLE-3::3.7.4.2::off26546` | 3.7.4.2 | 11-11 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 82 | `satcom-ngp::ARTICLE-3::3.7.4.3::off26806` | 3.7.4.3 | 11-11 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 83 | `satcom-ngp::ARTICLE-3::3.7.4.4::off26933` | 3.7.4.4 | 11-11 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 84 | `satcom-ngp::ARTICLE-3::3.7.4.5::off27075` | 3.7.4.5 | 11-11 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 85 | `satcom-ngp::ARTICLE-3::3.7.4.6::off27243` | 3.7.4.6 | 11-11 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 86 | `satcom-ngp::ARTICLE-3::3.7.4.7::off27452` | 3.7.4.7 | 11-11 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 87 | `satcom-ngp::ARTICLE-3::3.7.4.8::off27845` | 3.7.4.8 | 11-11 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 88 | `satcom-ngp::ARTICLE-3::3.7.5::off28001` | 3.7.5 | 12-12 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 89 | `satcom-ngp::ARTICLE-4::BODY::part_0::off28343` | None | 12-12 | Finding | Moderate | Ends at item (b) of a list; item (c)/(d) continue in part_1 (list split across chunks). |
| 90 | `satcom-ngp::ARTICLE-4::BODY::part_1::off29325` | None | 12-12 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 91 | `satcom-ngp::ARTICLE-4::4.1::off30178` | 4.1 | 13-13 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 92 | `satcom-ngp::ARTICLE-4::4.2::part_0::off30381` | 4.2 | 13-13 | Acceptable | - | Heading-only/short title chunk; body in adjacent related chunk(s). |
| 93 | `satcom-ngp::ARTICLE-4::4.2::part_1::off30425` | 4.2 | 13-13 | Finding | Moderate | Mid-sentence continuation: ends 'an' continues 'element of domestic traffic...' in next chunk. |
| 94 | `satcom-ngp::ARTICLE-4::4.2::part_2::off31425` | 4.2 | 13-13 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 95 | `satcom-ngp::ARTICLE-4::4.3::off31512` | 4.3 | 13-13 | Finding | Critical | List intro separated from child clauses 4.3.1-4.3.4 (actual categories). |
| 96 | `satcom-ngp::ARTICLE-4::4.3.1::off31777` | 4.3.1 | 13-13 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 97 | `satcom-ngp::ARTICLE-4::4.3.2::off32168` | 4.3.2 | 13-13 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 98 | `satcom-ngp::ARTICLE-4::4.3.3::off32452` | 4.3.3 | 13-14 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 99 | `satcom-ngp::ARTICLE-4::4.3.4::off32783` | 4.3.4 | 14-14 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 100 | `satcom-ngp::ARTICLE-4::4.4::off32975` | 4.4 | 14-14 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 101 | `satcom-ngp::ARTICLE-4::4.4.1::off33424` | 4.4.1 | 14-14 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 102 | `satcom-ngp::ARTICLE-4::4.4.2::off33695` | 4.4.2 | 14-14 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 103 | `satcom-ngp::ARTICLE-4::4.4.3::off33947` | 4.4.3 | 14-14 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 104 | `satcom-ngp::ARTICLE-4::4.4.4::off34494` | 4.4.4 | 14-14 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 105 | `satcom-ngp::ARTICLE-4::4.4.5::off34880` | 4.4.5 | 14-15 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |
| 106 | `satcom-ngp::ARTICLE-4::4.4.6::off35192` | 4.4.6 | 15-15 | Acceptable | - | Boundary preserves complete clause/heading/body unit or is an intentional structural split with adjacent context. |

## Limitations

- Audit used extracted PDF text and source-offset comparisons (no visual PDF layout rendering). Table cell layout/graphics cannot be fully confirmed visually; no table-structure corruption was detected in extracted text, but visual fidelity is **not fully verified**.
- PDF extraction contains spacing artifacts (e.g., "Co mmunications", "Signa tory") present in source extraction; treated as extraction-quality issues, not chunk-boundary semantic splits, unless they caused boundary loss.
- "Graph/expansion compensation" is based on repo-verified graph/service code; live production runtime behavior was not traced.
- No chunking/manifest/Weaviate/app code/tests/config changes were made.