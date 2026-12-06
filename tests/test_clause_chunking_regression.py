import json
from pathlib import Path

import pytest

from src.rag_core.chunker import StructureAwareChunker, audit_source_coverage
from src.rag_core.document import extract_source_document

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data" / "satcom-ngp.pdf"
GT = ROOT / "tests/fixtures/exp001/exp001_ground_truth.json"


def _doc():
    return extract_source_document(PDF)


def _chunks(max_chars=None):
    return StructureAwareChunker(max_chars=max_chars).chunk(_doc())


def _by_clause(chunks, clause_id):
    return [c for c in chunks if c.clause_id == clause_id or c.section == clause_id]


def _reconstruct(clause_chunks):
    parts = sorted(clause_chunks, key=lambda c: c.start_offset)
    return "".join(c.text for c in parts), parts[0].start_offset, parts[-1].end_offset


# A. A complete clause shorter than 1,000 characters remains one chunk.
def test_short_clause_remains_single_chunk():
    chunks = _chunks()
    short = [c for c in chunks if c.section and len(c.text) < 1000]
    assert short
    # pick one that is not continuation
    c = next(x for x in short if x.continuation_count == 1)
    same = _by_clause(chunks, c.section)
    assert len(same) == 1


# B. A complete clause longer than 1,000 characters remains one chunk when logically atomic.
def test_long_atomic_clause_not_hard_split_by_default():
    chunks = _chunks()  # no semantic max
    long_single = [c for c in chunks if c.section and len(c.text) > 1000 and c.continuation_count == 1]
    # There should be at least some long clauses in this document; if not, the test is still valid by checking none are char-split.
    for c in long_single:
        assert c.split_reason in (None, "no_safe_boundary_keep_whole")
        assert c.text == _doc().text[c.start_offset:c.end_offset]


# C. Long clause with multiple independent paragraphs split only at safe boundaries when splitting necessary.
def test_long_clause_splits_only_at_safe_boundaries_when_needed():
    text = (
        "ARTICLE-9: TEST\n\n"
        "9.1 Introductory provision.\n\n"
        "First independent paragraph with enough content to be meaningful. " + ("Alpha " * 60) + "\n\n"
        "Second independent paragraph with enough content to be meaningful. " + ("Beta " * 60) + "\n\n"
        "Third independent paragraph with enough content to be meaningful. " + ("Gamma " * 60)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=250).chunk(doc)
    clause_chunks = [c for c in chunks if c.section == "9.1"]
    assert len(clause_chunks) >= 2
    for c in clause_chunks:
        # no arbitrary mid-sentence char split: text must be exact slice
        assert doc.text[c.start_offset:c.end_offset] == c.text
        assert c.text.strip()


# D. Long enumerated list preserves introduction, item identities, complete items.
def test_enumerated_list_preserved():
    text = (
        "ARTICLE-9: TEST\n\n"
        "9.2 The following items apply:\n\n"
        "(a) First item " + ("detail " * 40) + "\n\n"
        "(b) Second item " + ("detail " * 40) + "\n\n"
        "(c) Third item " + ("detail " * 40)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=300).chunk(doc)
    clause_chunks = [c for c in chunks if c.section == "9.2"]
    combined = "".join(c.text for c in sorted(clause_chunks, key=lambda x: x.start_offset))
    assert "The following items apply:" in combined
    assert "(a) First item" in combined
    assert "(b) Second item" in combined
    assert "(c) Third item" in combined
    # intro should not be separated as a dangling chunk without context in a bad way; at minimum preserved
    for c in clause_chunks:
        assert doc.text[c.start_offset:c.end_offset] == c.text


# E. Conditions/exceptions/qualifications not separated from governing provision.
def test_condition_not_separated():
    text = (
        "ARTICLE-9: TEST\n\n"
        "9.3 A license may be granted.\n\n"
        "Provided that the applicant complies with all conditions. " + ("condition " * 40)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=120).chunk(doc)
    clause_chunks = [c for c in chunks if c.section == "9.3"]
    # if split, condition must stay with governing provision or be in a safe boundary; our heuristic should avoid splitting after colon/condition stub
    combined = " ".join(c.text for c in clause_chunks)
    assert "license may be granted" in combined
    assert "Provided that" in combined


# F. Single paragraph longer than 1000 chars never hard-split at arbitrary char position.
def test_single_long_paragraph_not_char_split():
    long_para = "This is a single paragraph sentence. " * 80  # > 1000 chars, no paragraph breaks
    text = "ARTICLE-9: TEST\n\n9.4 " + long_para
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=200).chunk(doc)
    clause_chunks = [c for c in chunks if c.section == "9.4"]
    # should remain one chunk because no safe paragraph boundary exists
    assert len(clause_chunks) == 1
    assert clause_chunks[0].split_reason == "no_safe_boundary_keep_whole"
    assert doc.text[clause_chunks[0].start_offset:clause_chunks[0].end_offset] == clause_chunks[0].text


# G. Reconstructing split parts produces exact original clause text.
def test_split_parts_reconstruct_exactly():
    text = (
        "ARTICLE-9: TEST\n\n"
        "9.5 " + ("Paragraph one. " * 30) + "\n\n" + ("Paragraph two. " * 30) + "\n\n" + ("Paragraph three. " * 30)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=200).chunk(doc)
    clause_chunks = sorted([c for c in chunks if c.section == "9.5"], key=lambda c: c.start_offset)
    assert len(clause_chunks) >= 2
    reconstructed = "".join(doc.text[c.start_offset:c.end_offset] for c in clause_chunks)
    # original clause span from first start to last end should match reconstructed
    original = doc.text[clause_chunks[0].start_offset:clause_chunks[-1].end_offset]
    assert reconstructed == original


# H. Continuation metadata links every part in order.
def test_continuation_metadata_ordered():
    text = (
        "ARTICLE-9: TEST\n\n"
        "9.6 " + ("Para A. " * 30) + "\n\n" + ("Para B. " * 30) + "\n\n" + ("Para C. " * 30)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=150).chunk(doc)
    clause_chunks = sorted([c for c in chunks if c.section == "9.6"], key=lambda c: c.start_offset)
    assert len(clause_chunks) >= 2
    assert [c.continuation_index for c in clause_chunks] == list(range(len(clause_chunks)))
    assert all(c.continuation_count == len(clause_chunks) for c in clause_chunks)
    for i in range(len(clause_chunks)-1):
        assert clause_chunks[i].next_chunk_id == clause_chunks[i+1].chunk_id


# I. Parent-child relationships match actual document hierarchy.
def test_parent_child_hierarchy_real_pdf():
    chunks = _chunks()
    c341 = next(c for c in chunks if c.section == "3.4.1")
    assert c341.article_id == "ARTICLE-3"
    assert c341.parent_clause_id in (None, "3.4", "ARTICLE-3") or str(c341.parent_clause_id).startswith("3")


# J. Cross-reference relationships preserve original reference text and unresolved/ambiguous status.
def test_cross_references_preserve_original_and_status():
    chunks = _chunks()
    with_refs = [c for c in chunks if c.references]
    assert with_refs
    for c in with_refs:
        for r in c.references:
            assert r.get("original_reference")
            assert r.get("resolution_status") in {"resolved","unresolved","ambiguous"}
    # known case from analysis
    unresolved = [r for c in chunks for r in c.references if r.get("resolution_status") == "unresolved"]
    assert any(r.get("original_reference") == "4.5.3" for r in unresolved)


# K. Heading ancestry and original clause IDs survive splitting.
def test_heading_ancestry_survives_splitting():
    text = (
        "ARTICLE-9: TEST TITLE\n\n"
        "9.7 A clause heading\n\n" + ("Para 1. " * 40) + "\n\n" + ("Para 2. " * 40)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=120).chunk(doc)
    clause_chunks = [c for c in chunks if c.section == "9.7"]
    assert len(clause_chunks) >= 2
    for c in clause_chunks:
        assert c.clause_id == "9.7"
        assert c.article_id == "ARTICLE-9"
        assert c.heading_ancestry


# L. Source offsets and page numbers remain correct.
def test_offsets_and_pages_correct_after_split():
    doc = _doc()
    chunks = StructureAwareChunker(max_chars=300).chunk(doc)
    audit = audit_source_coverage(doc, chunks, max_chars=300, allow_overlap=False)
    assert audit["fidelity_errors"] == []
    assert audit["page_mapping_errors"] == []


# SATCOM regression cases
def test_q08_clause_3_4_children_preserved():
    chunks = _chunks()
    for cid in ["3.4.1", "3.4.2", "3.4.3"]:
        cc = _by_clause(chunks, cid)
        assert cc, cid
        combined = " ".join(c.text for c in sorted(cc, key=lambda x: x.start_offset))
        assert cid in combined


def test_q13_section_4_3_categories_preserved():
    chunks = _chunks()
    for cid in ["4.3.1", "4.3.2", "4.3.3", "4.3.4"]:
        cc = _by_clause(chunks, cid)
        assert cc, cid
        combined = " ".join(c.text for c in sorted(cc, key=lambda x: x.start_offset))
        assert cid in combined


def test_q12_clause_4_2_definition_retained():
    chunks = _chunks()
    cc = _by_clause(chunks, "4.2")
    assert cc
    combined = " ".join(c.text for c in sorted(cc, key=lambda x: x.start_offset))
    assert "4.2" in combined
    assert "International communication" in combined


def test_q10_clause_3_6_8_reference_metadata_intact():
    chunks = _chunks()
    cc = _by_clause(chunks, "3.6.8")
    assert cc
    combined = " ".join(c.text for c in sorted(cc, key=lambda x: x.start_offset))
    assert "3.6.7(a)" in combined or "3.6.7" in combined
    refs = [r for c in cc for r in c.references]
    originals = [r.get("original_reference","") for r in refs]
    assert any("3.6.7" in o for o in originals)


# --- A. Canonical clause representation ---
def test_canonical_clause_representation_and_reconstruction():
    doc = _doc()
    result = StructureAwareChunker(max_chars=300).chunk(doc)
    assert hasattr(result, 'canonical_clauses')
    assert hasattr(result, 'retrieval_chunks')
    # one canonical record per logical clause
    canon_ids = [c.canonical_id for c in result.canonical_clauses]
    assert len(canon_ids) == len(set(canon_ids))
    # retrieval parts link to canonical
    for c in result.retrieval_chunks:
        assert c.canonical_record_id
        assert c.canonical_clause_text_hash
        assert c.canonical_start_offset is not None and c.canonical_end_offset is not None
    # exact reconstruction from retrieval parts including separators
    for cc in result.canonical_clauses:
        parts = [r for r in result.retrieval_chunks if r.canonical_record_id == cc.canonical_id]
        parts = sorted(parts, key=lambda x: x.start_offset)
        assert parts
        reconstructed = "".join(doc.text[p.start_offset:p.end_offset] for p in parts)
        assert reconstructed == cc.text
        assert cc.text == doc.text[cc.start_offset:cc.end_offset]
        assert [p.chunk_id for p in parts] == cc.retrieval_chunk_ids
        assert cc.part_count == len(parts)


# --- B. Safe splitting priority / negative cases ---
def test_no_split_before_list_intro_from_items():
    text = (
        "ARTICLE-9: TEST\n\n"
        "9.10 The following items apply:\n\n"
        "(a) " + ("first item detail " * 30) + "\n\n"
        "(b) " + ("second item detail " * 30)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=180).chunk(doc)
    clause = [c for c in chunks if c.section=="9.10"]
    combined = "".join(doc.text[c.start_offset:c.end_offset] for c in sorted(clause, key=lambda x:x.start_offset))
    assert combined == doc.text[clause[0].start_offset:clause[-1].end_offset]
    # if split happened, no part should start at (a) while previous part ended exactly at intro without including intro? easier: ensure intro appears with list in same reconstructed canonical
    canon = [cc for cc in chunks.canonical_clauses if cc.section=="9.10"][0]
    assert "The following items apply:" in canon.text
    assert "(a)" in canon.text


def test_condition_not_split_from_governing_provision_negative():
    text = (
        "ARTICLE-9: TEST\n\n"
        "9.11 A licence shall be granted\n\n"
        "provided that the applicant meets all requirements. " + ("detail " * 40)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=120).chunk(doc)
    clause = [c for c in chunks if c.section=="9.11"]
    # should not split so that "provided that" becomes a separate part without governing sentence
    for c in clause:
        t=c.text.lstrip().lower()
        if t.startswith("provided that"):
            # if it's a continuation part, that's bad; but our heuristic should prevent boundary before it
            assert c.continuation_index == 0


def test_nested_subclause_boundary_preferred():
    text = (
        "ARTICLE-9: TEST\n\n"
        "9.12 Parent clause text. " + ("parent " * 20) + "\n\n"
        "9.12.1 First nested subclause. " + ("child1 " * 20) + "\n\n"
        "9.12.2 Second nested subclause. " + ("child2 " * 20)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    # This will be parsed as headings by the chunker? 9.12 is clause, 9.12.1/9.12.2 are also clause headings
    chunks = StructureAwareChunker(max_chars=5000).chunk(doc)
    assert any(c.section=="9.12" for c in chunks)
    assert any(c.section=="9.12.1" for c in chunks)
    assert any(c.section=="9.12.2" for c in chunks)


# --- C. Relationship model invariants ---
def test_relationship_graph_invariants():
    from src.rag_core.relationships import build_relationship_graph, validate_relationship_graph
    doc = _doc()
    chunks = StructureAwareChunker().chunk(doc)
    graph = build_relationship_graph(list(chunks))
    val = validate_relationship_graph(graph, chunk_ids={c.chunk_id for c in chunks})
    assert val["ok"], val
    types = {e["relationship_type"] for e in graph["edges"]}
    assert "continuation" in types or not any(c.continuation_count>1 for c in chunks)
    assert "explicit_cross_reference" in types
    # continuation edges only connect same canonical clause parts
    by_id={c.chunk_id:c for c in chunks}
    for e in graph["edges"]:
        if e["relationship_type"]=="continuation":
            a=by_id[e["source_chunk_id"]]; b=by_id[e["target_chunk_id"]]
            assert a.canonical_record_id == b.canonical_record_id


def test_no_self_edges_or_invalid_endpoints():
    from src.rag_core.relationships import build_relationship_graph, validate_relationship_graph
    chunks = StructureAwareChunker().chunk(_doc())
    graph = build_relationship_graph(list(chunks))
    val = validate_relationship_graph(graph, chunk_ids={c.chunk_id for c in chunks})
    assert val["counts"]["self_edge"] == 0
    assert val["counts"]["missing_endpoint"] == 0
    assert val["counts"]["invalid_type"] == 0

# --- Experiment-driven hardening regressions ---

def test_heading_only_split_rejected_2_2_pattern():
    text = (
        "ARTICLE-2: TITLE\n\n"
        "2.2 FACTORS LEADING TO THE NORMS\n\n"
        + ("Body paragraph one. " * 40) + "\n\n"
        + ("Body paragraph two. " * 40)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=200).chunk(doc)
    c22 = [c for c in chunks if c.section == "2.2"]
    # heading must remain attached to meaningful body content; never heading-only part
    assert not any(c.text.strip() == "2.2 FACTORS LEADING TO THE NORMS" for c in c22)
    assert all(len(c.text.strip()) > 40 for c in c22)
    assert "FACTORS LEADING TO THE NORMS" in c22[0].text


def test_heading_only_split_rejected_3_5_and_4_2_patterns():
    for sec, heading in [("3.5", "RESPONSIBLE AUTHORITY FOR ISSUE OF LICENSES"), ("4.2", "INTERNATIONAL COMMUNICATION SERVICES")]:
        text = (
            f"ARTICLE-9: TEST\n\n{sec} {heading}\n\n" + ("Body content. " * 80)
        )
        from src.rag_core.document import SourceDocument, Page
        doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
        chunks = StructureAwareChunker(max_chars=120).chunk(doc)
        cs = [c for c in chunks if c.section == sec]
        assert cs
        assert not any(c.text.strip() == f"{sec} {heading}" for c in cs)
        assert all(heading in c.text or "Body content" in c.text for c in cs)


def test_enumerated_list_kept_intact_article4_pattern():
    text = (
        "ARTICLE-4: TEST\n\n"
        "4.9 Introductory sentence. Proposals may be allowed as follows:\n\n"
        "(a) " + ("First item content. " * 20) + "\n\n"
        "(b) " + ("Second item content. " * 20) + "\n\n"
        "(c) " + ("Third item content. " * 20)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=250).chunk(doc)
    c49 = sorted([c for c in chunks if c.section == "4.9"], key=lambda x: x.start_offset)
    # no split before item (c) that loses intro/governing context
    for c in c49:
        if "(c)" in c.text and c.continuation_index > 0:
            # if (c) appears in a continuation part, intro should also be present in same canonical reconstruction context? 
            # better: no part should start with (c) as a separated list fragment without intro
            assert "Proposals may be allowed" in "".join(p.text for p in c49)
    # stronger: the list group should not be split such that (c) loses intro; we prefer keeping whole clause
    starts_with_c = [c for c in c49 if c.text.lstrip().startswith("(c)")]
    assert not starts_with_c


def test_article1_independent_examples_can_split():
    text = (
        "ARTICLE-1: TEST\n\n"
        "1.1 General provision text. " + ("context " * 20) + "\n\n"
        "Broadcasting (TV and Sound) conditions will be governed by the Broadcast Bill. " + ("detail " * 15) + "\n\n"
        "Similarly in case of GMPCS, the operating license conditions will be as determined. " + ("detail " * 15)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=220).chunk(doc)
    c11 = [c for c in chunks if c.section == "1.1"]
    # should be able to split between genuinely independent examples
    assert len(c11) >= 2
    combined = "".join(doc.text[c.start_offset:c.end_offset] for c in sorted(c11, key=lambda x:x.start_offset))
    assert "Broadcasting (TV and Sound)" in combined
    assert "GMPCS" in combined


def test_3_6_1_contrast_exception_boundary_rejected():
    text = (
        "ARTICLE-3: TEST\n\n"
        "3.6.1 A company may be allowed subject to conditions. " + ("detail " * 30) + "\n\n"
        "However, CAISS may license Indian registered companies with 100 per cent foreign direct investment. " + ("detail " * 20)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=200).chunk(doc)
    c = sorted([x for x in chunks if x.section == "3.6.1"], key=lambda x:x.start_offset)
    # no part should start with However as a separated dependent fragment
    assert not any(x.text.lstrip().lower().startswith("however") and x.continuation_index > 0 for x in c)


def test_3_7_2_1_backward_dependent_reference_rejected():
    text = (
        "ARTICLE-3: TEST\n\n"
        "3.7.2.1 CAISS shall process the proposal and issue an authorisation. " + ("detail " * 30) + "\n\n"
        "The authorisation shall also prescribe a reasonable time-limit for commencement of services. " + ("detail " * 20)
    )
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    chunks = StructureAwareChunker(max_chars=200).chunk(doc)
    c = sorted([x for x in chunks if x.section == "3.7.2.1"], key=lambda x:x.start_offset)
    assert not any(x.text.lstrip().lower().startswith("the authorisation") and x.continuation_index > 0 for x in c)


def test_rejected_split_preserves_canonical_and_flags_oversized():
    # single block too large, no safe boundary -> keep whole and flag
    long_para = "3.9.9 " + ("Single paragraph with no safe split. " * 80)
    text = "ARTICLE-3: TEST\n\n" + long_para
    from src.rag_core.document import SourceDocument, Page
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    result = StructureAwareChunker(max_chars=200).chunk(doc)
    cs = [c for c in result if c.section == "3.9.9"]
    assert len(cs) == 1
    assert cs[0].embedding_limit_exceeded is True
    assert cs[0].split_reason == "no_safe_boundary_keep_whole"
    cc = [x for x in result.canonical_clauses if x.section == "3.9.9"][0]
    assert cc.text == doc.text[cc.start_offset:cc.end_offset]
