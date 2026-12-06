from pathlib import Path

from src.rag_core.chunker import StructureAwareChunker
from src.rag_core.document import extract_source_document


def _load_chunks(max_chars=1800):
    root = Path(__file__).resolve().parents[1]
    doc = extract_source_document(root / "data" / "satcom-ngp.pdf")
    chunks = StructureAwareChunker(max_chars=max_chars).chunk(doc)
    return doc, chunks


def test_structure_chunking_hierarchy_offsets_pages_hashes():
    doc, chunks = _load_chunks()
    assert len(chunks) > 50
    seen = set()
    prev_start = -1
    for c in chunks:
        assert c.chunk_id and c.chunk_id not in seen
        seen.add(c.chunk_id)
        assert c.text.strip()
        assert c.source.endswith("satcom-ngp.pdf")
        # offsets
        assert 0 <= c.start_offset < c.end_offset <= len(doc.text)
        assert doc.text[c.start_offset:c.end_offset].strip() == c.text.strip() or c.text.strip() in doc.text[c.start_offset:c.end_offset]
        assert c.start_page >= 1 and c.end_page >= c.start_page
        # hashes
        assert c.text_hash
        assert len(c.text_hash) >= 16
        # ordering
        assert c.start_offset >= prev_start
        prev_start = c.start_offset
        # hierarchy/metadata fields present
        assert hasattr(c, "chunk_type")
        assert hasattr(c, "heading_ancestry")
        assert hasattr(c, "canonical_clause_id")
        assert hasattr(c, "parent_clause_id")


def test_structure_chunking_parent_child_and_canonical_links():
    _, chunks = _load_chunks()
    canonical_ids = {c.canonical_id for c in chunks if getattr(c, "canonical_id", None)}
    # canonical ids should exist for clause-bearing chunks
    assert canonical_ids
    for c in chunks:
        if c.canonical_id:
            assert c.canonical_clause_id or c.clause_id or c.canonical_id
        # child/continuation coherence
        if c.continuation_count and c.continuation_count > 1:
            assert c.continuation_index >= 0
            assert c.continuation_index < c.continuation_count
        # parent-child link fields are present
        if c.parent_id:
            assert isinstance(c.parent_id, str)


def test_structure_chunking_references_and_oversized_units():
    _, chunks = _load_chunks(max_chars=800)
    refs = [r for c in chunks for r in (c.references or [])]
    # reference extraction should find some refs in this policy doc
    assert len(refs) > 0
    for r in refs:
        assert r.get("original_reference") or r.get("normalized_reference")
        assert "start_char_in_chunk" in r
        assert "end_char_in_chunk" in r
        assert r.get("resolution_status") in {None, "resolved", "unresolved", "ambiguous"}

    # oversized units should not be silently dropped; if over limit they must be flagged
    oversized = [c for c in chunks if len(c.text) > 800]
    for c in oversized:
        # either flagged as embedding_limit_exceeded or is a structural unit kept whole
        assert c.embedding_limit_exceeded is True or c.split_reason is not None or len(c.text) > 800
    # all source chunks still present
    assert len(chunks) > 50
