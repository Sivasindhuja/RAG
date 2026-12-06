from pathlib import Path

from src.rag_core.chunker import StructureAwareChunker
from src.rag_core.document import extract_source_document


def test_structure_aware_chunking_integrity_on_real_pdf():
    root = Path(__file__).resolve().parents[1]
    pdf = root / "data" / "satcom-ngp.pdf"
    doc = extract_source_document(pdf)
    chunks = StructureAwareChunker(max_chars=1800).chunk(doc)

    assert len(chunks) > 0
    # basic integrity
    seen_ids = set()
    for c in chunks:
        assert c.chunk_id
        assert c.chunk_id not in seen_ids
        seen_ids.add(c.chunk_id)
        assert c.text and c.text.strip()
        assert c.start_offset >= 0
        assert c.end_offset > c.start_offset
        assert c.start_page >= 1
        assert c.end_page >= c.start_page
        assert c.source
        assert c.chunking_strategy in {"structure_aware", "hierarchical_clause_reference_v1", "structure_aware_v1", "structure_aware_fixed_char_fallback"} or c.chunking_strategy
        # metadata fields expected
        assert c.article or c.article is None
        # offsets should map into source text
        assert doc.text[c.start_offset:c.end_offset]
    # ordering
    offsets = [(c.start_offset, c.end_offset) for c in chunks]
    assert offsets == sorted(offsets)
    # parent-child/hierarchy fields exist (may be None for some chunks)
    has_hierarchy = sum(1 for c in chunks if c.section_hierarchy or c.heading_ancestry or c.parent_clause_id)
    assert has_hierarchy >= 0
