from src.rag_core.document import extract_source_document
from src.rag_core.chunker import StructureAwareChunker
from src.rag_app.config import AppConfig


def _chunks():
    cfg = AppConfig.from_env()
    doc = extract_source_document(cfg.pdf_path)
    return doc, StructureAwareChunker(max_chars=1000).chunk(doc)


def _by_section(chunks, sec):
    return [c for c in chunks if c.section_id == sec or c.section == sec]


def test_no_mid_word_splits_for_known_findings():
    doc, chunks = _chunks()
    # known mid-word/mid-sentence splits from semantic audit
    checks = [
        ('2.2', 'Uni', 'ts,'),
        ('3.5', 'coo', 'rdination'),
        ('3.6.1', 'per', 'iod'),
        ('3.7.2.1', 'au', 'thorisation'),
        ('4.2', 'an', 'element'),
    ]
    for sec, bad_end, bad_start in checks:
        parts = _by_section(chunks, sec)
        assert parts, sec
        for i in range(len(parts)-1):
            end = parts[i].text.rstrip()
            start = parts[i+1].text.lstrip()
            assert not (end.endswith(bad_end) and start.startswith(bad_start)), (sec, end[-40:], start[:40])
            # also no mid-word generally
            if end and start and end[-1].isalpha() and start[0].islower():
                # allow only if it looks like intentional hyphenless wrap is impossible here
                raise AssertionError(f'mid-word split in {sec}: {end[-30:]!r} / {start[:30]!r}')


def test_list_intro_3_4_kept_with_children_or_children_exist():
    doc, chunks = _chunks()
    parent = _by_section(chunks, '3.4')
    assert len(parent) == 1
    # structural: parent is intro-only; children must exist as separate chunks
    assert parent[0].text.strip().endswith('These are:')
    for child in ['3.4.1','3.4.2','3.4.3']:
        c = _by_section(chunks, child)
        assert len(c) == 1
        assert len(c[0].text.strip()) > 50


def test_list_intro_4_3_kept_with_children_or_children_exist():
    doc, chunks = _chunks()
    parent = _by_section(chunks, '4.3')
    assert len(parent) == 1
    assert parent[0].text.strip().endswith('categorised as follows:')
    for child in ['4.3.1','4.3.2','4.3.3','4.3.4']:
        c = _by_section(chunks, child)
        assert len(c) == 1
        assert len(c[0].text.strip()) > 50


def test_2_2_list_intro_and_items_not_split_apart():
    doc, chunks = _chunks()
    parts = _by_section(chunks, '2.2')
    # intro "are:" and (a)-(g) should be in same chunk
    found = [p for p in parts if 'are:' in p.text and '(a)' in p.text and '(g)' in p.text]
    assert found, [(p.chunk_id, p.text[-40:]) for p in parts]


def test_article4_body_list_not_split_between_b_and_c():
    doc, chunks = _chunks()
    body = [c for c in chunks if c.chunk_id.startswith('satcom-ngp::ARTICLE-4::BODY')]
    # b and c should not be in different adjacent chunks with b at end and c at start
    for i in range(len(body)-1):
        end = body[i].text.rstrip()
        start = body[i+1].text.lstrip()
        assert not (end.endswith('preferential treatment.') and start.startswith('(c)'))


def test_source_text_reconstruction_exact():
    doc, chunks = _chunks()
    # each chunk text must equal exact source slice
    for c in chunks:
        assert doc.text[c.start_offset:c.end_offset] == c.text
    # no gaps in covered non-whitespace significant text? at least no overlap corruption
    covered = [False]*len(doc.text)
    for c in chunks:
        for i in range(c.start_offset, c.end_offset):
            covered[i] = True
    # uncovered should be whitespace only (or minimal)
    uncovered = ''.join(ch for i,ch in enumerate(doc.text) if not covered[i]).strip()
    assert uncovered == '' or len(uncovered) < 50


def test_offsets_and_pages_valid():
    doc, chunks = _chunks()
    for c in chunks:
        assert c.start_offset >= 0
        assert c.end_offset <= len(doc.text)
        assert c.end_offset >= c.start_offset
        assert c.start_page >= 1
        assert c.end_page >= c.start_page
