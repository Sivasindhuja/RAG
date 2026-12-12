from src.rag_core.document import extract_source_document
from src.rag_core.chunker import (
    StructureAwareChunker, audit_source_coverage, count_embedding_tokens,
    effective_embedding_token_limit, get_embedding_tokenizer,
)
from src.rag_app.config import AppConfig


MODEL = "Snowflake/snowflake-arctic-embed-l-v2.0"


def _doc():
    return extract_source_document(AppConfig.from_env().pdf_path)


def test_tokenizer_reports_8192_limit():
    tok = get_embedding_tokenizer(MODEL)
    limit = effective_embedding_token_limit(MODEL, tok)
    assert limit == 8192


def test_chunk_under_1000_chars_has_token_count():
    doc = _doc()
    chunks = StructureAwareChunker(max_chars=1000).chunk(doc)
    small = [c for c in chunks if len(c.text) < 1000]
    assert small
    n = count_embedding_tokens(small[0].text, MODEL)
    assert 0 < n < 8192


def test_chunks_above_1000_chars_but_below_token_limit_are_allowed():
    doc = _doc()
    chunks = StructureAwareChunker(max_chars=1000).chunk(doc)
    over_chars = [c for c in chunks if len(c.text) > 1000]
    assert over_chars, "expected some >1000 char chunks in current corpus"
    for c in over_chars:
        n = count_embedding_tokens(c.text, MODEL)
        assert n < 8192
    audit = audit_source_coverage(doc, chunks, max_chars=1000, allow_overlap=False, embedding_model_name=MODEL)
    assert "one or more chunks exceed the configured maximum size" not in audit["issues"]
    assert audit["token_over_limit"] == []


def test_over_token_limit_is_reported_as_issue():
    doc = _doc()
    chunks = StructureAwareChunker(max_chars=1000).chunk(doc)
    # simulate tiny token limit
    audit = audit_source_coverage(doc, chunks, max_chars=1000, allow_overlap=False, embedding_model_name=MODEL, max_embedding_tokens=10)
    assert "one or more chunks exceed the embedding model token limit" in audit["issues"]
    assert len(audit["token_over_limit"]) > 0


def test_no_silent_truncation_token_count_uses_full_text():
    tok = get_embedding_tokenizer(MODEL)
    text = "word " * 200  # long but under limit
    ids = tok.encode(text, add_special_tokens=True)
    n = count_embedding_tokens(text, MODEL, tok)
    assert n == len(ids)
    # ensure not truncated to a small number
    assert n > 100


def test_source_reconstruction_and_metadata_intact():
    doc = _doc()
    chunks = StructureAwareChunker(max_chars=1000).chunk(doc)
    for c in chunks:
        assert doc.text[c.start_offset:c.end_offset] == c.text
        assert c.start_page >= 1 and c.end_page >= c.start_page
    audit = audit_source_coverage(doc, chunks, max_chars=1000, allow_overlap=False, embedding_model_name=MODEL)
    assert not audit["fidelity_errors"]
    assert not audit["bound_errors"]
