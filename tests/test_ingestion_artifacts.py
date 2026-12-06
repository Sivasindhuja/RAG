import pytest

from src.rag_core.chunker import StructureAwareChunker
from src.rag_core.document import SourceDocument, Page, extract_source_document
from src.rag_core.ingestion_artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    CanonicalClauseRecord,
    RetrievalPartRecord,
    validate_canonical_clause_record,
    validate_canonical_part_mapping,
    validate_clause_graph,
    validate_relationship_artifact,
    validate_retrieval_part_graph,
    validate_retrieval_part_record,
)
from src.rag_core.relationships import build_relationship_graph, validate_relationship_graph


def _doc():
    text = (
        "ARTICLE-1: TEST\n\n"
        "1.1 First clause.\n\n"
        "Body paragraph one. " + ("alpha " * 40) + "\n\n"
        "1.1.1 Child clause.\n\n"
        "Child body. " + ("beta " * 20) + "\n\n"
        "1.2 Second clause refers to 1.1.1.\n\n"
        "Second body. " + ("gamma " * 20)
    )
    return SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])


def test_valid_canonical_and_retrieval_part_records():
    doc = _doc()
    result = StructureAwareChunker(max_chars=200).chunk(doc)
    for cc in result.canonical_clauses:
        rec = CanonicalClauseRecord(
            canonical_id=cc.canonical_id,
            clause_id=cc.clause_id,
            source=cc.source,
            start_offset=cc.start_offset,
            end_offset=cc.end_offset,
            start_page=cc.start_page,
            end_page=cc.end_page,
            text=cc.text,
            text_hash=cc.text_hash,
            retrieval_part_ids=list(cc.retrieval_chunk_ids),
            part_count=cc.part_count,
            heading=cc.heading,
            heading_ancestry=cc.heading_ancestry,
            canonical_clause_id=cc.clause_id,
            split_reason=cc.split_reason,
            embedding_limit_exceeded=cc.embedding_limit_exceeded,
        )
        assert validate_canonical_clause_record(rec) == []
        d = rec.to_dict()
        assert d["canonical_id"] == d["canonical_record_id"]
        assert d["artifact_schema_version"] == ARTIFACT_SCHEMA_VERSION

    for p in result.retrieval_chunks:
        rec = RetrievalPartRecord(
            chunk_id=p.chunk_id,
            canonical_id=p.canonical_record_id,
            source=p.source,
            text=p.text,
            start_offset=p.start_offset,
            end_offset=p.end_offset,
            start_page=p.start_page,
            end_page=p.end_page,
            continuation_index=p.continuation_index,
            continuation_count=p.continuation_count,
            canonical_clause_id=p.canonical_clause_id,
            clause_id=p.clause_id,
        )
        assert validate_retrieval_part_record(rec) == []
        d = rec.to_dict()
        assert d["canonical_id"] == d["canonical_record_id"]


def test_invalid_artifact_records():
    bad_canon = {
        "canonical_id": "",
        "clause_id": "1.1",
        "source": "x.pdf",
        "start_offset": 10,
        "end_offset": 10,
        "start_page": 1,
        "end_page": 1,
        "text": "x",
        "text_hash": "h",
        "retrieval_part_ids": [],
        "part_count": 0,
    }
    errs = validate_canonical_clause_record(bad_canon)
    codes = {e["code"] for e in errs}
    assert "missing_canonical_id" in codes
    assert "invalid_offsets" in codes
    assert "invalid_retrieval_part_ids" in codes
    assert "invalid_part_count" in codes

    bad_part = {
        "chunk_id": "",
        "canonical_id": "",
        "source": "",
        "text": "",
        "start_offset": 0,
        "end_offset": 0,
        "start_page": 0,
        "end_page": 0,
        "continuation_index": 2,
        "continuation_count": 1,
    }
    errs = validate_retrieval_part_record(bad_part)
    codes = {e["code"] for e in errs}
    assert "missing_chunk_id" in codes
    assert "missing_canonical_id" in codes
    assert "invalid_offsets" in codes
    assert "invalid_continuation" in codes


def test_two_layer_graph_build_and_backward_compat():
    result = StructureAwareChunker(max_chars=200).chunk(_doc())
    graph = build_relationship_graph(list(result))

    # backward-compatible flat view
    assert "edges" in graph
    assert "unresolved_references" in graph
    assert "ambiguous_references" in graph
    assert isinstance(graph["edge_count"], int)
    assert graph["chunk_count"] == len(result)

    # two-layer model
    assert "clause_graph" in graph
    assert "retrieval_part_graph" in graph
    assert "canonical_to_parts" in graph
    assert "part_to_canonical" in graph
    assert graph["clause_graph"]["node_id_type"] == "canonical_id"
    assert graph["retrieval_part_graph"]["node_id_type"] == "chunk_id"
    assert set(graph["clause_graph"]["authoritative_for"]) == {"parent_child", "sibling", "previous_next", "explicit_cross_reference"}
    assert set(graph["retrieval_part_graph"]["authoritative_for"]) == {"continuation"}

    # all flat edge types still present as compatibility view
    flat_types = {e["relationship_type"] for e in graph["edges"]}
    assert "continuation" in flat_types or not any(c.continuation_count > 1 for c in result)
    assert "previous_next" in flat_types

    # clause graph uses canonical endpoints
    for e in graph["clause_graph"]["edges"]:
        assert e["relationship_type"] in {"parent_child", "sibling", "previous_next", "explicit_cross_reference"}
        assert e.get("source_canonical_id")
        if e["relationship_type"] != "explicit_cross_reference" or e.get("resolution_status") == "resolved":
            if e.get("target_canonical_id") is not None:
                assert e.get("target_canonical_id")

    # retrieval-part graph continuation only
    for e in graph["retrieval_part_graph"]["edges"]:
        assert e["relationship_type"] == "continuation"
        assert e.get("source_chunk_id")
        assert e.get("target_chunk_id")
        assert e.get("canonical_id")


def test_invalid_graph_endpoints_and_types_and_self_duplicate():
    clause_graph = {
        "edges": [
            {"relationship_type": "bogus", "source_canonical_id": "C1", "target_canonical_id": "C2", "direction": "next"},
            {"relationship_type": "sibling", "source_canonical_id": "C1", "target_canonical_id": "C1", "direction": "symmetric"},
            {"relationship_type": "sibling", "source_canonical_id": "C1", "target_canonical_id": "C2", "direction": "symmetric"},
            {"relationship_type": "sibling", "source_canonical_id": "C1", "target_canonical_id": "C2", "direction": "symmetric"},
            {"relationship_type": "parent_child", "source_canonical_id": "C1", "target_canonical_id": "MISSING", "direction": "child_to_parent"},
        ]
    }
    res = validate_clause_graph(clause_graph, canonical_ids={"C1", "C2"})
    codes = {e["code"] for e in res["errors"]}
    assert "invalid_edge_type" in codes
    assert "self_edge" in codes
    assert "duplicate_edge" in codes
    assert "missing_endpoint" in codes

    part_graph = {
        "edges": [
            {"relationship_type": "previous_next", "source_chunk_id": "p1", "target_chunk_id": "p2", "direction": "next", "canonical_id": "C1"},
            {"relationship_type": "continuation", "source_chunk_id": "p1", "target_chunk_id": "p1", "direction": "next", "canonical_id": "C1"},
            {"relationship_type": "continuation", "source_chunk_id": "p1", "target_chunk_id": "p2", "direction": "next", "canonical_id": "C1"},
            {"relationship_type": "continuation", "source_chunk_id": "p1", "target_chunk_id": "p2", "direction": "next", "canonical_id": "C1"},
        ]
    }
    res = validate_retrieval_part_graph(part_graph, chunk_ids={"p1", "p2"}, part_to_canonical={"p1": "C1", "p2": "C1"})
    codes = {e["code"] for e in res["errors"]}
    assert "invalid_edge_type" in codes
    assert "self_edge" in codes
    assert "duplicate_edge" in codes


def test_mapping_missing_orphaned_and_multi_canonical():
    c2p = {"C1": ["p1"], "C2": ["p2"]}
    p2c = {"p1": "C1", "p2": "C2", "p3": "C2"}  # p3 orphaned from c2p
    res = validate_canonical_part_mapping(c2p, p2c, known_canonical_ids={"C1", "C2"}, known_chunk_ids={"p1", "p2", "p3"})
    codes = {e["code"] for e in res["errors"]}
    assert "orphaned_part" in codes or "missing_reverse_mapping" in codes

    c2p2 = {"C1": ["p1"], "C2": ["p1"]}
    p2c2 = {"p1": "C1"}
    res2 = validate_canonical_part_mapping(c2p2, p2c2)
    codes2 = {e["code"] for e in res2["errors"]}
    assert "multi_canonical_mapping" in codes2 or "orphaned_part" in codes2


def test_continuation_ordering_and_same_canonical_ownership():
    class C:
        def __init__(self, chunk_id, continuation_index):
            self.chunk_id = chunk_id
            self.continuation_index = continuation_index

    chunks_by_id = {"p1": C("p1", 0), "p2": C("p2", 2), "p3": C("p3", 1)}
    part_graph = {
        "edges": [
            {"relationship_type": "continuation", "source_chunk_id": "p1", "target_chunk_id": "p2", "direction": "next", "canonical_id": "C1"},
            {"relationship_type": "continuation", "source_chunk_id": "p1", "target_chunk_id": "p3", "direction": "next", "canonical_id": "C2"},
        ]
    }
    res = validate_retrieval_part_graph(
        part_graph,
        chunk_ids={"p1", "p2", "p3"},
        part_to_canonical={"p1": "C1", "p2": "C1", "p3": "C1"},
        chunks_by_id=chunks_by_id,
    )
    codes = {e["code"] for e in res["errors"]}
    assert "invalid_continuation_order" in codes
    assert "cross_canonical_continuation" in codes or "canonical_id_mismatch" in codes


def test_validate_relationship_artifact_and_backward_compat_validation():
    result = StructureAwareChunker(max_chars=200).chunk(_doc())
    graph = build_relationship_graph(list(result))
    # old validator still works
    old_val = validate_relationship_graph(graph, chunk_ids={c.chunk_id for c in result})
    assert old_val["ok"]
    assert "counts" in old_val
    # two-layer validation present
    assert old_val["mapping"]["ok"]
    assert old_val["clause_graph"]["ok"]
    assert old_val["retrieval_part_graph"]["ok"]

    artifact_val = validate_relationship_artifact(
        graph,
        known_canonical_ids=set(graph["canonical_to_parts"].keys()),
        known_chunk_ids={c.chunk_id for c in result},
        chunks_by_id={c.chunk_id: c for c in result},
    )
    assert artifact_val["ok"]


def test_canonical_record_id_alias_compatibility():
    result = StructureAwareChunker(max_chars=200).chunk(_doc())
    for c in result.retrieval_chunks:
        assert c.canonical_id == c.canonical_record_id
        # valid reassignment via canonical_id keeps alias equal
        c.canonical_id = "X1"
        assert c.canonical_id == "X1"
        assert c.canonical_record_id == "X1"
        # valid reassignment via canonical_record_id keeps alias equal
        c.canonical_record_id = "X2"
        assert c.canonical_id == "X2"
        assert c.canonical_record_id == "X2"
    for cc in result.canonical_clauses:
        assert cc.canonical_id


def _make_chunk(chunk_id, canonical_id=None, canonical_record_id=None, text="hello", start_offset=0):
    from src.rag_core.chunker import Chunk
    return Chunk(
        chunk_id=chunk_id,
        source="s.pdf",
        article=None,
        section=None,
        section_hierarchy=None,
        heading=None,
        start_page=1,
        end_page=1,
        start_offset=start_offset,
        end_offset=start_offset + len(text),
        text=text,
        chunking_strategy="x",
        chunk_sequence=0,
        canonical_id=canonical_id,
        canonical_record_id=canonical_record_id,
    )


def test_missing_canonical_identity_mapping_validation_fails():
    valid = _make_chunk("c1", canonical_id="C1", canonical_record_id="C1")
    missing = _make_chunk("c2", canonical_id=None, canonical_record_id=None, start_offset=10)
    graph = build_relationship_graph([valid, missing])

    mv = graph["mapping_validation"]
    assert mv["ok"] is False
    codes = [(e.get("code"), e.get("chunk_id")) for e in mv["errors"]]
    assert ("missing_canonical_identity", "c2") in codes or ("missing_reverse_mapping", "c2") in codes
    # explicit missing identity error required
    assert any(e.get("code") == "missing_canonical_identity" and e.get("chunk_id") == "c2" for e in mv["errors"])

    # validate_relationship_graph detects with complete chunk ID set
    val = validate_relationship_graph(graph, chunk_ids={"c1", "c2"})
    assert val["ok"] is False
    mapping_codes = [(e.get("code"), e.get("chunk_id")) for e in val["mapping"]["errors"]]
    assert any(cid == "c2" for _, cid in mapping_codes)


def test_mixed_valid_and_invalid_chunks_diagnostic_graph():
    valid = _make_chunk("c1", canonical_id="C1", canonical_record_id="C1")
    valid2 = _make_chunk("c3", canonical_id="C1", canonical_record_id="C1", start_offset=20)
    missing = _make_chunk("c2", canonical_id=None, canonical_record_id=None, start_offset=10)
    graph = build_relationship_graph([valid, missing, valid2])

    # diagnostic graph still constructed
    assert graph["chunk_count"] == 3
    assert "edges" in graph
    assert "clause_graph" in graph
    assert "retrieval_part_graph" in graph
    assert "canonical_to_parts" in graph
    assert graph["mapping_validation"]["ok"] is False
    assert any(e.get("chunk_id") == "c2" for e in graph["mapping_validation"]["errors"])
    # valid chunks still mapped
    assert graph["part_to_canonical"].get("c1") == "C1"
    assert graph["part_to_canonical"].get("c3") == "C1"


def test_conflicting_canonical_id_constructor_raises():
    from src.rag_core.chunker import Chunk
    with pytest.raises(ValueError, match="Conflicting canonical identity"):
        Chunk(
            chunk_id="c1",
            source="s.pdf",
            article=None,
            section=None,
            section_hierarchy=None,
            heading=None,
            start_page=1,
            end_page=1,
            start_offset=0,
            end_offset=5,
            text="hello",
            chunking_strategy="x",
            chunk_sequence=0,
            canonical_id="A",
            canonical_record_id="B",
        )


def test_clearing_canonical_identity_behavior():
    c = _make_chunk("c1", canonical_id="C1", canonical_record_id="C1")
    # Clearing populated canonical identity is rejected to preserve alias equality.
    with pytest.raises(ValueError, match="Cannot clear"):
        c.canonical_id = None
    assert c.canonical_id == "C1"
    assert c.canonical_record_id == "C1"
    with pytest.raises(ValueError, match="Cannot clear"):
        c.canonical_record_id = None
    assert c.canonical_id == "C1"
    assert c.canonical_record_id == "C1"


def test_canonical_identity_serialization_equality():
    from dataclasses import asdict
    c = _make_chunk("c1", canonical_id="C1", canonical_record_id="C1")
    d = asdict(c)
    assert d["canonical_id"] == "C1"
    assert d["canonical_record_id"] == "C1"
    assert d["canonical_id"] == d["canonical_record_id"]


def test_flat_graph_compatibility_valid_inputs():
    result = StructureAwareChunker(max_chars=200).chunk(_doc())
    graph = build_relationship_graph(list(result))
    # flat keys preserved
    for k in ["version", "chunk_count", "edge_count", "unresolved_reference_count", "ambiguous_reference_count", "unresolved_references", "ambiguous_references", "edges"]:
        assert k in graph
    # flat edge shape preserved
    for e in graph["edges"]:
        for k in ["source_chunk_id", "target_chunk_id", "source_clause_id", "target_clause_id", "relationship_type", "original_reference", "normalized_reference", "resolution_status", "metadata"]:
            assert k in e
    val = validate_relationship_graph(graph, chunk_ids={c.chunk_id for c in result})
    assert val["ok"]
    assert val["counts"]["total_issues"] == 0
