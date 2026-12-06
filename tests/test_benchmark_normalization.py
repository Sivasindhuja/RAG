from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.benchmark.metrics import (
    compute_extractive_statement_support,
    compute_retrieval_metrics_for_question,
    compute_selected_citation_precision,
)
from evaluation.benchmark.normalization import (
    build_chunk_source_map,
    normalize_evaluation_item,
    normalize_response_for_evaluation,
)


def test_normalize_retrieved_chunk_metadata_source():
    item = {
        "chunk_id": "c1",
        "start_offset": 10,
        "end_offset": 20,
        "metadata": {"source": "satcom-ngp.pdf"},
    }
    out = normalize_evaluation_item(item)
    assert out["source"] == "satcom-ngp.pdf"
    assert out["start_offset"] == 10 and out["end_offset"] == 20


def test_normalize_preserves_top_level_source():
    item = {"chunk_id": "c1", "source": "satcom-ngp.pdf", "start_offset": 1, "end_offset": 2, "metadata": {"source": "other.pdf"}}
    out = normalize_evaluation_item(item)
    assert out["source"] == "satcom-ngp.pdf"


def test_normalize_statement_via_chunk_source_map():
    citations = [{"chunk_id": "c1", "source": "satcom-ngp.pdf", "start_offset": 0, "end_offset": 10}]
    statements = [{"chunk_id": "c1", "start_offset": 1, "end_offset": 9, "text": "x", "marker": "[1]"}]
    smap = build_chunk_source_map(citations)
    out = normalize_evaluation_item(statements[0], chunk_source_map=smap)
    assert out["source"] == "satcom-ngp.pdf"


def test_normalize_response_for_evaluation_fills_retrieved_and_statements():
    rd = {
        "retrieved": [{"chunk_id": "c1", "start_offset": 0, "end_offset": 10, "metadata": {"source": "satcom-ngp.pdf"}}],
        "citations": [{"chunk_id": "c1", "source": "satcom-ngp.pdf", "start_offset": 0, "end_offset": 10}],
        "statements": [{"chunk_id": "c1", "start_offset": 1, "end_offset": 9, "text": "x", "marker": "[1]"}],
    }
    out = normalize_response_for_evaluation(rd)
    assert out["retrieved"][0]["source"] == "satcom-ngp.pdf"
    assert out["statements"][0]["source"] == "satcom-ngp.pdf"
    assert out["citations"][0]["source"] == "satcom-ngp.pdf"
    # original not mutated
    assert "source" not in rd["retrieved"][0]
    assert "source" not in rd["statements"][0]


def test_retrieval_metrics_match_with_metadata_source():
    evidence = [{"evidence_id": "E1", "question_id": "Q1", "source": "satcom-ngp.pdf", "start_offset": 100, "end_offset": 150}]
    retrieved = [{"chunk_id": "c1", "start_offset": 90, "end_offset": 160, "metadata": {"source": "satcom-ngp.pdf"}}]
    m = compute_retrieval_metrics_for_question(retrieved, evidence, k=5, question_id="Q1")
    assert m["recall@5"] == 1.0
    assert m["precision@5"] == 0.2
    assert m["hit_rate@5"] == 1.0
    assert m["covered_evidence_ids"] == ["E1"]


def test_statement_support_matches_with_normalized_source():
    evidence = [{"evidence_id": "E1", "question_id": "Q1", "source": "satcom-ngp.pdf", "start_offset": 100, "end_offset": 150}]
    statements = [{"chunk_id": "c1", "start_offset": 110, "end_offset": 140, "text": "x", "marker": "[1]", "metadata": {"source": "satcom-ngp.pdf"}}]
    m = compute_extractive_statement_support(statements, evidence)
    assert m["value"] == 1.0
    assert m["supported_count"] == 1


def test_selected_citation_precision_top_level_source_still_works():
    evidence = [{"evidence_id": "E1", "question_id": "Q1", "source": "satcom-ngp.pdf", "start_offset": 100, "end_offset": 150}]
    citations = [{"chunk_id": "c1", "source": "satcom-ngp.pdf", "start_offset": 100, "end_offset": 150}]
    m = compute_selected_citation_precision(citations, evidence)
    assert m["value"] == 1.0


@pytest.mark.parametrize("source_repr", ["top_level", "metadata"])
def test_overlap_supports_both_source_representations(source_repr):
    evidence = [{"evidence_id": "E1", "question_id": "Q1", "source": "satcom-ngp.pdf", "start_offset": 10, "end_offset": 20}]
    if source_repr == "top_level":
        item = {"chunk_id": "c1", "source": "satcom-ngp.pdf", "start_offset": 10, "end_offset": 20}
    else:
        item = {"chunk_id": "c1", "start_offset": 10, "end_offset": 20, "metadata": {"source": "satcom-ngp.pdf"}}
    m = compute_retrieval_metrics_for_question([item], evidence, k=1, question_id="Q1")
    assert m["hit_rate@1"] == 1.0


def test_all_20_canonical_exp001_evidence_units_match_with_normalized_retrieved_chunks():
    """Regression: every canonical EXP-001 evidence unit must be matchable by a
    retrieved chunk that carries source only in metadata.source (the shape that
    caused the invalid 0.0 metrics in the first controlled run).
    """
    from src.rag_core.document import extract_source_document
    from evaluation.benchmark.datasets import load_suite_a

    doc = extract_source_document(Path("data/satcom-ngp.pdf"))
    ds = load_suite_a(document=doc)

    # Collect all 20 evidence units across all Suite A questions.
    all_evidence = []
    for q in ds.questions:
        for ev in (q.evidence_units or []):
            evd = ev if isinstance(ev, dict) else ev.__dict__
            all_evidence.append(evd)
    assert len(all_evidence) == 20

    # For each evidence unit, build a retrieved chunk that overlaps it and only
    # has source in metadata.source. This simulates the actual runtime shape.
    for ev in all_evidence:
        retrieved = [{
            "chunk_id": f"synthetic::{ev['evidence_id']}",
            "start_offset": int(ev["start_offset"]),
            "end_offset": int(ev["end_offset"]),
            "metadata": {"source": ev["source"]},
            # no top-level source
        }]
        m = compute_retrieval_metrics_for_question([retrieved[0]], [ev], k=1, question_id=ev["question_id"])
        assert m["recall@1"] == 1.0, f"evidence {ev['evidence_id']} not matched"
        assert m["hit_rate@1"] == 1.0, f"evidence {ev['evidence_id']} not hit"
        assert ev["evidence_id"] in m["covered_evidence_ids"]
