import json
from pathlib import Path

import pytest

from evaluation.benchmark.datasets import (
    load_suite_b_answerable,
    load_suite_c_unanswerable,
    validate_suite_b_answerable,
    validate_suite_b_answerable_source,
    validate_suite_c_unanswerable,
)
from evaluation.benchmark.contract import DataValidationError

ROOT = Path(__file__).resolve().parents[1]


def test_suite_b_answerable_adapter_preserves_evidence_and_draft_status():
    dataset = load_suite_b_answerable(ROOT / "evaluation/drafts/suite_b_edge_case_answerable_draft_v4.json")
    assert dataset.provenance.question_count == 15
    assert dataset.provenance.answerable_count == 15
    assert dataset.provenance.unanswerable_count == 0
    assert dataset.provenance.evidence_unit_count == 23
    assert "draft" in dataset.provenance.verification_status
    assert dataset.questions[0].question_id == "SB-01"
    ev = dataset.questions[0].required_evidence_units[0]
    assert ev["start_offset"] == 17315
    assert ev["start_char"] == 2385
    assert ev["exact_supporting_excerpt"].startswith("3.6.7")
    assert validate_suite_b_answerable(dataset) == []


def test_suite_b_evidence_offsets_and_excerpts_match_source_pdf():
    from src.rag_core.document import extract_source_document

    dataset = load_suite_b_answerable(ROOT / "evaluation/drafts/suite_b_edge_case_answerable_draft_v4.json")
    document = extract_source_document(ROOT / "data/satcom-ngp.pdf")
    assert validate_suite_b_answerable_source(dataset, document) == []
    assert dataset.provenance.source_pdf_sha256 == "ffc7b389705ee324f9d650e31aa9209a3e9aa5934c3a983aa20ed43c2096ab62"
    assert dataset.provenance.verification_status == "draft_source_verified_pending_independent_review"


def test_suite_c_adapter_preserves_unanswerable_categories_and_draft_status():
    dataset = load_suite_c_unanswerable(ROOT / "evaluation/drafts/suite_c_unanswerable_draft_v1.json")
    assert dataset.provenance.question_count == 5
    assert dataset.provenance.answerable_count == 0
    assert dataset.provenance.unanswerable_count == 5
    assert dataset.provenance.evidence_unit_count == 0
    assert "draft" in dataset.provenance.verification_status
    assert dataset.questions[0].question_id == "UNANS-01"
    assert dataset.questions[0].category == "clearly_out_of_domain"
    assert dataset.questions[0].question_type == "unanswerable_out_of_domain"
    assert dataset.questions[3].question_type == "unanswerable_in_domain_missing_value"
    assert dataset.questions[4].question_type == "unanswerable_near_domain_unsupported"
    assert dataset.provenance.verification_status == "draft_source_reviewed_pending_independent_review"
    assert dataset.provenance.source_pdf_sha256 == "ffc7b389705ee324f9d650e31aa9209a3e9aa5934c3a983aa20ed43c2096ab62"
    assert dataset.questions[0].abstention_expected is True
    assert validate_suite_c_unanswerable(dataset) == []


def test_suite_b_rejects_invalid_global_offsets(tmp_path):
    source = json.loads((ROOT / "evaluation/drafts/suite_b_edge_case_answerable_draft_v4.json").read_text())
    source["questions"][0]["required_evidence_units"][0]["end_offset"] = 1
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(source))
    with pytest.raises(DataValidationError) as exc:
        load_suite_b_answerable(path)
    assert exc.value.code == "invalid_suite_b_global_offsets"


def test_suite_c_rejects_answerable_or_evidence_bearing_item(tmp_path):
    source = json.loads((ROOT / "evaluation/drafts/suite_c_unanswerable_draft_v1.json").read_text())
    source["questions"][0]["evidence_units"] = [{"evidence_id": "unexpected"}]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(source))
    with pytest.raises(DataValidationError) as exc:
        load_suite_c_unanswerable(path)
    assert exc.value.code == "invalid_suite_c_semantics"


class _FakeService:
    def __init__(self, *, abstain=False):
        self.abstain = abstain

    def query(self, question, **kwargs):
        return {
            "status": "abstained" if self.abstain else "answered",
            "abstained": self.abstain,
            "retrieved": [], "citations": [], "statements": [],
            "timings_ms": {"retrieval": 2.0, "generation": 1.0},
        }


def test_suite_b_answerable_runner_records_retrieval_and_draft_provenance(tmp_path):
    from evaluation.benchmark.runner import run_suite_b_answerable_deterministic

    dataset = load_suite_b_answerable(ROOT / "evaluation/drafts/suite_b_edge_case_answerable_draft_v4.json")
    report = run_suite_b_answerable_deterministic(
        service=_FakeService(), dataset=dataset, out_dir=tmp_path / "b", run_id="test-b"
    )
    assert report["manifest"]["suite_id"] == dataset.provenance.dataset_id
    assert report["manifest"]["verification_status"] == "draft_source_verified_pending_independent_review"
    assert len(report["per_question"]) == 15
    assert report["per_question"][0]["answerable"] is True


def test_suite_c_runner_scores_abstention_without_retrieval_metrics(tmp_path):
    from evaluation.benchmark.runner import run_suite_c_abstention

    dataset = load_suite_c_unanswerable(ROOT / "evaluation/drafts/suite_c_unanswerable_draft_v1.json")
    report = run_suite_c_abstention(
        service=_FakeService(abstain=True), dataset=dataset, out_dir=tmp_path / "c", run_id="test-c"
    )
    assert report["manifest"]["track"] == "C_abstention"
    assert len(report["per_question"]) == 5
    assert all(row["correct_abstention"] for row in report["per_question"])
    assert "retrieval quality" in " ".join(report["limitations"]).lower()
