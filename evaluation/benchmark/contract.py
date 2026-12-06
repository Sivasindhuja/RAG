"""Benchmark contract constants and schema versions.

Contract-only decisions implemented here follow the accepted Phase 0 contract
revision. This module must not alter runtime application behavior.
"""

from __future__ import annotations

METRIC_DEFINITIONS_VERSION = "phase2_2_v1"

SUITE_A_ID = "exp001_primary_v1"
SUITE_A_DEFAULT_QUESTIONS = "tests/fixtures/exp001/exp001_questions.csv"
SUITE_A_DEFAULT_GROUND_TRUTH = "tests/fixtures/exp001/exp001_ground_truth.json"
SUITE_A_VERIFICATION_STATUS = "verified_fixture_exp001"

SUITE_B_ID = "ci_unanswerable_subset_v1_draft"
SUITE_B_DEFAULT_DATASET = "evaluation/ci_golden_dataset.json"
SUITE_B_VERIFICATION_STATUS = "draft_not_independently_verified"

SUITE_B_ANSWERABLE_ID = "suite_b_edge_answerable_v4_draft"
SUITE_B_ANSWERABLE_DEFAULT_DATASET = "evaluation/drafts/suite_b_edge_case_answerable_draft_v4.json"
SUITE_C_ID = "suite_c_unanswerable_v1_draft"
SUITE_C_DEFAULT_DATASET = "evaluation/drafts/suite_c_unanswerable_draft_v1.json"

# Canonical metric names. Aliases are documented but not scored independently.
METRIC_RECALL_AT_K = "recall@k"
METRIC_PRECISION_AT_K = "precision@k"
METRIC_F1_AT_K = "f1@k"
METRIC_MRR_AT_K = "mrr@k"
METRIC_NDCG_AT_K = "ndcg@k"
METRIC_HIT_RATE_AT_K = "hit_rate@k"
METRIC_EVIDENCE_COVERAGE = "evidence_coverage"
METRIC_RETRIEVED_CONTEXT_PRECISION = "retrieved_context_precision@k"
METRIC_SELECTED_CITATION_PRECISION = "selected_citation_precision"
METRIC_CITATION_RECALL = "citation_recall"
METRIC_EXTRACTIVE_STATEMENT_SUPPORT = "extractive_statement_support"
METRIC_ABSTENTION_ACCURACY = "abstention_accuracy"
METRIC_FALSE_ABSTENTION_RATE = "false_abstention_rate"
METRIC_FAILURE_RATE = "failure_rate"

# Historical/backward-compatible aliases. Do not report as independent metrics.
ALIASES = {
    METRIC_EVIDENCE_COVERAGE: [METRIC_RECALL_AT_K, "context_recall_retrieved"],
    METRIC_RETRIEVED_CONTEXT_PRECISION: [METRIC_PRECISION_AT_K],
    METRIC_SELECTED_CITATION_PRECISION: ["citation_support_rate", "citation_precision"],
}

IDENTITY_NOTES = {
    "evidence_coverage_recall_at_k": (
        "Evidence Coverage is identical to Recall@K under the current "
        "evidence-unit overlap definition: covered_required_evidence_units / "
        "required_evidence_units over retrieved top-K chunks."
    ),
    "deterministic_context_recall_retrieved": (
        "Deterministic Context Recall is identical to Evidence Coverage/Recall@K "
        "only when context is defined as the retrieved top-K chunk set against "
        "canonical evidence units. Selected/post-retrieval context recall is a "
        "different metric and must be named separately."
    ),
    "citation_precision_support_rate": (
        "Citation Precision is identical to historical Citation Support Rate "
        "under the current canonical-evidence overlap definition: "
        "supported_citations / deduped_total_citations. Canonical name is "
        "Selected-Citation Precision/Citation Precision; citation_support_rate "
        "is a backward-compatible alias."
    ),
}

NDCG_RELEVANCE_SOURCE = "corpus_canonical_evidence_overlap"

class DataValidationError(ValueError):
    """Structured data-validation error for benchmark inputs/mapping."""

    def __init__(self, message: str, *, code: str, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}

    def to_dict(self) -> dict:
        return {"code": self.code, "message": str(self), "details": self.details}


# Phase 2.2 denominator/aggregation policy (explicit)
DENOMINATOR_POLICY = {
    "retrieval_metrics": "Aggregate over successful, applicable answerable questions only; failed questions excluded from numerators and denominators but counted in Failure Rate.",
    "false_abstention_rate": "Denominator includes successful answerable questions only; failed answerable rows excluded and reported separately.",
    "abstention_accuracy": "Denominator includes successful unanswerable questions only; failed unanswerable rows excluded and reported separately; failures are never classified as successful abstentions.",
    "latency_percentiles": "Linear interpolation percentile on sorted successful latency observations: idx=(n-1)*p, p50=p=0.5, p95=p=0.95; failed/missing latencies excluded and counted separately.",
}
