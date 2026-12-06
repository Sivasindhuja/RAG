"""Phase 1 benchmark infrastructure (contract-driven, deterministic-first).

This package adds evaluation/benchmark tooling without changing application
runtime behavior, canonical datasets, or historical evaluation artifacts.
"""

from .datasets import (
    SuiteADataset,
    SuiteBDataset,
    SuiteBAnswerableDataset,
    SuiteCDataset,
    load_suite_a,
    load_suite_b,
    load_suite_b_answerable,
    load_suite_c_unanswerable,
    validate_suite_a,
    validate_suite_b,
    validate_suite_b_answerable,
    validate_suite_c_unanswerable,
)
from .metrics import compute_deterministic_metrics

__all__ = [
    "SuiteADataset",
    "SuiteBDataset",
    "SuiteBAnswerableDataset",
    "SuiteCDataset",
    "load_suite_a",
    "load_suite_b",
    "load_suite_b_answerable",
    "load_suite_c_unanswerable",
    "validate_suite_a",
    "validate_suite_b",
    "validate_suite_b_answerable",
    "validate_suite_c_unanswerable",
    "compute_deterministic_metrics",
]
