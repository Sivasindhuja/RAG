"""Report schema helpers for Phase 1 benchmark infrastructure."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .manifest import write_json


@dataclass
class BenchmarkReport:
    manifest: Dict[str, Any]
    summary: Dict[str, Any]
    per_question: List[Dict[str, Any]]
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def write_report(report: BenchmarkReport, path: str | Path) -> Path:
    return write_json(path, report.to_dict())


def default_limitations() -> List[str]:
    return [
        "End-to-end comparison; not a vector-database isolation study.",
        "Deterministic metrics and LLM-judged metrics must be reported separately.",
        "Historical artifacts are immutable; new runs must use new run IDs/paths.",
        "Suite B abstention subset remains draft_not_independently_verified until independently verified.",
    ]
