"""Run manifest and report schema helpers for Phase 1 benchmark infrastructure."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .contract import METRIC_DEFINITIONS_VERSION


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class CorpusSnapshotRef:
    corpus_snapshot_id: str
    corpus_snapshot_hash: str
    index_id_or_collection: str
    chunk_manifest_path: str
    chunk_manifest_sha256: str
    chunk_count: int
    embedding_model: Optional[str] = None
    embedding_dimension: Optional[int] = None
    chunking_config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RunManifest:
    run_id: str
    timestamp_utc: str
    git_commit: Optional[str]
    git_dirty: Optional[bool]
    suite_id: str
    suite_version: str
    dataset_path: str
    dataset_sha256: str
    ground_truth_path: Optional[str]
    ground_truth_sha256: Optional[str]
    verification_status: str
    source_pdf_path: Optional[str]
    source_pdf_sha256: Optional[str]
    track: str
    architecture_label: str
    config: Dict[str, Any]
    corpus_snapshot: Optional[CorpusSnapshotRef]
    metrics: Dict[str, Any]
    outputs: Dict[str, Any]
    historical_provenance_ref: Optional[str] = None
    secrets_redacted: bool = True
    notes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.corpus_snapshot is not None:
            d["corpus_snapshot"] = self.corpus_snapshot.to_dict()
        return d


def build_manifest(
    *,
    run_id: str,
    suite_id: str,
    suite_version: str,
    dataset_path: str,
    dataset_sha256: str,
    ground_truth_path: Optional[str],
    ground_truth_sha256: Optional[str],
    verification_status: str,
    track: str,
    architecture_label: str,
    config: Dict[str, Any],
    corpus_snapshot: Optional[CorpusSnapshotRef],
    outputs: Dict[str, Any],
    git_commit: Optional[str] = None,
    git_dirty: Optional[bool] = None,
    source_pdf_path: Optional[str] = None,
    source_pdf_sha256: Optional[str] = None,
    historical_provenance_ref: Optional[str] = None,
    notes: Optional[Dict[str, Any]] = None,
) -> RunManifest:
    metrics = {
        "metric_definitions_version": METRIC_DEFINITIONS_VERSION,
        "nDCG_relevance_source": "corpus_canonical_evidence_overlap",
        "context_definition": config.get("context_definition", "retrieved_top_k"),
        "latency_aggregation_policy": config.get("latency_aggregation_policy", "both"),
    }
    return RunManifest(
        run_id=run_id,
        timestamp_utc=utc_now_iso(),
        git_commit=git_commit,
        git_dirty=git_dirty,
        suite_id=suite_id,
        suite_version=suite_version,
        dataset_path=dataset_path,
        dataset_sha256=dataset_sha256,
        ground_truth_path=ground_truth_path,
        ground_truth_sha256=ground_truth_sha256,
        verification_status=verification_status,
        source_pdf_path=source_pdf_path,
        source_pdf_sha256=source_pdf_sha256,
        track=track,
        architecture_label=architecture_label,
        config=config,
        corpus_snapshot=corpus_snapshot,
        metrics=metrics,
        outputs=outputs,
        historical_provenance_ref=historical_provenance_ref,
        secrets_redacted=True,
        notes=notes or {},
    )


def write_json(path: str | Path, payload: Dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p
