"""Preflight validation and run-plan construction for Suite A Track A benchmarks.

This module is offline-testable. It does not execute retrieval, connect to
databases, or call external models. Actual benchmark execution must be invoked
separately after preflight passes and explicit approval.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.rag_core.document import SourceDocument, extract_source_document

from .contract import (
    METRIC_DEFINITIONS_VERSION,
    SUITE_A_ID,
    SUITE_A_VERIFICATION_STATUS,
    DataValidationError,
)
from .corpus import CorpusManifest, load_manifest, verify_manifest_report
from .datasets import SuiteADataset, load_suite_a, validate_suite_a


class PreflightError(ValueError):
    """Structured preflight failure. Prevents service construction/execution."""

    def __init__(self, message: str, *, code: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "message": str(self), "details": self.details}


SNAPSHOT_ASSURANCE_VERIFIED_LIVE = "verified_live"
SNAPSHOT_ASSURANCE_OPERATOR_ASSERTED = "operator_asserted"
SNAPSHOT_ASSURANCE_UNVERIFIED = "unverified"
ALLOWED_ASSURANCE_MODES = {
    SNAPSHOT_ASSURANCE_VERIFIED_LIVE,
    SNAPSHOT_ASSURANCE_OPERATOR_ASSERTED,
    SNAPSHOT_ASSURANCE_UNVERIFIED,
}

TRACK_A_ALLOWED_RETRIEVAL_MODES = {"dense", "hybrid"}  # hybrid_rerank excluded (Cohere/external)
TRACK_A_ALLOWED_GENERATION_MODES = {"extractive"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SnapshotAssurance:
    mode: str
    manifest_path: str
    manifest_sha256: str
    snapshot_id: str
    collection: str
    operator_assertion_timestamp: Optional[str] = None
    operator_assertion_text: Optional[str] = None
    live_verification: Optional[Dict[str, Any]] = None
    limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PreflightConfig:
    """All inputs required for a Track A preflight."""

    pdf_path: str
    corpus_manifest_path: str
    requested_backend: str  # active backend: weaviate; chroma retained only for historical evaluation compatibility
    requested_collection: str
    report_output_path: str
    snapshot_assurance_mode: str
    operator_assertion_text: Optional[str] = None
    operator_assertion_timestamp: Optional[str] = None
    live_verification: Optional[Dict[str, Any]] = None
    # Runtime config assertions (actual runtime values, not assumed defaults)
    retrieval_mode: str = "hybrid"
    generation_mode: str = "extractive"
    top_k: int = 5
    hybrid_alpha: Optional[float] = None
    bm25_k: Optional[int] = None
    dense_k: Optional[int] = None
    rrf_k: Optional[int] = None
    reranker_enabled: bool = False
    rerank_model: Optional[str] = None
    rerank_candidate_k: Optional[int] = None
    filters: Optional[Dict[str, Any]] = None
    gemini_enabled: bool = False
    cohere_enabled: bool = False
    langfuse_enabled: bool = False
    external_tracing_enabled: bool = False
    allow_external_model_calls: bool = False
    # Optional expected identity checks
    expected_snapshot_id: Optional[str] = None
    expected_manifest_sha256: Optional[str] = None
    expected_embedding_model: Optional[str] = None
    expected_chunk_count: Optional[int] = None
    metric_definition_version: str = METRIC_DEFINITIONS_VERSION
    run_id: Optional[str] = None
    extra_runtime_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PreflightResult:
    ok: bool
    errors: List[Dict[str, Any]]
    warnings: List[str]
    dataset: Optional[SuiteADataset]
    manifest: Optional[CorpusManifest]
    snapshot_assurance: Optional[SnapshotAssurance]
    run_plan: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": self.errors,
            "warnings": self.warnings,
            "dataset_provenance": self.dataset.provenance.to_dict() if self.dataset else None,
            "manifest_summary": {
                "corpus_snapshot_id": self.manifest.corpus_snapshot_id,
                "manifest_sha256": self.manifest.manifest_sha256,
                "collection_name": self.manifest.collection_name,
                "backend": self.manifest.backend,
                "chunk_count": self.manifest.chunk_count,
                "text_inclusion": self.manifest.text_inclusion,
            } if self.manifest else None,
            "snapshot_assurance": self.snapshot_assurance.to_dict() if self.snapshot_assurance else None,
            "run_plan": self.run_plan,
        }


def _is_nonempty_str(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _validate_snapshot_assurance(cfg: PreflightConfig, manifest: CorpusManifest) -> SnapshotAssurance:
    mode = (cfg.snapshot_assurance_mode or "").strip()
    if mode not in ALLOWED_ASSURANCE_MODES:
        raise PreflightError(
            f"Invalid snapshot assurance mode: {mode!r}",
            code="invalid_snapshot_assurance_mode",
            details={"allowed": sorted(ALLOWED_ASSURANCE_MODES)},
        )

    assurance = SnapshotAssurance(
        mode=mode,
        manifest_path=str(Path(cfg.corpus_manifest_path).as_posix()),
        manifest_sha256=str(manifest.manifest_sha256 or ""),
        snapshot_id=str(manifest.corpus_snapshot_id or ""),
        collection=str(manifest.collection_name or ""),
    )

    if mode == SNAPSHOT_ASSURANCE_UNVERIFIED:
        raise PreflightError(
            "Snapshot assurance is unverified. A static manifest cannot prove live DB snapshot identity; provide operator_asserted or verified_live assurance.",
            code="snapshot_assurance_unverified",
            details=assurance.to_dict(),
        )

    if mode == SNAPSHOT_ASSURANCE_OPERATOR_ASSERTED:
        if not _is_nonempty_str(cfg.operator_assertion_text):
            raise PreflightError(
                "operator_assertion_text is required for operator_asserted snapshot assurance.",
                code="missing_operator_assertion_text",
                details=assurance.to_dict(),
            )
        ts = cfg.operator_assertion_timestamp or _utc_now()
        assurance.operator_assertion_timestamp = ts
        assurance.operator_assertion_text = cfg.operator_assertion_text.strip()
        assurance.limitations = [
            "Operator-asserted assurance does not prove the live database currently contains the manifest snapshot.",
            "Collection name/chunk count match alone is not treated as snapshot identity proof.",
        ]
        return assurance

    # verified_live
    lv = cfg.live_verification
    if not isinstance(lv, dict) or lv.get("ok") is not True:
        raise PreflightError(
            "verified_live snapshot assurance requires a supported live verification result with ok=true.",
            code="missing_or_invalid_live_verification",
            details={"live_verification": lv},
        )
    required_checks = ["snapshot_id", "manifest_sha256", "collection"]
    missing = [k for k in required_checks if not lv.get(f"checked_{k}")]
    if missing:
        raise PreflightError(
            "verified_live assurance missing required live identity checks.",
            code="incomplete_live_verification",
            details={"missing_checks": missing, "live_verification": lv},
        )
    # ensure verification matches manifest
    if str(lv.get("snapshot_id")) != str(manifest.corpus_snapshot_id):
        raise PreflightError("Live verification snapshot_id mismatch.", code="live_snapshot_id_mismatch", details={"live": lv.get("snapshot_id"), "manifest": manifest.corpus_snapshot_id})
    if str(lv.get("manifest_sha256")) != str(manifest.manifest_sha256):
        raise PreflightError("Live verification manifest_sha256 mismatch.", code="live_manifest_hash_mismatch", details={"live": lv.get("manifest_sha256"), "manifest": manifest.manifest_sha256})
    if str(lv.get("collection")) != str(manifest.collection_name):
        raise PreflightError("Live verification collection mismatch.", code="live_collection_mismatch", details={"live": lv.get("collection"), "manifest": manifest.collection_name})
    assurance.live_verification = lv
    assurance.limitations = ["Live verification result must come from a supported read-only check; this preflight does not connect to databases."]
    return assurance


def _validate_track_a_config(cfg: PreflightConfig) -> List[str]:
    warnings: List[str] = []
    if (cfg.generation_mode or "").lower() not in TRACK_A_ALLOWED_GENERATION_MODES:
        raise PreflightError(
            "Track A is extractive-only; generation_mode must be 'extractive'.",
            code="invalid_generation_mode_for_track_a",
            details={"generation_mode": cfg.generation_mode},
        )
    if cfg.gemini_enabled or cfg.allow_external_model_calls:
        raise PreflightError(
            "Track A forbids Gemini/external model calls.",
            code="external_model_calls_enabled",
            details={"gemini_enabled": cfg.gemini_enabled, "allow_external_model_calls": cfg.allow_external_model_calls},
        )
    if (cfg.retrieval_mode or "").lower() not in TRACK_A_ALLOWED_RETRIEVAL_MODES:
        raise PreflightError(
            "Unsupported retrieval mode for Track A preflight.",
            code="unsupported_retrieval_mode_for_track_a",
            details={"retrieval_mode": cfg.retrieval_mode, "allowed": sorted(TRACK_A_ALLOWED_RETRIEVAL_MODES)},
        )
    if cfg.reranker_enabled or (cfg.rerank_model and str(cfg.rerank_model).strip()) or cfg.cohere_enabled:
        raise PreflightError(
            "Track A forbids Cohere/reranking external calls.",
            code="reranker_enabled",
            details={"reranker_enabled": cfg.reranker_enabled, "rerank_model": cfg.rerank_model, "cohere_enabled": cfg.cohere_enabled},
        )
    if cfg.langfuse_enabled or cfg.external_tracing_enabled:
        raise PreflightError(
            "Track A preflight requires external tracing/export to be disabled unless explicitly supported; Langfuse/external tracing must be off.",
            code="external_tracing_enabled",
            details={"langfuse_enabled": cfg.langfuse_enabled, "external_tracing_enabled": cfg.external_tracing_enabled},
        )
    if cfg.top_k <= 0:
        raise PreflightError("top_k must be positive.", code="invalid_top_k", details={"top_k": cfg.top_k})
    return warnings


def run_preflight(
    cfg: PreflightConfig,
    *,
    document: Optional[SourceDocument] = None,
    manifest: Optional[CorpusManifest] = None,
) -> PreflightResult:
    errors: List[Dict[str, Any]] = []
    warnings: List[str] = []
    dataset: Optional[SuiteADataset] = None
    loaded_manifest: Optional[CorpusManifest] = manifest
    assurance: Optional[SnapshotAssurance] = None

    def add_error(code: str, message: str, details: Optional[Dict[str, Any]] = None):
        errors.append({"code": code, "message": message, "details": details or {}})

    # Report output path
    try:
        out = Path(cfg.report_output_path)
        if not str(cfg.report_output_path).strip():
            add_error("invalid_report_output_path", "report_output_path is required")
        else:
            # do not create; just validate path shape
            _ = out.as_posix()
    except Exception as exc:  # noqa: BLE001
        add_error("invalid_report_output_path", f"Invalid report_output_path: {exc}")

    # Track A config
    try:
        warnings.extend(_validate_track_a_config(cfg))
    except PreflightError as exc:
        add_error(exc.code, str(exc), exc.details)

    # PDF / evidence mapping
    pdf_path = Path(cfg.pdf_path)
    if document is None:
        if not pdf_path.exists():
            add_error("missing_pdf", f"PDF not found: {pdf_path.as_posix()}", {"pdf_path": pdf_path.as_posix()})
        else:
            try:
                document = extract_source_document(pdf_path)
            except Exception as exc:  # noqa: BLE001
                add_error("pdf_load_failed", f"Failed to load PDF: {type(exc).__name__}: {exc}", {"pdf_path": pdf_path.as_posix()})
    if document is not None:
        try:
            dataset = load_suite_a(document=document, source_pdf_path=str(pdf_path))
            ds_errors = validate_suite_a(dataset)
            if ds_errors:
                add_error("suite_a_validation_failed", "Suite A validation failed.", {"errors": ds_errors})
            # explicit checks
            qids = [q.question_id for q in dataset.questions]
            if len(qids) != 15 or len(set(qids)) != 15:
                add_error("invalid_suite_a_question_count", "Suite A must have 15 unique questions.", {"count": len(qids), "unique": len(set(qids))})
            ev_count = sum(len(q.evidence_units) for q in dataset.questions)
            if ev_count != 20:
                add_error("invalid_suite_a_evidence_count", "Suite A must have 20 mapped evidence units.", {"count": ev_count})
        except DataValidationError as exc:
            add_error(exc.code, str(exc), exc.details)
        except Exception as exc:  # noqa: BLE001
            add_error("suite_a_load_failed", f"Failed to load/map Suite A: {type(exc).__name__}: {exc}")

    # Manifest
    manifest_path = Path(cfg.corpus_manifest_path)
    if loaded_manifest is None:
        if not str(cfg.corpus_manifest_path).strip():
            add_error("missing_manifest_path", "corpus_manifest_path is required.")
        elif not manifest_path.exists():
            add_error("missing_manifest", f"Manifest not found: {manifest_path.as_posix()}", {"manifest_path": manifest_path.as_posix()})
        else:
            try:
                loaded_manifest = load_manifest(manifest_path)
            except Exception as exc:  # noqa: BLE001
                add_error("manifest_load_failed", f"Failed to load manifest: {type(exc).__name__}: {exc}", {"manifest_path": manifest_path.as_posix()})
    if loaded_manifest is not None:
        try:
            report = verify_manifest_report(loaded_manifest)
            if not report.get("ok"):
                add_error("manifest_integrity_failed", "Manifest integrity validation failed.", {"errors": report.get("errors"), "warnings": report.get("warnings")})
            warnings.extend(report.get("warnings") or [])
        except Exception as exc:  # noqa: BLE001
            add_error("manifest_verification_failed", f"Manifest verification failed: {type(exc).__name__}: {exc}")

        # backend/collection/identity checks
        if str(loaded_manifest.backend).lower() != str(cfg.requested_backend).lower():
            add_error("manifest_backend_mismatch", "Manifest backend does not match requested backend.", {"manifest_backend": loaded_manifest.backend, "requested_backend": cfg.requested_backend})
        if str(loaded_manifest.collection_name) != str(cfg.requested_collection):
            add_error("manifest_collection_mismatch", "Manifest collection does not match requested collection.", {"manifest_collection": loaded_manifest.collection_name, "requested_collection": cfg.requested_collection})
        if cfg.expected_snapshot_id and str(loaded_manifest.corpus_snapshot_id) != str(cfg.expected_snapshot_id):
            add_error("manifest_snapshot_id_mismatch", "Manifest snapshot ID mismatch.", {"manifest": loaded_manifest.corpus_snapshot_id, "expected": cfg.expected_snapshot_id})
        if cfg.expected_manifest_sha256 and str(loaded_manifest.manifest_sha256) != str(cfg.expected_manifest_sha256):
            add_error("manifest_hash_mismatch", "Manifest hash mismatch.", {"manifest": loaded_manifest.manifest_sha256, "expected": cfg.expected_manifest_sha256})
        if cfg.expected_chunk_count is not None and int(loaded_manifest.chunk_count) != int(cfg.expected_chunk_count):
            add_error("manifest_chunk_count_mismatch", "Manifest chunk count mismatch.", {"manifest": loaded_manifest.chunk_count, "expected": cfg.expected_chunk_count})
        if cfg.expected_embedding_model and str(loaded_manifest.embedding_model) != str(cfg.expected_embedding_model):
            add_error("manifest_embedding_model_mismatch", "Manifest embedding model mismatch.", {"manifest": loaded_manifest.embedding_model, "expected": cfg.expected_embedding_model})

        # snapshot assurance
        try:
            assurance = _validate_snapshot_assurance(cfg, loaded_manifest)
        except PreflightError as exc:
            add_error(exc.code, str(exc), exc.details)

    # Build run plan (no execution). Even if errors exist, include partial plan for diagnostics.
    run_plan = {
        "track": "A_deterministic",
        "suite_id": SUITE_A_ID,
        "suite_verification_status": SUITE_A_VERIFICATION_STATUS,
        "metric_definition_version": cfg.metric_definition_version,
        "pdf_path": str(Path(cfg.pdf_path).as_posix()),
        "pdf_sha256": _sha256_file(Path(cfg.pdf_path)) if Path(cfg.pdf_path).exists() else None,
        "corpus_manifest_path": str(Path(cfg.corpus_manifest_path).as_posix()) if cfg.corpus_manifest_path else None,
        "requested_backend": cfg.requested_backend,
        "requested_collection": cfg.requested_collection,
        "report_output_path": str(Path(cfg.report_output_path).as_posix()) if cfg.report_output_path else None,
        "config": {
            "retrieval_mode": cfg.retrieval_mode,
            "generation_mode": cfg.generation_mode,
            "top_k": cfg.top_k,
            "hybrid_alpha": cfg.hybrid_alpha,
            "bm25_k": cfg.bm25_k,
            "dense_k": cfg.dense_k,
            "rrf_k": cfg.rrf_k,
            "reranker_enabled": cfg.reranker_enabled,
            "rerank_model": cfg.rerank_model,
            "rerank_candidate_k": cfg.rerank_candidate_k,
            "filters": cfg.filters,
            "gemini_enabled": cfg.gemini_enabled,
            "cohere_enabled": cfg.cohere_enabled,
            "langfuse_enabled": cfg.langfuse_enabled,
            "external_tracing_enabled": cfg.external_tracing_enabled,
            "allow_external_model_calls": cfg.allow_external_model_calls,
            **cfg.extra_runtime_config,
        },
        "snapshot_assurance": assurance.to_dict() if assurance else {"mode": cfg.snapshot_assurance_mode},
        "provenance": {
            "dataset_hash": dataset.provenance.dataset_sha256 if dataset else None,
            "ground_truth_hash": dataset.provenance.ground_truth_sha256 if dataset else None,
            "manifest_sha256": loaded_manifest.manifest_sha256 if loaded_manifest else None,
            "snapshot_id": loaded_manifest.corpus_snapshot_id if loaded_manifest else None,
            "text_inclusion": loaded_manifest.text_inclusion if loaded_manifest else None,
        },
        "limitations": [
            "A static manifest cannot prove the live database currently contains the same snapshot; operator_asserted or verified_live assurance is required and recorded.",
            "verified_live requires a supported read-only live verification result; this preflight does not connect to databases.",
            "Track A is extractive-only and forbids external model/reranker/tracing calls.",
        ],
    }

    return PreflightResult(
        ok=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        dataset=dataset,
        manifest=loaded_manifest,
        snapshot_assurance=assurance,
        run_plan=run_plan,
    )


def require_preflight_ok(result: PreflightResult) -> PreflightResult:
    if not result.ok:
        raise PreflightError(
            "Preflight failed; benchmark execution blocked.",
            code="preflight_failed",
            details={"errors": result.errors, "warnings": result.warnings},
        )
    return result
