"""Phase 1 benchmark runner adapters.

Uses existing RAGService/evaluation components where practical. Does not modify
application runtime behavior, datasets, or historical reports.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.rag_core.evaluation import evidence_for_question

from .corpus import (
    CorpusManifest,
    compute_manifest_hash,
    corpus_relevance_from_manifest,
    export_chroma_chunk_manifest,
    export_weaviate_chunk_manifest,
    load_manifest,
    verify_manifest,
    write_manifest,
)
from .datasets import SuiteADataset, SuiteBDataset, SuiteBAnswerableDataset, SuiteCDataset
from .manifest import CorpusSnapshotRef, build_manifest, utc_now_iso, write_json
from .metrics import (
    compute_citation_recall,
    compute_deterministic_metrics,
    compute_extractive_statement_support,
    compute_expanded_context_metrics,
    compute_retrieval_metrics_for_question,
    compute_selected_citation_precision,
)
from .normalization import normalize_response_for_evaluation
from .reports import BenchmarkReport, default_limitations, write_report
from .contract import DataValidationError


def _git_commit() -> Optional[str]:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        return None
    return None


def _git_dirty() -> Optional[bool]:
    try:
        r = subprocess.run(["git", "status", "--short"], capture_output=True, text=True, check=False)
        if r.returncode == 0:
            return bool(r.stdout.strip())
    except Exception:
        return None
    return None


def _resp_to_dict(resp: Any) -> Dict[str, Any]:
    if hasattr(resp, "model_dump"):
        return resp.model_dump()
    if hasattr(resp, "dict"):
        return resp.dict()
    if isinstance(resp, dict):
        return resp
    raise TypeError(f"Unsupported response type: {type(resp)}")


def _total_ms(resp_dict: Dict[str, Any]) -> Optional[float]:
    timings = resp_dict.get("timings_ms") or {}
    if timings:
        try:
            return round(sum(float(v) for v in timings.values()), 4)
        except Exception:
            pass
    return None


def _safe_error_description(exc: Exception, limit: int = 500) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    msg = msg.replace("\n", " ").strip()
    return msg[:limit]


def _question_error_row(*, suite: str, answerable: bool, question_id: str, question: str, exc: Exception, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    err = {
        "type": type(exc).__name__,
        "message": _safe_error_description(exc),
    }
    if isinstance(exc, DataValidationError):
        err["code"] = exc.code
        err["details"] = exc.details
    row = {
        "suite": suite,
        "answerable": answerable,
        "question_id": question_id,
        "question": question,
        "status": "error",
        "abstained": False,
        "failed": True,
        "total_ms": None,
        "error": err,
        "metrics_available": False,
    }
    if extra:
        row.update(extra)
    return row


def export_corpus_manifest_for_service(service: Any, out_path: str | Path, *, include_text: bool = True) -> Dict[str, Any]:
    """Export corpus manifest for the configured service backend.

    Chroma: exports from local persistent collection without loading embedding model.
    Weaviate: requires live configured client/credentials; if unavailable, returns
    unavailable status with reason. Does not approximate/fabricate.
    """
    cfg = service.config
    backend = (getattr(cfg, "retriever_backend", "weaviate") or "weaviate").lower()
    out_path = Path(out_path)

    if backend == "chroma":
        manifest = export_chroma_chunk_manifest(
            persist_dir=cfg.persist_dir,
            collection_name=cfg.collection_name,
            chunking_config={
                "strategy": cfg.chunk_strategy,
                "chunk_size": cfg.chunk_size,
                "chunk_overlap": cfg.chunk_overlap,
            },
            embedding_model=cfg.embedding_model,
            include_text=include_text,
        )
        errors = verify_manifest(manifest)
        if errors:
            return {"ok": False, "backend": backend, "errors": errors}
        write_manifest(manifest, out_path)
        return {
            "ok": True,
            "backend": backend,
            "manifest_path": str(out_path.as_posix()),
            "manifest_sha256": manifest.manifest_sha256,
            "chunk_count": manifest.chunk_count,
            "collection_name": manifest.collection_name,
        }

    if backend == "weaviate":
        # Verify capability/config without exposing secrets.
        url = (getattr(cfg, "weaviate_url", None) or "").strip()
        api_key = (getattr(cfg, "weaviate_api_key", None) or "").strip()
        collection = (getattr(cfg, "weaviate_collection", None) or "").strip()
        if not (url and api_key and collection):
            return {
                "ok": False,
                "backend": backend,
                "available": False,
                "reason": "missing_weaviate_credentials_or_collection",
                "notes": "Weaviate manifest export requires live credentials/config; nDCG unavailable for this run.",
            }
        try:
            retriever = service.weaviate_retriever
            client = retriever.client
            manifest = export_weaviate_chunk_manifest(
                client,
                collection,
                chunking_config={
                    "strategy": cfg.chunk_strategy,
                    "chunk_size": cfg.chunk_size,
                    "chunk_overlap": cfg.chunk_overlap,
                },
                embedding_model=getattr(cfg, "weaviate_embedding_model", None),
                include_text=include_text,
            )
            errors = verify_manifest(manifest)
            if errors:
                return {"ok": False, "backend": backend, "errors": errors}
            write_manifest(manifest, out_path)
            return {
                "ok": True,
                "backend": backend,
                "manifest_path": str(out_path.as_posix()),
                "manifest_sha256": manifest.manifest_sha256,
                "chunk_count": manifest.chunk_count,
                "collection_name": collection,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "backend": backend,
                "available": False,
                "reason": f"weaviate_export_failed:{type(exc).__name__}",
                "error": str(exc),
                "notes": "Do not approximate/fabricate relevance judgments; mark nDCG unavailable for this run.",
            }

    return {"ok": False, "backend": backend, "reason": "unsupported_backend"}


def run_suite_a_deterministic(
    *,
    service: Any,
    dataset: SuiteADataset,
    out_dir: str | Path,
    run_id: str,
    k: int = 5,
    architecture_label: str = "unspecified",
    corpus_manifest_path: Optional[str | Path] = None,
    generation_mode: str = "extractive",
    retrieval_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Suite A deterministic benchmark (Track A) against a configured service.

    nDCG is computed only when a valid corpus manifest is provided. If unavailable,
    nDCG is marked unavailable with reason.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_manifest: Optional[CorpusManifest] = None
    corpus_relevance: Optional[Dict[str, Any]] = None
    corpus_snapshot_ref: Optional[CorpusSnapshotRef] = None
    if corpus_manifest_path:
        corpus_manifest = load_manifest(corpus_manifest_path)
        errors = verify_manifest(corpus_manifest)
        if errors:
            raise ValueError(f"Corpus manifest invalid: {errors}")
        corpus_manifest.manifest_sha256 = corpus_manifest.manifest_sha256 or compute_manifest_hash(corpus_manifest)
        evidence_for_relevance = list(dataset.raw_evidence or [])
        if not evidence_for_relevance:
            # B4 fallback: use validated/available canonical evidence objects from questions
            for q in dataset.questions:
                for ev in (q.evidence_units or []):
                    if isinstance(ev, dict):
                        if ev.get("question_id") and ev.get("source") and ev.get("start_offset") is not None and ev.get("end_offset") is not None:
                            evidence_for_relevance.append(ev)
                    else:
                        evidence_for_relevance.append(ev)
        corpus_relevance = corpus_relevance_from_manifest(corpus_manifest, evidence_for_relevance)
        if not evidence_for_relevance:
            corpus_relevance = None
        corpus_snapshot_ref = CorpusSnapshotRef(
            corpus_snapshot_id=corpus_manifest.corpus_snapshot_id,
            corpus_snapshot_hash=corpus_manifest.manifest_sha256,
            index_id_or_collection=corpus_manifest.collection_name,
            chunk_manifest_path=str(Path(corpus_manifest_path).as_posix()),
            chunk_manifest_sha256=corpus_manifest.manifest_sha256,
            chunk_count=corpus_manifest.chunk_count,
            embedding_model=corpus_manifest.embedding_model,
            chunking_config=corpus_manifest.chunking_config,
        )

    rows: List[Dict[str, Any]] = []
    for q in dataset.questions:
        try:
            resp = service.query(q.question, mode=generation_mode, top_k=k, retrieval_mode=retrieval_mode)
            rd = _resp_to_dict(resp)
            eval_rd = normalize_response_for_evaluation(rd)
            evidence = evidence_for_question(dataset.raw_evidence, q.question_id)
            if not evidence:
                # B4/B6 fallback: use question evidence units if available
                evidence = list(q.evidence_units or [])
            if not evidence:
                rows.append(_question_error_row(
                    suite="A", answerable=True, question_id=q.question_id, question=q.question,
                    exc=ValueError("missing_evidence_units"),
                    extra={"total_ms": _total_ms(rd), "raw_response": rd, "data_error": "missing_evidence_units"},
                ))
                continue
            retrieved = eval_rd.get("retrieved") or []
            citations = eval_rd.get("citations") or []
            statements = eval_rd.get("statements") or []
            retrieval = compute_retrieval_metrics_for_question(retrieved, evidence, k=k, corpus_relevance=corpus_relevance, question_id=q.question_id)
            scp = compute_selected_citation_precision(citations, evidence)
            cit_recall = compute_citation_recall(citations, evidence)
            stmt_support = compute_extractive_statement_support(statements, evidence)
            debug = rd.get("debug") or {}
            expansion_debug = debug.get("expansion_debug") or {}
            expanded_ids = expansion_debug.get("expanded_chunk_ids") or []
            initial_ids = [str(item.get("chunk_id")) for item in retrieved if isinstance(item, dict) and item.get("chunk_id")]
            expanded_context_metrics = None
            if corpus_manifest is not None and initial_ids:
                expanded_context_metrics = compute_expanded_context_metrics(
                    initial_ids, expanded_ids, corpus_manifest.chunks, evidence
                )
            abstained = bool(rd.get("abstained")) or rd.get("status") == "abstained"
            failed = rd.get("status") == "error"
            row = {
                "suite": "A",
                "answerable": True,
                "question_id": q.question_id,
                "question": q.question,
                "status": rd.get("status"),
                "abstained": abstained,
                "failed": failed,
                "total_ms": _total_ms(rd),
                "retrieved": retrieval,
                **{k2: retrieval.get(k2) for k2 in retrieval.keys() if k2.startswith("recall@") or k2.startswith("precision@") or k2.startswith("f1@") or k2.startswith("mrr@") or k2.startswith("ndcg@") or k2.startswith("hit_rate@") or k2.startswith("retrieved_context_precision@")},
                "evidence_coverage": retrieval.get("evidence_coverage"),
                "selected_citation_precision": scp,
                "citation_recall": cit_recall,
                "extractive_statement_support": stmt_support,
                "expanded_context_metrics": expanded_context_metrics,
                "raw_response": rd,
            }
            if failed:
                row["error"] = {"type": "query_error_status", "message": "service returned status=error"}
            rows.append(row)
        except Exception as exc:  # noqa: BLE001
            rows.append(_question_error_row(
                suite="A", answerable=True, question_id=q.question_id, question=q.question, exc=exc,
            ))

    summary = compute_deterministic_metrics(question_rows=rows, k=k)
    expansion_rows = [r.get("expanded_context_metrics") for r in rows if r.get("expanded_context_metrics")]
    if expansion_rows:
        def _mean_coverage(path: str) -> Optional[float]:
            vals = []
            for item in expansion_rows:
                node: Any = item
                for part in path.split("."):
                    node = node.get(part) if isinstance(node, dict) else None
                value = node.get("evidence_coverage") if isinstance(node, dict) else None
                if isinstance(value, (int, float)):
                    vals.append(float(value))
            return round(sum(vals) / len(vals), 4) if vals else None
        summary["expanded_context_evaluation"] = {
            "question_count": len(expansion_rows),
            "mean_initial_evidence_coverage": _mean_coverage("initial_retrieval"),
            "mean_expanded_only_evidence_coverage": _mean_coverage("expanded_only"),
            "mean_assembled_context_evidence_coverage": _mean_coverage("assembled_context"),
            "definition": "Diagnostic only; does not replace canonical top-K retrieval metrics.",
        }
    prov = dataset.provenance
    manifest = build_manifest(
        run_id=run_id,
        suite_id=prov.dataset_id,
        suite_version=prov.dataset_version,
        dataset_path=prov.dataset_path,
        dataset_sha256=prov.dataset_sha256,
        ground_truth_path=prov.ground_truth_path,
        ground_truth_sha256=prov.ground_truth_sha256,
        verification_status=prov.verification_status,
        track="A_deterministic",
        architecture_label=architecture_label,
        config={
            "k": k,
            "generation_mode": generation_mode,
            "retrieval_mode": retrieval_mode,
            "context_definition": "retrieved_top_k",
            "latency_aggregation_policy": "both",
        },
        corpus_snapshot=corpus_snapshot_ref,
        outputs={
            "raw_results_path": str((out_dir / "per_question.json").as_posix()),
            "summary_path": str((out_dir / "summary.json").as_posix()),
            "report_path": str((out_dir / "report.json").as_posix()),
        },
        git_commit=_git_commit(),
        git_dirty=_git_dirty(),
        source_pdf_path=prov.source_pdf_path,
        source_pdf_sha256=prov.source_pdf_sha256,
        notes={
            "ndcg_available": corpus_snapshot_ref is not None,
            "ndcg_unavailable_reason": None if corpus_snapshot_ref is not None else "missing_corpus_manifest",
        },
    )

    report = BenchmarkReport(
        manifest=manifest.to_dict(),
        summary=summary,
        per_question=rows,
        diagnostics={"corpus_manifest_path": str(Path(corpus_manifest_path).as_posix()) if corpus_manifest_path else None},
        limitations=default_limitations() + (["nDCG unavailable: missing corpus manifest/snapshot."] if corpus_snapshot_ref is None else []),
    )
    write_json(out_dir / "per_question.json", {"rows": rows})
    write_json(out_dir / "summary.json", summary)
    write_report(report, out_dir / "report.json")
    write_json(out_dir / "manifest.json", manifest.to_dict())
    return report.to_dict()


def run_suite_b_abstention(
    *,
    service: Any,
    dataset: SuiteBDataset,
    out_dir: str | Path,
    run_id: str,
    k: int = 5,
    architecture_label: str = "unspecified",
    generation_mode: str = "extractive",
    retrieval_mode: Optional[str] = None,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for q in dataset.questions:
        try:
            resp = service.query(q.question, mode=generation_mode, top_k=k, retrieval_mode=retrieval_mode)
            rd = _resp_to_dict(resp)
            abstained = bool(rd.get("abstained")) or rd.get("status") == "abstained"
            failed = rd.get("status") == "error"
            row = {
                "suite": "B",
                "answerable": False,
                "question_id": q.id,
                "question": q.question,
                "category": q.category,
                "abstention_expected": q.abstention_expected,
                "status": rd.get("status"),
                "abstained": abstained,
                "correct_abstention": abstained if q.abstention_expected else (not abstained),
                "failed": failed,
                "total_ms": _total_ms(rd),
                "raw_response": rd,
            }
            if failed:
                row["error"] = {"type": "query_error_status", "message": "service returned status=error"}
            rows.append(row)
        except Exception as exc:  # noqa: BLE001
            rows.append(_question_error_row(
                suite="B", answerable=False, question_id=q.id, question=q.question, exc=exc,
                extra={"category": q.category, "abstention_expected": q.abstention_expected, "correct_abstention": False},
            ))
    summary = compute_deterministic_metrics(question_rows=rows, k=k)
    prov = dataset.provenance
    manifest = build_manifest(
        run_id=run_id,
        suite_id=prov.dataset_id,
        suite_version=prov.dataset_version,
        dataset_path=prov.dataset_path,
        dataset_sha256=prov.dataset_sha256,
        ground_truth_path=prov.ground_truth_path,
        ground_truth_sha256=prov.ground_truth_sha256,
        verification_status=prov.verification_status,
        track="abstention",
        architecture_label=architecture_label,
        config={"k": k, "generation_mode": generation_mode, "retrieval_mode": retrieval_mode},
        corpus_snapshot=None,
        outputs={
            "raw_results_path": str((out_dir / "per_question.json").as_posix()),
            "summary_path": str((out_dir / "summary.json").as_posix()),
            "report_path": str((out_dir / "report.json").as_posix()),
        },
        git_commit=_git_commit(),
        git_dirty=_git_dirty(),
        notes={"suite_b_draft_status_preserved": True},
    )
    report = BenchmarkReport(
        manifest=manifest.to_dict(),
        summary=summary,
        per_question=rows,
        diagnostics={},
        limitations=default_limitations() + ["Suite B is draft_not_independently_verified; abstention results are diagnostic only."],
    )
    write_json(out_dir / "per_question.json", {"rows": rows})
    write_json(out_dir / "summary.json", summary)
    write_report(report, out_dir / "report.json")
    write_json(out_dir / "manifest.json", manifest.to_dict())
    return report.to_dict()


def run_suite_b_answerable_deterministic(
    *, service: Any, dataset: SuiteBAnswerableDataset, out_dir: str | Path,
    run_id: str, k: int = 5, architecture_label: str = "unspecified",
    generation_mode: str = "extractive", retrieval_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Run deterministic retrieval/grounding metrics for Suite B answerable items.

    The suite is draft; results are diagnostic and must not be treated as a
    frozen release gate until the dataset is independently reviewed.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for q in dataset.questions:
        try:
            resp = service.query(q.question, mode=generation_mode, top_k=k, retrieval_mode=retrieval_mode)
            rd = _resp_to_dict(resp)
            ev_rd = normalize_response_for_evaluation(rd)
            evidence = list(q.required_evidence_units)
            retrieved = ev_rd.get("retrieved") or []
            citations = ev_rd.get("citations") or []
            statements = ev_rd.get("statements") or []
            retrieval = compute_retrieval_metrics_for_question(retrieved, evidence, k=k, question_id=q.question_id)
            scp = compute_selected_citation_precision(citations, evidence)
            cit_recall = compute_citation_recall(citations, evidence)
            stmt_support = compute_extractive_statement_support(statements, evidence)
            abstained = bool(rd.get("abstained")) or rd.get("status") == "abstained"
            failed = rd.get("status") == "error"
            row = {
                "suite": "B_answerable", "answerable": True, "question_id": q.question_id,
                "question": q.question, "category_tags": q.category_tags,
                "status": rd.get("status"), "abstained": abstained, "failed": failed,
                "total_ms": _total_ms(rd), "retrieved": retrieval,
                **{key: retrieval.get(key) for key in retrieval if key.startswith(("recall@", "precision@", "f1@", "mrr@", "ndcg@", "hit_rate@", "retrieved_context_precision@"))},
                "evidence_coverage": retrieval.get("evidence_coverage"),
                "selected_citation_precision": scp, "citation_recall": cit_recall,
                "extractive_statement_support": stmt_support, "raw_response": rd,
            }
            if failed:
                row["error"] = {"type": "query_error_status", "message": "service returned status=error"}
            rows.append(row)
        except Exception as exc:  # noqa: BLE001
            rows.append(_question_error_row(suite="B_answerable", answerable=True, question_id=q.question_id, question=q.question, exc=exc))
    summary = compute_deterministic_metrics(question_rows=rows, k=k)
    prov = dataset.provenance
    manifest = build_manifest(
        run_id=run_id, suite_id=prov.dataset_id, suite_version=prov.dataset_version,
        dataset_path=prov.dataset_path, dataset_sha256=prov.dataset_sha256,
        ground_truth_path=prov.ground_truth_path, ground_truth_sha256=prov.ground_truth_sha256,
        verification_status=prov.verification_status, track="B_answerable_deterministic",
        architecture_label=architecture_label,
        config={"k": k, "generation_mode": generation_mode, "retrieval_mode": retrieval_mode, "context_definition": "retrieved_top_k"},
        corpus_snapshot=None, outputs={
            "raw_results_path": str((out_dir / "per_question.json").as_posix()),
            "summary_path": str((out_dir / "summary.json").as_posix()),
            "report_path": str((out_dir / "report.json").as_posix()),
        }, git_commit=_git_commit(), git_dirty=_git_dirty(),
        source_pdf_path=prov.source_pdf_path,
        notes={"suite_status": prov.verification_status, "ndcg_available": False, "ndcg_unavailable_reason": "no_verified_corpus_manifest_supplied"},
    )
    report = BenchmarkReport(manifest=manifest.to_dict(), summary=summary, per_question=rows, diagnostics={},
        limitations=default_limitations() + [f"Suite B answerable status is {prov.verification_status}; results are diagnostic only until independent human review.", "nDCG unavailable without a verified corpus manifest."])
    write_json(out_dir / "per_question.json", {"rows": rows})
    write_json(out_dir / "summary.json", summary)
    write_report(report, out_dir / "report.json")
    write_json(out_dir / "manifest.json", manifest.to_dict())
    return report.to_dict()


def run_suite_c_abstention(
    *, service: Any, dataset: SuiteCDataset, out_dir: str | Path, run_id: str,
    k: int = 5, architecture_label: str = "unspecified",
    generation_mode: str = "extractive", retrieval_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Run abstention-only metrics for Suite C; never mix it into retrieval scores."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for q in dataset.questions:
        try:
            resp = service.query(q.question, mode=generation_mode, top_k=k, retrieval_mode=retrieval_mode)
            rd = _resp_to_dict(resp)
            abstained = bool(rd.get("abstained")) or rd.get("status") == "abstained"
            failed = rd.get("status") == "error"
            rows.append({
                "suite": "C", "answerable": False, "question_id": q.question_id,
                "question": q.question, "category": q.category, "abstention_expected": True,
                "status": rd.get("status"), "abstained": abstained,
                "correct_abstention": abstained, "failed": failed,
                "total_ms": _total_ms(rd), "raw_response": rd,
                **({"error": {"type": "query_error_status", "message": "service returned status=error"}} if failed else {}),
            })
        except Exception as exc:  # noqa: BLE001
            rows.append(_question_error_row(suite="C", answerable=False, question_id=q.question_id, question=q.question, exc=exc,
                extra={"category": q.category, "abstention_expected": True, "correct_abstention": False}))
    summary = compute_deterministic_metrics(question_rows=rows, k=k)
    prov = dataset.provenance
    manifest = build_manifest(
        run_id=run_id, suite_id=prov.dataset_id, suite_version=prov.dataset_version,
        dataset_path=prov.dataset_path, dataset_sha256=prov.dataset_sha256,
        ground_truth_path=prov.ground_truth_path, ground_truth_sha256=prov.ground_truth_sha256,
        verification_status=prov.verification_status, track="C_abstention",
        architecture_label=architecture_label,
        config={"k": k, "generation_mode": generation_mode, "retrieval_mode": retrieval_mode},
        corpus_snapshot=None, outputs={
            "raw_results_path": str((out_dir / "per_question.json").as_posix()),
            "summary_path": str((out_dir / "summary.json").as_posix()),
            "report_path": str((out_dir / "report.json").as_posix()),
        }, git_commit=_git_commit(), git_dirty=_git_dirty(),
        notes={"suite_status": prov.verification_status, "scoring": "abstention_only_no_retrieval_metrics"},
    )
    report = BenchmarkReport(manifest=manifest.to_dict(), summary=summary, per_question=rows, diagnostics={},
        limitations=default_limitations() + [f"Suite C status is {prov.verification_status}; results are diagnostic only until independent human review.", "Suite C is scored only for abstention, not retrieval quality."])
    write_json(out_dir / "per_question.json", {"rows": rows})
    write_json(out_dir / "summary.json", summary)
    write_report(report, out_dir / "report.json")
    write_json(out_dir / "manifest.json", manifest.to_dict())
    return report.to_dict()
