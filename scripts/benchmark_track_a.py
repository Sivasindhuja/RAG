#!/usr/bin/env python
"""Supported Suite A Track A benchmark entry point (extractive-only).

SAFETY: This script performs preflight checks and, only when explicitly invoked
for execution with valid assurance, runs the deterministic benchmark. It does
not modify embeddings/chunking/retrieval algorithms. It refuses unsafe configs.

Static manifest limitation: a manifest cannot prove a live DB currently contains
that snapshot. Execution requires operator_asserted or verified_live assurance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.benchmark.preflight import PreflightConfig, run_preflight, require_preflight_ok  # noqa: E402
from evaluation.benchmark.runner import run_suite_a_deterministic  # noqa: E402
from evaluation.benchmark.manifest import write_json  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Suite A Track A benchmark preflight/execution")
    p.add_argument("--pdf-path", default="data/satcom-ngp.pdf")
    p.add_argument("--manifest-path", required=True, help="Required corpus manifest path (JSON)")
    p.add_argument("--backend", required=True, choices=["chroma", "weaviate"])
    p.add_argument("--collection", required=True)
    p.add_argument("--report-out", required=True, help="Output directory for report artifacts")
    p.add_argument("--run-id", required=True)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--retrieval-mode", default="hybrid", choices=["dense", "hybrid"])
    p.add_argument("--generation-mode", default="extractive", choices=["extractive"])
    p.add_argument("--snapshot-assurance", required=True, choices=["operator_asserted", "verified_live", "unverified"],
                   help="unverified blocks execution. operator_asserted requires --operator-assertion. verified_live requires --live-verification-json.")
    p.add_argument("--operator-assertion", default=None, help="Required for operator_asserted. Explicit confirmation text that manifest represents the corpus used by this run.")
    p.add_argument("--operator-assertion-timestamp", default=None)
    p.add_argument("--live-verification-json", default=None, help="Path to supported live verification result JSON (must include ok=true and checked snapshot/hash/collection). This script does not perform live verification.")
    p.add_argument("--expected-snapshot-id", default=None)
    p.add_argument("--expected-manifest-sha256", default=None)
    p.add_argument("--expected-chunk-count", type=int, default=None)
    p.add_argument("--expected-embedding-model", default=None)
    p.add_argument("--preflight-only", action="store_true", help="Run preflight and write preflight result; do not execute benchmark.")
    p.add_argument("--execute", action="store_true", help="Execute benchmark after preflight passes. Requires separate approval/process; do not use casually.")
    p.add_argument("--architecture-label", default="unspecified")
    # explicit runtime config assertions
    p.add_argument("--hybrid-alpha", type=float, default=None)
    p.add_argument("--chunk-size", type=int, default=None)
    p.add_argument("--chunk-overlap", type=int, default=None)
    p.add_argument("--chunk-strategy", default=None)
    p.add_argument("--bm25-k", type=int, default=None)
    p.add_argument("--dense-k", type=int, default=None)
    p.add_argument("--rrf-k", type=int, default=None)
    p.add_argument("--reranker-enabled", action="store_true")
    p.add_argument("--rerank-model", default=None)
    p.add_argument("--rerank-candidate-k", type=int, default=None)
    p.add_argument("--gemini-enabled", action="store_true")
    p.add_argument("--cohere-enabled", action="store_true")
    p.add_argument("--langfuse-enabled", action="store_true")
    p.add_argument("--external-tracing-enabled", action="store_true")
    p.add_argument("--allow-external-model-calls", action="store_true")
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.execute and args.preflight_only:
        print(json.dumps({"ok": False, "error": "choose_either_preflight_only_or_execute"}))
        return 2

    live_verification = None
    if args.live_verification_json:
        live_verification = json.loads(Path(args.live_verification_json).read_text(encoding="utf-8"))

    cfg = PreflightConfig(
        pdf_path=args.pdf_path,
        corpus_manifest_path=args.manifest_path,
        requested_backend=args.backend,
        requested_collection=args.collection,
        report_output_path=str(Path(args.report_out) / "report.json"),
        snapshot_assurance_mode=args.snapshot_assurance,
        operator_assertion_text=args.operator_assertion,
        operator_assertion_timestamp=args.operator_assertion_timestamp,
        live_verification=live_verification,
        retrieval_mode=args.retrieval_mode,
        generation_mode=args.generation_mode,
        top_k=args.top_k,
        hybrid_alpha=args.hybrid_alpha,
        bm25_k=args.bm25_k,
        dense_k=args.dense_k,
        rrf_k=args.rrf_k,
        reranker_enabled=args.reranker_enabled,
        rerank_model=args.rerank_model,
        rerank_candidate_k=args.rerank_candidate_k,
        gemini_enabled=args.gemini_enabled,
        cohere_enabled=args.cohere_enabled,
        langfuse_enabled=args.langfuse_enabled,
        external_tracing_enabled=args.external_tracing_enabled,
        allow_external_model_calls=args.allow_external_model_calls,
        expected_snapshot_id=args.expected_snapshot_id,
        expected_manifest_sha256=args.expected_manifest_sha256,
        expected_chunk_count=args.expected_chunk_count,
        expected_embedding_model=args.expected_embedding_model,
        run_id=args.run_id,
        extra_runtime_config={k:v for k,v in {
            "chunking.chunk_size": args.chunk_size,
            "chunking.chunk_overlap": args.chunk_overlap,
            "chunking.chunk_strategy": args.chunk_strategy,
        }.items() if v is not None},
    )

    result = run_preflight(cfg)
    out_dir = Path(args.report_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    preflight_path = out_dir / "preflight.json"
    write_json(preflight_path, result.to_dict())
    print(json.dumps({"ok": result.ok, "preflight": str(preflight_path.as_posix()), "errors": result.errors, "warnings": result.warnings}))

    if not result.ok:
        return 1
    if args.preflight_only or not args.execute:
        return 0

    # Execution path - only after preflight passes and explicit --execute
    require_preflight_ok(result)
    from src.rag_app.config import AppConfig
    from src.rag_app.service import RAGService
    from evaluation.benchmark.execution import execute_track_a
    from evaluation.benchmark.runtime_config import RuntimeConfigMismatchError

    # Resolve runtime config exactly once; pass the same object through all execution stages.
    app_cfg = AppConfig.from_env()
    try:
        report = execute_track_a(
            preflight_result=result,
            preflight_cfg=cfg,
            app_config=app_cfg,
            out_dir=out_dir,
            run_id=args.run_id,
            architecture_label=args.architecture_label,
            service_factory=lambda resolved_cfg: RAGService(resolved_cfg),
        )
    except RuntimeConfigMismatchError as exc:
        failure = {
            "ok": False,
            "error": exc.to_dict(),
            "preflight": result.to_dict(),
        }
        write_json(out_dir / "runtime_config_mismatch.json", failure)
        print(json.dumps(failure))
        return 1

    print(json.dumps({"ok": True, "report": str((out_dir / "report.json").as_posix()), "runtime_mismatch_count": report.get("diagnostics", {}).get("runtime_config", {}).get("mismatch_count")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
