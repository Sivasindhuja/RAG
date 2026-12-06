"""Isolated Weaviate vs baseline retrieval experiment.

Compares:
A) Existing production baseline: dense+BM25+RRF (chroma backend, retrieval_mode=hybrid)
B) Weaviate native hybrid retrieval (weaviate backend, hosted embeddings)

Uses the same 15-question CI dataset and existing evaluation logic.

Safety:
- Does not modify production code paths/defaults.
- Does not touch chroma_db_production.
- Requires explicit env vars for Weaviate mode.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag_app import AppConfig, RAGService
from src.rag_core import extract_source_document
from evaluation.ci_eval import (
    _abstention_diagnostics,
    _retrieved_diagnostic,
    aggregate_mode,
    compare_modes,
    evaluate_answerable,
    evaluate_unanswerable,
    evidence_units_for_question,
    load_ci_dataset,
)


def run_mode(
    service: RAGService,
    dataset,
    doc,
    label: str,
    retrieval_mode: str,
    k: int,
    generation_mode: str = "extractive",
    weaviate_alpha: float | None = None,
):
    import time

    results = []
    for q in dataset["questions"]:
        resp = service.query(
            q["question"],
            mode=generation_mode,
            top_k=k,
            retrieval_mode=retrieval_mode,
            weaviate_alpha=weaviate_alpha,
        )
        eval_started = time.perf_counter()
        if q["type"] == "answerable":
            ev = evidence_units_for_question(q, doc)
            row = evaluate_answerable(q, resp, ev, k)
        else:
            row = evaluate_unanswerable(q, resp)
        eval_ms = (time.perf_counter() - eval_started) * 1000.0
        row["_question"] = q["question"]
        row["_retrieval_mode"] = label
        retrieved_diag = [_retrieved_diagnostic(r) for r in (getattr(resp, "retrieved", []) or [])]
        cited_ids = [c.chunk_id for c in (getattr(resp, "citations", []) or []) if getattr(c, "chunk_id", None)]
        overlap_by_chunk = {}
        for ov in (row.get("retrieval", {}).get("evidence_overlaps", []) if isinstance(row.get("retrieval"), dict) else []):
            overlap_by_chunk[ov.get("chunk_id")] = ov
        row["diagnostics"] = {
            "retrieved_chunks": retrieved_diag,
            "retrieved_chunk_ids_ordered": [d.get("chunk_id") for d in retrieved_diag],
            "selected_citation_chunk_ids": cited_ids,
            "selected_citation_chunks": [
                {
                    "chunk_id": cid,
                    "cited": True,
                    "satisfies_expected_evidence_ids": (overlap_by_chunk.get(cid, {}) or {}).get("evidence_ids", []),
                    "overlap_chars": (overlap_by_chunk.get(cid, {}) or {}).get("overlap_chars", 0),
                }
                for cid in cited_ids
            ],
            "required_evidence_ids": row.get("retrieval", {}).get("required_evidence_ids", []) if isinstance(row.get("retrieval"), dict) else [],
            "abstention": _abstention_diagnostics(resp),
            "latency": {
                "total_ms": row.get("total_ms"),
                "timings_ms": dict(getattr(resp, "timings_ms", {}) or {}),
                "components": {
                    "retrieval_ms": (getattr(resp, "timings_ms", {}) or {}).get("retrieval"),
                    "selection_and_extractive_ms": (getattr(resp, "timings_ms", {}) or {}).get("selection_and_extractive"),
                    "gemini_generation_ms": (getattr(resp, "timings_ms", {}) or {}).get("gemini_generation"),
                    "evaluation_ms": round(eval_ms, 3),
                },
                "latency_note": "total_ms includes query execution; evaluation_ms is local harness scoring time. Remote Weaviate embedding/query time is inside retrieval_ms when Weaviate backend is used, but not separately instrumented.",
            },
        }
        row["weaviate_alpha"] = weaviate_alpha
        row["weaviate_retrieval_mode"] = retrieval_mode
        results.append(row)
    summary = aggregate_mode(results, k)
    return {
        "retrieval_mode": label,
        "summary": summary,
        "results": results,
        "weaviate_alpha": weaviate_alpha,
        "weaviate_retrieval_mode": retrieval_mode,
    }


def _parse_weaviate_modes_arg(raw: str | None) -> list[tuple[str, float | None]]:
    """Parse --weaviate-modes like 'dense,bm25,hybrid:0.25,hybrid:0.5,hybrid:0.75'."""
    if not raw:
        return [("hybrid", 0.5)]
    out: list[tuple[str, float | None]] = []
    for part in raw.split(","):
        p = part.strip().lower()
        if not p:
            continue
        if p in {"dense", "bm25"}:
            out.append((p, None))
            continue
        if p.startswith("hybrid"):
            alpha = 0.5
            for sep in (":", "@", "="):
                if sep in p:
                    _, a = p.split(sep, 1)
                    alpha = float(a.strip())
                    break
            if alpha < 0.0 or alpha > 1.0:
                raise SystemExit(f"Invalid hybrid alpha {alpha}; expected 0 <= alpha <= 1")
            out.append(("hybrid", alpha))
            continue
        raise SystemExit(f"Invalid --weaviate-modes entry: {part!r}. Expected dense, bm25, or hybrid:<alpha>")
    if not out:
        raise SystemExit("No valid Weaviate modes parsed from --weaviate-modes")
    return out


def _weaviate_label(mode: str, alpha: float | None) -> str:
    if mode == "hybrid":
        a = 0.5 if alpha is None else float(alpha)
        if abs(a - 0.5) < 1e-9:
            return "weaviate_hybrid"
        return f"weaviate_hybrid_a{a:g}"
    return f"weaviate_{mode}"


def _has_gRPC_failure(run: dict) -> list[str]:
    ids: list[str] = []
    for row in run.get("results", []):
        errs = " ".join(row.get("errors", []) or [])
        if "WeaviateGRPCUnavailableError" in errs or "DEADLINE_EXCEEDED" in errs or "Weaviate connection failed" in errs:
            ids.append(row.get("id"))
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description="Isolated Weaviate vs baseline retrieval experiment")
    ap.add_argument("--dataset", type=Path, default=ROOT / "evaluation" / "ci_golden_dataset.json")
    ap.add_argument("--out", type=Path, default=None, help="Output directory. Default: evaluation/results/weaviate_experiment/<UTC timestamp>")
    ap.add_argument("--overwrite", action="store_true", help="Allow writing into an existing non-empty output directory (explicit authorization)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--generation-mode", default="extractive", choices=["extractive", "gemini"])
    ap.add_argument("--run-baseline", action="store_true", help="Run existing chroma hybrid baseline (A)")
    ap.add_argument("--run-weaviate", action="store_true", help="Run Weaviate native hybrid (B, default alpha 0.5)")
    ap.add_argument("--weaviate-modes", default=None, help="Comma-separated Weaviate modes: dense,bm25,hybrid:0.25,hybrid:0.5,hybrid:0.75")
    args = ap.parse_args()

    if not args.run_baseline and not args.run_weaviate and not args.weaviate_modes:
        raise SystemExit("Specify --run-baseline and/or --run-weaviate/--weaviate-modes")

    dataset = load_ci_dataset(args.dataset)
    doc = extract_source_document(AppConfig.from_env().pdf_path)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or (ROOT / "evaluation" / "results" / "weaviate_experiment" / ts)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output directory already exists and is not empty: {out}. Pass --overwrite to authorize overwrite.")
    out.mkdir(parents=True, exist_ok=True)

    runs = []
    failures: dict[str, list[str]] = {}

    if args.run_baseline:
        # A: existing production baseline - dense+BM25+RRF on chroma
        cfg = AppConfig.from_env()
        cfg = AppConfig(**{**cfg.__dict__, "retriever_backend": "chroma", "retrieval_mode": "hybrid"})
        service = RAGService(config=cfg)
        runs.append(run_mode(service, dataset, doc, "baseline_hybrid_rrf", "hybrid", args.k, args.generation_mode))

    weaviate_modes: list[tuple[str, float | None]] = []
    if args.weaviate_modes:
        weaviate_modes = _parse_weaviate_modes_arg(args.weaviate_modes)
    elif args.run_weaviate:
        weaviate_modes = [("hybrid", 0.5)]

    if weaviate_modes:
        missing = [k for k in ["WEAVIATE_URL", "WEAVIATE_API_KEY", "WEAVIATE_COLLECTION"] if not (os.getenv(k) or os.getenv(f"RAG_{k}"))]
        if missing:
            raise SystemExit(f"Missing required Weaviate env vars for Weaviate runs: {missing}")
        for mode, alpha in weaviate_modes:
            cfg = AppConfig.from_env()
            cfg = AppConfig(
                **{
                    **cfg.__dict__,
                    "retriever_backend": "weaviate",
                    "retrieval_mode": "hybrid",
                    "weaviate_search_mode": mode,
                    "weaviate_alpha": 0.5 if alpha is None else float(alpha),
                }
            )
            service = RAGService(config=cfg)
            label = _weaviate_label(mode, alpha)
            run = run_mode(service, dataset, doc, label, mode, args.k, args.generation_mode, weaviate_alpha=alpha)
            runs.append(run)
            # Persist per-run result immediately so partial results survive a later failure.
            (out / f"{label}.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
            try:
                service.weaviate_retriever.close()
            except Exception:
                pass
            g_fail = _has_gRPC_failure(run)
            if g_fail:
                failures[label] = g_fail
                print(json.dumps({"stopped_due_to_gRPC_failure": label, "failed_question_ids": g_fail}, indent=2))
                break

    comparison = compare_modes(runs, args.k)
    cfg = AppConfig.from_env()
    focus_ids = {"EXP001-Q01", "EXP001-Q03", "EXP001-Q07", "EXP001-Q08", "EXP001-Q12", "EXP001-Q14", "UNANS-11"}
    focus = {}
    for r in runs:
        for row in r.get("results", []):
            if row.get("id") in focus_ids:
                focus.setdefault(row["id"], {})[r["retrieval_mode"]] = {
                    "status": row.get("status"),
                    "abstained": row.get("abstained"),
                    "abstention_reason": row.get("abstention_reason"),
                    "answer_supported": (row.get("answer") or {}).get("answer_supported"),
                    "citation_support_rate": (row.get("answer") or {}).get("citation_support_rate"),
                    "retrieval": row.get("retrieval"),
                    "diagnostics": row.get("diagnostics"),
                }
    payload = {
        "dataset": str(args.dataset),
        "dataset_version": dataset.get("version") or dataset.get("name") or Path(args.dataset).name,
        "dataset_question_count": len(dataset.get("questions", [])),
        "k": args.k,
        "generation_mode": args.generation_mode,
        "weaviate_collection": os.getenv("WEAVIATE_COLLECTION") or os.getenv("RAG_WEAVIATE_COLLECTION") or cfg.weaviate_collection,
        "weaviate_embedding_model": os.getenv("WEAVIATE_EMBEDDING_MODEL") or os.getenv("RAG_WEAVIATE_EMBEDDING_MODEL") or cfg.weaviate_embedding_model,
        "weaviate_alpha_default": 0.5,
        "weaviate_modes_requested": args.weaviate_modes,
        "timestamp_utc": ts,
        "runs": [
            {
                "retrieval_mode": r["retrieval_mode"],
                "summary": r["summary"],
                "weaviate_alpha": r.get("weaviate_alpha"),
                "weaviate_retrieval_mode": r.get("weaviate_retrieval_mode"),
            }
            for r in runs
        ],
        "comparison": comparison,
        "focus_question_diagnostics": focus,
        "grpc_failures": failures,
        "stopped_early": bool(failures),
    }
    (out / "report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    # per-mode details (baseline also written here; weaviate runs already written incrementally)
    for r in runs:
        (out / f"{r['retrieval_mode']}.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"comparison": comparison, "grpc_failures": failures, "stopped_early": bool(failures)}, indent=2))


if __name__ == "__main__":
    main()
