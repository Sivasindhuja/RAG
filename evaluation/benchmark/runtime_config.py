"""Runtime configuration snapshot, comparison, and Track A enforcement.

Safe by design: never includes secrets (API keys, tokens, secret keys, credential-bearing URLs).
Unknown values are represented as null/unknown, never inferred.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .preflight import PreflightConfig, PreflightError


class RuntimeConfigMismatchError(PreflightError):
    """Raised when resolved runtime config differs from approved preflight config."""


SENSITIVE_CONFIG_KEYS = {
    "weaviate_api_key",
    "langfuse_public_key",
    "langfuse_secret_key",
    "ingest_token",
    "google_api_key",
    "gemini_api_key",
    "cohere_api_key",
    "api_key",
    "secret_key",
    "token",
    "password",
}


def _redact_value(key: str, value: Any) -> Any:
    k = (key or "").lower()
    if any(s in k for s in ("api_key", "secret", "token", "password", "credential")):
        return "***REDACTED***"
    if k.endswith("_url") and isinstance(value, str) and "@" in value:
        return "***REDACTED_URL***"
    return value


def _safe_get(obj: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(obj, name)
    except Exception:
        return default


def snapshot_from_app_config(config: Any) -> Dict[str, Any]:
    """Extract a safe resolved runtime snapshot from AppConfig-like object."""
    backend = (_safe_get(config, "retriever_backend", "weaviate") or "weaviate").lower()
    collection = (
        _safe_get(config, "weaviate_collection")
        if backend == "weaviate"
        else _safe_get(config, "collection_name")
    )
    embedding_model = (
        _safe_get(config, "weaviate_embedding_model")
        if backend == "weaviate"
        else _safe_get(config, "embedding_model")
    )
    snapshot = {
        "backend": backend,
        "collection": collection,
        "embedding_model": embedding_model,
        "embedding_dimensions": None,  # unknown unless explicitly provided by runtime metadata
        "chunking": {
            "strategy": _safe_get(config, "chunk_strategy"),
            "chunk_size": _safe_get(config, "chunk_size"),
            "chunk_overlap": _safe_get(config, "chunk_overlap"),
        },
        "retrieval": {
            "retrieval_mode": (_safe_get(config, "retrieval_mode") or "").lower() or None,
            "top_k": _safe_get(config, "top_k"),
            "hybrid_alpha": _safe_get(config, "weaviate_alpha") if backend == "weaviate" else None,
            "dense_k": _safe_get(config, "dense_k"),
            "bm25_k": _safe_get(config, "bm25_k"),
            "rrf_k": _safe_get(config, "rrf_k"),
            "candidate_k": _safe_get(config, "rerank_candidate_k"),
            "filters": None,
            "reranker_enabled": False,  # resolved below
            "rerank_model": _safe_get(config, "rerank_model"),
            "rerank_candidate_k": _safe_get(config, "rerank_candidate_k"),
        },
        "generation": {
            "generation_mode": (_safe_get(config, "default_generation_mode") or "").lower() or None,
            "provider": "gemini" if _safe_get(config, "allow_gemini") else "unknown",
            "model": _safe_get(config, "gemini_model"),
            "prompt_version_or_hash": None,
            "temperature": _safe_get(config, "gemini_temperature"),
            "max_output_tokens": _safe_get(config, "gemini_max_output_tokens"),
            "gemini_enabled": bool(_safe_get(config, "allow_gemini")),
            "allow_external_model_calls": bool(_safe_get(config, "allow_gemini")),
        },
        "observability": {
            "langfuse_enabled": bool(_safe_get(config, "langfuse_enabled")),
            "external_tracing_enabled": bool(_safe_get(config, "langfuse_enabled")),
            "other_external_export_settings": "unknown",
        },
        "provenance": {
            "config_source": type(config).__name__,
        },
    }
    # reranker: enabled if retrieval mode is hybrid_rerank or rerank model configured for rerank path
    retrieval_mode = snapshot["retrieval"]["retrieval_mode"]
    rerank_model = snapshot["retrieval"]["rerank_model"]
    snapshot["retrieval"]["reranker_enabled"] = bool(retrieval_mode == "hybrid_rerank")
    snapshot["retrieval"]["cohere_enabled"] = bool(retrieval_mode == "hybrid_rerank")
    # keep rerank model visible but mark as configured; not proof reranker active except mode
    if not snapshot["retrieval"]["reranker_enabled"]:
        # model may be configured in env but not active; keep as configured value
        pass
    return snapshot


def snapshot_runtime(config: Any = None, service: Any = None, manifest: Any = None) -> Dict[str, Any]:
    """Build a safe runtime snapshot.

    For Weaviate, chunking describes the already-ingested collection, not the
    current application's ingestion defaults. The corpus manifest is therefore
    authoritative for those fields and carries its own provenance annotation.
    """
    cfg = config or (_safe_get(service, "config") if service is not None else None)
    if cfg is None:
        raise RuntimeConfigMismatchError(
            "Runtime config unavailable for snapshot.",
            code="runtime_config_unavailable",
            details={},
        )
    snap = snapshot_from_app_config(cfg)
    if snap.get("backend") == "weaviate" and manifest is not None:
        observed = dict(getattr(manifest, "chunking_config", None) or {})
        notes = dict(getattr(manifest, "notes", None) or {})
        provenance = notes.get("chunking_config_provenance", "unknown")
        # Do not fall back to current .env values: they do not prove how the
        # existing Weaviate objects were created.
        snap["chunking"] = {
            "strategy": observed.get("strategy"),
            "chunk_size": observed.get("chunk_size"),
            "chunk_overlap": observed.get("chunk_overlap"),
        }
        snap["chunking_provenance"] = {
            "source": provenance,
            "observed_strategy_counts": notes.get("observed_chunking_strategy_counts", {}),
            "observed_version_counts": notes.get("observed_chunking_version_counts", {}),
            "observed_chunk_size_values": notes.get("observed_chunk_size_values", []),
            "observed_chunk_overlap_values": notes.get("observed_chunk_overlap_values", []),
        }
    elif snap.get("backend") == "weaviate":
        # Current ingestion settings are not evidence about an existing index.
        snap["chunking"] = {"strategy": None, "chunk_size": None, "chunk_overlap": None}
        snap["chunking_provenance"] = {"source": "not_available_manifest_required"}
    # If service is present, we can add safe non-secret observability/model info
    if service is not None:
        langfuse = _safe_get(service, "_langfuse")
        if langfuse is not None and hasattr(langfuse, "status"):
            try:
                status = langfuse.status()
                if isinstance(status, dict):
                    snap["observability"]["langfuse_status"] = {k: _redact_value(k, v) for k, v in status.items()}
                    if "enabled" in status:
                        snap["observability"]["langfuse_enabled"] = bool(status.get("enabled"))
                        snap["observability"]["external_tracing_enabled"] = bool(status.get("enabled"))
            except Exception:
                pass
    return snap


def execution_critical_fields(expected: Dict[str, Any], actual: Dict[str, Any]) -> List[str]:
    fields = [
        "backend",
        "collection",
        "embedding_model",
        "retrieval.retrieval_mode",
        "retrieval.top_k",
        "chunking.strategy",
        "generation.generation_mode",
        "generation.gemini_enabled",
        "generation.allow_external_model_calls",
        "retrieval.reranker_enabled",
        "retrieval.cohere_enabled",
        "observability.langfuse_enabled",
        "observability.external_tracing_enabled",
    ]
    backend = (expected.get("backend") or actual.get("backend") or "").lower()
    retrieval_mode = (_get_path(expected, "retrieval.retrieval_mode") or _get_path(actual, "retrieval.retrieval_mode") or "").lower()
    # Weaviate object metadata currently stores strategy/version but not the
    # fixed-character chunk-size/overlap parameters. Those values are not
    # execution-critical for querying an existing collection and must remain
    # unknown rather than blocking a valid benchmark. Chroma manifests retain
    # the local chunker config, so compare size/overlap there.
    if backend != "weaviate":
        fields.extend(["chunking.chunk_size", "chunking.chunk_overlap"])
    # hybrid alpha relevant for weaviate hybrid; for chroma not applicable
    if backend == "weaviate" and retrieval_mode == "hybrid":
        fields.append("retrieval.hybrid_alpha")
    # rerank model relevant only when reranker/cohere enabled
    if bool(_get_path(expected, "retrieval.reranker_enabled")) or bool(_get_path(actual, "retrieval.reranker_enabled")) or bool(_get_path(expected, "retrieval.cohere_enabled")) or bool(_get_path(actual, "retrieval.cohere_enabled")):
        fields.append("retrieval.rerank_model")
        fields.append("retrieval.rerank_candidate_k")
    # dense/bm25/rrf relevant for local chroma hybrid; weaviate native hybrid uses alpha - keep unknown-safe if declared
    if backend == "chroma":
        for f in ["retrieval.dense_k", "retrieval.bm25_k", "retrieval.rrf_k"]:
            if _get_path(expected, f) is not None:
                fields.append(f)
    return fields


def _get_path(d: Dict[str, Any], path: str) -> Any:
    cur: Any = d
    for part in path.split('.'):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def _is_unknown(v: Any) -> bool:
    return v is None or v == "unknown" or v == "UNKNOWN"


def _norm(v: Any) -> Any:
    if isinstance(v, str):
        return v.strip()
    return v


def expected_runtime_from_preflight(cfg: PreflightConfig, manifest: Any = None) -> Dict[str, Any]:
    """Build expected runtime shape from approved preflight config."""
    backend = (cfg.requested_backend or "").lower()
    collection = cfg.requested_collection
    embedding_model = cfg.expected_embedding_model
    if manifest is not None and embedding_model is None:
        embedding_model = getattr(manifest, "embedding_model", None)
    chunking = {"strategy": None, "chunk_size": None, "chunk_overlap": None}
    if manifest is not None:
        cc = getattr(manifest, "chunking_config", None) or {}
        chunking = {
            "strategy": cc.get("strategy"),
            "chunk_size": cc.get("chunk_size"),
            "chunk_overlap": cc.get("chunk_overlap"),
        }
    # if preflight provided extra runtime config, allow it to fill
    extra = cfg.extra_runtime_config or {}
    chunking["strategy"] = extra.get("chunking.chunk_strategy", extra.get("chunking_strategy", chunking["strategy"]))
    chunking["chunk_size"] = extra.get("chunking.chunk_size", extra.get("chunk_size", chunking["chunk_size"]))
    chunking["chunk_overlap"] = extra.get("chunking.chunk_overlap", extra.get("chunk_overlap", chunking["chunk_overlap"]))

    hybrid_alpha = cfg.hybrid_alpha
    if hybrid_alpha is None and backend == "chroma":
        # chroma local hybrid does not use weaviate alpha; treat as not applicable
        hybrid_alpha = "NOT_APPLICABLE"

    return {
        "backend": backend,
        "collection": collection,
        "embedding_model": embedding_model,
        "embedding_dimensions": extra.get("embedding_dimensions"),
        "chunking": chunking,
        "retrieval": {
            "retrieval_mode": (cfg.retrieval_mode or "").lower(),
            "top_k": cfg.top_k,
            "hybrid_alpha": hybrid_alpha,
            "dense_k": cfg.dense_k,
            "bm25_k": cfg.bm25_k,
            "rrf_k": cfg.rrf_k,
            "candidate_k": cfg.rerank_candidate_k,
            "filters": cfg.filters,
            "reranker_enabled": bool(cfg.reranker_enabled),
            "rerank_model": cfg.rerank_model,
            "rerank_candidate_k": cfg.rerank_candidate_k,
            "cohere_enabled": bool(cfg.cohere_enabled),
        },
        "generation": {
            "generation_mode": (cfg.generation_mode or "").lower(),
            "gemini_enabled": bool(cfg.gemini_enabled),
            "allow_external_model_calls": bool(cfg.allow_external_model_calls),
        },
        "observability": {
            "langfuse_enabled": bool(cfg.langfuse_enabled),
            "external_tracing_enabled": bool(cfg.external_tracing_enabled),
        },
    }


def compare_preflight_to_runtime(
    preflight_cfg: PreflightConfig,
    runtime_snapshot: Dict[str, Any],
    *,
    manifest: Any = None,
) -> Dict[str, Any]:
    expected = expected_runtime_from_preflight(preflight_cfg, manifest=manifest)
    mismatches: List[Dict[str, Any]] = []
    unknowns: List[Dict[str, Any]] = []
    fields = execution_critical_fields(expected, runtime_snapshot)

    for field in fields:
        exp = _get_path(expected, field)
        act = _get_path(runtime_snapshot, field)
        if exp == "NOT_APPLICABLE":
            continue
        if _is_unknown(exp):
            unknowns.append({"field": field, "expected": exp, "actual": _redact_value(field, act), "reason": "expected_unknown"})
            continue
        if _is_unknown(act):
            unknowns.append({"field": field, "expected": _redact_value(field, exp), "actual": act, "reason": "actual_unknown"})
            continue
        if _norm(exp) != _norm(act):
            mismatches.append({"field": field, "expected": _redact_value(field, exp), "actual": _redact_value(field, act)})

    return {
        "ok": len(mismatches) == 0 and len(unknowns) == 0,
        "mismatch_count": len(mismatches),
        "unknown_count": len(unknowns),
        "mismatches": mismatches,
        "unknowns": unknowns,
        "compared_fields": fields,
        "expected": expected,
        "actual": runtime_snapshot,
    }


def enforce_runtime_matches_preflight(
    preflight_cfg: PreflightConfig,
    runtime_snapshot: Dict[str, Any],
    *,
    manifest: Any = None,
) -> Dict[str, Any]:
    cmp = compare_preflight_to_runtime(preflight_cfg, runtime_snapshot, manifest=manifest)
    if not cmp["ok"]:
        code = "runtime_unknown_critical_fields" if cmp["unknown_count"] else "runtime_config_mismatch"
        raise RuntimeConfigMismatchError(
            "Resolved runtime configuration does not match approved preflight configuration.",
            code=code,
            details={
                "mismatch_count": cmp["mismatch_count"],
                "unknown_count": cmp["unknown_count"],
                "mismatches": cmp["mismatches"],
                "unknowns": cmp["unknowns"],
            },
        )
    return cmp


TRACK_A_ALLOWED_RUNTIME_RETRIEVAL_MODES = {"dense","hybrid"}
TRACK_A_ALLOWED_RUNTIME_GENERATION_MODES = {"extractive"}


def enforce_track_a_runtime(runtime_snapshot: Dict[str, Any]) -> None:
    """Enforce Track A restrictions against resolved runtime settings."""
    retrieval_mode = (_get_path(runtime_snapshot, "retrieval.retrieval_mode") or "").lower()
    generation_mode = (_get_path(runtime_snapshot, "generation.generation_mode") or "").lower()
    gemini_enabled = bool(_get_path(runtime_snapshot, "generation.gemini_enabled"))
    allow_external = bool(_get_path(runtime_snapshot, "generation.allow_external_model_calls"))
    reranker_enabled = bool(_get_path(runtime_snapshot, "retrieval.reranker_enabled"))
    cohere_enabled = bool(_get_path(runtime_snapshot, "retrieval.cohere_enabled"))
    rerank_model = _get_path(runtime_snapshot, "retrieval.rerank_model")
    langfuse_enabled = bool(_get_path(runtime_snapshot, "observability.langfuse_enabled"))
    external_tracing = bool(_get_path(runtime_snapshot, "observability.external_tracing_enabled"))

    if generation_mode not in TRACK_A_ALLOWED_RUNTIME_GENERATION_MODES:
        raise RuntimeConfigMismatchError("Track A requires extractive generation mode in resolved runtime config.", code="runtime_track_a_generation_mode_invalid", details={"generation_mode": generation_mode})
    if gemini_enabled or allow_external:
        raise RuntimeConfigMismatchError("Track A forbids Gemini/external model calls in resolved runtime config.", code="runtime_track_a_external_models_enabled", details={"gemini_enabled": gemini_enabled, "allow_external_model_calls": allow_external})
    if retrieval_mode not in TRACK_A_ALLOWED_RUNTIME_RETRIEVAL_MODES:
        raise RuntimeConfigMismatchError("Track A forbids unsupported retrieval mode in resolved runtime config.", code="runtime_track_a_retrieval_mode_invalid", details={"retrieval_mode": retrieval_mode})
    if reranker_enabled or cohere_enabled or retrieval_mode == "hybrid_rerank" or (isinstance(rerank_model, str) and rerank_model.strip() and retrieval_mode == "hybrid_rerank"):
        raise RuntimeConfigMismatchError("Track A forbids reranking/Cohere in resolved runtime config.", code="runtime_track_a_reranker_enabled", details={"reranker_enabled": reranker_enabled, "cohere_enabled": cohere_enabled, "rerank_model": rerank_model, "retrieval_mode": retrieval_mode})
    if langfuse_enabled or external_tracing:
        raise RuntimeConfigMismatchError("Track A forbids Langfuse/external tracing in resolved runtime config.", code="runtime_track_a_external_tracing_enabled", details={"langfuse_enabled": langfuse_enabled, "external_tracing_enabled": external_tracing})
