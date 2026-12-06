"""Controlled execution helpers for Suite A Track A.

This module enforces single-source runtime config resolution. It does not run by
itself in tests unless explicitly invoked with injected fakes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .manifest import write_json
from .preflight import PreflightResult, require_preflight_ok
from .runner import run_suite_a_deterministic
from .runtime_config import (
    RuntimeConfigMismatchError,
    compare_preflight_to_runtime,
    enforce_runtime_matches_preflight,
    enforce_track_a_runtime,
    snapshot_runtime,
)


def execute_track_a(
    *,
    preflight_result: PreflightResult,
    preflight_cfg: Any,
    app_config: Any,
    out_dir: str | Path,
    run_id: str,
    architecture_label: str = "unspecified",
    service_factory: Callable[[Any], Any],
    runner: Callable[..., Dict[str, Any]] = run_suite_a_deterministic,
) -> Dict[str, Any]:
    """Execute Track A after enforcing single-source runtime config consistency.

    `app_config` must be the exact resolved AppConfig instance. It is passed
    unchanged to `service_factory` and recorded in provenance. Once created,
    the service is always closed, including validation and runner failures.
    """
    require_preflight_ok(preflight_result)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # The manifest describes the already-ingested collection. For Weaviate it
    # is authoritative for chunking provenance; current .env values are not.
    runtime_snapshot_pre = snapshot_runtime(
        config=app_config, service=None, manifest=preflight_result.manifest
    )
    enforce_track_a_runtime(runtime_snapshot_pre)
    cmp_pre = enforce_runtime_matches_preflight(
        preflight_cfg, runtime_snapshot_pre, manifest=preflight_result.manifest
    )

    service = service_factory(app_config)
    try:
        if getattr(service, "config", None) is not app_config:
            raise RuntimeConfigMismatchError(
                "Service was constructed with a different config object than the validated runtime config.",
                code="runtime_config_identity_mismatch",
                details={
                    "expected_config_id": id(app_config),
                    "actual_config_id": id(getattr(service, "config", None)),
                },
            )

        runtime_snapshot_post = snapshot_runtime(
            config=app_config, service=service, manifest=preflight_result.manifest
        )
        cmp_post = compare_preflight_to_runtime(
            preflight_cfg, runtime_snapshot_post, manifest=preflight_result.manifest
        )
        if not cmp_post.get("ok"):
            raise RuntimeConfigMismatchError(
                "Post-construction runtime configuration mismatch.",
                code="runtime_config_post_construction_mismatch",
                details={
                    "mismatches": cmp_post.get("mismatches"),
                    "unknowns": cmp_post.get("unknowns"),
                },
            )

        resolved_retrieval_mode = getattr(
            app_config, "retrieval_mode", preflight_cfg.retrieval_mode
        )
        resolved_generation_mode = getattr(
            app_config, "default_generation_mode", preflight_cfg.generation_mode
        )
        resolved_top_k = int(getattr(app_config, "top_k", preflight_cfg.top_k))

        report = runner(
            service=service,
            dataset=preflight_result.dataset,
            out_dir=out_dir,
            run_id=run_id,
            k=resolved_top_k,
            architecture_label=architecture_label,
            corpus_manifest_path=preflight_cfg.corpus_manifest_path,
            generation_mode=resolved_generation_mode,
            retrieval_mode=resolved_retrieval_mode,
        )

        report.setdefault("diagnostics", {})["preflight"] = preflight_result.to_dict()
        report.setdefault("diagnostics", {})["snapshot_assurance"] = (
            preflight_result.snapshot_assurance.to_dict()
            if preflight_result.snapshot_assurance
            else None
        )
        report.setdefault("diagnostics", {})["runtime_config"] = {
            "approved_preflight_config": preflight_result.run_plan.get("config"),
            "resolved_runtime_config_pre_service": runtime_snapshot_pre,
            "resolved_runtime_config_post_service": runtime_snapshot_post,
            "comparison_pre_service": cmp_pre,
            "comparison_post_service": cmp_post,
            "mismatch_count": cmp_post.get("mismatch_count"),
            "resolved_config_object_id": id(app_config),
            "service_config_object_id": id(getattr(service, "config", None)),
            "single_source_config": True,
        }
        report.setdefault("provenance", {})
        report["provenance"].update({
            "runtime_config_pre_service": runtime_snapshot_pre,
            "runtime_config_post_service": runtime_snapshot_post,
            "runtime_preflight_comparison": cmp_post,
            "resolved_config_object_id": id(app_config),
        })
        write_json(out_dir / "report.json", report)
        return report
    finally:
        close = getattr(service, "close", None)
        if callable(close):
            close()
