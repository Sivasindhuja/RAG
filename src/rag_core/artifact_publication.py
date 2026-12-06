"""S3 local ingestion artifact generation and atomic publication.

Plan/spec authority: S3 Final Implementation Specification (amended). 
S3 success ends at artifacts_validated. Never produces validated_success.
No Weaviate/ingest/runtime wiring. No auto-cleanup of locks/temp dirs.
"""

from __future__ import annotations

import json
import os
import socket
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .ingestion_artifacts import (
    ALLOWED_S3_STATUSES,
    ARTIFACT_ENVELOPE_SCHEMA_VERSION_V1,
    ARTIFACT_TYPE_CANONICAL_CLAUSES,
    ARTIFACT_TYPE_RELATIONSHIP_GRAPH,
    ARTIFACT_TYPE_RETRIEVAL_PARTS,
    ARTIFACT_TYPE_RUN_CONTRACT,
    DETERMINISTIC_ORDERING_VERSION_V1,
    INGESTION_CONTRACT_VERSION,
    INGESTION_MANIFEST_SCHEMA_VERSION_V1,
    INGESTION_STATUS_ARTIFACTS_GENERATED,
    INGESTION_STATUS_ARTIFACTS_VALIDATED,
    INGESTION_STATUS_FAILED,
    PAYLOAD_HASH_RULE_CANONICAL_LOGICAL_PAYLOAD,
    RECORD_FORMAT_JSONL,
    REQUIRED_ARTIFACT_FILES,
    RUN_CONTRACT_PAYLOAD_VERSION_V1,
    S3ValidationError,
    build_artifact_envelope,
    build_canonical_logical_payload,
    build_ingestion_manifest,
    build_relationship_logical_payload,
    build_retrieval_part_logical_payload,
    build_run_contract_payload_v3,
    compare_run_contract_deterministic_fields,
    compute_artifact_content_hash,
    compute_relationship_counts,
    compute_run_contract_hash_v3,
    compute_source_fingerprint_digest_from_fields,
    normalize_and_sort_relationship_edges_for_s3,
    posthash_validate_publication,
    prehash_validate_artifacts,
    validate_artifact_envelope,
    validate_ingestion_manifest,
    validate_manifest_artifact_refs,
    validate_source_fingerprint_structured_fields,
)
from .ingestion_identity import (
    ID_SCHEME_VERSION,
    UUID_SCHEME_VERSION,
    SourceFingerprint,
    canonical_json_dumps,
    sha256_canonical_json,
    validate_source_fingerprint,
)


class ArtifactPublicationError(RuntimeError):
    """Base error for S3 publication failures."""


class ArtifactConflictError(ArtifactPublicationError):
    """Conflict: existing lock/final dir/hash mismatch; fail closed."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _ensure_safe_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id.strip():
        raise ArtifactPublicationError("run_id must be non-empty string")
    rid = run_id.strip()
    # filesystem-safe: no path separators, no traversal, no empty segments
    if "/" in rid or "\\" in rid or ".." in rid:
        raise ArtifactPublicationError("run_id must be filesystem-safe")
    if rid in {".", ""}:
        raise ArtifactPublicationError("run_id must be filesystem-safe")
    # keep it conservative
    for ch in rid:
        if not (ch.isalnum() or ch in {"-", "_", "."}):
            raise ArtifactPublicationError(f"run_id contains unsafe character: {ch!r}")
    return rid


def _fsync_file_best_effort(path: Path) -> Dict[str, Any]:
    result = {"path": str(path), "fsync": "skipped", "ok": True}
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
            result["fsync"] = "ok"
        finally:
            os.close(fd)
    except Exception as e:
        result["fsync"] = "best_effort_failed"
        result["ok"] = False
        result["error"] = str(e)
    return result


def fsync_dir_best_effort(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    result = {"path": str(p), "dir_fsync": "unsupported_or_best_effort", "ok": True, "crash_durability_claimed": False}
    try:
        flags = os.O_RDONLY
        if hasattr(os, "O_DIRECTORY"):
            flags |= os.O_DIRECTORY
        fd = os.open(str(p), flags)
        try:
            os.fsync(fd)
            result["dir_fsync"] = "ok"
        finally:
            os.close(fd)
    except Exception as e:
        # Windows commonly fails; best effort, no false durability claim
        result["dir_fsync"] = "best_effort_failed"
        result["ok"] = False
        result["error"] = str(e)
        result["crash_durability_claimed"] = False
    return result


def atomic_write_json(path: str | Path, obj: Mapping[str, Any] | Sequence[Any]) -> Dict[str, Any]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex}.tmp")
    data = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(p))
    file_fsync = _fsync_file_best_effort(p)
    dir_fsync = fsync_dir_best_effort(p.parent)
    return {"path": str(p), "file_fsync": file_fsync, "dir_fsync": dir_fsync}


def atomic_write_jsonl(path: str | Path, records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            if not isinstance(rec, dict):
                raise S3ValidationError("JSONL record must be dict")
            # JSONL formatting is incidental; logical payload hash is separate.
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(p))
    file_fsync = _fsync_file_best_effort(p)
    dir_fsync = fsync_dir_best_effort(p.parent)
    return {"path": str(p), "file_fsync": file_fsync, "dir_fsync": dir_fsync}


def _same_filesystem(path_a: Path, path_b: Path) -> bool:
    try:
        return os.stat(str(path_a)).st_dev == os.stat(str(path_b)).st_dev
    except Exception:
        return False


def create_temp_run_dir(*, runs_root: str | Path, run_id: str) -> Path:
    rid = _ensure_safe_run_id(run_id)
    root = Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    # same filesystem as root
    tmp = root / f".tmp_ingestion_run_{rid}_{uuid.uuid4().hex}"
    tmp.mkdir(mode=0o755, parents=False, exist_ok=False)
    return tmp


def acquire_publish_lock(*, runs_root: str | Path, run_id: str, metadata: Mapping[str, Any]) -> Path:
    rid = _ensure_safe_run_id(run_id)
    root = Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / f".publish_{rid}.lock"
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(lock_path), flags, 0o644)
    except FileExistsError as e:
        raise ArtifactConflictError(f"Publish lock already exists: {lock_path}") from e
    except Exception as e:
        raise ArtifactPublicationError(f"Failed to acquire publish lock: {lock_path}: {e}") from e
    try:
        payload = dict(metadata)
        payload.setdefault("run_id", rid)
        payload.setdefault("lock_path", str(lock_path))
        data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        # best-effort dir fsync
        fsync_dir_best_effort(root)
    except Exception:
        try:
            os.close(fd)
        except Exception:
            pass
        raise
    return lock_path


def _no_overwrite_rename_dir(src: Path, dst: Path) -> Dict[str, Any]:
    """Rename src dir to dst without overwriting. Fail closed when no-overwrite cannot be guaranteed.

    POSIX: requires renameat2(RENAME_NOREPLACE) or equivalent; otherwise fail closed.
    Windows: os.rename fails if destination exists, but precheck+rename is not a proven
    atomic no-overwrite primitive against arbitrary external filesystem races. S3 lock
    protocol + prechecks/rechecks provide protection for S3 publishers; external TOCTOU
    outside the S3 protocol remains a documented residual limitation.
    """
    if dst.exists():
        raise ArtifactConflictError(f"Final directory already exists: {dst}")
    if os.name == "nt":
        # Windows: os.rename fails if destination exists, but this is not proven equivalent
        # to POSIX RENAME_NOREPLACE against arbitrary external races. S3 lock protocol
        # and pre/post checks mitigate S3 publisher races; residual external TOCTOU remains.
        os.rename(str(src), str(dst))
        return {
            "method": "windows_os_rename",
            "no_overwrite_guaranteed": False,
            "s3_lock_protocol_protection": True,
            "residual_external_toctou": True,
            "note": "Windows rename protected by S3 lock+prechecks; not proven atomic no-overwrite against arbitrary external races.",
        }
    # POSIX: require renameat2(RENAME_NOREPLACE) or equivalent. os.rename is not acceptable.
    renameat2 = getattr(os, "renameat2", None)
    RENAME_NOREPLACE = getattr(os, "RENAME_NOREPLACE", 1)
    if callable(renameat2):
        # os.renameat2(src_dirfd, src, dst_dirfd, dst, flags) - Python may expose it
        try:
            renameat2(str(src), str(dst), RENAME_NOREPLACE)
            return {"method": "os_renameat2", "no_overwrite_guaranteed": True}
        except FileExistsError as e:
            raise ArtifactConflictError(f"Final directory already exists: {dst}") from e
    # Try ctypes libc renameat2
    try:
        import ctypes
        import ctypes.util
        libc_name = ctypes.util.find_library("c")
        if libc_name:
            libc = ctypes.CDLL(libc_name, use_errno=True)
            if hasattr(libc, "renameat2"):
                AT_FDCWD = -100
                # int renameat2(int olddirfd, const char *oldpath, int newdirfd, const char *newpath, unsigned int flags);
                func = libc.renameat2
                func.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
                func.restype = ctypes.c_int
                res = func(AT_FDCWD, os.fsencode(str(src)), AT_FDCWD, os.fsencode(str(dst)), int(RENAME_NOREPLACE))
                if res == 0:
                    return {"method": "libc_renameat2", "no_overwrite_guaranteed": True}
                err = ctypes.get_errno()
                if err == 17:  # EEXIST
                    raise ArtifactConflictError(f"Final directory already exists: {dst}")
                # other errors -> fall through to fail closed
    except ArtifactConflictError:
        raise
    except Exception:
        pass
    raise ArtifactPublicationError(
        "POSIX no-overwrite directory publish capability not guaranteed (renameat2/RENAME_NOREPLACE unavailable); fail closed"
    )


def publish_temp_run_dir_atomic(
    *,
    temp_dir: str | Path,
    final_dir: str | Path,
    runs_root: str | Path,
    lock_path: str | Path,
) -> Dict[str, Any]:
    """Atomically publish temp run dir to final dir with no-overwrite guarantees.

    POSIX: requires renameat2(RENAME_NOREPLACE) or equivalent; fail closed otherwise.
    Windows: protected by S3 O_EXCL lock + pre/post checks; os.rename fails if destination
    exists, but this is not proven atomic no-overwrite against arbitrary external filesystem
    races. Residual external TOCTOU limitation documented; no copy+delete fallback.
    """
    tmp = Path(temp_dir)
    final = Path(final_dir)
    root = Path(runs_root)
    lock = Path(lock_path)
    if not tmp.exists() or not tmp.is_dir():
        raise ArtifactPublicationError(f"Temp dir missing: {tmp}")
    if final.exists():
        raise ArtifactConflictError(f"Final directory already exists: {final}")
    if not lock.exists():
        raise ArtifactConflictError(f"Publish lock missing: {lock}")
    # same filesystem
    if not _same_filesystem(tmp, root):
        raise ArtifactPublicationError("Cross-filesystem publish not supported; temp dir must be on same filesystem as runs_root")
    # Ensure parent exists
    final.parent.mkdir(parents=True, exist_ok=True)
    if not _same_filesystem(root, final.parent):
        raise ArtifactPublicationError("Cross-filesystem publish not supported; final dir parent on different filesystem")
    rename_info = _no_overwrite_rename_dir(tmp, final)
    root_fsync = fsync_dir_best_effort(root)
    final_fsync = fsync_dir_best_effort(final)
    return {
        "published": True,
        "final_dir": str(final),
        "rename": rename_info,
        "root_fsync": root_fsync,
        "final_dir_fsync": final_fsync,
    }


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise S3ValidationError(f"JSONL record must be object: {path}")
            rows.append(obj)
    return rows


def _reconstruct_source_fingerprint_payload(fields: Mapping[str, Any]) -> Dict[str, Any]:
    required = ["source_fingerprint_schema_version", "corpus_id", "document_id", "document_id_case_policy", "source_sha256", "source_size_bytes"]
    missing = [k for k in required if k not in fields]
    if missing:
        raise S3ValidationError(f"Missing source identity fields: {missing}")
    payload: Dict[str, Any] = {
        "schema_version": fields["source_fingerprint_schema_version"],
        "corpus_id": fields["corpus_id"],
        "document_id": fields["document_id"],
        "document_id_case_policy": fields["document_id_case_policy"],
        "source_sha256": fields["source_sha256"],
        "source_size_bytes": fields["source_size_bytes"],
    }
    if "source_uri" in fields and fields["source_uri"] is not None:
        payload["source_uri"] = fields["source_uri"]
    validate_source_fingerprint(payload)
    return payload


def verify_existing_run(
    *,
    final_dir: str | Path,
    expected_run_contract_hash: str,
    expected_artifact_content_hashes: Mapping[str, str],
    expected_source_fingerprint: SourceFingerprint | Mapping[str, Any],
    expected_counts: Mapping[str, int],
    expected_versions: Mapping[str, str],
    expected_target_collection_name: str,
    expected_record_format: str,
    expected_payload_hash_rule: str,
    expected_deterministic_ordering_version: str,
    expected_run_contract: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Read-only verification. No lock creation/removal, no writes, no deletes."""
    if expected_run_contract is None:
        raise ArtifactConflictError(
            "verify_existing_run requires expected_run_contract for explicit deterministic contract comparison"
        )
    final = Path(final_dir)
    if not final.exists() or not final.is_dir():
        raise ArtifactConflictError(f"Final directory does not exist: {final}")

    errors: List[str] = []

    # Validate expected source fingerprint and compute expected digest
    try:
        if isinstance(expected_source_fingerprint, SourceFingerprint):
            sf = expected_source_fingerprint
        else:
            validate_source_fingerprint(expected_source_fingerprint)
            d = dict(expected_source_fingerprint)
            sf = SourceFingerprint(
                schema_version=d["schema_version"],
                corpus_id=d["corpus_id"],
                document_id=d["document_id"],
                document_id_case_policy=d["document_id_case_policy"],
                source_sha256=d["source_sha256"],
                source_size_bytes=d["source_size_bytes"],
                source_uri=d.get("source_uri"),
            )
        expected_sf_digest = sf.fingerprint_hex().lower()
        expected_sf_payload = sf.payload()
    except Exception as e:
        raise ArtifactConflictError(f"Invalid expected source fingerprint: {e}") from e

    # Read required files
    files = {k: final / v for k, v in REQUIRED_ARTIFACT_FILES.items()}
    for k, p in files.items():
        if not p.exists():
            errors.append(f"Missing file: {p.name}")

    def _fail_if_errors():
        if errors:
            raise ArtifactConflictError("verify_existing mismatch/invalid: " + "; ".join(errors[:20]))

    _fail_if_errors()

    manifest = _read_json(files["ingestion_manifest"])
    if not isinstance(manifest, dict):
        raise ArtifactConflictError("Manifest is not an object")
    manifest_errs = validate_ingestion_manifest(manifest)
    if manifest_errs:
        raise ArtifactConflictError(f"Manifest invalid: {manifest_errs[:5]}")
    # Correction A: final manifest lifecycle status must be artifacts_validated
    if manifest.get("status") != INGESTION_STATUS_ARTIFACTS_VALIDATED:
        raise ArtifactConflictError(
            f"verify_existing rejected: manifest status must be {INGESTION_STATUS_ARTIFACTS_VALIDATED}, got {manifest.get('status')!r}"
        )

    # Read envelopes
    envelopes = {}
    for name in ["canonical_clauses_envelope", "retrieval_parts_envelope", "relationship_graph_envelope", "run_contract_envelope"]:
        env = _read_json(files[name])
        if not isinstance(env, dict):
            errors.append(f"Invalid envelope object: {name}")
            continue
        env_errs = validate_artifact_envelope(env)
        if env_errs:
            errors.append(f"Invalid envelope {name}: {env_errs[:3]}")
        envelopes[name] = env
    _fail_if_errors()

    # Read content files and recompute hashes
    canonical_records = _read_jsonl(files["canonical_clauses"])
    retrieval_records = _read_jsonl(files["retrieval_parts"])
    rel_graph = _read_json(files["relationship_graph"])
    run_contract = _read_json(files["run_contract"])

    if not isinstance(rel_graph, dict):
        errors.append("relationship_graph must be object")
    if not isinstance(run_contract, dict):
        errors.append("run_contract must be object")
    _fail_if_errors()

    # Internal consistency: recompute logical payload hashes
    try:
        canon_logical = build_canonical_logical_payload(records=canonical_records, artifact_schema_version=envelopes["canonical_clauses_envelope"].get("artifact_schema_version", ""))
        actual_canon_hash = compute_artifact_content_hash(canon_logical)
    except Exception as e:
        errors.append(f"canonical logical hash error: {e}")
        actual_canon_hash = ""
    try:
        parts_logical = build_retrieval_part_logical_payload(records=retrieval_records, artifact_schema_version=envelopes["retrieval_parts_envelope"].get("artifact_schema_version", ""))
        actual_parts_hash = compute_artifact_content_hash(parts_logical)
    except Exception as e:
        errors.append(f"retrieval logical hash error: {e}")
        actual_parts_hash = ""
    try:
        rel_logical = build_relationship_logical_payload(relationship_graph=rel_graph, artifact_schema_version=envelopes["relationship_graph_envelope"].get("artifact_schema_version", ""))
        actual_rel_hash = compute_artifact_content_hash(rel_logical)
    except Exception as e:
        errors.append(f"relationship logical hash error: {e}")
        actual_rel_hash = ""
    try:
        actual_rc_hash = compute_run_contract_hash_v3(run_contract)
        actual_rc_content_hash = compute_artifact_content_hash(dict(run_contract))
    except Exception as e:
        errors.append(f"run contract hash error: {e}")
        actual_rc_hash = ""
        actual_rc_content_hash = ""

    _fail_if_errors()

    # Envelope content hash consistency
    if envelopes["canonical_clauses_envelope"].get("content_hash", "").lower() != actual_canon_hash.lower():
        errors.append("canonical envelope content_hash mismatch")
    if envelopes["retrieval_parts_envelope"].get("content_hash", "").lower() != actual_parts_hash.lower():
        errors.append("retrieval envelope content_hash mismatch")
    if envelopes["relationship_graph_envelope"].get("content_hash", "").lower() != actual_rel_hash.lower():
        errors.append("relationship envelope content_hash mismatch")
    for name in envelopes:
        if envelopes[name].get("run_contract_hash", "").lower() != actual_rc_hash.lower():
            errors.append(f"{name} run_contract_hash mismatch")

    # Manifest internal consistency
    if manifest.get("run_contract_hash", "").lower() != actual_rc_hash.lower():
        errors.append("manifest run_contract_hash mismatch")

    # Correction B: strict manifest artifact_refs validation
    env_by_type = {
        ARTIFACT_TYPE_CANONICAL_CLAUSES: envelopes.get("canonical_clauses_envelope", {}),
        ARTIFACT_TYPE_RETRIEVAL_PARTS: envelopes.get("retrieval_parts_envelope", {}),
        ARTIFACT_TYPE_RELATIONSHIP_GRAPH: envelopes.get("relationship_graph_envelope", {}),
        ARTIFACT_TYPE_RUN_CONTRACT: envelopes.get("run_contract_envelope", {}),
    }
    ref_errs = validate_manifest_artifact_refs(
        manifest,
        run_contract_hash=actual_rc_hash,
        actual_artifact_content_hashes={
            "canonical_content_hash": actual_canon_hash,
            "retrieval_part_content_hash": actual_parts_hash,
            "relationship_content_hash": actual_rel_hash,
            "run_contract_content_hash": actual_rc_content_hash,
        },
        artifact_dir=final,
        envelopes=env_by_type,
    )
    for e in ref_errs:
        errors.append(f"manifest artifact ref: {e.get('code')}: {e.get('message')}")

    # Source fingerprint internal consistency (stored structured fields)
    try:
        stored_sf_payload = _reconstruct_source_fingerprint_payload(run_contract)
        stored_sf_digest = sha256_canonical_json(stored_sf_payload).lower()
        if run_contract.get("source_fingerprint", "").lower() != stored_sf_digest:
            errors.append("stored source_fingerprint digest mismatch")
    except Exception as e:
        errors.append(f"stored source fingerprint invalid: {e}")
        stored_sf_payload = {}

    _fail_if_errors()

    # Compare against caller-expected values
    if actual_rc_hash.lower() != str(expected_run_contract_hash).lower():
        errors.append("run_contract_hash differs from expected")
    expected_hash_map = dict(expected_artifact_content_hashes)
    if actual_canon_hash.lower() != str(expected_hash_map.get("canonical_content_hash", "")).lower():
        errors.append("canonical_content_hash differs from expected")
    if actual_parts_hash.lower() != str(expected_hash_map.get("retrieval_part_content_hash", "")).lower():
        errors.append("retrieval_part_content_hash differs from expected")
    if actual_rel_hash.lower() != str(expected_hash_map.get("relationship_content_hash", "")).lower():
        errors.append("relationship_content_hash differs from expected")

    # Source fingerprint comparison - full structured identity
    if stored_sf_digest != expected_sf_digest:
        errors.append("source_fingerprint digest differs from expected")
    for k in ("schema_version", "corpus_id", "document_id", "document_id_case_policy", "source_sha256", "source_size_bytes", "source_uri"):
        ev = expected_sf_payload.get(k)
        sv = stored_sf_payload.get(k)
        if ev != sv:
            errors.append(f"source_fingerprint field differs: {k}")

    # Counts
    mcounts = manifest.get("expected_counts") or {}
    for k, v in dict(expected_counts).items():
        if mcounts.get(k) != v:
            errors.append(f"count differs: {k}")
        if run_contract.get(k) != v:
            errors.append(f"run_contract count differs: {k}")

    # Versions/config/format/ordering/collection
    for k, v in dict(expected_versions).items():
        if run_contract.get(k) != v:
            errors.append(f"version/config differs: {k}")
        if manifest.get(k) is not None and manifest.get(k) != v:
            errors.append(f"manifest version differs: {k}")
    if run_contract.get("target_collection_name") != expected_target_collection_name:
        errors.append("target_collection_name differs")
    if run_contract.get("record_format") != expected_record_format:
        errors.append("record_format differs")
    if run_contract.get("payload_hash_rule") != expected_payload_hash_rule:
        errors.append("payload_hash_rule differs")
    if run_contract.get("deterministic_ordering_version") != expected_deterministic_ordering_version:
        errors.append("deterministic_ordering_version differs")

    # Correction C: explicit deterministic run-contract field comparison
    if expected_run_contract is not None:
        cmp_errs = compare_run_contract_deterministic_fields(run_contract, dict(expected_run_contract))
        for e in cmp_errs:
            errors.append(f"run_contract field: {e.get('code')}: {e.get('field', e.get('message'))}")

    _fail_if_errors()

    return {
        "ok": True,
        "verified_existing": True,
        "published": True,
        "status": INGESTION_STATUS_ARTIFACTS_VALIDATED,
        "run_id": manifest.get("run_id"),
        "run_contract_hash": actual_rc_hash.lower(),
        "final_dir": str(final),
        "artifact_hashes": {
            "canonical_content_hash": actual_canon_hash.lower(),
            "retrieval_part_content_hash": actual_parts_hash.lower(),
            "relationship_content_hash": actual_rel_hash.lower(),
        },
    }


def _write_failure_diagnostics(temp_dir: Optional[Path], payload: Dict[str, Any]) -> None:
    if temp_dir is None:
        return
    try:
        diag = dict(payload)
        diag.setdefault("status", INGESTION_STATUS_FAILED)
        p = temp_dir / "failure_diagnostics.json"
        # best effort; do not overwrite existing diagnostics carelessly? temp dir is ours
        atomic_write_json(p, diag)
    except Exception:
        pass


def _build_expected_versions(
    *,
    contract_version: str,
    run_contract_payload_version: str,
    id_scheme_version: str,
    uuid_scheme_version: str,
    artifact_envelope_schema_version: str,
    ingestion_manifest_schema_version: str,
    weaviate_schema_version: str,
    artifact_schema_version: str,
    relationship_artifact_version: str,
) -> Dict[str, str]:
    return {
        "contract_version": contract_version,
        "run_contract_payload_version": run_contract_payload_version,
        "id_scheme_version": id_scheme_version,
        "uuid_scheme_version": uuid_scheme_version,
        "artifact_envelope_schema_version": artifact_envelope_schema_version,
        "ingestion_manifest_schema_version": ingestion_manifest_schema_version,
        "weaviate_schema_version": weaviate_schema_version,
        "artifact_schema_version": artifact_schema_version,
        "relationship_artifact_version": relationship_artifact_version,
    }


def _normalize_inputs_for_contract(
    *,
    canonical_records: Sequence[Mapping[str, Any]],
    retrieval_records: Sequence[Mapping[str, Any]],
    relationship_graph: Mapping[str, Any],
    artifact_schema_version: str,
) -> Dict[str, Any]:
    canon_logical = build_canonical_logical_payload(records=[dict(r) for r in canonical_records], artifact_schema_version=artifact_schema_version)
    parts_logical = build_retrieval_part_logical_payload(records=[dict(r) for r in retrieval_records], artifact_schema_version=artifact_schema_version)
    rel_logical = build_relationship_logical_payload(relationship_graph=dict(relationship_graph), artifact_schema_version=artifact_schema_version)
    rel_counts = compute_relationship_counts(rel_logical)
    return {
        "canonical_logical": canon_logical,
        "retrieval_logical": parts_logical,
        "relationship_logical": rel_logical,
        "canonical_records": canon_logical["records"],
        "retrieval_records": parts_logical["records"],
        "relationship_graph": rel_logical,
        "expected_counts": {
            "expected_canonical_count": canon_logical["record_count"],
            "expected_retrieval_part_count": parts_logical["record_count"],
            "expected_clause_edge_count": rel_counts["expected_clause_edge_count"],
            "expected_continuation_edge_count": rel_counts["expected_continuation_edge_count"],
        },
        "artifact_hashes": {
            "canonical_content_hash": compute_artifact_content_hash(canon_logical),
            "retrieval_part_content_hash": compute_artifact_content_hash(parts_logical),
            "relationship_content_hash": compute_artifact_content_hash(rel_logical),
        },
    }


def generate_local_ingestion_artifacts(
    *,
    runs_root: str | Path = "data/ingestion_runs",
    run_id: str,
    document_text: Optional[str],
    canonical_records: Sequence[Mapping[str, Any]],
    retrieval_records: Sequence[Mapping[str, Any]],
    relationship_graph: Mapping[str, Any],
    source_fingerprint: SourceFingerprint | Mapping[str, Any],
    chunker_config: Mapping[str, Any],
    embedding_config: Mapping[str, Any],
    vectorizer_config: Mapping[str, Any],
    target_collection_name: str,
    weaviate_schema_version: str,
    artifact_schema_version: str,
    relationship_artifact_version: str,
    # Required deterministic contract fields - explicit, no defaults:
    contract_version: str,
    run_contract_payload_version: str,
    id_scheme_version: str,
    uuid_scheme_version: str,
    artifact_envelope_schema_version: str,
    ingestion_manifest_schema_version: str,
    record_format: str,
    payload_hash_rule: str,
    deterministic_ordering_version: str,
    # Run metadata (non-contract):
    created_at: str,
    producer: str,
    # Behavior:
    verify_existing: bool = False,
    allow_metadata_only_reconstruction: bool = False,
) -> Dict[str, Any]:
    """Orchestrate S3 local artifact generation/publication.

    Successful publication requires full reconstruction validation against
    original document_text. Metadata-only mode is diagnostic-only.
    """
    rid = _ensure_safe_run_id(run_id)
    root = Path(runs_root)
    final_dir = root / rid
    lock_path = root / f".publish_{rid}.lock"
    temp_dir: Optional[Path] = None
    lock_acquired = False
    attempt_id = uuid.uuid4().hex

    # Validate basic required explicit args (no defaults)
    required_str_args = {
        "contract_version": contract_version,
        "run_contract_payload_version": run_contract_payload_version,
        "id_scheme_version": id_scheme_version,
        "uuid_scheme_version": uuid_scheme_version,
        "artifact_envelope_schema_version": artifact_envelope_schema_version,
        "ingestion_manifest_schema_version": ingestion_manifest_schema_version,
        "record_format": record_format,
        "payload_hash_rule": payload_hash_rule,
        "deterministic_ordering_version": deterministic_ordering_version,
        "target_collection_name": target_collection_name,
        "weaviate_schema_version": weaviate_schema_version,
        "artifact_schema_version": artifact_schema_version,
        "relationship_artifact_version": relationship_artifact_version,
        "created_at": created_at,
        "producer": producer,
    }
    for k, v in required_str_args.items():
        if not isinstance(v, str) or not v.strip():
            raise ArtifactPublicationError(f"{k} must be a non-empty string")

    # Validate source fingerprint early (S2 rules)
    try:
        if isinstance(source_fingerprint, SourceFingerprint):
            sf_obj = source_fingerprint
        else:
            validate_source_fingerprint(source_fingerprint)
            d = dict(source_fingerprint)
            sf_obj = SourceFingerprint(
                schema_version=d["schema_version"],
                corpus_id=d["corpus_id"],
                document_id=d["document_id"],
                document_id_case_policy=d["document_id_case_policy"],
                source_sha256=d["source_sha256"],
                source_size_bytes=d["source_size_bytes"],
                source_uri=d.get("source_uri"),
            )
        validate_source_fingerprint(sf_obj)
    except Exception as e:
        raise ArtifactPublicationError(f"Invalid source_fingerprint: {e}") from e

    # Step 1: diagnostic-only metadata path
    metadata_only_requested = bool(allow_metadata_only_reconstruction) or document_text is None or (isinstance(document_text, str) and document_text == "" and allow_metadata_only_reconstruction)
    # Note: empty document_text is suspicious; require explicit full validation. But easier to treat missing/None as metadata-only.
    if document_text is None or bool(allow_metadata_only_reconstruction):
        # Diagnostic-only: no publish, no lock, no final dir, never artifacts_validated
        try:
            pre = prehash_validate_artifacts(
                canonical_records=[dict(r) for r in canonical_records],
                retrieval_records=[dict(r) for r in retrieval_records],
                relationship_graph=dict(relationship_graph),
                document_text=document_text if isinstance(document_text, str) else None,
                allow_metadata_only_reconstruction=True,
            )
        except Exception as e:
            pre = {"ok": False, "errors": [{"code": "prehash_error", "message": str(e)}], "full_validation_performed": False, "successful_publication_allowed": False}
        return {
            "ok": False,
            "published": False,
            "verified_existing": False,
            "status": INGESTION_STATUS_FAILED,
            "run_id": rid,
            "run_contract_hash": None,
            "final_dir": str(final_dir),
            "temp_dir": None,
            "artifact_hashes": None,
            "validation_summary": pre,
            "errors": pre.get("errors", []),
            "diagnostic_only": True,
            "reason": "metadata_only_or_missing_document_text",
        }

    # From here, full validation is required. document_text is a string.
    if not isinstance(document_text, str) or not document_text:
        return {
            "ok": False, "published": False, "verified_existing": False, "status": INGESTION_STATUS_FAILED,
            "run_id": rid, "run_contract_hash": None, "final_dir": str(final_dir), "temp_dir": None,
            "artifact_hashes": None, "validation_summary": {"ok": False, "errors": [{"code": "missing_document_text", "message": "full reconstruction requires non-empty document_text"}]},
            "errors": [{"code": "missing_document_text", "message": "full reconstruction requires non-empty document_text"}],
            "diagnostic_only": True,
        }

    # Helper: compute expected values from caller inputs
    def _compute_expected():
        norm = _normalize_inputs_for_contract(
            canonical_records=canonical_records,
            retrieval_records=retrieval_records,
            relationship_graph=relationship_graph,
            artifact_schema_version=artifact_schema_version,
        )
        contract = build_run_contract_payload_v3(
            contract_version=contract_version,
            run_contract_payload_version=run_contract_payload_version,
            id_scheme_version=id_scheme_version,
            uuid_scheme_version=uuid_scheme_version,
            artifact_envelope_schema_version=artifact_envelope_schema_version,
            ingestion_manifest_schema_version=ingestion_manifest_schema_version,
            source_fingerprint=sf_obj,
            chunker_config=dict(chunker_config),
            embedding_config=dict(embedding_config),
            vectorizer_config=dict(vectorizer_config),
            weaviate_schema_version=weaviate_schema_version,
            target_collection_name=target_collection_name,
            artifact_schema_version=artifact_schema_version,
            relationship_artifact_version=relationship_artifact_version,
            canonical_content_hash=norm["artifact_hashes"]["canonical_content_hash"],
            retrieval_part_content_hash=norm["artifact_hashes"]["retrieval_part_content_hash"],
            relationship_content_hash=norm["artifact_hashes"]["relationship_content_hash"],
            expected_canonical_count=norm["expected_counts"]["expected_canonical_count"],
            expected_retrieval_part_count=norm["expected_counts"]["expected_retrieval_part_count"],
            expected_clause_edge_count=norm["expected_counts"]["expected_clause_edge_count"],
            expected_continuation_edge_count=norm["expected_counts"]["expected_continuation_edge_count"],
            record_format=record_format,
            payload_hash_rule=payload_hash_rule,
            deterministic_ordering_version=deterministic_ordering_version,
        )
        rc_hash = compute_run_contract_hash_v3(contract)
        return norm, contract, rc_hash

    # Step 2: if final dir exists
    if final_dir.exists():
        if not verify_existing:
            raise ArtifactConflictError(f"Final directory already exists: {final_dir}")
        # read-only verify-existing before lock acquisition
        # full reconstruction validation on caller inputs required
        pre = prehash_validate_artifacts(
            canonical_records=[dict(r) for r in canonical_records],
            retrieval_records=[dict(r) for r in retrieval_records],
            relationship_graph=dict(relationship_graph),
            document_text=document_text,
            allow_metadata_only_reconstruction=False,
        )
        if not pre.get("ok") or not pre.get("full_validation_performed"):
            raise ArtifactConflictError(f"verify_existing caller inputs failed full validation: {pre.get('errors', [])[:5]}")
        norm, contract, rc_hash = _compute_expected()
        expected_versions = _build_expected_versions(
            contract_version=contract_version,
            run_contract_payload_version=run_contract_payload_version,
            id_scheme_version=id_scheme_version,
            uuid_scheme_version=uuid_scheme_version,
            artifact_envelope_schema_version=artifact_envelope_schema_version,
            ingestion_manifest_schema_version=ingestion_manifest_schema_version,
            weaviate_schema_version=weaviate_schema_version,
            artifact_schema_version=artifact_schema_version,
            relationship_artifact_version=relationship_artifact_version,
        )
        return verify_existing_run(
            final_dir=final_dir,
            expected_run_contract_hash=rc_hash,
            expected_artifact_content_hashes=norm["artifact_hashes"],
            expected_source_fingerprint=sf_obj,
            expected_counts=norm["expected_counts"],
            expected_versions=expected_versions,
            expected_target_collection_name=target_collection_name,
            expected_record_format=record_format,
            expected_payload_hash_rule=payload_hash_rule,
            expected_deterministic_ordering_version=deterministic_ordering_version,
            expected_run_contract=contract,
        )

    # Step 3: acquire exclusive lock before expensive generation
    lock_meta = {
        "run_id": rid,
        "attempt_id": attempt_id,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "created_at": _utc_now_iso(),
        "temp_dir": None,
        "final_dir": str(final_dir),
    }
    lock_path_acquired = acquire_publish_lock(runs_root=root, run_id=rid, metadata=lock_meta)
    lock_acquired = True

    try:
        # Step 4: recheck final dir after lock acquisition
        if final_dir.exists():
            raise ArtifactConflictError(f"Final directory appeared after lock acquisition: {final_dir}")

        # Step 5: create temp run dir on same filesystem
        temp_dir = create_temp_run_dir(runs_root=root, run_id=rid)
        # Update lock metadata best-effort? lock is immutable file; spec says contains metadata - we wrote it. Can't rewrite atomically; leave as-is.
        if not _same_filesystem(temp_dir, root):
            raise ArtifactPublicationError("Temp dir not on same filesystem as runs_root")

        # Step 6: Stage A - prehash full validation
        pre = prehash_validate_artifacts(
            canonical_records=[dict(r) for r in canonical_records],
            retrieval_records=[dict(r) for r in retrieval_records],
            relationship_graph=dict(relationship_graph),
            document_text=document_text,
            allow_metadata_only_reconstruction=False,
        )
        if not pre.get("ok") or not pre.get("full_validation_performed") or not pre.get("successful_publication_allowed"):
            _write_failure_diagnostics(temp_dir, {"run_id": rid, "attempt_id": attempt_id, "stage": "prehash", "validation": pre})
            return {
                "ok": False, "published": False, "verified_existing": False, "status": INGESTION_STATUS_FAILED,
                "run_id": rid, "run_contract_hash": None, "final_dir": str(final_dir), "temp_dir": str(temp_dir),
                "artifact_hashes": None, "validation_summary": pre, "errors": pre.get("errors", []),
            }

        # Step 7: Stage B - hash phase
        norm, contract, rc_hash = _compute_expected()
        artifact_hashes = norm["artifact_hashes"]
        expected_counts = norm["expected_counts"]

        # Step 8: write temp artifacts atomically
        now = created_at
        canon_env = build_artifact_envelope(
            artifact_type=ARTIFACT_TYPE_CANONICAL_CLAUSES,
            artifact_schema_version=artifact_schema_version,
            created_at=now, producer=producer,
            content_hash=artifact_hashes["canonical_content_hash"],
            run_contract_hash=rc_hash,
            record_format=RECORD_FORMAT_JSONL,
            record_count=expected_counts["expected_canonical_count"],
        )
        parts_env = build_artifact_envelope(
            artifact_type=ARTIFACT_TYPE_RETRIEVAL_PARTS,
            artifact_schema_version=artifact_schema_version,
            created_at=now, producer=producer,
            content_hash=artifact_hashes["retrieval_part_content_hash"],
            run_contract_hash=rc_hash,
            record_format=RECORD_FORMAT_JSONL,
            record_count=expected_counts["expected_retrieval_part_count"],
        )
        rel_env = build_artifact_envelope(
            artifact_type=ARTIFACT_TYPE_RELATIONSHIP_GRAPH,
            artifact_schema_version=artifact_schema_version,
            created_at=now, producer=producer,
            content_hash=artifact_hashes["relationship_content_hash"],
            run_contract_hash=rc_hash,
            record_format="json",
            record_count=None,
        )
        rc_env = build_artifact_envelope(
            artifact_type=ARTIFACT_TYPE_RUN_CONTRACT,
            artifact_schema_version=artifact_schema_version,
            created_at=now, producer=producer,
            content_hash=compute_artifact_content_hash(contract),
            run_contract_hash=rc_hash,
            record_format="json",
            record_count=None,
        )

        atomic_write_jsonl(temp_dir / REQUIRED_ARTIFACT_FILES["canonical_clauses"], norm["canonical_records"])
        atomic_write_json(temp_dir / REQUIRED_ARTIFACT_FILES["canonical_clauses_envelope"], canon_env)
        atomic_write_jsonl(temp_dir / REQUIRED_ARTIFACT_FILES["retrieval_parts"], norm["retrieval_records"])
        atomic_write_json(temp_dir / REQUIRED_ARTIFACT_FILES["retrieval_parts_envelope"], parts_env)
        atomic_write_json(temp_dir / REQUIRED_ARTIFACT_FILES["relationship_graph"], norm["relationship_graph"])
        atomic_write_json(temp_dir / REQUIRED_ARTIFACT_FILES["relationship_graph_envelope"], rel_env)
        atomic_write_json(temp_dir / REQUIRED_ARTIFACT_FILES["run_contract"], contract)
        atomic_write_json(temp_dir / REQUIRED_ARTIFACT_FILES["run_contract_envelope"], rc_env)

        validation_summary = {
            "prehash": pre,
            "hashes": artifact_hashes,
            "run_contract_hash": rc_hash,
        }
        manifest = build_ingestion_manifest(
            run_id=rid,
            run_contract_hash=rc_hash,
            status=INGESTION_STATUS_ARTIFACTS_GENERATED,
            created_at=now,
            producer=producer,
            artifact_refs=[
                {"type": ARTIFACT_TYPE_CANONICAL_CLAUSES, "path": REQUIRED_ARTIFACT_FILES["canonical_clauses"], "envelope": REQUIRED_ARTIFACT_FILES["canonical_clauses_envelope"], "content_hash": artifact_hashes["canonical_content_hash"]},
                {"type": ARTIFACT_TYPE_RETRIEVAL_PARTS, "path": REQUIRED_ARTIFACT_FILES["retrieval_parts"], "envelope": REQUIRED_ARTIFACT_FILES["retrieval_parts_envelope"], "content_hash": artifact_hashes["retrieval_part_content_hash"]},
                {"type": ARTIFACT_TYPE_RELATIONSHIP_GRAPH, "path": REQUIRED_ARTIFACT_FILES["relationship_graph"], "envelope": REQUIRED_ARTIFACT_FILES["relationship_graph_envelope"], "content_hash": artifact_hashes["relationship_content_hash"]},
                {"type": ARTIFACT_TYPE_RUN_CONTRACT, "path": REQUIRED_ARTIFACT_FILES["run_contract"], "envelope": REQUIRED_ARTIFACT_FILES["run_contract_envelope"], "content_hash": rc_env["content_hash"]},
            ],
            expected_counts=expected_counts,
            validation_summary={"stage": "artifacts_generated"},
            source_fingerprint={
                "source_fingerprint_schema_version": contract["source_fingerprint_schema_version"],
                "corpus_id": contract["corpus_id"],
                "document_id": contract["document_id"],
                "document_id_case_policy": contract["document_id_case_policy"],
                "source_sha256": contract["source_sha256"],
                "source_size_bytes": contract["source_size_bytes"],
                **({"source_uri": contract["source_uri"]} if "source_uri" in contract else {}),
                "source_fingerprint": contract["source_fingerprint"],
            },
            attempt_id=attempt_id,
        )
        atomic_write_json(temp_dir / REQUIRED_ARTIFACT_FILES["ingestion_manifest"], manifest)
        atomic_write_json(temp_dir / REQUIRED_ARTIFACT_FILES["validation_report"], {"run_id": rid, "attempt_id": attempt_id, "status": "pre_publish", "prehash": pre, "artifact_hashes": artifact_hashes, "run_contract_hash": rc_hash})

        # Step 9: Stage C - post-hash validation
        post = posthash_validate_publication(
            temp_dir=temp_dir,
            expected_run_contract_hash=rc_hash,
            expected_artifact_content_hashes=artifact_hashes,
            expected_counts=expected_counts,
        )
        if not post.get("ok"):
            _write_failure_diagnostics(temp_dir, {"run_id": rid, "attempt_id": attempt_id, "stage": "posthash", "posthash": post})
            return {
                "ok": False, "published": False, "verified_existing": False, "status": INGESTION_STATUS_FAILED,
                "run_id": rid, "run_contract_hash": rc_hash, "final_dir": str(final_dir), "temp_dir": str(temp_dir),
                "artifact_hashes": artifact_hashes, "validation_summary": {"prehash": pre, "posthash": post}, "errors": post.get("errors", []),
            }

        # Update manifest to artifacts_validated before publish? manifest status inside published run should reflect validated state.
        manifest["status"] = INGESTION_STATUS_ARTIFACTS_VALIDATED
        manifest["validation_summary"] = {"stage": "artifacts_validated", "prehash_ok": True, "posthash_ok": True}
        atomic_write_json(temp_dir / REQUIRED_ARTIFACT_FILES["ingestion_manifest"], manifest)
        atomic_write_json(temp_dir / REQUIRED_ARTIFACT_FILES["validation_report"], {"run_id": rid, "attempt_id": attempt_id, "status": INGESTION_STATUS_ARTIFACTS_VALIDATED, "prehash": pre, "posthash": post, "artifact_hashes": artifact_hashes, "run_contract_hash": rc_hash})

        # Final pre-publish checks
        if not lock_path_acquired.exists():
            raise ArtifactConflictError("Lock missing before publish")
        if final_dir.exists():
            raise ArtifactConflictError("Final dir appeared before publish")
        # Re-run posthash for safety
        post2 = posthash_validate_publication(
            temp_dir=temp_dir,
            expected_run_contract_hash=rc_hash,
            expected_artifact_content_hashes=artifact_hashes,
            expected_counts=expected_counts,
            require_artifacts_validated_status=True,
        )
        if not post2.get("ok"):
            _write_failure_diagnostics(temp_dir, {"run_id": rid, "attempt_id": attempt_id, "stage": "final_prehash", "posthash": post2})
            return {
                "ok": False, "published": False, "verified_existing": False, "status": INGESTION_STATUS_FAILED,
                "run_id": rid, "run_contract_hash": rc_hash, "final_dir": str(final_dir), "temp_dir": str(temp_dir),
                "artifact_hashes": artifact_hashes, "validation_summary": {"prehash": pre, "posthash": post2}, "errors": post2.get("errors", []),
            }

        # Step 10: publish
        pub = publish_temp_run_dir_atomic(temp_dir=temp_dir, final_dir=final_dir, runs_root=root, lock_path=lock_path_acquired)

        # Step 11: success
        return {
            "ok": True,
            "published": True,
            "verified_existing": False,
            "status": INGESTION_STATUS_ARTIFACTS_VALIDATED,
            "run_id": rid,
            "run_contract_hash": rc_hash,
            "final_dir": str(final_dir),
            "temp_dir": str(temp_dir),
            "artifact_hashes": artifact_hashes,
            "validation_summary": {"prehash": pre, "posthash": post2},
            "errors": [],
            "publication": pub,
        }

    except (ArtifactConflictError, ArtifactPublicationError, S3ValidationError) as e:
        _write_failure_diagnostics(temp_dir, {"run_id": rid, "attempt_id": attempt_id, "stage": "exception", "error": str(e), "type": type(e).__name__})
        return {
            "ok": False, "published": False, "verified_existing": False, "status": INGESTION_STATUS_FAILED,
            "run_id": rid, "run_contract_hash": None, "final_dir": str(final_dir),
            "temp_dir": str(temp_dir) if temp_dir else None,
            "artifact_hashes": None, "validation_summary": {"ok": False, "error": str(e)},
            "errors": [{"code": "publication_error", "message": str(e), "type": type(e).__name__}],
        }
    except Exception as e:
        _write_failure_diagnostics(temp_dir, {"run_id": rid, "attempt_id": attempt_id, "stage": "unexpected_exception", "error": str(e), "type": type(e).__name__})
        return {
            "ok": False, "published": False, "verified_existing": False, "status": INGESTION_STATUS_FAILED,
            "run_id": rid, "run_contract_hash": None, "final_dir": str(final_dir),
            "temp_dir": str(temp_dir) if temp_dir else None,
            "artifact_hashes": None, "validation_summary": {"ok": False, "error": str(e)},
            "errors": [{"code": "unexpected_error", "message": str(e), "type": type(e).__name__}],
        }
