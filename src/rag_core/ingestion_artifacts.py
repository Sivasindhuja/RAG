"""S1 artifact schema definitions and validation (design-contract v3 aligned).

Scope (S1 only):
- Schema definitions and validation for canonical clause records, retrieval-part
  records, relationship artifacts, and version fields.
- Two-layer graph validation helpers and cross-layer mapping validation.
- No ID generation, no run_contract_hash, no object fingerprints, no atomic
  publication, no Weaviate/ingest/retriever/service changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ARTIFACT_SCHEMA_VERSION = "1.0.0-s1"
RELATIONSHIP_ARTIFACT_VERSION = "2.0.0-s1"
CLAUSE_GRAPH_RELATIONSHIP_TYPES = {
    "parent_child",
    "sibling",
    "previous_next",
    "explicit_cross_reference",
}
RETRIEVAL_PART_GRAPH_RELATIONSHIP_TYPES = {"continuation"}
ALLOWED_RELATIONSHIP_TYPES = CLAUSE_GRAPH_RELATIONSHIP_TYPES | RETRIEVAL_PART_GRAPH_RELATIONSHIP_TYPES
CLAUSE_EDGE_DIRECTIONS = {"parent_to_child", "child_to_parent", "next", "previous", "refers_to", "symmetric"}
CONTINUATION_DIRECTIONS = {"next", "previous"}


def _err(errors: List[Dict[str, Any]], code: str, message: str, **ctx: Any) -> None:
    e = {"code": code, "message": message}
    e.update(ctx)
    errors.append(e)


def _is_non_empty_str(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def normalize_canonical_id(obj: Any) -> Optional[str]:
    """Return machine canonical identity. canonical_record_id is alias of canonical_id."""
    cid = _get(obj, "canonical_id", None)
    rid = _get(obj, "canonical_record_id", None)
    if _is_non_empty_str(cid):
        return str(cid)
    if _is_non_empty_str(rid):
        return str(rid)
    return None


def normalize_canonical_clause_id(obj: Any) -> Optional[str]:
    v = _get(obj, "canonical_clause_id", None)
    if _is_non_empty_str(v):
        return str(v)
    # fallback to clause/section for existing records
    for k in ("clause_id", "section", "article"):
        v = _get(obj, k, None)
        if _is_non_empty_str(v):
            return str(v)
    return None


@dataclass
class CanonicalClauseRecord:
    """Schema for canonical clause artifact record (S1 validation shape)."""

    canonical_id: str
    clause_id: Optional[str]
    source: str
    start_offset: int
    end_offset: int
    start_page: int
    end_page: int
    text: str
    text_hash: str
    retrieval_part_ids: List[str] = field(default_factory=list)
    part_count: int = 1
    heading: Optional[str] = None
    heading_ancestry: Optional[str] = None
    article_id: Optional[str] = None
    section_id: Optional[str] = None
    subsection_id: Optional[str] = None
    canonical_clause_id: Optional[str] = None
    split_reason: Optional[str] = None
    embedding_limit_exceeded: bool = False
    artifact_schema_version: str = ARTIFACT_SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "artifact_schema_version": self.artifact_schema_version,
            "canonical_id": self.canonical_id,
            "canonical_record_id": self.canonical_id,  # compatibility alias
            "canonical_clause_id": self.canonical_clause_id or self.clause_id,
            "clause_id": self.clause_id,
            "source": self.source,
            "article_id": self.article_id,
            "section_id": self.section_id,
            "subsection_id": self.subsection_id,
            "heading": self.heading,
            "heading_ancestry": self.heading_ancestry,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "text": self.text,
            "text_hash": self.text_hash,
            "retrieval_part_ids": list(self.retrieval_part_ids),
            "part_count": self.part_count,
            "split_reason": self.split_reason,
            "embedding_limit_exceeded": self.embedding_limit_exceeded,
        }


@dataclass
class RetrievalPartRecord:
    """Schema for retrieval-part artifact record (S1 validation shape)."""

    chunk_id: str
    canonical_id: str
    source: str
    text: str
    start_offset: int
    end_offset: int
    start_page: int
    end_page: int
    continuation_index: int = 0
    continuation_count: int = 1
    canonical_clause_id: Optional[str] = None
    clause_id: Optional[str] = None
    heading_ancestry: Optional[str] = None
    split_reason: Optional[str] = None
    embedding_limit_exceeded: bool = False
    artifact_schema_version: str = ARTIFACT_SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "artifact_schema_version": self.artifact_schema_version,
            "chunk_id": self.chunk_id,
            "canonical_id": self.canonical_id,
            "canonical_record_id": self.canonical_id,  # compatibility alias
            "canonical_clause_id": self.canonical_clause_id or self.clause_id,
            "clause_id": self.clause_id,
            "source": self.source,
            "text": self.text,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "continuation_index": self.continuation_index,
            "continuation_count": self.continuation_count,
            "heading_ancestry": self.heading_ancestry,
            "split_reason": self.split_reason,
            "embedding_limit_exceeded": self.embedding_limit_exceeded,
        }


def validate_canonical_clause_record(record: Any) -> List[Dict[str, Any]]:
    errors: List[Dict[str, Any]] = []
    cid = normalize_canonical_id(record)
    if not _is_non_empty_str(cid):
        _err(errors, "missing_canonical_id", "canonical_id (machine identity) is required")
    source = _get(record, "source")
    if not _is_non_empty_str(source):
        _err(errors, "missing_source", "source is required")
    text = _get(record, "text")
    if not isinstance(text, str) or not text:
        _err(errors, "missing_text", "text is required")
    for k in ("start_offset", "end_offset", "start_page", "end_page"):
        v = _get(record, k)
        if not _is_int(v):
            _err(errors, "invalid_int", f"{k} must be int", field=k)
    so, eo = _get(record, "start_offset"), _get(record, "end_offset")
    if _is_int(so) and _is_int(eo) and not (0 <= so < eo):
        _err(errors, "invalid_offsets", "start_offset/end_offset must satisfy 0 <= start < end")
    sp, ep = _get(record, "start_page"), _get(record, "end_page")
    if _is_int(sp) and _is_int(ep) and not (0 <= sp <= ep):
        _err(errors, "invalid_pages", "start_page/end_page must satisfy 0 <= start <= end")
    part_ids = _get(record, "retrieval_part_ids")
    if not isinstance(part_ids, list) or not part_ids or not all(_is_non_empty_str(x) for x in part_ids):
        _err(errors, "invalid_retrieval_part_ids", "retrieval_part_ids must be non-empty list of non-empty strings")
    part_count = _get(record, "part_count")
    if not _is_int(part_count) or part_count < 1:
        _err(errors, "invalid_part_count", "part_count must be int >= 1")
    if isinstance(part_ids, list) and _is_int(part_count) and len(part_ids) != part_count:
        _err(errors, "part_count_mismatch", "part_count must equal len(retrieval_part_ids)")
    text_hash = _get(record, "text_hash")
    if not _is_non_empty_str(text_hash):
        _err(errors, "missing_text_hash", "text_hash is required")
    # canonical_clause_id is human/legal label - may be null for preamble/body
    ccl = _get(record, "canonical_clause_id")
    if ccl is not None and not _is_non_empty_str(ccl):
        _err(errors, "invalid_canonical_clause_id", "canonical_clause_id must be non-empty string or null")
    return errors


def validate_retrieval_part_record(record: Any) -> List[Dict[str, Any]]:
    errors: List[Dict[str, Any]] = []
    chunk_id = _get(record, "chunk_id")
    if not _is_non_empty_str(chunk_id):
        _err(errors, "missing_chunk_id", "chunk_id (retrieval-part machine identity) is required")
    cid = normalize_canonical_id(record)
    if not _is_non_empty_str(cid):
        _err(errors, "missing_canonical_id", "canonical_id (machine identity) is required")
    source = _get(record, "source")
    if not _is_non_empty_str(source):
        _err(errors, "missing_source", "source is required")
    text = _get(record, "text")
    if not isinstance(text, str) or not text:
        _err(errors, "missing_text", "text is required")
    for k in ("start_offset", "end_offset", "start_page", "end_page", "continuation_index", "continuation_count"):
        v = _get(record, k)
        if not _is_int(v):
            _err(errors, "invalid_int", f"{k} must be int", field=k)
    so, eo = _get(record, "start_offset"), _get(record, "end_offset")
    if _is_int(so) and _is_int(eo) and not (0 <= so < eo):
        _err(errors, "invalid_offsets", "start_offset/end_offset must satisfy 0 <= start < end")
    ci, cc = _get(record, "continuation_index"), _get(record, "continuation_count")
    if _is_int(ci) and _is_int(cc) and not (0 <= ci < cc):
        _err(errors, "invalid_continuation", "continuation_index must be < continuation_count")
    ccl = _get(record, "canonical_clause_id")
    if ccl is not None and not _is_non_empty_str(ccl):
        _err(errors, "invalid_canonical_clause_id", "canonical_clause_id must be non-empty string or null")
    return errors


def _edge_id(edge: Dict[str, Any]) -> Tuple:
    return (
        edge.get("graph_layer"),
        edge.get("relationship_type"),
        edge.get("source_canonical_id") or edge.get("source_chunk_id"),
        edge.get("target_canonical_id") or edge.get("target_chunk_id"),
        edge.get("direction"),
        edge.get("original_reference"),
        edge.get("normalized_reference"),
        edge.get("resolution_status"),
    )


def validate_clause_graph(
    clause_graph: Dict[str, Any],
    canonical_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    errors: List[Dict[str, Any]] = []
    edges = clause_graph.get("edges", []) if isinstance(clause_graph, dict) else []
    known = set(canonical_ids) if canonical_ids is not None else None
    seen: Set[Tuple] = set()
    for i, e in enumerate(edges):
        rtype = e.get("relationship_type")
        src = e.get("source_canonical_id")
        tgt = e.get("target_canonical_id")
        direction = e.get("direction") or e.get("directionality")
        ctx = {"index": i, "relationship_type": rtype, "source_canonical_id": src, "target_canonical_id": tgt}
        if rtype not in CLAUSE_GRAPH_RELATIONSHIP_TYPES:
            _err(errors, "invalid_edge_type", "invalid clause graph relationship type", **ctx)
        if not _is_non_empty_str(src):
            _err(errors, "missing_source_canonical_id", "source_canonical_id required", **ctx)
        if rtype == "explicit_cross_reference":
            if tgt is not None and not _is_non_empty_str(tgt):
                _err(errors, "invalid_target_canonical_id", "target_canonical_id must be string or null", **ctx)
            status = e.get("resolution_status")
            if status not in {"resolved", "unresolved", "ambiguous", None}:
                _err(errors, "invalid_cross_reference_status", "invalid resolution_status", **ctx)
            if not _is_non_empty_str(e.get("original_reference")):
                _err(errors, "missing_original_reference", "original_reference required for cross-reference", **ctx)
            if status == "ambiguous":
                cands = e.get("candidate_canonical_ids")
                if cands is not None and (not isinstance(cands, list) or not all(_is_non_empty_str(x) for x in cands)):
                    _err(errors, "invalid_candidates", "candidate_canonical_ids must be list of strings", **ctx)
        else:
            if not _is_non_empty_str(tgt):
                _err(errors, "missing_target_canonical_id", "target_canonical_id required for non-cross-reference clause edge", **ctx)
        if _is_non_empty_str(src) and _is_non_empty_str(tgt) and src == tgt:
            _err(errors, "self_edge", "self-edge not allowed", **ctx)
        if direction is not None and direction not in CLAUSE_EDGE_DIRECTIONS and direction not in {"directed", "symmetric"}:
            _err(errors, "invalid_direction", "invalid clause edge direction/directionality", **ctx)
        if known is not None:
            if _is_non_empty_str(src) and src not in known:
                _err(errors, "missing_endpoint", "source canonical endpoint missing", **ctx)
            if _is_non_empty_str(tgt) and tgt not in known:
                _err(errors, "missing_endpoint", "target canonical endpoint missing", **ctx)
        k = _edge_id({"graph_layer": "clause", **e})
        if k in seen:
            _err(errors, "duplicate_edge", "duplicate clause edge", **ctx)
        seen.add(k)
    return {"ok": len(errors) == 0, "errors": errors, "edge_count": len(edges)}


def validate_retrieval_part_graph(
    part_graph: Dict[str, Any],
    chunk_ids: Optional[Set[str]] = None,
    part_to_canonical: Optional[Dict[str, str]] = None,
    chunks_by_id: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    errors: List[Dict[str, Any]] = []
    edges = part_graph.get("edges", []) if isinstance(part_graph, dict) else []
    known = set(chunk_ids) if chunk_ids is not None else None
    seen: Set[Tuple] = set()
    for i, e in enumerate(edges):
        rtype = e.get("relationship_type")
        src = e.get("source_chunk_id")
        tgt = e.get("target_chunk_id")
        direction = e.get("direction") or ((e.get("metadata") or {}).get("order"))
        cid = e.get("canonical_id") or ((e.get("metadata") or {}).get("canonical_record_id"))
        ctx = {"index": i, "relationship_type": rtype, "source_chunk_id": src, "target_chunk_id": tgt, "canonical_id": cid}
        if rtype not in RETRIEVAL_PART_GRAPH_RELATIONSHIP_TYPES:
            _err(errors, "invalid_edge_type", "retrieval-part graph only allows continuation", **ctx)
        if not _is_non_empty_str(src) or not _is_non_empty_str(tgt):
            _err(errors, "missing_endpoint", "source_chunk_id and target_chunk_id required", **ctx)
        if _is_non_empty_str(src) and _is_non_empty_str(tgt) and src == tgt:
            _err(errors, "self_edge", "self-edge not allowed", **ctx)
        if direction not in CONTINUATION_DIRECTIONS:
            _err(errors, "invalid_direction", "continuation direction must be next/previous", **ctx)
        if not _is_non_empty_str(cid):
            _err(errors, "missing_canonical_id", "continuation edge requires canonical_id", **ctx)
        if known is not None:
            if _is_non_empty_str(src) and src not in known:
                _err(errors, "missing_endpoint", "source chunk endpoint missing", **ctx)
            if _is_non_empty_str(tgt) and tgt not in known:
                _err(errors, "missing_endpoint", "target chunk endpoint missing", **ctx)
        if part_to_canonical is not None and _is_non_empty_str(src) and _is_non_empty_str(tgt):
            csrc = part_to_canonical.get(src)
            ctgt = part_to_canonical.get(tgt)
            if csrc is None or ctgt is None:
                _err(errors, "missing_mapping", "continuation endpoint missing canonical mapping", **ctx)
            elif csrc != ctgt:
                _err(errors, "cross_canonical_continuation", "continuation endpoints must share canonical_id", **ctx)
            if _is_non_empty_str(cid) and csrc and cid != csrc:
                _err(errors, "canonical_id_mismatch", "continuation edge canonical_id mismatch", **ctx)
        if chunks_by_id is not None and _is_non_empty_str(src) and _is_non_empty_str(tgt):
            a = chunks_by_id.get(src)
            b = chunks_by_id.get(tgt)
            if a is not None and b is not None:
                ai = _get(a, "continuation_index")
                bi = _get(b, "continuation_index")
                if _is_int(ai) and _is_int(bi):
                    if direction == "next" and bi != ai + 1:
                        _err(errors, "invalid_continuation_order", "next continuation must be adjacent", **ctx)
                    if direction == "previous" and bi != ai - 1:
                        _err(errors, "invalid_continuation_order", "previous continuation must be adjacent", **ctx)
        k = _edge_id({"graph_layer": "retrieval_part", **e, "canonical_id": cid, "direction": direction})
        if k in seen:
            _err(errors, "duplicate_edge", "duplicate continuation edge", **ctx)
        seen.add(k)
    return {"ok": len(errors) == 0, "errors": errors, "edge_count": len(edges)}


def validate_canonical_part_mapping(
    canonical_to_parts: Dict[str, List[str]],
    part_to_canonical: Dict[str, str],
    known_canonical_ids: Optional[Set[str]] = None,
    known_chunk_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """One-to-many canonical-to-parts with total, single-valued reverse mapping."""
    errors: List[Dict[str, Any]] = []
    known_canon = set(known_canonical_ids) if known_canonical_ids is not None else None
    known_parts = set(known_chunk_ids) if known_chunk_ids is not None else None

    for cid, parts in (canonical_to_parts or {}).items():
        if not _is_non_empty_str(cid):
            _err(errors, "invalid_canonical_id", "canonical_to_parts key must be non-empty string")
            continue
        if known_canon is not None and cid not in known_canon:
            _err(errors, "unknown_canonical_id", "canonical_id not in known canonical set", canonical_id=cid)
        if not isinstance(parts, list) or not parts:
            _err(errors, "invalid_parts", "each canonical must map to one or more ordered part IDs", canonical_id=cid)
            continue
        seen_local: Set[str] = set()
        for pid in parts:
            if not _is_non_empty_str(pid):
                _err(errors, "invalid_part_id", "part ID must be non-empty string", canonical_id=cid)
                continue
            if pid in seen_local:
                _err(errors, "duplicate_part_in_canonical", "duplicate part in canonical mapping", canonical_id=cid, chunk_id=pid)
            seen_local.add(pid)
            if known_parts is not None and pid not in known_parts:
                _err(errors, "unknown_part_id", "part ID not in known chunk set", canonical_id=cid, chunk_id=pid)
            rev = (part_to_canonical or {}).get(pid)
            if rev is None:
                _err(errors, "missing_reverse_mapping", "part missing reverse mapping", canonical_id=cid, chunk_id=pid)
            elif rev != cid:
                _err(errors, "multi_canonical_mapping", "part maps to multiple/different canonical IDs", canonical_id=cid, chunk_id=pid, mapped_to=rev)

    for pid, cid in (part_to_canonical or {}).items():
        if not _is_non_empty_str(pid) or not _is_non_empty_str(cid):
            _err(errors, "invalid_reverse_mapping", "reverse mapping must be string->string")
            continue
        if known_parts is not None and pid not in known_parts:
            _err(errors, "unknown_part_id", "reverse mapping part not in known chunk set", chunk_id=pid)
        if known_canon is not None and cid not in known_canon:
            _err(errors, "unknown_canonical_id", "reverse mapping canonical not in known canonical set", canonical_id=cid)
        parts = (canonical_to_parts or {}).get(cid, [])
        if pid not in parts:
            _err(errors, "orphaned_part", "part reverse-maps to canonical but canonical does not list part", canonical_id=cid, chunk_id=pid)

    if known_parts is not None:
        for pid in known_parts:
            if pid not in (part_to_canonical or {}):
                _err(errors, "missing_reverse_mapping", "known part missing reverse mapping", chunk_id=pid)
    if known_canon is not None:
        for cid in known_canon:
            if cid not in (canonical_to_parts or {}) or not (canonical_to_parts or {}).get(cid):
                _err(errors, "missing_canonical_mapping", "known canonical missing part mapping", canonical_id=cid)

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "canonical_count": len(canonical_to_parts or {}),
        "part_count": len(part_to_canonical or {}),
    }


def validate_relationship_artifact(
    artifact: Dict[str, Any],
    known_canonical_ids: Optional[Set[str]] = None,
    known_chunk_ids: Optional[Set[str]] = None,
    chunks_by_id: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    errors: List[Dict[str, Any]] = []
    if not isinstance(artifact, dict):
        return {"ok": False, "errors": [{"code": "invalid_artifact", "message": "artifact must be dict"}]}
    c2p = artifact.get("canonical_to_parts") or {}
    p2c = artifact.get("part_to_canonical") or {}
    clause_graph = artifact.get("clause_graph") or {"edges": []}
    part_graph = artifact.get("retrieval_part_graph") or {"edges": []}

    mapping = validate_canonical_part_mapping(c2p, p2c, known_canonical_ids, known_chunk_ids)
    if not mapping["ok"]:
        errors.extend(mapping["errors"])
    clause = validate_clause_graph(clause_graph, known_canonical_ids)
    if not clause["ok"]:
        errors.extend(clause["errors"])
    part = validate_retrieval_part_graph(part_graph, known_chunk_ids, p2c, chunks_by_id)
    if not part["ok"]:
        errors.extend(part["errors"])

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "mapping": mapping,
        "clause_graph": clause,
        "retrieval_part_graph": part,
    }


# ---------------------------------------------------------------------------
# S3: Local ingestion artifact generation & publication contracts
# ---------------------------------------------------------------------------
# Additive S3 schemas/constants/validators. No S1 semantic changes.
# S3 success ends at artifacts_validated. Never validated_success.

import copy
import hashlib
import json as _json
from pathlib import Path as _Path

from .ingestion_identity import (
    ID_SCHEME_VERSION as _S2_ID_SCHEME_VERSION,
    RUN_CONTRACT_VERSION as _S2_RUN_CONTRACT_VERSION,
    UUID_SCHEME_VERSION as _S2_UUID_SCHEME_VERSION,
    IdentityRegistry as _IdentityRegistry,
    SourceFingerprint as _SourceFingerprint,
    canonical_json_dumps as _canonical_json_dumps,
    sha256_canonical_json as _sha256_canonical_json,
    validate_source_fingerprint as _validate_source_fingerprint,
)

# Lifecycle (S3 only)
# Note: INTERRUPTED is reserved for future recovery/reconciliation flows; S3 local
# publication currently does not emit it.
INGESTION_STATUS_PENDING = "pending"
INGESTION_STATUS_ARTIFACTS_GENERATED = "artifacts_generated"
INGESTION_STATUS_ARTIFACTS_VALIDATED = "artifacts_validated"
INGESTION_STATUS_FAILED = "failed"
INGESTION_STATUS_INTERRUPTED = "interrupted"
ALLOWED_S3_STATUSES = {
    INGESTION_STATUS_PENDING,
    INGESTION_STATUS_ARTIFACTS_GENERATED,
    INGESTION_STATUS_ARTIFACTS_VALIDATED,
    INGESTION_STATUS_FAILED,
    INGESTION_STATUS_INTERRUPTED,
}
TERMINAL_S3_STATUSES = {
    INGESTION_STATUS_ARTIFACTS_VALIDATED,
    INGESTION_STATUS_FAILED,
    INGESTION_STATUS_INTERRUPTED,
}
# Explicitly forbidden in S3
FORBIDDEN_S3_STATUSES = {"validated_success"}

# S3 schema/version constants (additive, immutable)
INGESTION_CONTRACT_VERSION = _S2_RUN_CONTRACT_VERSION  # reuse S2 value/meaning
RUN_CONTRACT_PAYLOAD_VERSION_V1 = "run_contract_payload:v1"
ARTIFACT_ENVELOPE_SCHEMA_VERSION_V1 = "artifact_envelope:v1"
INGESTION_MANIFEST_SCHEMA_VERSION_V1 = "ingestion_manifest:v1"
DETERMINISTIC_ORDERING_VERSION_V1 = "ordering:v1"
RECORD_FORMAT_JSONL = "jsonl"
PAYLOAD_HASH_RULE_CANONICAL_LOGICAL_PAYLOAD = "canonical_logical_payload"

ARTIFACT_TYPE_CANONICAL_CLAUSES = "canonical_clauses"
ARTIFACT_TYPE_RETRIEVAL_PARTS = "retrieval_parts"
ARTIFACT_TYPE_RELATIONSHIP_GRAPH = "relationship_graph"
ARTIFACT_TYPE_RUN_CONTRACT = "run_contract"

REQUIRED_ARTIFACT_FILES = {
    "canonical_clauses": "canonical_clauses.jsonl",
    "canonical_clauses_envelope": "canonical_clauses.envelope.json",
    "retrieval_parts": "retrieval_parts.jsonl",
    "retrieval_parts_envelope": "retrieval_parts.envelope.json",
    "relationship_graph": "relationship_graph.json",
    "relationship_graph_envelope": "relationship_graph.envelope.json",
    "run_contract": "run_contract.json",
    "run_contract_envelope": "run_contract.envelope.json",
    "ingestion_manifest": "ingestion_manifest.json",
    "validation_report": "validation_report.json",
}

EXPECTED_MANIFEST_ARTIFACT_REFS = {
    ARTIFACT_TYPE_CANONICAL_CLAUSES: {
        "path": REQUIRED_ARTIFACT_FILES["canonical_clauses"],
        "envelope": REQUIRED_ARTIFACT_FILES["canonical_clauses_envelope"],
    },
    ARTIFACT_TYPE_RETRIEVAL_PARTS: {
        "path": REQUIRED_ARTIFACT_FILES["retrieval_parts"],
        "envelope": REQUIRED_ARTIFACT_FILES["retrieval_parts_envelope"],
    },
    ARTIFACT_TYPE_RELATIONSHIP_GRAPH: {
        "path": REQUIRED_ARTIFACT_FILES["relationship_graph"],
        "envelope": REQUIRED_ARTIFACT_FILES["relationship_graph_envelope"],
    },
    ARTIFACT_TYPE_RUN_CONTRACT: {
        "path": REQUIRED_ARTIFACT_FILES["run_contract"],
        "envelope": REQUIRED_ARTIFACT_FILES["run_contract_envelope"],
    },
}

RUN_CONTRACT_V3_REQUIRED_FIELDS = {
    "contract_version",
    "run_contract_payload_version",
    "id_scheme_version",
    "uuid_scheme_version",
    "artifact_envelope_schema_version",
    "ingestion_manifest_schema_version",
    "source_fingerprint_schema_version",
    "corpus_id",
    "document_id",
    "document_id_case_policy",
    "source_fingerprint",
    "source_sha256",
    "source_size_bytes",
    "chunker_config",
    "embedding_config",
    "vectorizer_config",
    "weaviate_schema_version",
    "target_collection_name",
    "artifact_schema_version",
    "relationship_artifact_version",
    "canonical_content_hash",
    "retrieval_part_content_hash",
    "relationship_content_hash",
    "expected_canonical_count",
    "expected_retrieval_part_count",
    "expected_clause_edge_count",
    "expected_continuation_edge_count",
    "record_format",
    "payload_hash_rule",
    "deterministic_ordering_version",
}
RUN_CONTRACT_V3_OPTIONAL_FIELDS = {"source_uri"}
RUN_CONTRACT_V3_EXCLUDED_FIELDS = {
    "run_contract_hash",
    "manifest_final_hash",
    "envelope_hash",
    "self_hash",
    "content_hash",
    "run_id",
    "attempt_id",
    "created_at",
    "validated_at",
    "finalized_at",
    "imported_at",
    "timestamps",
    "durations",
    "host",
    "pid",
    "process_id",
    "process_metadata",
    "local_absolute_paths",
    "temp_dirs",
    "runs_root",
    "lock_path",
    "credentials",
    "secrets",
    "api_keys",
    "tokens",
    "raw_document_text",
    "mutable_status",
    "post_ingest_status",
    "post_ingest_counts",
    "weaviate_object_uuids",
    "remote_cluster_metadata",
    "producer",
    "diagnostic_notes",
}


class S3ValidationError(ValueError):
    """Raised when S3 validation fails closed."""


def _sha256_hex_str(v: Any) -> bool:
    return isinstance(v, str) and bool(__import__("re").fullmatch(r"[0-9a-f]{64}", v.lower()))


def _ensure_mapping(value: Any, *, name: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise S3ValidationError(f"{name} must be a dict")
    if not all(isinstance(k, str) for k in value.keys()):
        raise S3ValidationError(f"{name} must have string keys")
    return value


def _json_clone(value: Any) -> Any:
    return _json.loads(_canonical_json_dumps(value))


def _normalized_edge_for_hash(edge: Dict[str, Any]) -> Dict[str, Any]:
    d = _json_clone(_ensure_mapping(edge, name="edge"))
    d.pop("stable_fallback_hash", None)
    return d


def stable_edge_fallback_hash(edge: Dict[str, Any]) -> str:
    return _sha256_canonical_json(_normalized_edge_for_hash(edge))


def _edge_semantic_key_clause(edge: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        "clause",
        edge.get("relationship_type"),
        edge.get("source_canonical_id"),
        edge.get("target_canonical_id") or "",
        edge.get("direction") or edge.get("directionality") or "",
        edge.get("normalized_reference") or "",
        edge.get("resolution_status") or "",
        edge.get("original_reference") or "",
    )


def _edge_semantic_key_part(edge: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        "retrieval_part",
        edge.get("relationship_type"),
        edge.get("source_chunk_id"),
        edge.get("target_chunk_id"),
        edge.get("direction") or "",
        edge.get("canonical_id") or "",
        edge.get("normalized_reference") or "",
        edge.get("resolution_status") or "",
        edge.get("original_reference") or "",
    )


def _edge_semantic_key_flat(edge: Dict[str, Any]) -> Tuple[Any, ...]:
    meta = edge.get("metadata") if isinstance(edge.get("metadata"), dict) else {}
    meta_order = meta.get("order") if meta.get("order") is not None else meta.get("direction")
    return (
        "flat",
        edge.get("relationship_type"),
        edge.get("source_chunk_id") or "",
        edge.get("target_chunk_id") or "",
        edge.get("normalized_reference") or "",
        edge.get("resolution_status") or "",
        edge.get("original_reference") or "",
        "" if meta_order is None else str(meta_order),
    )


def normalize_and_sort_relationship_edges_for_s3(
    relationship_graph: Dict[str, Any],
) -> Dict[str, Any]:
    """Return a normalized/sorted copy of relationship graph for S3 payloads.

    Does not modify relationships.py runtime behavior; caller passes graph data.
    """
    graph = _json_clone(_ensure_mapping(relationship_graph, name="relationship_graph"))

    def _norm_edges(edges: Any, layer: str) -> List[Dict[str, Any]]:
        if edges is None:
            return []
        if not isinstance(edges, list):
            raise S3ValidationError(f"{layer} edges must be a list")
        seen: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        for i, raw in enumerate(edges):
            edge = _json_clone(_ensure_mapping(raw, name=f"{layer}.edges[{i}]"))
            if layer == "clause_graph":
                if edge.get("graph_layer") not in (None, "clause"):
                    # preserve but do not change meaning; normalize
                    pass
                edge.setdefault("graph_layer", "clause")
                rtype = edge.get("relationship_type")
                if rtype not in CLAUSE_GRAPH_RELATIONSHIP_TYPES:
                    raise S3ValidationError(f"Invalid clause_graph relationship_type: {rtype}")
                if not _is_non_empty_str(edge.get("source_canonical_id")):
                    raise S3ValidationError("clause_graph edge missing source_canonical_id")
                if rtype != "explicit_cross_reference" and not _is_non_empty_str(edge.get("target_canonical_id")):
                    raise S3ValidationError("clause_graph non-cross-reference edge missing target_canonical_id")
                if rtype == "explicit_cross_reference":
                    tgt = edge.get("target_canonical_id")
                    if tgt is not None and not _is_non_empty_str(tgt):
                        raise S3ValidationError("clause_graph cross-reference target_canonical_id must be string or null")
                sk = _edge_semantic_key_clause(edge)
            elif layer == "retrieval_part_graph":
                edge.setdefault("graph_layer", "retrieval_part")
                rtype = edge.get("relationship_type")
                if rtype not in RETRIEVAL_PART_GRAPH_RELATIONSHIP_TYPES:
                    raise S3ValidationError(f"Invalid retrieval_part_graph relationship_type: {rtype}")
                for k in ("source_chunk_id", "target_chunk_id", "canonical_id"):
                    if not _is_non_empty_str(edge.get(k)):
                        raise S3ValidationError(f"retrieval_part_graph edge missing {k}")
                direction = edge.get("direction") or ((edge.get("metadata") or {}).get("order"))
                if direction not in CONTINUATION_DIRECTIONS:
                    raise S3ValidationError("retrieval_part_graph continuation direction must be next/previous")
                edge["direction"] = direction
                sk = _edge_semantic_key_part(edge)
            elif layer == "edges":
                rtype = edge.get("relationship_type")
                if not _is_non_empty_str(rtype):
                    raise S3ValidationError("flat edge missing relationship_type")
                sk = _edge_semantic_key_flat(edge)
            else:
                raise S3ValidationError(f"Unknown edge layer: {layer}")
            ph = _sha256_canonical_json(_normalized_edge_for_hash(edge))
            existing = seen.get(sk)
            if existing is None:
                edge["stable_fallback_hash"] = stable_edge_fallback_hash(edge)
                seen[sk] = {"edge": edge, "payload_hash": ph, "semantic_key": sk}
            else:
                if existing["payload_hash"] != ph:
                    raise S3ValidationError(
                        f"Conflicting duplicate edge in {layer}: semantic_key={sk}, existing_hash={existing['payload_hash']}, new_hash={ph}"
                    )
                # identical payload -> dedupe
        out = [v["edge"] for v in seen.values()]
        out.sort(key=lambda e: (
            _edge_semantic_key_clause(e) if layer == "clause_graph" else
            _edge_semantic_key_part(e) if layer == "retrieval_part_graph" else
            _edge_semantic_key_flat(e),
            e.get("stable_fallback_hash", ""),
        ))
        return out

    clause = graph.get("clause_graph") if isinstance(graph.get("clause_graph"), dict) else {"edges": []}
    part = graph.get("retrieval_part_graph") if isinstance(graph.get("retrieval_part_graph"), dict) else {"edges": []}
    clause_edges = _norm_edges(clause.get("edges", []), "clause_graph")
    part_edges = _norm_edges(part.get("edges", []), "retrieval_part_graph")
    flat_edges = _norm_edges(graph.get("edges", []), "edges")

    # remove stable_fallback_hash from emitted payload? spec requires it computed for ordering; keeping in normalized payload is harmless and deterministic.
    # Preserve meaning; keep stable_fallback_hash as explicit deterministic metadata.
    graph["clause_graph"] = {**clause, "edges": clause_edges}
    graph["retrieval_part_graph"] = {**part, "edges": part_edges}
    graph["edges"] = flat_edges
    return graph


def build_canonical_logical_payload(
    *,
    records: Sequence[Dict[str, Any]],
    artifact_schema_version: str,
) -> Dict[str, Any]:
    if not isinstance(artifact_schema_version, str) or not artifact_schema_version.strip():
        raise S3ValidationError("artifact_schema_version must be non-empty string")
    recs = []
    seen_ids: Set[str] = set()
    for i, r in enumerate(records):
        rec = _json_clone(_ensure_mapping(r, name=f"canonical_records[{i}]"))
        cid = normalize_canonical_id(rec)
        if not _is_non_empty_str(cid):
            raise S3ValidationError(f"canonical_records[{i}] missing canonical_id")
        if cid in seen_ids:
            raise S3ValidationError(f"Duplicate canonical_id in canonical payload: {cid}")
        seen_ids.add(cid)
        for k in ("start_offset", "end_offset"):
            if not _is_int(rec.get(k)):
                raise S3ValidationError(f"canonical_records[{i}] missing int {k}")
        if not _is_non_empty_str(rec.get("source")):
            raise S3ValidationError(f"canonical_records[{i}] missing source")
        rec["canonical_id"] = cid
        rec.setdefault("canonical_record_id", cid)
        if rec.get("canonical_record_id") != cid:
            raise S3ValidationError(f"canonical_records[{i}] canonical_id/canonical_record_id mismatch")
        recs.append(rec)
    recs.sort(key=lambda r: (int(r["start_offset"]), int(r["end_offset"]), str(r["canonical_id"]), str(r.get("source", ""))))
    return {
        "artifact_type": ARTIFACT_TYPE_CANONICAL_CLAUSES,
        "artifact_schema_version": artifact_schema_version,
        "record_count": len(recs),
        "records": recs,
    }


def build_retrieval_part_logical_payload(
    *,
    records: Sequence[Dict[str, Any]],
    artifact_schema_version: str,
) -> Dict[str, Any]:
    if not isinstance(artifact_schema_version, str) or not artifact_schema_version.strip():
        raise S3ValidationError("artifact_schema_version must be non-empty string")
    recs = []
    seen_ids: Set[str] = set()
    for i, r in enumerate(records):
        rec = _json_clone(_ensure_mapping(r, name=f"retrieval_records[{i}]"))
        chunk_id = rec.get("chunk_id")
        cid = normalize_canonical_id(rec)
        if not _is_non_empty_str(chunk_id):
            raise S3ValidationError(f"retrieval_records[{i}] missing chunk_id")
        if chunk_id in seen_ids:
            raise S3ValidationError(f"Duplicate chunk_id in retrieval payload: {chunk_id}")
        seen_ids.add(chunk_id)
        if not _is_non_empty_str(cid):
            raise S3ValidationError(f"retrieval_records[{i}] missing canonical_id")
        for k in ("continuation_index", "start_offset", "end_offset"):
            if not _is_int(rec.get(k)):
                raise S3ValidationError(f"retrieval_records[{i}] missing int {k}")
        rec["canonical_id"] = cid
        rec.setdefault("canonical_record_id", cid)
        if rec.get("canonical_record_id") != cid:
            raise S3ValidationError(f"retrieval_records[{i}] canonical_id/canonical_record_id mismatch")
        recs.append(rec)
    recs.sort(key=lambda r: (
        str(r["canonical_id"]),
        int(r["continuation_index"]),
        int(r["start_offset"]),
        int(r["end_offset"]),
        str(r["chunk_id"]),
    ))
    return {
        "artifact_type": ARTIFACT_TYPE_RETRIEVAL_PARTS,
        "artifact_schema_version": artifact_schema_version,
        "record_count": len(recs),
        "records": recs,
    }


def build_relationship_logical_payload(
    *,
    relationship_graph: Dict[str, Any],
    artifact_schema_version: str,
) -> Dict[str, Any]:
    if not isinstance(artifact_schema_version, str) or not artifact_schema_version.strip():
        raise S3ValidationError("artifact_schema_version must be non-empty string")
    graph = normalize_and_sort_relationship_edges_for_s3(relationship_graph)
    # deterministic top-level shape for hashing
    payload = {
        "artifact_type": ARTIFACT_TYPE_RELATIONSHIP_GRAPH,
        "artifact_schema_version": artifact_schema_version,
        "relationship_artifact_version": graph.get("relationship_artifact_version"),
        "chunk_count": graph.get("chunk_count"),
        "edge_count": len(graph.get("edges", [])),
        "unresolved_reference_count": graph.get("unresolved_reference_count"),
        "ambiguous_reference_count": graph.get("ambiguous_reference_count"),
        "canonical_to_parts": graph.get("canonical_to_parts") or {},
        "part_to_canonical": graph.get("part_to_canonical") or {},
        "clause_graph": graph.get("clause_graph") or {"edges": []},
        "retrieval_part_graph": graph.get("retrieval_part_graph") or {"edges": []},
        "edges": graph.get("edges") or [],
        "unresolved_references": graph.get("unresolved_references") or [],
        "ambiguous_references": graph.get("ambiguous_references") or [],
    }
    # ensure canonicalizable
    _canonical_json_dumps(payload)
    return payload


def compute_artifact_content_hash(logical_payload: Dict[str, Any]) -> str:
    if not isinstance(logical_payload, dict):
        raise S3ValidationError("logical_payload must be dict")
    return _sha256_canonical_json(logical_payload)


def build_artifact_envelope(
    *,
    artifact_type: str,
    artifact_schema_version: str,
    created_at: str,
    producer: str,
    content_hash: str,
    run_contract_hash: str,
    record_format: str,
    record_count: Optional[int] = None,
) -> Dict[str, Any]:
    for name, val in (
        ("artifact_type", artifact_type),
        ("artifact_schema_version", artifact_schema_version),
        ("created_at", created_at),
        ("producer", producer),
        ("content_hash", content_hash),
        ("run_contract_hash", run_contract_hash),
        ("record_format", record_format),
    ):
        if not isinstance(val, str) or not val.strip():
            raise S3ValidationError(f"{name} must be non-empty string")
    if not _sha256_hex_str(content_hash) or not _sha256_hex_str(run_contract_hash):
        raise S3ValidationError("content_hash and run_contract_hash must be 64-char hex")
    if record_count is not None and (not _is_int(record_count) or record_count < 0):
        raise S3ValidationError("record_count must be non-negative int or None")
    env = {
        "envelope_schema_version": ARTIFACT_ENVELOPE_SCHEMA_VERSION_V1,
        "artifact_type": artifact_type,
        "artifact_schema_version": artifact_schema_version,
        "created_at": created_at,
        "producer": producer,
        "content_hash": content_hash.lower(),
        "run_contract_hash": run_contract_hash.lower(),
        "record_format": record_format,
    }
    if record_count is not None:
        env["record_count"] = record_count
    _canonical_json_dumps(env)
    return env


def validate_artifact_envelope(envelope: Dict[str, Any]) -> List[Dict[str, Any]]:
    errs: List[Dict[str, Any]] = []
    if not isinstance(envelope, dict):
        return [{"code": "invalid_envelope", "message": "envelope must be dict"}]
    for k in ("envelope_schema_version", "artifact_type", "artifact_schema_version", "created_at", "producer", "content_hash", "run_contract_hash", "record_format"):
        if not _is_non_empty_str(envelope.get(k)):
            _err(errs, "missing_field", f"{k} is required", field=k)
    for k in ("content_hash", "run_contract_hash"):
        v = envelope.get(k)
        if isinstance(v, str) and not _sha256_hex_str(v):
            _err(errs, "invalid_hash", f"{k} must be 64-char hex", field=k)
    rc = envelope.get("record_count")
    if rc is not None and (not _is_int(rc) or rc < 0):
        _err(errs, "invalid_record_count", "record_count must be non-negative int", field="record_count")
    return errs


def _reconstruct_s2_source_fingerprint_payload_from_structured_fields(fields: Dict[str, Any]) -> Dict[str, Any]:
    """Reconstruct exact S2 SourceFingerprint.payload() shape from structured fields."""
    required = ["source_fingerprint_schema_version", "corpus_id", "document_id", "document_id_case_policy", "source_sha256", "source_size_bytes"]
    missing = [k for k in required if k not in fields]
    if missing:
        raise S3ValidationError(f"Missing source identity fields for S2 reconstruction: {missing}")
    schema_version = fields["source_fingerprint_schema_version"]
    corpus_id = fields["corpus_id"]
    document_id = fields["document_id"]
    case_policy = fields["document_id_case_policy"]
    source_sha256 = fields["source_sha256"]
    source_size_bytes = fields["source_size_bytes"]
    source_uri = fields.get("source_uri")
    payload: Dict[str, Any] = {
        "schema_version": schema_version,
        "corpus_id": corpus_id,
        "document_id": document_id,
        "document_id_case_policy": case_policy,
        "source_sha256": source_sha256,
        "source_size_bytes": source_size_bytes,
    }
    if source_uri is not None:
        payload["source_uri"] = source_uri
    # Validate through S2 rules to ensure exact compatibility
    _validate_source_fingerprint(payload)
    return payload


def compute_source_fingerprint_digest_from_fields(fields: Dict[str, Any]) -> str:
    payload = _reconstruct_s2_source_fingerprint_payload_from_structured_fields(fields)
    return _sha256_canonical_json(payload)


def validate_source_fingerprint_structured_fields(fields: Dict[str, Any]) -> List[Dict[str, Any]]:
    errs: List[Dict[str, Any]] = []
    try:
        payload = _reconstruct_s2_source_fingerprint_payload_from_structured_fields(fields)
    except Exception as e:
        return [{"code": "invalid_source_fingerprint", "message": str(e)}]
    expected = _sha256_canonical_json(payload)
    actual = fields.get("source_fingerprint")
    if not _sha256_hex_str(actual):
        _err(errs, "invalid_source_fingerprint_digest", "source_fingerprint must be 64-char hex")
    elif actual.lower() != expected.lower():
        _err(errs, "source_fingerprint_mismatch", "Stored source_fingerprint digest does not match reconstructed S2 payload", expected=expected, actual=actual.lower())
    return errs


def build_run_contract_payload_v3(
    *,
    contract_version: str,
    run_contract_payload_version: str,
    id_scheme_version: str,
    uuid_scheme_version: str,
    artifact_envelope_schema_version: str,
    ingestion_manifest_schema_version: str,
    source_fingerprint: Any,
    chunker_config: Dict[str, Any],
    embedding_config: Dict[str, Any],
    vectorizer_config: Dict[str, Any],
    weaviate_schema_version: str,
    target_collection_name: str,
    artifact_schema_version: str,
    relationship_artifact_version: str,
    canonical_content_hash: str,
    retrieval_part_content_hash: str,
    relationship_content_hash: str,
    expected_canonical_count: int,
    expected_retrieval_part_count: int,
    expected_clause_edge_count: int,
    expected_continuation_edge_count: int,
    record_format: str,
    payload_hash_rule: str,
    deterministic_ordering_version: str,
) -> Dict[str, Any]:
    """Build deterministic S3 v3 run-contract payload. No defaults for required fields."""
    # Required explicit string args
    required_str = {
        "contract_version": contract_version,
        "run_contract_payload_version": run_contract_payload_version,
        "id_scheme_version": id_scheme_version,
        "uuid_scheme_version": uuid_scheme_version,
        "artifact_envelope_schema_version": artifact_envelope_schema_version,
        "ingestion_manifest_schema_version": ingestion_manifest_schema_version,
        "weaviate_schema_version": weaviate_schema_version,
        "target_collection_name": target_collection_name,
        "artifact_schema_version": artifact_schema_version,
        "relationship_artifact_version": relationship_artifact_version,
        "canonical_content_hash": canonical_content_hash,
        "retrieval_part_content_hash": retrieval_part_content_hash,
        "relationship_content_hash": relationship_content_hash,
        "record_format": record_format,
        "payload_hash_rule": payload_hash_rule,
        "deterministic_ordering_version": deterministic_ordering_version,
    }
    for k, v in required_str.items():
        if not isinstance(v, str) or not v.strip():
            raise S3ValidationError(f"{k} must be a non-empty string")

    # Validate S2 source fingerprint and derive complete source identity
    if isinstance(source_fingerprint, _SourceFingerprint):
        sf_obj = source_fingerprint
    elif isinstance(source_fingerprint, dict):
        _validate_source_fingerprint(source_fingerprint)
        # Build from mapping to get normalized object
        d = dict(source_fingerprint)
        sf_obj = _SourceFingerprint(
            schema_version=d["schema_version"],
            corpus_id=d["corpus_id"],
            document_id=d["document_id"],
            document_id_case_policy=d["document_id_case_policy"],
            source_sha256=d["source_sha256"],
            source_size_bytes=d["source_size_bytes"],
            source_uri=d.get("source_uri"),
        )
    else:
        raise S3ValidationError("source_fingerprint must be S2 SourceFingerprint or mapping")
    _validate_source_fingerprint(sf_obj)
    sf_payload = sf_obj.payload()
    sf_hex = sf_obj.fingerprint_hex().lower()

    for k in ("chunker_config", "embedding_config", "vectorizer_config"):
        if not isinstance(locals()[k], dict):
            raise S3ValidationError(f"{k} must be dict")

    for k, v in (
        ("expected_canonical_count", expected_canonical_count),
        ("expected_retrieval_part_count", expected_retrieval_part_count),
        ("expected_clause_edge_count", expected_clause_edge_count),
        ("expected_continuation_edge_count", expected_continuation_edge_count),
    ):
        if not _is_int(v) or v < 0:
            raise S3ValidationError(f"{k} must be non-negative int")

    for k in ("canonical_content_hash", "retrieval_part_content_hash", "relationship_content_hash"):
        if not _sha256_hex_str(required_str[k]):
            raise S3ValidationError(f"{k} must be 64-char hex")

    payload: Dict[str, Any] = {
        "contract_version": contract_version,
        "run_contract_payload_version": run_contract_payload_version,
        "id_scheme_version": id_scheme_version,
        "uuid_scheme_version": uuid_scheme_version,
        "artifact_envelope_schema_version": artifact_envelope_schema_version,
        "ingestion_manifest_schema_version": ingestion_manifest_schema_version,
        "source_fingerprint_schema_version": sf_payload["schema_version"],
        "corpus_id": sf_payload["corpus_id"],
        "document_id": sf_payload["document_id"],
        "document_id_case_policy": sf_payload["document_id_case_policy"],
        "source_fingerprint": sf_hex,
        "source_sha256": str(sf_payload["source_sha256"]).lower(),
        "source_size_bytes": sf_payload["source_size_bytes"],
        "chunker_config": _json_clone(chunker_config),
        "embedding_config": _json_clone(embedding_config),
        "vectorizer_config": _json_clone(vectorizer_config),
        "weaviate_schema_version": weaviate_schema_version,
        "target_collection_name": target_collection_name,
        "artifact_schema_version": artifact_schema_version,
        "relationship_artifact_version": relationship_artifact_version,
        "canonical_content_hash": canonical_content_hash.lower(),
        "retrieval_part_content_hash": retrieval_part_content_hash.lower(),
        "relationship_content_hash": relationship_content_hash.lower(),
        "expected_canonical_count": expected_canonical_count,
        "expected_retrieval_part_count": expected_retrieval_part_count,
        "expected_clause_edge_count": expected_clause_edge_count,
        "expected_continuation_edge_count": expected_continuation_edge_count,
        "record_format": record_format,
        "payload_hash_rule": payload_hash_rule,
        "deterministic_ordering_version": deterministic_ordering_version,
    }
    if "source_uri" in sf_payload and sf_payload["source_uri"] is not None:
        payload["source_uri"] = sf_payload["source_uri"]

    # reject excluded fields (none should be present; defensive)
    for k in RUN_CONTRACT_V3_EXCLUDED_FIELDS:
        if k in payload:
            raise S3ValidationError(f"Excluded field present in run contract payload: {k}")
    for k in RUN_CONTRACT_V3_REQUIRED_FIELDS:
        if k not in payload:
            raise S3ValidationError(f"Missing required run contract field: {k}")

    # verify reconstructed digest matches
    fp_check = validate_source_fingerprint_structured_fields(payload)
    if fp_check:
        raise S3ValidationError(f"Source fingerprint reconstruction check failed: {fp_check}")

    _canonical_json_dumps(payload)
    return payload


def compute_run_contract_hash_v3(payload: Dict[str, Any]) -> str:
    if not isinstance(payload, dict):
        raise S3ValidationError("run contract payload must be dict")
    for k in RUN_CONTRACT_V3_EXCLUDED_FIELDS:
        if k in payload:
            raise S3ValidationError(f"Excluded/self-referential field in run contract payload: {k}")
    for k in RUN_CONTRACT_V3_REQUIRED_FIELDS:
        if k not in payload:
            raise S3ValidationError(f"Missing run contract field: {k}")
    fp_errs = validate_source_fingerprint_structured_fields(payload)
    if fp_errs:
        raise S3ValidationError(f"Invalid source fingerprint in contract: {fp_errs}")
    return _sha256_canonical_json(payload)


def compare_run_contract_deterministic_fields(
    stored: Dict[str, Any],
    expected: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Compare all deterministic v3 run-contract fields explicitly.

    Retains caller responsibility to also verify run_contract_hash.
    """
    errs: List[Dict[str, Any]] = []
    if not isinstance(stored, dict) or not isinstance(expected, dict):
        return [{"code": "invalid_run_contract", "message": "stored and expected run contracts must be dicts"}]

    required = set(RUN_CONTRACT_V3_REQUIRED_FIELDS)
    optional = set(RUN_CONTRACT_V3_OPTIONAL_FIELDS)
    allowed = required | optional
    excluded = set(RUN_CONTRACT_V3_EXCLUDED_FIELDS)

    for label, payload in (("stored", stored), ("expected", expected)):
        for k in required:
            if k not in payload:
                _err(errs, "missing_deterministic_field", f"{label} run contract missing required field", field=k)
        for k in payload.keys():
            if k in excluded:
                _err(errs, "excluded_field_present", f"{label} run contract contains excluded field", field=k)
            elif k not in allowed:
                _err(errs, "unexpected_deterministic_field", f"{label} run contract contains unexpected field", field=k)

    # Compare required fields exactly
    for k in sorted(required):
        if k not in stored or k not in expected:
            continue
        sv = stored.get(k)
        ev = expected.get(k)
        if _sha256_canonical_json(sv) != _sha256_canonical_json(ev):
            _err(errs, "run_contract_field_mismatch", f"deterministic field mismatch: {k}", field=k, stored=sv, expected=ev)

    # Optional field presence/absence and value
    for k in sorted(optional):
        s_has = k in stored
        e_has = k in expected
        if s_has != e_has:
            _err(errs, "run_contract_optional_field_presence_mismatch", f"optional field presence mismatch: {k}", field=k, stored_present=s_has, expected_present=e_has)
            continue
        if s_has and e_has:
            if _sha256_canonical_json(stored.get(k)) != _sha256_canonical_json(expected.get(k)):
                _err(errs, "run_contract_field_mismatch", f"deterministic field mismatch: {k}", field=k, stored=stored.get(k), expected=expected.get(k))

    # Verify hash agreement as additional integrity check if both hashes provided by caller context
    # Caller should still verify run_contract_hash separately.
    return errs


def build_ingestion_manifest(
    *,
    run_id: str,
    run_contract_hash: str,
    status: str,
    created_at: str,
    producer: str,
    artifact_refs: Sequence[Dict[str, Any]],
    expected_counts: Dict[str, Any],
    validation_summary: Dict[str, Any],
    source_fingerprint: Dict[str, Any],
    attempt_id: Optional[str] = None,
    notes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    for name, val in {"run_id": run_id, "run_contract_hash": run_contract_hash, "status": status, "created_at": created_at, "producer": producer}.items():
        if not isinstance(val, str) or not val.strip():
            raise S3ValidationError(f"{name} must be non-empty string")
    if status not in ALLOWED_S3_STATUSES:
        raise S3ValidationError(f"Invalid S3 status: {status}")
    if status in FORBIDDEN_S3_STATUSES:
        raise S3ValidationError(f"Forbidden S3 status: {status}")
    if not _sha256_hex_str(run_contract_hash):
        raise S3ValidationError("run_contract_hash must be 64-char hex")
    if not isinstance(artifact_refs, list) or not all(isinstance(x, dict) for x in artifact_refs):
        raise S3ValidationError("artifact_refs must be list of dicts")
    if not isinstance(expected_counts, dict) or not isinstance(validation_summary, dict) or not isinstance(source_fingerprint, dict):
        raise S3ValidationError("expected_counts/validation_summary/source_fingerprint must be dicts")
    manifest = {
        "manifest_schema_version": INGESTION_MANIFEST_SCHEMA_VERSION_V1,
        "run_id": run_id,
        "run_contract_hash": run_contract_hash.lower(),
        "status": status,
        "created_at": created_at,
        "producer": producer,
        "artifact_refs": _json_clone(list(artifact_refs)),
        "expected_counts": _json_clone(expected_counts),
        "validation_summary": _json_clone(validation_summary),
        "source_fingerprint": _json_clone(source_fingerprint),
    }
    if attempt_id is not None:
        if not isinstance(attempt_id, str) or not attempt_id.strip():
            raise S3ValidationError("attempt_id must be non-empty string when provided")
        manifest["attempt_id"] = attempt_id
    if notes is not None:
        if not isinstance(notes, dict):
            raise S3ValidationError("notes must be dict when provided")
        manifest["notes"] = _json_clone(notes)
    _canonical_json_dumps(manifest)
    return manifest


def validate_ingestion_manifest(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    errs: List[Dict[str, Any]] = []
    if not isinstance(manifest, dict):
        return [{"code": "invalid_manifest", "message": "manifest must be dict"}]
    for k in ("manifest_schema_version", "run_id", "run_contract_hash", "status", "created_at", "producer"):
        if not _is_non_empty_str(manifest.get(k)):
            _err(errs, "missing_field", f"{k} is required", field=k)
    status = manifest.get("status")
    if isinstance(status, str) and status not in ALLOWED_S3_STATUSES:
        _err(errs, "invalid_status", f"Invalid S3 status: {status}", field="status")
    if status in FORBIDDEN_S3_STATUSES:
        _err(errs, "forbidden_status", f"Forbidden S3 status: {status}", field="status")
    rh = manifest.get("run_contract_hash")
    if isinstance(rh, str) and not _sha256_hex_str(rh):
        _err(errs, "invalid_hash", "run_contract_hash must be 64-char hex", field="run_contract_hash")
    for k in ("artifact_refs", "expected_counts", "validation_summary", "source_fingerprint"):
        if not isinstance(manifest.get(k), (list if k == "artifact_refs" else dict)):
            _err(errs, "invalid_field_type", f"{k} has invalid type", field=k)
    return errs


def validate_manifest_artifact_refs(
    manifest: Dict[str, Any],
    *,
    run_contract_hash: str,
    actual_artifact_content_hashes: Dict[str, str],
    artifact_dir: Optional[Any] = None,
    envelopes: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Strictly validate manifest.artifact_refs against S3 schema/contract."""
    errs: List[Dict[str, Any]] = []
    if not isinstance(manifest, dict):
        return [{"code": "invalid_manifest", "message": "manifest must be dict"}]
    refs = manifest.get("artifact_refs")
    if not isinstance(refs, list):
        return [{"code": "invalid_artifact_refs", "message": "artifact_refs must be a list"}]

    expected = EXPECTED_MANIFEST_ARTIFACT_REFS
    seen_types: Set[str] = set()
    normalized_refs: Dict[str, Dict[str, Any]] = {}

    for i, ref in enumerate(refs):
        if not isinstance(ref, dict):
            _err(errs, "malformed_artifact_ref", "artifact ref must be an object", index=i)
            continue
        rtype = ref.get("type")
        if not _is_non_empty_str(rtype):
            _err(errs, "malformed_artifact_ref", "artifact ref missing non-empty type", index=i)
            continue
        if rtype in seen_types:
            _err(errs, "duplicate_artifact_ref_type", f"duplicate artifact ref type: {rtype}", type=rtype)
            continue
        seen_types.add(rtype)
        if rtype not in expected:
            _err(errs, "unexpected_artifact_ref", f"unexpected artifact ref type: {rtype}", type=rtype)
            continue
        exp = expected[rtype]
        path = ref.get("path")
        env_path = ref.get("envelope")
        ch = ref.get("content_hash")
        if not _is_non_empty_str(path) or not _is_non_empty_str(env_path):
            _err(errs, "malformed_artifact_ref", "artifact ref path/envelope must be non-empty strings", type=rtype)
            continue
        if path != exp["path"]:
            _err(errs, "artifact_ref_path_mismatch", f"incorrect path for {rtype}", type=rtype, expected=exp["path"], actual=path)
        if env_path != exp["envelope"]:
            _err(errs, "artifact_ref_envelope_mismatch", f"incorrect envelope path for {rtype}", type=rtype, expected=exp["envelope"], actual=env_path)
        if not _sha256_hex_str(ch):
            _err(errs, "invalid_artifact_ref_hash", f"invalid content_hash for {rtype}", type=rtype)
            continue
        normalized_refs[rtype] = {"path": path, "envelope": env_path, "content_hash": ch.lower()}

    for rtype in expected.keys():
        if rtype not in seen_types:
            _err(errs, "missing_artifact_ref", f"missing required artifact ref: {rtype}", type=rtype)

    # Hash agreement and envelope agreement
    for rtype, ref in normalized_refs.items():
        # expected content hash key
        hash_key = "canonical_content_hash" if rtype == ARTIFACT_TYPE_CANONICAL_CLAUSES else (
            "retrieval_part_content_hash" if rtype == ARTIFACT_TYPE_RETRIEVAL_PARTS else (
                "relationship_content_hash" if rtype == ARTIFACT_TYPE_RELATIONSHIP_GRAPH else (
                    "run_contract_content_hash" if rtype == ARTIFACT_TYPE_RUN_CONTRACT else None)))
        actual = (actual_artifact_content_hashes or {}).get(hash_key) if hash_key else None
        if actual is not None and _sha256_hex_str(actual):
            if ref["content_hash"] != actual.lower():
                _err(errs, "artifact_ref_hash_mismatch", f"artifact ref content_hash mismatch for {rtype}", type=rtype, expected=actual.lower(), actual=ref["content_hash"])

        if artifact_dir is not None:
            base = _Path(artifact_dir)
            p = base / ref["path"]
            e = base / ref["envelope"]
            if not p.exists():
                _err(errs, "missing_artifact_file", f"missing artifact file for {rtype}", type=rtype, path=ref["path"])
            if not e.exists():
                _err(errs, "missing_envelope_file", f"missing envelope file for {rtype}", type=rtype, path=ref["envelope"])

        env_obj = None
        if envelopes is not None and rtype in envelopes:
            env_obj = envelopes[rtype]
        elif artifact_dir is not None:
            epath = _Path(artifact_dir) / ref["envelope"]
            if epath.exists():
                try:
                    loaded = _read_json_file(epath)
                    if isinstance(loaded, dict):
                        env_obj = loaded
                except Exception:
                    env_obj = None
        if env_obj is not None:
            if env_obj.get("artifact_type") != rtype:
                _err(errs, "envelope_artifact_type_mismatch", f"envelope artifact_type mismatch for {rtype}", type=rtype)
            env_ch = env_obj.get("content_hash")
            if _sha256_hex_str(env_ch) and env_ch.lower() != ref["content_hash"]:
                _err(errs, "envelope_ref_hash_mismatch", f"envelope content_hash disagrees with manifest ref for {rtype}", type=rtype)
            env_rch = env_obj.get("run_contract_hash")
            if _sha256_hex_str(env_rch) and _sha256_hex_str(run_contract_hash) and env_rch.lower() != run_contract_hash.lower():
                _err(errs, "envelope_run_contract_hash_mismatch", f"envelope run_contract_hash mismatch for {rtype}", type=rtype)

    # manifest run_contract_hash agreement
    mrh = manifest.get("run_contract_hash")
    if _sha256_hex_str(mrh) and _sha256_hex_str(run_contract_hash) and mrh.lower() != run_contract_hash.lower():
        _err(errs, "manifest_run_contract_hash_mismatch", "manifest run_contract_hash disagrees with validated run contract")

    return errs


def _validate_continuation_integrity(canon: Dict[str, Any], parts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    errs: List[Dict[str, Any]] = []
    cid = normalize_canonical_id(canon)
    expected_n = canon.get("part_count")
    part_ids = canon.get("retrieval_part_ids") or []
    if not isinstance(part_ids, list):
        return [{"code": "invalid_retrieval_part_ids", "message": "retrieval_part_ids must be list", "canonical_id": cid}]
    if _is_int(expected_n) and expected_n != len(part_ids):
        _err(errs, "part_count_mismatch", "part_count must equal len(retrieval_part_ids)", canonical_id=cid)
    if parts:
        indices = [p.get("continuation_index") for p in parts]
        if not all(_is_int(i) for i in indices):
            _err(errs, "invalid_continuation_index", "continuation_index must be int", canonical_id=cid)
        else:
            idx_set = set(indices)
            expected_set = set(range(len(parts)))
            if idx_set != expected_set:
                _err(errs, "continuation_index_gap_or_duplicate", "continuation indices must form exact set {0..n-1}", canonical_id=cid)
            for p in parts:
                cc = p.get("continuation_count")
                if _is_int(cc) and cc != len(parts):
                    _err(errs, "continuation_count_mismatch", "continuation_count must equal number of parts", canonical_id=cid, chunk_id=p.get("chunk_id"))
        # order by continuation_index then offsets
        sorted_parts = sorted(parts, key=lambda p: (int(p.get("continuation_index", 0)), int(p.get("start_offset", 0)), str(p.get("chunk_id"))))
        if [p.get("chunk_id") for p in sorted_parts] != list(part_ids):
            # also allow if part_ids same set and ordering corresponds to continuation order
            if set(part_ids) != {p.get("chunk_id") for p in parts}:
                _err(errs, "canonical_part_id_mismatch", "canonical retrieval_part_ids do not match actual parts", canonical_id=cid)
            else:
                _err(errs, "canonical_part_order_mismatch", "canonical retrieval_part_ids must be in continuation order", canonical_id=cid)
    return errs


def validate_reconstruction_metadata_only(
    *,
    canonical_records: Sequence[Dict[str, Any]],
    retrieval_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    errors: List[Dict[str, Any]] = []
    canon = [_json_clone(_ensure_mapping(r, name=f"canonical[{i}]")) for i, r in enumerate(canonical_records)]
    parts = [_json_clone(_ensure_mapping(r, name=f"retrieval[{i}]")) for i, r in enumerate(retrieval_records)]
    by_canon: Dict[str, List[Dict[str, Any]]] = {}
    part_to_canon: Dict[str, str] = {}
    for r in parts:
        cid = normalize_canonical_id(r)
        chid = r.get("chunk_id")
        if _is_non_empty_str(cid) and _is_non_empty_str(chid):
            by_canon.setdefault(cid, []).append(r)
            if chid in part_to_canon and part_to_canon[chid] != cid:
                _err(errors, "ambiguous_part_mapping", "part maps to multiple canonicals", chunk_id=chid)
            part_to_canon[chid] = cid
    known_canon_ids = {normalize_canonical_id(r) for r in canon if normalize_canonical_id(r)}
    known_part_ids = {r.get("chunk_id") for r in parts if _is_non_empty_str(r.get("chunk_id"))}
    c2p = {normalize_canonical_id(r): list(r.get("retrieval_part_ids") or []) for r in canon if normalize_canonical_id(r)}
    mapping = validate_canonical_part_mapping(c2p, part_to_canon, known_canon_ids, known_part_ids)
    errors.extend(mapping.get("errors", []))
    for c in canon:
        cid = normalize_canonical_id(c)
        errs_c = validate_canonical_clause_record(c)
        errors.extend([{**e, "canonical_id": cid} for e in errs_c])
        cparts = sorted(by_canon.get(cid, []), key=lambda p: (int(p.get("continuation_index", 0)), int(p.get("start_offset", 0))))
        errors.extend(_validate_continuation_integrity(c, cparts))
        # containment/boundaries
        so, eo = c.get("start_offset"), c.get("end_offset")
        if _is_int(so) and _is_int(eo) and cparts:
            prev_end = None
            for p in cparts:
                ps, pe = p.get("start_offset"), p.get("end_offset")
                if not (_is_int(ps) and _is_int(pe)):
                    continue
                if not (so <= ps < pe <= eo):
                    _err(errors, "part_outside_canonical_bounds", "part offsets outside canonical bounds", canonical_id=cid, chunk_id=p.get("chunk_id"))
                if prev_end is not None and ps < prev_end:
                    _err(errors, "part_overlap", "retrieval parts overlap", canonical_id=cid, chunk_id=p.get("chunk_id"))
                prev_end = pe
    for p in parts:
        errors.extend([{**e, "chunk_id": p.get("chunk_id")} for e in validate_retrieval_part_record(p)])
    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "mode": "metadata_only",
        "full_validation_possible": False,
        "full_validation_performed": False,
        "document_text_required": True,
    }


def validate_reconstruction(
    *,
    canonical_records: Sequence[Dict[str, Any]],
    retrieval_records: Sequence[Dict[str, Any]],
    document_text: str,
) -> Dict[str, Any]:
    if not isinstance(document_text, str):
        raise S3ValidationError("document_text must be a string for full reconstruction validation")
    base = validate_reconstruction_metadata_only(canonical_records=canonical_records, retrieval_records=retrieval_records)
    errors = list(base.get("errors", []))
    canon = [_json_clone(_ensure_mapping(r, name=f"canonical[{i}]")) for i, r in enumerate(canonical_records)]
    parts = [_json_clone(_ensure_mapping(r, name=f"retrieval[{i}]")) for i, r in enumerate(retrieval_records)]
    by_canon: Dict[str, List[Dict[str, Any]]] = {}
    for p in parts:
        cid = normalize_canonical_id(p)
        if _is_non_empty_str(cid):
            by_canon.setdefault(cid, []).append(p)
    for c in canon:
        cid = normalize_canonical_id(c)
        cparts = sorted(by_canon.get(cid, []), key=lambda p: (int(p.get("continuation_index", 0)), int(p.get("start_offset", 0)), str(p.get("chunk_id"))))
        so, eo = c.get("start_offset"), c.get("end_offset")
        ctext = c.get("text")
        if not (_is_int(so) and _is_int(eo)):
            continue
        if not (0 <= so < eo <= len(document_text)):
            _err(errors, "canonical_out_of_bounds", "canonical offsets out of document bounds", canonical_id=cid)
            continue
        src_slice = document_text[so:eo]
        if isinstance(ctext, str) and ctext != src_slice:
            _err(errors, "canonical_text_mismatch", "canonical text does not match source slice", canonical_id=cid)
        # parts contiguity and exact reconstruction
        if cparts:
            part_concat = ""
            prev_end = None
            for p in cparts:
                ps, pe = p.get("start_offset"), p.get("end_offset")
                ptext = p.get("text")
                if not (_is_int(ps) and _is_int(pe)):
                    continue
                if not (0 <= ps < pe <= len(document_text)):
                    _err(errors, "part_out_of_bounds", "part offsets out of document bounds", canonical_id=cid, chunk_id=p.get("chunk_id"))
                    continue
                psrc = document_text[ps:pe]
                if isinstance(ptext, str) and ptext != psrc:
                    _err(errors, "part_text_mismatch", "part text does not match source slice", canonical_id=cid, chunk_id=p.get("chunk_id"))
                if prev_end is not None and ps != prev_end:
                    _err(errors, "part_not_contiguous", "retrieval parts must be contiguous with no gaps/overlaps", canonical_id=cid, chunk_id=p.get("chunk_id"), expected_start=prev_end, actual_start=ps)
                part_concat += psrc
                prev_end = pe
            if cparts and _is_int(cparts[0].get("start_offset")) and cparts[0]["start_offset"] != so:
                _err(errors, "part_coverage_start_mismatch", "first part does not start at canonical start", canonical_id=cid)
            if cparts and prev_end != eo:
                _err(errors, "part_coverage_end_mismatch", "last part does not end at canonical end", canonical_id=cid)
            if part_concat != src_slice:
                _err(errors, "reconstruction_mismatch", "concatenated part source slices do not equal canonical source slice", canonical_id=cid)
            if isinstance(ctext, str) and part_concat != ctext:
                _err(errors, "reconstruction_mismatch_canonical_text", "concatenated part source slices do not equal canonical text", canonical_id=cid)
    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "mode": "full",
        "full_validation_possible": True,
        "full_validation_performed": True,
        "document_text_required": True,
    }


def compute_relationship_counts(relationship_graph: Dict[str, Any]) -> Dict[str, int]:
    g = _ensure_mapping(relationship_graph, name="relationship_graph")
    clause_edges = ((g.get("clause_graph") or {}).get("edges") or [])
    part_edges = ((g.get("retrieval_part_graph") or {}).get("edges") or [])
    if not isinstance(clause_edges, list) or not isinstance(part_edges, list):
        raise S3ValidationError("relationship graph edges must be lists")
    return {
        "expected_clause_edge_count": len(clause_edges),
        "expected_continuation_edge_count": len(part_edges),
        "edge_count": len(g.get("edges") or []),
    }


def _validate_id_consistency_and_collisions(
    *,
    canonical_records: Sequence[Dict[str, Any]],
    retrieval_records: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    errors: List[Dict[str, Any]] = []
    reg = _IdentityRegistry()
    for i, r in enumerate(canonical_records):
        cid = normalize_canonical_id(r)
        if not _is_non_empty_str(cid):
            _err(errors, "missing_canonical_id", "canonical record missing canonical_id", index=i)
            continue
        payload = {"type": "canonical", "record": _json_clone(_ensure_mapping(r, name=f"canonical[{i}]"))}
        try:
            reg.register(id_value=cid, payload=payload)
        except Exception as e:
            _err(errors, "identity_collision", str(e), canonical_id=cid)
        # alias consistency
        rid = r.get("canonical_record_id")
        if rid is not None and rid != cid:
            _err(errors, "canonical_alias_mismatch", "canonical_record_id must equal canonical_id when present", canonical_id=cid)
    for i, r in enumerate(retrieval_records):
        chid = r.get("chunk_id")
        if not _is_non_empty_str(chid):
            _err(errors, "missing_chunk_id", "retrieval record missing chunk_id", index=i)
            continue
        payload = {"type": "retrieval_part", "record": _json_clone(_ensure_mapping(r, name=f"retrieval[{i}]"))}
        try:
            reg.register(id_value=chid, payload=payload)
        except Exception as e:
            _err(errors, "identity_collision", str(e), chunk_id=chid)
        cid = normalize_canonical_id(r)
        rid = r.get("canonical_record_id")
        if rid is not None and rid != cid:
            _err(errors, "canonical_alias_mismatch", "canonical_record_id must equal canonical_id when present", chunk_id=chid)
    return errors


def prehash_validate_artifacts(
    *,
    canonical_records: Sequence[Dict[str, Any]],
    retrieval_records: Sequence[Dict[str, Any]],
    relationship_graph: Dict[str, Any],
    document_text: Optional[str],
    allow_metadata_only_reconstruction: bool = False,
) -> Dict[str, Any]:
    """Stage A pre-hash validation. Full reconstruction requires document_text."""
    errors: List[Dict[str, Any]] = []
    canon = [_json_clone(_ensure_mapping(r, name=f"canonical[{i}]")) for i, r in enumerate(canonical_records)]
    parts = [_json_clone(_ensure_mapping(r, name=f"retrieval[{i}]")) for i, r in enumerate(retrieval_records)]
    graph = _json_clone(_ensure_mapping(relationship_graph, name="relationship_graph"))

    # schema validation
    for c in canon:
        errors.extend(validate_canonical_clause_record(c))
    for p in parts:
        errors.extend(validate_retrieval_part_record(p))

    # ID consistency/collisions
    errors.extend(_validate_id_consistency_and_collisions(canonical_records=canon, retrieval_records=parts))

    # mapping and graph
    known_canon = {normalize_canonical_id(c) for c in canon if normalize_canonical_id(c)}
    known_parts = {p.get("chunk_id") for p in parts if _is_non_empty_str(p.get("chunk_id"))}
    chunks_by_id = {p.get("chunk_id"): p for p in parts if _is_non_empty_str(p.get("chunk_id"))}
    graph_val = validate_relationship_artifact(graph, known_canon, known_parts, chunks_by_id)
    if not graph_val.get("ok"):
        errors.extend(graph_val.get("errors", []))

    # reconstruction
    metadata_only_requested = bool(allow_metadata_only_reconstruction) or document_text is None
    if metadata_only_requested:
        recon = validate_reconstruction_metadata_only(canonical_records=canon, retrieval_records=parts)
        # metadata-only cannot lead to successful publication
        recon["publication_eligible"] = False
        recon["successful_publication_allowed"] = False
    else:
        recon = validate_reconstruction(canonical_records=canon, retrieval_records=parts, document_text=document_text)
        recon["publication_eligible"] = bool(recon.get("ok"))
        recon["successful_publication_allowed"] = bool(recon.get("ok"))
    if not recon.get("ok"):
        errors.extend(recon.get("errors", []))

    counts = {
        "expected_canonical_count": len(canon),
        "expected_retrieval_part_count": len(parts),
        **compute_relationship_counts(graph),
    }
    return {
        "ok": len(errors) == 0 and (not metadata_only_requested) and bool(recon.get("ok")),
        "errors": errors,
        "reconstruction": recon,
        "graph_validation": graph_val,
        "counts": counts,
        "metadata_only_requested": metadata_only_requested,
        "full_validation_performed": bool(recon.get("full_validation_performed")),
        "successful_publication_allowed": bool(recon.get("successful_publication_allowed")),
    }


def _read_json_file(path: _Path) -> Any:
    return _json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl_file(path: _Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = _json.loads(line)
            if not isinstance(obj, dict):
                raise S3ValidationError(f"JSONL record must be object: {path}")
            rows.append(obj)
    return rows


def posthash_validate_publication(
    *,
    temp_dir: Any,
    expected_run_contract_hash: str,
    expected_artifact_content_hashes: Dict[str, str],
    expected_counts: Dict[str, int],
    require_artifacts_validated_status: bool = False,
) -> Dict[str, Any]:
    """Stage C post-hash validation. Verifies envelopes, manifest, files, hashes."""
    errors: List[Dict[str, Any]] = []
    temp = _Path(temp_dir)
    if not temp.exists() or not temp.is_dir():
        return {"ok": False, "errors": [{"code": "missing_temp_dir", "message": "temp dir missing"}]}

    required = REQUIRED_ARTIFACT_FILES
    for k, name in required.items():
        p = temp / name
        if not p.exists():
            _err(errors, "missing_file", f"Missing required artifact file: {name}", file=name)

    def _load_env(name: str) -> Optional[Dict[str, Any]]:
        p = temp / name
        if not p.exists():
            return None
        obj = _read_json_file(p)
        if not isinstance(obj, dict):
            _err(errors, "invalid_envelope", f"Envelope must be object: {name}", file=name)
            return None
        for e in validate_artifact_envelope(obj):
            _err(errors, e.get("code", "invalid_envelope"), e.get("message", "invalid envelope"), file=name)
        if obj.get("run_contract_hash", "").lower() != expected_run_contract_hash.lower():
            _err(errors, "run_contract_hash_mismatch", "Envelope run_contract_hash mismatch", file=name)
        return obj

    env_canon = _load_env(required["canonical_clauses_envelope"])
    env_parts = _load_env(required["retrieval_parts_envelope"])
    env_rel = _load_env(required["relationship_graph_envelope"])
    env_rc = _load_env(required["run_contract_envelope"])

    # read and recompute content hashes
    actual_hashes: Dict[str, str] = {}
    try:
        canon_records = _read_jsonl_file(temp / required["canonical_clauses"]) if (temp / required["canonical_clauses"]).exists() else []
        canon_logical = build_canonical_logical_payload(records=canon_records, artifact_schema_version=(env_canon or {}).get("artifact_schema_version", ARTIFACT_SCHEMA_VERSION))
        actual_hashes["canonical_content_hash"] = compute_artifact_content_hash(canon_logical)
    except Exception as e:
        _err(errors, "canonical_hash_error", str(e))
    try:
        part_records = _read_jsonl_file(temp / required["retrieval_parts"]) if (temp / required["retrieval_parts"]).exists() else []
        part_logical = build_retrieval_part_logical_payload(records=part_records, artifact_schema_version=(env_parts or {}).get("artifact_schema_version", ARTIFACT_SCHEMA_VERSION))
        actual_hashes["retrieval_part_content_hash"] = compute_artifact_content_hash(part_logical)
    except Exception as e:
        _err(errors, "retrieval_hash_error", str(e))
    try:
        rel_obj = _read_json_file(temp / required["relationship_graph"]) if (temp / required["relationship_graph"]).exists() else {}
        rel_logical = build_relationship_logical_payload(relationship_graph=rel_obj, artifact_schema_version=(env_rel or {}).get("artifact_schema_version", ARTIFACT_SCHEMA_VERSION))
        actual_hashes["relationship_content_hash"] = compute_artifact_content_hash(rel_logical)
    except Exception as e:
        _err(errors, "relationship_hash_error", str(e))
    try:
        rc_obj = _read_json_file(temp / required["run_contract"]) if (temp / required["run_contract"]).exists() else {}
        actual_hashes["run_contract_content_hash"] = compute_artifact_content_hash(_json_clone(rc_obj))
        actual_rc_hash = compute_run_contract_hash_v3(rc_obj)
        if actual_rc_hash.lower() != expected_run_contract_hash.lower():
            _err(errors, "run_contract_hash_mismatch", "Run contract hash does not match expected", actual=actual_rc_hash)
        # source fingerprint reconstruction
        sf_errs = validate_source_fingerprint_structured_fields(rc_obj)
        for e in sf_errs:
            _err(errors, e.get("code", "source_fingerprint_error"), e.get("message", "source fingerprint error"))
    except Exception as e:
        _err(errors, "run_contract_error", str(e))

    for k, expected in (expected_artifact_content_hashes or {}).items():
        actual = actual_hashes.get(k)
        if actual is None:
            _err(errors, "missing_actual_hash", f"Missing actual hash for {k}", field=k)
        elif isinstance(expected, str) and actual.lower() != expected.lower():
            _err(errors, "content_hash_mismatch", f"Content hash mismatch for {k}", field=k, expected=expected.lower(), actual=actual.lower())

    # envelope content hash consistency
    for env, key, fname in ((env_canon, "canonical_content_hash", required["canonical_clauses_envelope"]), (env_parts, "retrieval_part_content_hash", required["retrieval_parts_envelope"]), (env_rel, "relationship_content_hash", required["relationship_graph_envelope"])):
        if env and key in actual_hashes:
            if env.get("content_hash", "").lower() != actual_hashes[key].lower():
                _err(errors, "envelope_content_hash_mismatch", f"Envelope content hash mismatch: {fname}", file=fname)

    # manifest checks
    manifest_path = temp / required["ingestion_manifest"]
    if manifest_path.exists():
        try:
            manifest = _read_json_file(manifest_path)
            for e in validate_ingestion_manifest(manifest):
                _err(errors, e.get("code", "manifest_error"), e.get("message", "manifest invalid"))
            if isinstance(manifest, dict):
                if require_artifacts_validated_status and manifest.get("status") != INGESTION_STATUS_ARTIFACTS_VALIDATED:
                    _err(errors, "invalid_final_manifest_status", "manifest status must be artifacts_validated for final publication validation", actual=manifest.get("status"))
                if manifest.get("run_contract_hash", "").lower() != expected_run_contract_hash.lower():
                    _err(errors, "manifest_run_contract_hash_mismatch", "Manifest run_contract_hash mismatch")
                mcounts = manifest.get("expected_counts") or {}
                for ck, cv in (expected_counts or {}).items():
                    if mcounts.get(ck) != cv:
                        _err(errors, "manifest_count_mismatch", f"Manifest count mismatch for {ck}", field=ck, expected=cv, actual=mcounts.get(ck))
                envelopes = {}
                if isinstance(env_canon, dict):
                    envelopes[ARTIFACT_TYPE_CANONICAL_CLAUSES] = env_canon
                if isinstance(env_parts, dict):
                    envelopes[ARTIFACT_TYPE_RETRIEVAL_PARTS] = env_parts
                if isinstance(env_rel, dict):
                    envelopes[ARTIFACT_TYPE_RELATIONSHIP_GRAPH] = env_rel
                if isinstance(env_rc, dict):
                    envelopes[ARTIFACT_TYPE_RUN_CONTRACT] = env_rc
                ref_errs = validate_manifest_artifact_refs(
                    manifest,
                    run_contract_hash=expected_run_contract_hash,
                    actual_artifact_content_hashes=actual_hashes,
                    artifact_dir=temp,
                    envelopes=envelopes,
                )
                for e in ref_errs:
                    _err(errors, e.get("code", "manifest_artifact_ref_error"), e.get("message", "manifest artifact refs invalid"), **{k: v for k, v in e.items() if k not in {"code", "message"}})
        except Exception as e:
            _err(errors, "manifest_read_error", str(e))

    # validation report
    vr_path = temp / required["validation_report"]
    if vr_path.exists():
        try:
            vr = _read_json_file(vr_path)
            if not isinstance(vr, dict):
                _err(errors, "invalid_validation_report", "validation report must be object")
        except Exception as e:
            _err(errors, "validation_report_read_error", str(e))

    return {"ok": len(errors) == 0, "errors": errors, "actual_hashes": actual_hashes}

