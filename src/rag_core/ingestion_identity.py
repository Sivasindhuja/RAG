"""S2 deterministic identity, hashing, and fingerprint helpers (pure, no runtime wiring).

Scope:
- Canonical JSON serialization and SHA-256 hashing
- Source fingerprint normalization/validation
- Versioned canonical/retrieval-part identity generation (v1)
- Explicit identity registry/collision validation
- run_contract_hash and object fingerprint builders
- Weaviate UUIDv5 helper (approved formula)

Out of scope: artifact publication, ingestion, Weaviate/runtime wiring, chunker emission changes.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence

# ---------------------------------------------------------------------------
# Versions / constants
# ---------------------------------------------------------------------------

SOURCE_FINGERPRINT_SCHEMA_VERSION = "source_fingerprint:v1"
CANONICAL_ID_SCHEME_V1 = "canon:v1"
PART_ID_SCHEME_V1 = "part:v1"
ID_SCHEME_VERSION = "identity:v1"
UUID_SCHEME_VERSION = "weaviate_uuid:v1"
OBJECT_SCHEMA_VERSION = "weaviate_object:v1"
RUN_CONTRACT_VERSION = "ingestion_contract_v3"

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_CORPUS_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_DOC_ID_PRESERVE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,191}$")
_DOC_ID_CASEFOLD_RE = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,191}$")

VERIFIED_WEAVIATE_INDEXED_PROPERTIES_41: tuple[tuple[str, str], ...] = (
    ("chunk_id", "TEXT"),
    ("text", "TEXT"),
    ("embedding_text", "TEXT"),
    ("source", "TEXT"),
    ("article", "TEXT"),
    ("article_id", "TEXT"),
    ("article_title", "TEXT"),
    ("section", "TEXT"),
    ("section_id", "TEXT"),
    ("section_title", "TEXT"),
    ("subsection_id", "TEXT"),
    ("subsection_title", "TEXT"),
    ("clause_id", "TEXT"),
    ("parent_clause_id", "TEXT"),
    ("subclause_id", "TEXT"),
    ("section_hierarchy", "TEXT"),
    ("heading", "TEXT"),
    ("heading_ancestry", "TEXT"),
    ("chunk_type", "TEXT"),
    ("continuation_index", "INT"),
    ("continuation_count", "INT"),
    ("paragraph_index", "INT"),
    ("previous_chunk_id", "TEXT"),
    ("next_chunk_id", "TEXT"),
    ("parent_id", "TEXT"),
    ("references_json", "TEXT"),
    ("start_page", "INT"),
    ("end_page", "INT"),
    ("source_page_start", "INT"),
    ("source_page_end", "INT"),
    ("start_offset", "INT"),
    ("end_offset", "INT"),
    ("start_char", "INT"),
    ("end_char", "INT"),
    ("chunk_sequence", "INT"),
    ("part", "INT"),
    ("chunking_strategy", "TEXT"),
    ("chunking_version", "TEXT"),
    ("text_hash", "TEXT"),
    ("start_page_char", "INT"),
    ("end_page_char", "INT"),
)

VERIFIED_WEAVIATE_VECTORIZER_SOURCE_PROPERTIES: tuple[str, ...] = (
    "embedding_text",
    "heading_ancestry",
    "heading",
    "section",
    "article",
    "text",
)

UNRESOLVED_FUTURE_INDEXED_PROPERTIES: tuple[str, ...] = (
    "canonical_id",
    "canonical_record_id",
    "canonical_clause_id",
    "canonical_clause_text_hash",
    "canonical_start_offset",
    "canonical_end_offset",
    "split_reason",
    "embedding_limit_exceeded",
    "run_contract_hash",
    "object_fingerprint",
    "artifact_schema_version",
)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class CanonicalizationError(TypeError, ValueError):
    """Raised when a value cannot be canonically serialized/hashed."""


class IdentityCollisionError(ValueError):
    """Raised when an ID is registered with a different payload."""


# ---------------------------------------------------------------------------
# Canonical JSON / hashing
# ---------------------------------------------------------------------------


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_canonical_json_value(obj: Any, *, path: str = "$", allow_floats: bool = False) -> None:
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        return
    if isinstance(obj, float):
        if not allow_floats:
            raise CanonicalizationError(f"Float not allowed at {path}")
        if not math.isfinite(obj):
            raise CanonicalizationError(f"Non-finite float at {path}")
        return
    if isinstance(obj, str):
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            validate_canonical_json_value(v, path=f"{path}[{i}]", allow_floats=allow_floats)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise CanonicalizationError(f"Non-string mapping key at {path}: {type(k).__name__}")
            validate_canonical_json_value(v, path=f"{path}.{k}", allow_floats=allow_floats)
        return
    raise CanonicalizationError(f"Unsupported object at {path}: {type(obj).__name__}")


def canonical_json_dumps(obj: Any, *, allow_floats: bool = False) -> str:
    validate_canonical_json_value(obj, allow_floats=allow_floats)
    try:
        return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise CanonicalizationError(str(exc)) from exc


def canonical_json_bytes(obj: Any, *, allow_floats: bool = False) -> bytes:
    return canonical_json_dumps(obj, allow_floats=allow_floats).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text_utf8(text: str) -> str:
    return sha256_hex(text.encode("utf-8"))


def sha256_canonical_json(obj: Any, *, allow_floats: bool = False) -> str:
    return sha256_hex(canonical_json_bytes(obj, allow_floats=allow_floats))


# ---------------------------------------------------------------------------
# Source fingerprint
# ---------------------------------------------------------------------------


def _reject_local_path_like(value: str, *, field: str) -> None:
    v = value.strip()
    if re.match(r"^[A-Za-z]:[\\/]", v):
        raise ValueError(f"{field} must not be a machine-local absolute path")
    if v.startswith("file:"):
        raise ValueError(f"{field} must not be a file: URI")
    lower = v.lower().replace("\\", "/")
    for marker in ("/users/", "/home/", "/tmp/", "/var/tmp/", "/appdata/local/temp", "c:/", "d:/"):
        if marker in lower:
            raise ValueError(f"{field} must not contain machine-local/temp path markers")
    if ".." in v.replace("\\", "/").split("/"):
        raise ValueError(f"{field} must not contain path traversal segments")


def normalize_corpus_id(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("corpus_id must be a string")
    trimmed = value.strip()
    if not trimmed:
        raise ValueError("corpus_id must not be empty")
    normalized = trimmed.lower()
    if "/" in normalized or "\\" in normalized or ".." in normalized:
        raise ValueError("corpus_id must not contain path separators or traversal")
    if not _CORPUS_ID_RE.fullmatch(normalized):
        raise ValueError("corpus_id must match ^[a-z0-9][a-z0-9._-]{0,127}$ after normalization")
    return normalized


def normalize_document_id(
    value: str,
    *,
    case_policy: str = "preserve",
    corpus_case_insensitive_declared: bool = False,
) -> str:
    if not isinstance(value, str):
        raise ValueError("document_id must be a string")
    trimmed = value.strip()
    if not trimmed:
        raise ValueError("document_id must not be empty")
    if case_policy not in {"preserve", "corpus_case_insensitive"}:
        raise ValueError("document_id_case_policy must be 'preserve' or 'corpus_case_insensitive'")
    if case_policy == "corpus_case_insensitive":
        if not corpus_case_insensitive_declared:
            raise ValueError("corpus_case_insensitive policy requires corpus_case_insensitive_declared=True")
        normalized = trimmed.casefold()
        pattern = _DOC_ID_CASEFOLD_RE
    else:
        normalized = trimmed
        pattern = _DOC_ID_PRESERVE_RE
    _reject_local_path_like(normalized, field="document_id")
    if "/" in normalized or "\\" in normalized:
        raise ValueError("document_id must not contain path separators")
    if not pattern.fullmatch(normalized):
        raise ValueError("document_id contains invalid characters or format for selected case policy")
    return normalized


@dataclass(frozen=True)
class SourceFingerprint:
    schema_version: str
    corpus_id: str
    document_id: str
    document_id_case_policy: str
    source_sha256: str
    source_size_bytes: int
    source_uri: Optional[str] = None

    def payload(self) -> Dict[str, Any]:
        p: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "corpus_id": self.corpus_id,
            "document_id": self.document_id,
            "document_id_case_policy": self.document_id_case_policy,
            "source_sha256": self.source_sha256,
            "source_size_bytes": self.source_size_bytes,
        }
        if self.source_uri is not None:
            p["source_uri"] = self.source_uri
        return p

    def fingerprint_hex(self) -> str:
        return sha256_canonical_json(self.payload())


def validate_source_fingerprint(fp: SourceFingerprint | Mapping[str, Any]) -> None:
    if isinstance(fp, SourceFingerprint):
        case_policy = fp.document_id_case_policy
        declared = case_policy == "corpus_case_insensitive"
        source_uri = fp.source_uri
        source_size = fp.source_size_bytes
        schema_version = fp.schema_version
        corpus_id = fp.corpus_id
        document_id = fp.document_id
        source_sha256 = fp.source_sha256
    else:
        data = dict(fp)
        case_policy = str(data.get("document_id_case_policy", "preserve"))
        declared = case_policy == "corpus_case_insensitive"
        source_uri = data.get("source_uri")
        source_size = data.get("source_size_bytes")
        schema_version = data.get("schema_version")
        corpus_id = data.get("corpus_id")
        document_id = data.get("document_id")
        source_sha256 = data.get("source_sha256")

    if schema_version != SOURCE_FINGERPRINT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported source fingerprint schema_version: {schema_version}")
    normalize_corpus_id(str(corpus_id))
    normalize_document_id(str(document_id), case_policy=case_policy, corpus_case_insensitive_declared=declared)
    if not isinstance(source_sha256, str) or not _SHA256_HEX_RE.fullmatch(source_sha256.lower()):
        raise ValueError("source_sha256 must be 64-char lowercase/hex string")
    if not _is_int_not_bool(source_size) or source_size < 0:
        raise ValueError("source_size_bytes must be a non-negative int")
    if source_uri is not None:
        if not isinstance(source_uri, str) or not source_uri.strip():
            raise ValueError("source_uri must be a non-empty string when provided")
        _reject_local_path_like(source_uri, field="source_uri")


def build_source_fingerprint(
    *,
    corpus_id: str,
    document_id: str,
    source_sha256: str,
    source_size_bytes: int,
    source_uri: Optional[str] = None,
    document_id_case_policy: str = "preserve",
    corpus_case_insensitive_declared: bool = False,
) -> SourceFingerprint:
    norm_corpus = normalize_corpus_id(corpus_id)
    norm_doc = normalize_document_id(
        document_id,
        case_policy=document_id_case_policy,
        corpus_case_insensitive_declared=corpus_case_insensitive_declared,
    )
    if not isinstance(source_sha256, str):
        raise ValueError("source_sha256 must be a string")
    norm_sha = source_sha256.strip().lower()
    if not _SHA256_HEX_RE.fullmatch(norm_sha):
        raise ValueError("source_sha256 must be 64-char hex")
    if not _is_int_not_bool(source_size_bytes) or source_size_bytes < 0:
        raise ValueError("source_size_bytes must be a non-negative int")
    norm_uri = None
    if source_uri is not None:
        if not isinstance(source_uri, str) or not source_uri.strip():
            raise ValueError("source_uri must be a non-empty string when provided")
        _reject_local_path_like(source_uri, field="source_uri")
        norm_uri = source_uri.strip()
    fp = SourceFingerprint(
        schema_version=SOURCE_FINGERPRINT_SCHEMA_VERSION,
        corpus_id=norm_corpus,
        document_id=norm_doc,
        document_id_case_policy=document_id_case_policy,
        source_sha256=norm_sha,
        source_size_bytes=source_size_bytes,
        source_uri=norm_uri,
    )
    validate_source_fingerprint(fp)
    return fp


# ---------------------------------------------------------------------------
# Canonical clause key normalization / IDs
# ---------------------------------------------------------------------------


def normalize_canonical_clause_key(canonical_clause_id_original: Optional[str], *, source_start_offset: int) -> str:
    if not _is_int_not_bool(source_start_offset) or source_start_offset < 0:
        raise ValueError("source_start_offset must be a non-negative int")
    raw_for_key = "" if canonical_clause_id_original is None else str(canonical_clause_id_original)
    trimmed = raw_for_key.strip()
    if trimmed == "":
        return f"UNLABELED@{source_start_offset}"
    normalized = re.sub(r"\s+", "_", trimmed)
    normalized = "".join(ch if re.match(r"[A-Za-z0-9._:()\-]", ch) else "_" for ch in normalized)
    normalized = re.sub(r"_+", "_", normalized)
    normalized = normalized.strip("_:")
    if not normalized:
        normalized = f"UNLABELED@{source_start_offset}"
    max_key_len = 128
    suffix_len = 10  # "_h" + 8 hex
    prefix_max = max_key_len - suffix_len  # 118
    if len(normalized) > max_key_len:
        suffix = "_h" + sha256_hex(trimmed.encode("utf-8"))[:8]
        normalized = normalized[:prefix_max] + suffix
    assert len(normalized) <= 128
    return normalized


def canonical_identity_payload(
    *,
    source_fingerprint: SourceFingerprint,
    canonical_clause_id_original: Optional[str],
    source_start_offset: int,
    source_end_offset: int,
    canonical_text_hash: str,
) -> Dict[str, Any]:
    validate_source_fingerprint(source_fingerprint)
    if canonical_clause_id_original is not None and not isinstance(canonical_clause_id_original, str):
        raise ValueError("canonical_clause_id_original must be None or str")
    if not _is_int_not_bool(source_start_offset) or not _is_int_not_bool(source_end_offset):
        raise ValueError("source offsets must be ints")
    if not (0 <= source_start_offset < source_end_offset):
        raise ValueError("source_start_offset/end_offset must satisfy 0 <= start < end")
    if not isinstance(canonical_text_hash, str) or not _SHA256_HEX_RE.fullmatch(canonical_text_hash.lower()):
        raise ValueError("canonical_text_hash must be 64-char hex")
    key = normalize_canonical_clause_key(canonical_clause_id_original, source_start_offset=source_start_offset)
    return {
        "id_type": "canonical_clause",
        "id_scheme_version": CANONICAL_ID_SCHEME_V1,
        "corpus_id": source_fingerprint.corpus_id,
        "document_id": source_fingerprint.document_id,
        "source_fingerprint": source_fingerprint.fingerprint_hex(),
        "canonical_clause_id_original": canonical_clause_id_original,
        "canonical_clause_key_normalized": key,
        "source_start_offset": source_start_offset,
        "source_end_offset": source_end_offset,
        "canonical_text_hash": canonical_text_hash.lower(),
    }


def build_canonical_id_v1(
    *,
    source_fingerprint: SourceFingerprint,
    canonical_clause_id_original: Optional[str],
    source_start_offset: int,
    source_end_offset: int,
    canonical_text_hash: str,
) -> str:
    payload = canonical_identity_payload(
        source_fingerprint=source_fingerprint,
        canonical_clause_id_original=canonical_clause_id_original,
        source_start_offset=source_start_offset,
        source_end_offset=source_end_offset,
        canonical_text_hash=canonical_text_hash,
    )
    digest = sha256_canonical_json(payload)
    return f"{CANONICAL_ID_SCHEME_V1}:{source_fingerprint.fingerprint_hex()}:{digest}"


def part_identity_payload(
    *,
    source_fingerprint: SourceFingerprint,
    canonical_id: str,
    continuation_index: int,
    part_start_offset: int,
    part_end_offset: int,
    part_text_hash: str,
) -> Dict[str, Any]:
    validate_source_fingerprint(source_fingerprint)
    if not isinstance(canonical_id, str) or not canonical_id.startswith(f"{CANONICAL_ID_SCHEME_V1}:"):
        raise ValueError("canonical_id must be a canon:v1 identity")
    if not _is_int_not_bool(continuation_index) or continuation_index < 0:
        raise ValueError("continuation_index must be non-negative int")
    if not _is_int_not_bool(part_start_offset) or not _is_int_not_bool(part_end_offset):
        raise ValueError("part offsets must be ints")
    if not (0 <= part_start_offset < part_end_offset):
        raise ValueError("part_start_offset/end_offset must satisfy 0 <= start < end")
    if not isinstance(part_text_hash, str) or not _SHA256_HEX_RE.fullmatch(part_text_hash.lower()):
        raise ValueError("part_text_hash must be 64-char hex")
    return {
        "id_type": "retrieval_part",
        "id_scheme_version": PART_ID_SCHEME_V1,
        "corpus_id": source_fingerprint.corpus_id,
        "document_id": source_fingerprint.document_id,
        "source_fingerprint": source_fingerprint.fingerprint_hex(),
        "canonical_id": canonical_id,
        "continuation_index": continuation_index,
        "part_start_offset": part_start_offset,
        "part_end_offset": part_end_offset,
        "part_text_hash": part_text_hash.lower(),
    }


def build_part_id_v1(
    *,
    source_fingerprint: SourceFingerprint,
    canonical_id: str,
    continuation_index: int,
    part_start_offset: int,
    part_end_offset: int,
    part_text_hash: str,
) -> str:
    payload = part_identity_payload(
        source_fingerprint=source_fingerprint,
        canonical_id=canonical_id,
        continuation_index=continuation_index,
        part_start_offset=part_start_offset,
        part_end_offset=part_end_offset,
        part_text_hash=part_text_hash,
    )
    digest = sha256_canonical_json(payload)
    return f"{PART_ID_SCHEME_V1}:{source_fingerprint.fingerprint_hex()}:{digest}"


_LEGACY_CANON_RE = re.compile(r"^.+::CANON::.+::off\d+$")


def is_legacy_canonical_id(value: str) -> bool:
    return isinstance(value, str) and bool(_LEGACY_CANON_RE.match(value))


def is_legacy_chunk_id(value: str) -> bool:
    return isinstance(value, str) and ("::off" in value) and not is_legacy_canonical_id(value)


def parse_deterministic_id(value: str) -> Dict[str, Any]:
    if not isinstance(value, str) or not value:
        raise ValueError("id must be a non-empty string")
    for scheme in (CANONICAL_ID_SCHEME_V1, PART_ID_SCHEME_V1):
        prefix = scheme + ":"
        if value.startswith(prefix):
            rest = value[len(prefix):]
            parts = rest.split(":")
            if len(parts) != 2:
                raise ValueError(f"Invalid {scheme} format")
            source_fp, digest = parts
            if not _SHA256_HEX_RE.fullmatch(source_fp) or not _SHA256_HEX_RE.fullmatch(digest):
                raise ValueError(f"Invalid {scheme} hash components")
            return {"scheme": scheme, "source_fingerprint": source_fp, "identity_digest": digest, "legacy": False}
    if is_legacy_canonical_id(value):
        return {"scheme": "legacy_canonical", "legacy": True, "value": value}
    if is_legacy_chunk_id(value):
        return {"scheme": "legacy_part", "legacy": True, "value": value}
    raise ValueError("Unrecognized identity format")


class IdentityRegistry:
    """Explicit in-memory identity registry for collision validation."""

    def __init__(self) -> None:
        self._by_id: Dict[str, Dict[str, Any]] = {}

    def get(self, id_value: str) -> Optional[Dict[str, Any]]:
        return self._by_id.get(id_value)

    def validate(self, *, id_value: str, payload: Mapping[str, Any]) -> None:
        if not isinstance(id_value, str) or not id_value:
            raise ValueError("id_value must be a non-empty string")
        incoming = json.loads(canonical_json_dumps(dict(payload)))
        existing = self._by_id.get(id_value)
        if existing is None:
            return
        if existing == incoming:
            return
        raise IdentityCollisionError(
            "Identity collision: same ID maps to different payloads: "
            f"id={id_value} existing_digest={sha256_canonical_json(existing)} incoming_digest={sha256_canonical_json(incoming)}"
        )

    def register(self, *, id_value: str, payload: Mapping[str, Any]) -> None:
        self.validate(id_value=id_value, payload=payload)
        if id_value not in self._by_id:
            self._by_id[id_value] = json.loads(canonical_json_dumps(dict(payload)))


def detect_identity_collision(registry: IdentityRegistry, *, id_value: str, payload: Mapping[str, Any]) -> None:
    registry.validate(id_value=id_value, payload=payload)


def serialize_references_json_runtime(refs: Any) -> Optional[str]:
    """Match current runtime construction: json.dumps(refs, ensure_ascii=False), omitted when falsy/empty."""
    if not refs:
        return None
    return json.dumps(refs, ensure_ascii=False)


def serialize_references_json_canonical(refs: Any) -> Optional[str]:
    """Target canonical serialization (labeled target-only; runtime wiring out of scope)."""
    if not refs:
        return None
    return canonical_json_dumps(refs)


def build_weaviate_object_uuid(*, collection_name: str, run_contract_hash: str, chunk_id: str) -> str:
    for name, val in ("collection_name", collection_name), ("run_contract_hash", run_contract_hash), ("chunk_id", chunk_id):
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if not _SHA256_HEX_RE.fullmatch(run_contract_hash.lower()):
        raise ValueError("run_contract_hash must be 64-char hex")
    name = f"weaviate:{collection_name}:{run_contract_hash.lower()}:{chunk_id}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, name))


# ---------------------------------------------------------------------------
# Run contract hash
# ---------------------------------------------------------------------------

RUN_CONTRACT_REQUIRED_FIELDS = {
    "contract_version",
    "id_scheme_version",
    "uuid_scheme_version",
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
    "artifact_schema_version",
    "relationship_artifact_version",
    "canonical_content_hash",
    "retrieval_part_content_hash",
    "relationship_content_hash",
    "expected_canonical_count",
    "expected_retrieval_part_count",
    "expected_clause_edge_count",
    "expected_continuation_edge_count",
    "target_collection_name",
}

RUN_CONTRACT_EXCLUDED_FIELDS = {
    "run_contract_hash",
    "envelope_hash",
    "manifest_final_hash",
    "created_at",
    "validated_at",
    "finalized_at",
    "imported_at",
    "timestamps",
    "mutable_status",
    "post_ingest_status",
    "local_absolute_paths",
    "temp_dirs",
    "credentials",
    "secrets",
    "raw_document_text",
    "weaviate_object_uuids",
}


def build_run_contract_payload(
    *,
    corpus_id: str,
    document_id: str,
    document_id_case_policy: str,
    source_fingerprint: str,
    source_sha256: str,
    source_size_bytes: int,
    chunker_config: Mapping[str, Any],
    embedding_config: Mapping[str, Any],
    vectorizer_config: Mapping[str, Any],
    weaviate_schema_version: str,
    artifact_schema_version: str,
    relationship_artifact_version: str,
    canonical_content_hash: str,
    retrieval_part_content_hash: str,
    relationship_content_hash: str,
    expected_canonical_count: int,
    expected_retrieval_part_count: int,
    expected_clause_edge_count: int,
    expected_continuation_edge_count: int,
    target_collection_name: str,
    source_uri: Optional[str] = None,
    contract_version: str = RUN_CONTRACT_VERSION,
    id_scheme_version: str = ID_SCHEME_VERSION,
    uuid_scheme_version: str = UUID_SCHEME_VERSION,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "contract_version": contract_version,
        "id_scheme_version": id_scheme_version,
        "uuid_scheme_version": uuid_scheme_version,
        "corpus_id": normalize_corpus_id(corpus_id),
        "document_id": normalize_document_id(document_id, case_policy=document_id_case_policy, corpus_case_insensitive_declared=(document_id_case_policy == "corpus_case_insensitive")),
        "document_id_case_policy": document_id_case_policy,
        "source_fingerprint": source_fingerprint.lower() if isinstance(source_fingerprint, str) else source_fingerprint,
        "source_sha256": source_sha256.lower() if isinstance(source_sha256, str) else source_sha256,
        "source_size_bytes": source_size_bytes,
        "chunker_config": dict(chunker_config),
        "embedding_config": dict(embedding_config),
        "vectorizer_config": dict(vectorizer_config),
        "weaviate_schema_version": weaviate_schema_version,
        "artifact_schema_version": artifact_schema_version,
        "relationship_artifact_version": relationship_artifact_version,
        "canonical_content_hash": canonical_content_hash.lower() if isinstance(canonical_content_hash, str) else canonical_content_hash,
        "retrieval_part_content_hash": retrieval_part_content_hash.lower() if isinstance(retrieval_part_content_hash, str) else retrieval_part_content_hash,
        "relationship_content_hash": relationship_content_hash.lower() if isinstance(relationship_content_hash, str) else relationship_content_hash,
        "expected_canonical_count": expected_canonical_count,
        "expected_retrieval_part_count": expected_retrieval_part_count,
        "expected_clause_edge_count": expected_clause_edge_count,
        "expected_continuation_edge_count": expected_continuation_edge_count,
        "target_collection_name": target_collection_name,
    }
    if source_uri is not None:
        _reject_local_path_like(source_uri, field="source_uri")
        payload["source_uri"] = source_uri.strip()
    # validation
    for k in RUN_CONTRACT_REQUIRED_FIELDS:
        if k not in payload:
            raise ValueError(f"Missing run contract field: {k}")
    for k in RUN_CONTRACT_EXCLUDED_FIELDS:
        if k in payload:
            raise ValueError(f"Excluded field present in run contract payload: {k}")
    for k in ("source_fingerprint", "source_sha256", "canonical_content_hash", "retrieval_part_content_hash", "relationship_content_hash"):
        if not isinstance(payload[k], str) or not _SHA256_HEX_RE.fullmatch(payload[k]):
            raise ValueError(f"{k} must be 64-char hex")
    if not _is_int_not_bool(source_size_bytes) or source_size_bytes < 0:
        raise ValueError("source_size_bytes must be non-negative int")
    for k in ("expected_canonical_count", "expected_retrieval_part_count", "expected_clause_edge_count", "expected_continuation_edge_count"):
        if not _is_int_not_bool(payload[k]) or payload[k] < 0:
            raise ValueError(f"{k} must be non-negative int")
    if not isinstance(target_collection_name, str) or not target_collection_name.strip():
        raise ValueError("target_collection_name must be non-empty string")
    # ensure no self-referential/excluded keys nested? top-level check is primary; payload is explicit.
    canonical_json_dumps(payload)  # validate serializable
    return payload


def compute_run_contract_hash(payload: Mapping[str, Any]) -> str:
    p = dict(payload)
    for k in RUN_CONTRACT_EXCLUDED_FIELDS:
        if k in p:
            raise ValueError(f"Excluded/self-referential field in run contract payload: {k}")
    for k in RUN_CONTRACT_REQUIRED_FIELDS:
        if k not in p:
            raise ValueError(f"Missing run contract field: {k}")
    return sha256_canonical_json(p)


# ---------------------------------------------------------------------------
# Object fingerprint
# ---------------------------------------------------------------------------


def _normalize_indexed_property_schema(indexed_property_schema: Sequence[Mapping[str, Any]] | Sequence[tuple[str, str]]) -> list[dict[str, str]]:
    norm = []
    for item in indexed_property_schema:
        if isinstance(item, tuple) and len(item) == 2:
            name, dtype = item
        elif isinstance(item, Mapping):
            name, dtype = item.get("name"), item.get("data_type")
        else:
            raise ValueError("indexed_property_schema entries must be (name, data_type) or mappings")
        if not isinstance(name, str) or not isinstance(dtype, str):
            raise ValueError("indexed property name/data_type must be strings")
        norm.append({"name": name, "data_type": dtype})
    return norm


def build_object_fingerprint_payload(
    *,
    object_schema_version: str = OBJECT_SCHEMA_VERSION,
    id_scheme_version: str = ID_SCHEME_VERSION,
    run_contract_hash: str,
    corpus_id: str,
    document_id: str,
    source_fingerprint: str,
    indexed_property_schema: Sequence[Mapping[str, Any]] | Sequence[tuple[str, str]],
    indexed_properties: Mapping[str, Any],
    vectorizer_config: Mapping[str, Any],
    conditional_absent_as: str = "omit",
    references_serialization: str = "runtime",
) -> Dict[str, Any]:
    if not isinstance(run_contract_hash, str) or not _SHA256_HEX_RE.fullmatch(run_contract_hash.lower()):
        raise ValueError("run_contract_hash must be 64-char hex")
    if conditional_absent_as not in {"omit", "null"}:
        raise ValueError("conditional_absent_as must be 'omit' or 'null'")
    if references_serialization not in {"runtime", "canonical"}:
        raise ValueError("references_serialization must be 'runtime' or 'canonical'")

    schema = _normalize_indexed_property_schema(indexed_property_schema)
    schema_names = [p["name"] for p in schema]
    if len(schema_names) != len(set(schema_names)):
        raise ValueError("indexed_property_schema contains duplicate property names")

    # reject unresolved future properties being silently assumed
    unresolved_present = [n for n in schema_names if n in UNRESOLVED_FUTURE_INDEXED_PROPERTIES]
    if unresolved_present:
        raise ValueError(f"UNRESOLVED future indexed properties cannot be assumed: {unresolved_present}")

    props_in = dict(indexed_properties)
    for k in props_in.keys():
        if k not in schema_names:
            raise ValueError(f"Property not in indexed_property_schema: {k}")

    props_out: Dict[str, Any] = {}
    for p in schema:
        name = p["name"]
        if name not in props_in:
            if conditional_absent_as == "null":
                props_out[name] = None
            continue
        val = props_in[name]
        if name == "references_json":
            # Represent accurately: caller should pass structured refs or already serialized string.
            if isinstance(val, str):
                # assume already serialized as sent; preserve as-is
                props_out[name] = val
            else:
                if references_serialization == "runtime":
                    ser = serialize_references_json_runtime(val)
                else:
                    ser = serialize_references_json_canonical(val)
                if ser is None:
                    if conditional_absent_as == "null":
                        props_out[name] = None
                    continue
                props_out[name] = ser
            continue
        props_out[name] = val

    vc = dict(vectorizer_config)
    sp = vc.get("source_properties")
    if sp is not None:
        if not isinstance(sp, (list, tuple)) or not all(isinstance(x, str) for x in sp):
            raise ValueError("vectorizer_config.source_properties must be an ordered list of strings")
        vc["source_properties"] = list(sp)
    # mark unresolved if fallback/unknown
    vc.setdefault("vectorizer_schema_unresolved_fields", [])
    if not isinstance(vc.get("vectorizer_schema_unresolved_fields"), list):
        raise ValueError("vectorizer_schema_unresolved_fields must be a list")

    payload = {
        "object_schema_version": object_schema_version,
        "id_scheme_version": id_scheme_version,
        "run_contract_hash": run_contract_hash.lower(),
        "corpus_id": normalize_corpus_id(corpus_id),
        "document_id": document_id,
        "source_fingerprint": source_fingerprint.lower(),
        "indexed_property_schema": schema,
        "indexed_property_names_ordered": schema_names,
        "indexed_properties": props_out,
        "vectorizer_config": vc,
        "conditional_absent_as": conditional_absent_as,
        "references_serialization": references_serialization,
    }
    canonical_json_dumps(payload)
    return payload


def compute_object_fingerprint(payload: Mapping[str, Any]) -> str:
    return sha256_canonical_json(dict(payload))
