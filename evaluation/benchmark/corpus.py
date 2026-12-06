"""Corpus/chunk manifest export and validation for reproducible nDCG.

Manifests are retained as artifacts (not only hashed). Relevance judgments for
nDCG must be reproducible from the manifest + canonical ground truth.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .contract import DataValidationError

MANIFEST_SCHEMA_VERSION = "1.1"
TEXT_INCLUSION_INCLUDED = "text_included"
TEXT_INCLUSION_OMITTED = "text_omitted"
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ChunkManifestEntry:
    chunk_id: str
    source: str
    text: str
    text_hash: str
    start_offset: Optional[int]
    end_offset: Optional[int]
    start_page: Optional[int]
    end_page: Optional[int]
    chunk_sequence: Optional[int] = None
    section: Optional[str] = None
    heading: Optional[str] = None
    article: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CorpusManifest:
    corpus_snapshot_id: str
    backend: str  # chroma|weaviate
    index_id: str
    collection_name: str
    chunking_config: Dict[str, Any]
    embedding_model: Optional[str]
    chunk_count: int
    created_at_utc: str
    chunks: List[ChunkManifestEntry]
    manifest_sha256: Optional[str] = None
    notes: Dict[str, Any] = field(default_factory=dict)
    manifest_schema_version: str = MANIFEST_SCHEMA_VERSION
    text_inclusion: str = TEXT_INCLUSION_INCLUDED

    def to_dict(self, include_chunks: bool = True) -> Dict[str, Any]:
        d = {
            "manifest_schema_version": self.manifest_schema_version,
            "text_inclusion": self.text_inclusion,
            "corpus_snapshot_id": self.corpus_snapshot_id,
            "backend": self.backend,
            "index_id": self.index_id,
            "collection_name": self.collection_name,
            "chunking_config": self.chunking_config,
            "embedding_model": self.embedding_model,
            "chunk_count": self.chunk_count,
            "created_at_utc": self.created_at_utc,
            "manifest_sha256": self.manifest_sha256,
            "notes": self.notes,
        }
        if include_chunks:
            d["chunks"] = [c.to_dict() for c in self.chunks]
        return d


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_HEX_RE.fullmatch(value))


def infer_text_inclusion(manifest: "CorpusManifest", payload: Optional[Dict[str, Any]] = None) -> str:
    explicit = getattr(manifest, "text_inclusion", None)
    if explicit in (TEXT_INCLUSION_INCLUDED, TEXT_INCLUSION_OMITTED):
        return explicit
    if payload:
        p = payload.get("text_inclusion")
        if p in (TEXT_INCLUSION_INCLUDED, TEXT_INCLUSION_OMITTED):
            return p
    note = (manifest.notes or {}).get("include_text")
    if note is True:
        return TEXT_INCLUSION_INCLUDED
    if note is False:
        return TEXT_INCLUSION_OMITTED
    if any((c.text or "") != "" for c in manifest.chunks):
        return TEXT_INCLUSION_INCLUDED
    return TEXT_INCLUSION_OMITTED


def canonical_snapshot_payload(manifest: CorpusManifest) -> Dict[str, Any]:
    """Canonical content for deterministic snapshot identity.

    Excludes created_at_utc, manifest_sha256, corpus_snapshot_id, and generated run IDs.
    Ordering is deterministic: chunks sorted by chunk_id; JSON uses sort_keys and compact separators.
    """
    chunks = []
    for c in sorted(manifest.chunks, key=lambda x: x.chunk_id):
        chunks.append(
            {
                "chunk_id": c.chunk_id,
                "source": c.source,
                "start_page": c.start_page,
                "end_page": c.end_page,
                "start_offset": c.start_offset,
                "end_offset": c.end_offset,
                "text_hash": c.text_hash,
                "chunk_sequence": c.chunk_sequence,
            }
        )
    return {
        "backend": manifest.backend,
        "index_id": manifest.index_id,
        "collection_name": manifest.collection_name,
        "chunking_config": manifest.chunking_config,
        "embedding_model": manifest.embedding_model,
        "text_inclusion": infer_text_inclusion(manifest),
        "chunks": chunks,
    }


def compute_snapshot_id(manifest: CorpusManifest) -> str:
    payload = canonical_snapshot_payload(manifest)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    return f"snapshot:{digest}"


def canonical_manifest_bytes(manifest: CorpusManifest) -> bytes:
    """Stable bytes for hashing. Excludes created_at_utc and manifest_sha256 itself.

    Legacy (schema 1.0 / missing) manifests keep the original canonical payload shape
    so historical stored hashes remain verifiable. New manifests (1.1+) include
    explicit schema/text-inclusion fields.
    """
    schema = str(getattr(manifest, "manifest_schema_version", "1.0") or "1.0")
    if schema == "1.0":
        payload = {
            "corpus_snapshot_id": manifest.corpus_snapshot_id,
            "backend": manifest.backend,
            "index_id": manifest.index_id,
            "collection_name": manifest.collection_name,
            "chunking_config": manifest.chunking_config,
            "embedding_model": manifest.embedding_model,
            "chunk_count": manifest.chunk_count,
            "chunks": [c.to_dict() for c in sorted(manifest.chunks, key=lambda x: x.chunk_id)],
        }
    else:
        payload = {
            "manifest_schema_version": schema,
            "text_inclusion": infer_text_inclusion(manifest),
            "corpus_snapshot_id": manifest.corpus_snapshot_id,
            "backend": manifest.backend,
            "index_id": manifest.index_id,
            "collection_name": manifest.collection_name,
            "chunking_config": manifest.chunking_config,
            "embedding_model": manifest.embedding_model,
            "chunk_count": manifest.chunk_count,
            "chunks": [c.to_dict() for c in sorted(manifest.chunks, key=lambda x: x.chunk_id)],
        }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def compute_manifest_hash(manifest: CorpusManifest) -> str:
    return hashlib.sha256(canonical_manifest_bytes(manifest)).hexdigest()


def write_manifest(manifest: CorpusManifest, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.manifest_sha256 = compute_manifest_hash(manifest)
    path.write_text(json.dumps(manifest.to_dict(include_chunks=True), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_manifest(path: str | Path) -> CorpusManifest:
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    chunks = [ChunkManifestEntry(**c) for c in payload.get("chunks", [])]
    m = CorpusManifest(
        corpus_snapshot_id=payload.get("corpus_snapshot_id", ""),
        backend=payload.get("backend", ""),
        index_id=payload.get("index_id", ""),
        collection_name=payload.get("collection_name", ""),
        chunking_config=dict(payload.get("chunking_config") or {}),
        embedding_model=payload.get("embedding_model"),
        chunk_count=int(payload.get("chunk_count") or len(chunks)),
        created_at_utc=payload.get("created_at_utc", ""),
        chunks=chunks,
        manifest_sha256=payload.get("manifest_sha256"),
        notes=dict(payload.get("notes") or {}),
        manifest_schema_version=str(payload.get("manifest_schema_version") or "1.0"),
        text_inclusion=str(payload.get("text_inclusion") or ""),
    )
    m.text_inclusion = infer_text_inclusion(m, payload)
    if not payload.get("manifest_schema_version"):
        # Preserve legacy schema version marker for old manifests loaded from disk.
        m.manifest_schema_version = "1.0"
    return m


def _coerce_manifest_int(value: Any) -> Tuple[Optional[int], Optional[str]]:
    if value is None:
        return None, "missing"
    if isinstance(value, bool):
        return None, "invalid_bool"
    if isinstance(value, int):
        return value, None
    if isinstance(value, float) and value.is_integer():
        return int(value), None
    if isinstance(value, str):
        s = value.strip()
        if s == "":
            return None, "missing"
        if s.lstrip("+").isdigit() or (s.startswith("-") and s[1:].isdigit()):
            try:
                return int(s), None
            except Exception:
                return None, "invalid_format"
        return None, "invalid_format"
    return None, f"invalid_type:{type(value).__name__}"


def verify_manifest_report(manifest: CorpusManifest) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    text_inclusion = infer_text_inclusion(manifest)
    if manifest.chunk_count != len(manifest.chunks):
        errors.append(f"chunk_count {manifest.chunk_count} != actual {len(manifest.chunks)}")
    ids = [c.chunk_id for c in manifest.chunks]
    if len(ids) != len(set(ids)):
        errors.append("duplicate chunk_ids in manifest")

    text_hash_status_counts = {
        "verified_from_included_text": 0,
        "present_not_independently_verifiable_text_omitted": 0,
        "missing": 0,
        "malformed": 0,
        "mismatch": 0,
    }

    for c in manifest.chunks:
        if not c.chunk_id:
            errors.append("missing chunk_id")
        if not c.source:
            errors.append(f"{c.chunk_id}: missing source")
        for field_name in ("start_offset", "end_offset", "start_page", "end_page"):
            v = getattr(c, field_name)
            if v is None:
                errors.append(f"{c.chunk_id}: missing {field_name}")
            elif not isinstance(v, int) or isinstance(v, bool):
                errors.append(f"{c.chunk_id}: invalid {field_name}")
        if isinstance(c.start_offset, int) and isinstance(c.end_offset, int) and c.end_offset < c.start_offset:
            errors.append(f"{c.chunk_id}: end_offset < start_offset")
        if isinstance(c.start_page, int) and c.start_page <= 0:
            errors.append(f"{c.chunk_id}: invalid start_page")
        if isinstance(c.end_page, int) and c.end_page <= 0:
            errors.append(f"{c.chunk_id}: invalid end_page")

        if not c.text_hash:
            errors.append(f"{c.chunk_id}: missing text_hash")
            text_hash_status_counts["missing"] += 1
        elif not _is_sha256_hex(c.text_hash):
            errors.append(f"{c.chunk_id}: malformed text_hash")
            text_hash_status_counts["malformed"] += 1
        elif text_inclusion == TEXT_INCLUSION_OMITTED:
            text_hash_status_counts["present_not_independently_verifiable_text_omitted"] += 1
        else:
            if c.text_hash != _sha256_text(c.text or ""):
                errors.append(f"{c.chunk_id}: text_hash mismatch")
                text_hash_status_counts["mismatch"] += 1
            else:
                text_hash_status_counts["verified_from_included_text"] += 1

    expected = compute_manifest_hash(manifest)
    if manifest.manifest_sha256 and manifest.manifest_sha256 != expected:
        errors.append(f"manifest_sha256 mismatch: {manifest.manifest_sha256} != {expected}")

    if text_inclusion == TEXT_INCLUSION_OMITTED:
        warnings.append(
            "text_inclusion=text_omitted: text_hash values were generated during export from source text but cannot be independently recomputed from this artifact because raw text is intentionally absent."
        )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "text_inclusion": text_inclusion,
        "text_hash_status_counts": text_hash_status_counts,
        "manifest_sha256_expected": expected,
        "manifest_sha256_present": manifest.manifest_sha256,
    }


def verify_manifest(manifest: CorpusManifest) -> List[str]:
    return list(verify_manifest_report(manifest)["errors"])


def export_chroma_chunk_manifest(
    persist_dir: str | Path,
    collection_name: str,
    *,
    corpus_snapshot_id: Optional[str] = None,
    chunking_config: Optional[Dict[str, Any]] = None,
    embedding_model: Optional[str] = None,
    include_text: bool = True,
) -> CorpusManifest:
    """Export complete chunk manifest from a local Chroma persistent collection.

    Uses chromadb PersistentClient directly; does not load embedding models.
    """
    import chromadb  # lazy import

    client = chromadb.PersistentClient(path=str(persist_dir))
    col = client.get_collection(collection_name)
    data = col.get(include=["documents", "metadatas"])
    ids = data.get("ids") or []
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []
    n = min(len(ids), len(docs), len(metas))
    chunks: List[ChunkManifestEntry] = []
    validation_errors: List[Dict[str, Any]] = []
    strategy_counts: Dict[str, int] = {}
    version_counts: Dict[str, int] = {}
    chunk_size_counts: Dict[int, int] = {}
    chunk_overlap_counts: Dict[int, int] = {}
    for i in range(n):
        meta = dict(metas[i] or {})
        text = str(docs[i] or "")
        chunk_id = str(ids[i])
        start_offset, s_err = _coerce_manifest_int(meta.get("start_offset"))
        end_offset, e_err = _coerce_manifest_int(meta.get("end_offset"))
        start_page, sp_err = _coerce_manifest_int(meta.get("start_page"))
        end_page, ep_err = _coerce_manifest_int(meta.get("end_page"))
        # Observe chunking metadata from stored objects when present; do not
        # fabricate config from current runtime settings.
        strategy = str(meta.get("chunking_strategy") or "").strip()
        version = str(meta.get("chunking_version") or "").strip()
        if strategy:
            strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
        if version:
            version_counts[version] = version_counts.get(version, 0) + 1
        for prop_name, counts in (("chunk_size", chunk_size_counts), ("chunk_overlap", chunk_overlap_counts)):
            parsed, parse_error = _coerce_manifest_int(meta.get(prop_name))
            if parsed is not None:
                counts[parsed] = counts.get(parsed, 0) + 1
            elif parse_error not in (None, "missing"):
                validation_errors.append({"chunk_id": chunk_id, "field": prop_name, "reason": parse_error})
        seq_raw = meta.get("chunk_sequence")
        chunk_sequence, seq_err = (None, None)
        if seq_raw is not None:
            chunk_sequence, seq_err = _coerce_manifest_int(seq_raw)
        for field_name, err in [("start_offset", s_err), ("end_offset", e_err), ("start_page", sp_err), ("end_page", ep_err), ("chunk_sequence", seq_err)]:
            if err:
                validation_errors.append({"chunk_id": chunk_id, "field": field_name, "reason": err})
        chunks.append(
            ChunkManifestEntry(
                chunk_id=chunk_id,
                source=str(meta.get("source") or ""),
                text=text if include_text else "",
                text_hash=_sha256_text(text),
                start_offset=start_offset,
                end_offset=end_offset,
                start_page=start_page,
                end_page=end_page,
                chunk_sequence=chunk_sequence,
                section=str(meta.get("section") or "") or None,
                heading=str(meta.get("heading") or "") or None,
                article=str(meta.get("article") or "") or None,
                metadata=meta,
            )
        )
    created = datetime.now(timezone.utc).isoformat()
    text_inclusion = TEXT_INCLUSION_INCLUDED if include_text else TEXT_INCLUSION_OMITTED

    def _single_observed_value(counts: Dict[Any, int]) -> Any:
        return next(iter(counts)) if len(counts) == 1 else None

    observed_strategy = _single_observed_value(strategy_counts)
    observed_version = _single_observed_value(version_counts)
    observed_size = _single_observed_value(chunk_size_counts)
    observed_overlap = _single_observed_value(chunk_overlap_counts)
    metadata_fields_present = {
        "chunking_strategy": sum(strategy_counts.values()),
        "chunking_version": sum(version_counts.values()),
        "chunk_size": sum(chunk_size_counts.values()),
        "chunk_overlap": sum(chunk_overlap_counts.values()),
    }
    if any(len(counts) > 1 for counts in (strategy_counts, version_counts, chunk_size_counts, chunk_overlap_counts)):
        chunking_provenance = "mixed_observed_from_chroma_object_metadata"
    elif any(metadata_fields_present.values()):
        chunking_provenance = "observed_from_chroma_object_metadata"
    else:
        chunking_provenance = "not_stored_in_chroma_object_metadata"

    manifest = CorpusManifest(
        corpus_snapshot_id=corpus_snapshot_id or "",
        backend="chroma",
        index_id=str(persist_dir),
        collection_name=collection_name,
        # Only homogeneous values observed on stored objects are promoted to
        # the canonical config. Missing/mixed values remain unknown (None).
        chunking_config={
            "strategy": observed_strategy,
            "version": observed_version,
            "chunk_size": observed_size,
            "chunk_overlap": observed_overlap,
        },
        embedding_model=embedding_model,
        chunk_count=len(chunks),
        created_at_utc=created,
        chunks=chunks,
        notes={
            "include_text": include_text,
            "text_inclusion": text_inclusion,
            "text_hash_verification": (
                "independently_recomputable_from_artifact"
                if include_text
                else "computed_from_source_text_during_export_not_independently_recomputable_from_text_omitted_artifact"
            ),
            "embedding_model_provenance": "configured_or_passed_not_verified_from_collection_metadata",
            "chunking_config_provenance": chunking_provenance,
            "observed_chunking_strategy_counts": dict(strategy_counts),
            "observed_chunking_version_counts": dict(version_counts),
            "observed_chunk_size_values": sorted(chunk_size_counts.keys()),
            "observed_chunk_overlap_values": sorted(chunk_overlap_counts.keys()),
            "validation_errors": validation_errors,
        },
        manifest_schema_version=MANIFEST_SCHEMA_VERSION,
        text_inclusion=text_inclusion,
    )
    if not corpus_snapshot_id:
        manifest.corpus_snapshot_id = compute_snapshot_id(manifest)
    manifest.manifest_sha256 = compute_manifest_hash(manifest)
    return manifest


def export_weaviate_chunk_manifest(
    client: Any,
    collection_name: str,
    *,
    corpus_snapshot_id: Optional[str] = None,
    chunking_config: Optional[Dict[str, Any]] = None,
    embedding_model: Optional[str] = None,
    include_text: bool = True,
    page_size: int = 100,
) -> CorpusManifest:
    """Export complete chunk manifest from a Weaviate collection.

    Requires a connected weaviate v4 client. Uses iterator() when available,
    falls back to fetch_objects pagination. Manifest must be retained as artifact.
    """
    collection = client.collections.use(collection_name)
    objects: List[Any] = []

    # Preferred: iterator (v4)
    if hasattr(collection, "iterator"):
        try:
            for obj in collection.iterator(include_vector=False):
                objects.append(obj)
        except TypeError:
            # older signature
            for obj in collection.iterator():
                objects.append(obj)
    else:
        # Fallback: paginated fetch_objects
        offset = 0
        while True:
            resp = collection.query.fetch_objects(limit=page_size, offset=offset, include_vector=False)
            batch = getattr(resp, "objects", []) or []
            if not batch:
                break
            objects.extend(batch)
            if len(batch) < page_size:
                break
            offset += len(batch)

    chunks: List[ChunkManifestEntry] = []
    validation_errors: List[Dict[str, Any]] = []
    strategy_counts: Dict[str, int] = {}
    version_counts: Dict[str, int] = {}
    chunk_size_counts: Dict[int, int] = {}
    chunk_overlap_counts: Dict[int, int] = {}
    for obj in objects:
        props = dict(getattr(obj, "properties", {}) or {})
        text = str(props.get("text") or props.get("chunk_text") or "")
        cid = str(props.get("chunk_id") or props.get("id") or getattr(obj, "uuid", ""))
        start_offset, s_err = _coerce_manifest_int(props.get("start_offset"))
        end_offset, e_err = _coerce_manifest_int(props.get("end_offset"))
        start_page, sp_err = _coerce_manifest_int(props.get("start_page"))
        end_page, ep_err = _coerce_manifest_int(props.get("end_page"))
        # These fields describe the objects actually stored in Weaviate. Never
        # substitute current application/ingestion configuration for missing
        # object metadata: that would misstate the provenance of an existing index.
        strategy = str(props.get("chunking_strategy") or "").strip()
        version = str(props.get("chunking_version") or "").strip()
        if strategy:
            strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
        if version:
            version_counts[version] = version_counts.get(version, 0) + 1
        for prop_name, counts in (("chunk_size", chunk_size_counts), ("chunk_overlap", chunk_overlap_counts)):
            parsed, parse_error = _coerce_manifest_int(props.get(prop_name))
            if parsed is not None:
                counts[parsed] = counts.get(parsed, 0) + 1
            elif parse_error not in (None, "missing"):
                validation_errors.append({"chunk_id": cid, "field": prop_name, "reason": parse_error})

        seq_raw = props.get("chunk_sequence")
        chunk_sequence, seq_err = (None, None)
        if seq_raw is not None:
            chunk_sequence, seq_err = _coerce_manifest_int(seq_raw)
        for field_name, err in [("start_offset", s_err), ("end_offset", e_err), ("start_page", sp_err), ("end_page", ep_err), ("chunk_sequence", seq_err)]:
            if err:
                validation_errors.append({"chunk_id": cid, "field": field_name, "reason": err})
        chunks.append(
            ChunkManifestEntry(
                chunk_id=cid,
                source=str(props.get("source") or ""),
                text=text if include_text else "",
                text_hash=_sha256_text(text),
                start_offset=start_offset,
                end_offset=end_offset,
                start_page=start_page,
                end_page=end_page,
                chunk_sequence=chunk_sequence,
                section=str(props.get("section") or "") or None,
                heading=str(props.get("heading") or "") or None,
                article=str(props.get("article") or "") or None,
                metadata=props,
            )
        )

    created = datetime.now(timezone.utc).isoformat()
    text_inclusion = TEXT_INCLUSION_INCLUDED if include_text else TEXT_INCLUSION_OMITTED

    def _single_observed_value(counts: Dict[Any, int]) -> Any:
        return next(iter(counts)) if len(counts) == 1 else None

    observed_strategy = _single_observed_value(strategy_counts)
    observed_version = _single_observed_value(version_counts)
    observed_size = _single_observed_value(chunk_size_counts)
    observed_overlap = _single_observed_value(chunk_overlap_counts)
    metadata_fields_present = {
        "chunking_strategy": sum(strategy_counts.values()),
        "chunking_version": sum(version_counts.values()),
        "chunk_size": sum(chunk_size_counts.values()),
        "chunk_overlap": sum(chunk_overlap_counts.values()),
    }
    if any(len(counts) > 1 for counts in (strategy_counts, version_counts, chunk_size_counts, chunk_overlap_counts)):
        chunking_provenance = "mixed_observed_from_weaviate_object_metadata"
    elif any(metadata_fields_present.values()):
        chunking_provenance = "observed_from_weaviate_object_metadata"
    else:
        chunking_provenance = "not_stored_in_weaviate_object_metadata"

    manifest = CorpusManifest(
        corpus_snapshot_id=corpus_snapshot_id or "",
        backend="weaviate",
        index_id=collection_name,
        collection_name=collection_name,
        # Only homogeneous values observed on stored objects are promoted to
        # the canonical config. Missing/mixed values remain unknown (None).
        chunking_config={
            "strategy": observed_strategy,
            "version": observed_version,
            "chunk_size": observed_size,
            "chunk_overlap": observed_overlap,
        },
        embedding_model=embedding_model,
        chunk_count=len(chunks),
        created_at_utc=created,
        chunks=chunks,
        notes={
            "include_text": include_text,
            "text_inclusion": text_inclusion,
            "text_hash_verification": (
                "independently_recomputable_from_artifact"
                if include_text
                else "computed_from_source_text_during_export_not_independently_recomputable_from_text_omitted_artifact"
            ),
            "embedding_model_provenance": "configured_or_passed_not_verified_from_collection_metadata",
            "chunking_config_provenance": chunking_provenance,
            "observed_chunking_strategy_counts": dict(sorted(strategy_counts.items())),
            "observed_chunking_version_counts": dict(sorted(version_counts.items())),
            "observed_chunk_size_counts": {str(k): v for k, v in sorted(chunk_size_counts.items())},
            "observed_chunk_overlap_counts": {str(k): v for k, v in sorted(chunk_overlap_counts.items())},
            "observed_chunk_size_values": sorted(chunk_size_counts),
            "observed_chunk_overlap_values": sorted(chunk_overlap_counts),
            "chunking_metadata_object_coverage": {
                key: {"present": count, "missing": max(0, len(objects) - count)}
                for key, count in metadata_fields_present.items()
            },
            "chunking_config_argument_ignored_for_weaviate": bool(chunking_config),
            "object_count": len(objects),
            "validation_errors": validation_errors,
        },
        manifest_schema_version=MANIFEST_SCHEMA_VERSION,
        text_inclusion=text_inclusion,
    )
    if not corpus_snapshot_id:
        manifest.corpus_snapshot_id = compute_snapshot_id(manifest)
    manifest.manifest_sha256 = compute_manifest_hash(manifest)
    return manifest


def _validate_corpus_evidence_unit(ev: Any) -> Dict[str, Any]:
    if isinstance(ev, dict):
        d = ev
    elif hasattr(ev, "to_dict"):
        d = ev.to_dict()
    else:
        d = {k: getattr(ev, k) for k in dir(ev) if not k.startswith("_")}
    qid = d.get("question_id")
    eid = d.get("evidence_id")
    src = d.get("source")
    s = d.get("start_offset")
    e = d.get("end_offset")
    errs = []
    if "start_char" in d and (s is None):
        errs.append("unmapped_page_relative_offset")
    if s is None or isinstance(s, bool) or not isinstance(s, int):
        errs.append("invalid_start_offset")
    if e is None or isinstance(e, bool) or not isinstance(e, int):
        errs.append("invalid_end_offset")
    if isinstance(s, int) and isinstance(e, int) and e <= s:
        errs.append("non_positive_span")
    if not src:
        errs.append("missing_source")
    return {"question_id": qid, "evidence_id": eid, "source": src, "start_offset": s, "end_offset": e, "errors": errs, "raw": d}


def corpus_relevance_from_manifest(
    manifest: CorpusManifest,
    evidence_units: Sequence[Any],
) -> Dict[str, Any]:
    """Compute corpus-level relevance judgments for nDCG reproducibility.

    Relevance is binary by canonical evidence overlap, independent of retrieval.
    Returns per-question N_rel and relevant chunk IDs.

    Raises DataValidationError when evidence is invalid/unmapped; genuine zero-relevance
    in a valid corpus is returned as n_rel=0.
    """
    by_q: Dict[str, List[Any]] = {}
    validation_errors: List[Dict[str, Any]] = []
    for ev in evidence_units:
        info = _validate_corpus_evidence_unit(ev)
        qid = str(info.get("question_id") or "")
        if info["errors"]:
            validation_errors.append({"question_id": qid, "evidence_id": info.get("evidence_id"), "errors": info["errors"]})
        by_q.setdefault(qid, []).append(info)
    if validation_errors:
        raise DataValidationError(
            "Cannot compute corpus relevance: invalid/unmapped canonical evidence offsets.",
            code="invalid_canonical_evidence_for_corpus_relevance",
            details={"errors": validation_errors[:50], "error_count": len(validation_errors)},
        )

    out: Dict[str, Any] = {}
    for qid, evs in by_q.items():
        relevant_ids: List[str] = []
        for chunk in manifest.chunks:
            is_rel = False
            for ev in evs:
                if ev["source"] != chunk.source:
                    continue
                s = ev["start_offset"]
                e = ev["end_offset"]
                if int(s) < chunk.end_offset and chunk.start_offset < int(e):
                    is_rel = True
                    break
            if is_rel:
                relevant_ids.append(chunk.chunk_id)
        out[qid] = {
            "n_rel": len(relevant_ids),
            "relevant_chunk_ids": sorted(relevant_ids),
        }
    return out
