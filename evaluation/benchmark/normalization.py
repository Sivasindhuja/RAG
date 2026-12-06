"""Shared normalization for benchmark evaluation inputs.

This module fixes evaluation-time schema mismatches (e.g. retrieved chunks
carrying source in metadata.source) without changing retrieval, ranking,
embedding, chunking, generation, or corpus data.

Normalization is conservative: it only fills missing top-level source from
trusted same-response fields (metadata.source, or chunk_id lookup in the same
response). It never transforms offsets or guesses incompatible conventions.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


def _as_dict(item: Any) -> Dict[str, Any]:
    if isinstance(item, dict):
        return dict(item)
    if hasattr(item, "model_dump"):
        return item.model_dump()
    if hasattr(item, "dict"):
        return item.dict()
    try:
        return dict(item)
    except Exception:
        return {"_unsupported": repr(item)}


def _get(item: Any, key: str) -> Any:
    if isinstance(item, dict):
        return item.get(key)
    return getattr(item, key, None)


def build_chunk_source_map(*item_groups: Sequence[Any]) -> Dict[str, str]:
    """Build chunk_id -> source map from same-response items.

    Only includes entries where source is a non-empty string. If conflicting
    sources are observed for the same chunk_id, the chunk_id is omitted to avoid
    guessing.
    """
    candidates: Dict[str, set[str]] = {}
    for group in item_groups:
        for item in group or []:
            cid = _get(item, "chunk_id")
            if cid is None:
                continue
            cid = str(cid)
            src = _get(item, "source")
            if not isinstance(src, str) or not src.strip():
                meta = _get(item, "metadata")
                if isinstance(meta, Mapping):
                    src = meta.get("source")
            if isinstance(src, str) and src.strip():
                candidates.setdefault(cid, set()).add(src)
    out: Dict[str, str] = {}
    for cid, srcs in candidates.items():
        if len(srcs) == 1:
            out[cid] = next(iter(srcs))
    return out


def normalize_evaluation_item(item: Any, *, chunk_source_map: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Return a dict copy with missing top-level source conservatively filled.

    Priority:
    1. Existing top-level non-empty string source (preserved).
    2. metadata.source if present and non-empty string.
    3. chunk_source_map[chunk_id] when unambiguous.

    Offsets, chunk_id, and other fields are preserved as-is.
    """
    d = _as_dict(item)
    src = d.get("source")
    if isinstance(src, str) and src.strip():
        return d

    meta = d.get("metadata")
    meta_src = meta.get("source") if isinstance(meta, Mapping) else None
    if isinstance(meta_src, str) and meta_src.strip():
        d["source"] = meta_src
        return d

    cid = d.get("chunk_id")
    if cid is not None and chunk_source_map is not None:
        mapped = chunk_source_map.get(str(cid))
        if isinstance(mapped, str) and mapped.strip():
            d["source"] = mapped
    return d


def normalize_evaluation_items(items: Sequence[Any], *, chunk_source_map: Optional[Mapping[str, str]] = None) -> List[Dict[str, Any]]:
    return [normalize_evaluation_item(i, chunk_source_map=chunk_source_map) for i in (items or [])]


def normalize_response_for_evaluation(resp_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize retrieved/citations/statements for evaluation.

    Returns a shallow-copied response dict with normalized item lists. The
    original input is not mutated.
    """
    out = dict(resp_dict)
    retrieved = list(out.get("retrieved") or [])
    citations = list(out.get("citations") or [])
    statements = list(out.get("statements") or [])

    # Build map from all available sources in the same response.
    source_map = build_chunk_source_map(retrieved, citations, statements)

    out["retrieved"] = normalize_evaluation_items(retrieved, chunk_source_map=source_map)
    out["citations"] = normalize_evaluation_items(citations, chunk_source_map=source_map)
    out["statements"] = normalize_evaluation_items(statements, chunk_source_map=source_map)
    out["_evaluation_normalization"] = {
        "applied": True,
        "source_map_size": len(source_map),
        "source_map_chunk_ids": sorted(source_map.keys()),
    }
    return out
