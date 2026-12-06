"""Relationship extraction and query helpers for hierarchical chunking.

Stores structural and explicit cross-reference relationships in a simple JSON-serializable
format that can be loaded by the retrieval layer for selective expansion.

S1: Two-layer graph model
- Clause graph (authoritative for clause-level relationships): canonical_id endpoints;
  types parent_child, sibling, previous_next, explicit_cross_reference.
- Retrieval-part graph (authoritative for continuation): chunk_id endpoints;
  type continuation only.
- Flat `edges` list is a backward-compatible compatibility view.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from .ingestion_artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    RELATIONSHIP_ARTIFACT_VERSION,
    validate_canonical_part_mapping,
    validate_clause_graph,
    validate_retrieval_part_graph,
)


def _machine_canonical_id(obj: Any) -> Optional[str]:
    for k in ("canonical_id", "canonical_record_id"):
        v = getattr(obj, k, None)
        if isinstance(v, str) and v.strip():
            return v
    return None


def _human_canonical_clause_id(obj: Any) -> Optional[str]:
    for k in ("clause_id", "section", "article"):
        v = getattr(obj, k, None)
        if isinstance(v, str) and v.strip():
            return v
    return None


@dataclass
class RelationshipEdge:
    """Compatibility flat edge (legacy view)."""

    source_chunk_id: str
    target_chunk_id: Optional[str]
    source_clause_id: Optional[str]
    target_clause_id: Optional[str]
    relationship_type: str  # parent_child|previous_next|sibling|continuation|explicit_cross_reference
    original_reference: Optional[str] = None
    normalized_reference: Optional[str] = None
    resolution_status: Optional[str] = None
    metadata: Dict[str, Any] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d.get("metadata") is None:
            d["metadata"] = {}
        return d


def build_relationship_graph(chunks: List[Any]) -> Dict[str, Any]:
    """Build two-layer relationship graph with backward-compatible flat edge view.

    Authoritative layers:
    - clause_graph: canonical_id endpoints for parent_child/sibling/previous_next/explicit_cross_reference
    - retrieval_part_graph: chunk_id endpoints for continuation only
    Compatibility view:
    - edges: legacy flat chunk-level edges (preserved for existing consumers)
    """
    by_id = {c.chunk_id: c for c in chunks}
    by_clause: Dict[str, List[str]] = {}
    by_canonical: Dict[str, List[Any]] = {}
    canonical_to_parts: Dict[str, List[str]] = {}
    part_to_canonical: Dict[str, str] = {}
    canonical_to_clause_id: Dict[str, Optional[str]] = {}

    for c in chunks:
        cid = getattr(c, "clause_id", None)
        if cid:
            by_clause.setdefault(cid, []).append(c.chunk_id)
        can_id = _machine_canonical_id(c)
        if can_id:
            part_to_canonical[c.chunk_id] = can_id
            canonical_to_parts.setdefault(can_id, [])
            canonical_to_clause_id.setdefault(can_id, _human_canonical_clause_id(c))
            by_canonical.setdefault(can_id, []).append(c)

    # deterministic part ordering
    for can_id, parts in by_canonical.items():
        parts_sorted = sorted(parts, key=lambda x: (getattr(x, "continuation_index", 0), getattr(x, "start_offset", 0)))
        canonical_to_parts[can_id] = [p.chunk_id for p in parts_sorted]
        by_canonical[can_id] = parts_sorted

    flat_edges: List[Dict[str, Any]] = []
    clause_edges: List[Dict[str, Any]] = []
    part_edges: List[Dict[str, Any]] = []
    unresolved = []
    ambiguous = []

    # continuation: retrieval-part graph (authoritative) + flat compatibility
    for can_id, parts in by_canonical.items():
        if len(parts) <= 1:
            continue
        for i in range(len(parts) - 1):
            a, b = parts[i], parts[i + 1]
            base_meta = {"canonical_id": can_id, "canonical_record_id": can_id}
            next_edge = {
                "graph_layer": "retrieval_part",
                "relationship_type": "continuation",
                "source_chunk_id": a.chunk_id,
                "target_chunk_id": b.chunk_id,
                "source_canonical_id": can_id,
                "target_canonical_id": can_id,
                "canonical_id": can_id,
                "direction": "next",
                "metadata": {"order": "next", "canonical_id": can_id, "canonical_record_id": can_id, "continuation_index": getattr(a, "continuation_index", None)},
            }
            prev_edge = {
                "graph_layer": "retrieval_part",
                "relationship_type": "continuation",
                "source_chunk_id": b.chunk_id,
                "target_chunk_id": a.chunk_id,
                "source_canonical_id": can_id,
                "target_canonical_id": can_id,
                "canonical_id": can_id,
                "direction": "previous",
                "metadata": {"order": "previous", "canonical_id": can_id, "canonical_record_id": can_id, "continuation_index": getattr(b, "continuation_index", None)},
            }
            part_edges.append(next_edge)
            part_edges.append(prev_edge)
            flat_edges.append(RelationshipEdge(a.chunk_id, b.chunk_id, getattr(a, "clause_id", None), getattr(b, "clause_id", None), "continuation", metadata=next_edge["metadata"]).to_dict())
            flat_edges.append(RelationshipEdge(b.chunk_id, a.chunk_id, getattr(b, "clause_id", None), getattr(a, "clause_id", None), "continuation", metadata=prev_edge["metadata"]).to_dict())

    # clause-level structural edges (authoritative in clause_graph) + flat compatibility
    # previous_next: clause adjacency in document order, represented at canonical level
    ordered_chunks = list(chunks)
    for i, c in enumerate(ordered_chunks):
        c_can = _machine_canonical_id(c)
        c_clause = _human_canonical_clause_id(c)
        # previous/next clause adjacency
        for j, direction in ((i - 1, "previous"), (i + 1, "next")):
            if j < 0 or j >= len(ordered_chunks):
                continue
            n = ordered_chunks[j]
            n_can = _machine_canonical_id(n)
            n_clause = _human_canonical_clause_id(n)
            if c_can and n_can and c_can != n_can:
                clause_edges.append({
                    "graph_layer": "clause",
                    "relationship_type": "previous_next",
                    "source_canonical_id": c_can,
                    "target_canonical_id": n_can,
                    "source_clause_id": c_clause,
                    "target_clause_id": n_clause,
                    "direction": direction,
                    "metadata": {"direction": direction},
                })
            # compatibility flat view keeps chunk adjacency as before
            if direction == "previous" and getattr(c, "previous_chunk_id", None) and c.previous_chunk_id in by_id:
                pass
            if direction == "next" and getattr(c, "next_chunk_id", None) and c.next_chunk_id in by_id:
                pass
        if getattr(c, "previous_chunk_id", None) and c.previous_chunk_id in by_id:
            prev = by_id[c.previous_chunk_id]
            flat_edges.append(RelationshipEdge(c.chunk_id, prev.chunk_id, getattr(c, "clause_id", None), getattr(prev, "clause_id", None), "previous_next", metadata={"direction": "previous"}).to_dict())
        if getattr(c, "next_chunk_id", None) and c.next_chunk_id in by_id:
            nxt = by_id[c.next_chunk_id]
            flat_edges.append(RelationshipEdge(c.chunk_id, nxt.chunk_id, getattr(c, "clause_id", None), getattr(nxt, "clause_id", None), "previous_next", metadata={"direction": "next"}).to_dict())

        # parent-child
        parent_clause = getattr(c, "parent_clause_id", None)
        if parent_clause and parent_clause in by_clause:
            # clause-level edge: child canonical -> parent canonical (best-effort by first parent chunk canonical)
            parent_chunk_ids = by_clause[parent_clause]
            parent_can = _machine_canonical_id(by_id[parent_chunk_ids[0]]) if parent_chunk_ids else None
            if c_can and parent_can and c_can != parent_can:
                clause_edges.append({
                    "graph_layer": "clause",
                    "relationship_type": "parent_child",
                    "source_canonical_id": c_can,
                    "target_canonical_id": parent_can,
                    "source_clause_id": c_clause,
                    "target_clause_id": parent_clause,
                    "direction": "child_to_parent",
                    "metadata": {"role": "child_to_parent"},
                })
            for tid in parent_chunk_ids:
                if tid == c.chunk_id:
                    continue
                flat_edges.append(RelationshipEdge(c.chunk_id, tid, getattr(c, "clause_id", None), parent_clause, "parent_child", metadata={"role": "child_to_parent_clause_chunk"}).to_dict())

        # siblings
        if parent_clause:
            for sib in chunks:
                if sib.chunk_id == c.chunk_id:
                    continue
                if getattr(sib, "parent_clause_id", None) == parent_clause and getattr(sib, "clause_id", None) != getattr(c, "clause_id", None):
                    sib_can = _machine_canonical_id(sib)
                    sib_clause = _human_canonical_clause_id(sib)
                    if c_can and sib_can and c_can != sib_can:
                        clause_edges.append({
                            "graph_layer": "clause",
                            "relationship_type": "sibling",
                            "source_canonical_id": c_can,
                            "target_canonical_id": sib_can,
                            "source_clause_id": c_clause,
                            "target_clause_id": sib_clause,
                            "direction": "symmetric",
                            "metadata": {},
                        })
                    flat_edges.append(RelationshipEdge(c.chunk_id, sib.chunk_id, getattr(c, "clause_id", None), getattr(sib, "clause_id", None), "sibling").to_dict())

    # explicit cross-references (no inference; preserve existing represented refs)
    for c in chunks:
        c_can = _machine_canonical_id(c)
        c_clause = _human_canonical_clause_id(c)
        for ref in (getattr(c, "references", None) or []):
            status = ref.get("resolution_status")
            target_clause = ref.get("resolved_target_id")
            target_chunk_ids = by_clause.get(target_clause, []) if target_clause else []
            # clause-level authoritative edge
            target_canonical_ids = []
            for tid in target_chunk_ids:
                tcan = _machine_canonical_id(by_id.get(tid)) if tid in by_id else None
                if tcan and tcan not in target_canonical_ids:
                    target_canonical_ids.append(tcan)
            # filter self-targets for clause-level graph (matches flat self-edge guard)
            target_canonical_ids_noself = [t for t in target_canonical_ids if t != c_can]
            if c_can:
                if status == "resolved" and target_canonical_ids and not target_canonical_ids_noself:
                    pass  # self-reference only
                elif status == "resolved" and target_canonical_ids_noself:
                    for tcan in target_canonical_ids_noself:
                        clause_edges.append({
                            "graph_layer": "clause",
                            "relationship_type": "explicit_cross_reference",
                            "source_canonical_id": c_can,
                            "target_canonical_id": tcan,
                            "source_clause_id": c_clause,
                            "target_clause_id": target_clause,
                            "direction": "refers_to",
                            "original_reference": ref.get("original_reference"),
                            "normalized_reference": ref.get("normalized_reference"),
                            "resolution_status": status,
                            "candidate_canonical_ids": [],
                            "metadata": {"reference_type": ref.get("reference_type"), "resolved_target_ids": ref.get("resolved_target_ids")},
                        })
                else:
                    clause_edges.append({
                        "graph_layer": "clause",
                        "relationship_type": "explicit_cross_reference",
                        "source_canonical_id": c_can,
                        "target_canonical_id": None,
                        "source_clause_id": c_clause,
                        "target_clause_id": target_clause,
                        "direction": "refers_to",
                        "original_reference": ref.get("original_reference"),
                        "normalized_reference": ref.get("normalized_reference"),
                        "resolution_status": status,
                        "candidate_canonical_ids": target_canonical_ids_noself if status == "ambiguous" else [],
                        "metadata": {"reference_type": ref.get("reference_type"), "resolved_target_ids": ref.get("resolved_target_ids")},
                    })
            # flat compatibility edge
            edge_common = dict(
                source_chunk_id=c.chunk_id,
                source_clause_id=getattr(c, "clause_id", None),
                target_clause_id=target_clause,
                relationship_type="explicit_cross_reference",
                original_reference=ref.get("original_reference"),
                normalized_reference=ref.get("normalized_reference"),
                resolution_status=status,
                metadata={"reference_type": ref.get("reference_type"), "resolved_target_ids": ref.get("resolved_target_ids")},
            )
            if status == "resolved" and target_chunk_ids:
                for tid in target_chunk_ids:
                    if tid == c.chunk_id:
                        continue
                    flat_edges.append(RelationshipEdge(target_chunk_id=tid, **edge_common).to_dict())
            else:
                tid = target_chunk_ids[0] if target_chunk_ids else None
                if tid == c.chunk_id:
                    tid = None
                flat_edges.append(RelationshipEdge(target_chunk_id=tid, **edge_common).to_dict())
                rec = {"source_chunk_id": c.chunk_id, "source_clause_id": getattr(c, "clause_id", None), **ref}
                if status == "ambiguous":
                    ambiguous.append(rec)
                else:
                    unresolved.append(rec)

    # dedupe flat edges (compatibility)
    seen: Set[tuple] = set()
    deduped = []
    for e in flat_edges:
        k = (e.get("source_chunk_id"), e.get("target_chunk_id"), e.get("relationship_type"), e.get("normalized_reference"), e.get("resolution_status"))
        if k in seen:
            continue
        seen.add(k)
        deduped.append(e)

    # dedupe clause/part graph edges
    def _dedupe_edges(edges: List[Dict[str, Any]], keys: List[str]) -> List[Dict[str, Any]]:
        s: Set[tuple] = set()
        out = []
        for e in edges:
            k = tuple(e.get(x) for x in keys)
            if k in s:
                continue
            s.add(k)
            out.append(e)
        return out

    clause_edges = _dedupe_edges(clause_edges, ["relationship_type", "source_canonical_id", "target_canonical_id", "direction", "normalized_reference", "resolution_status", "original_reference"])
    part_edges = _dedupe_edges(part_edges, ["relationship_type", "source_chunk_id", "target_chunk_id", "direction", "canonical_id"])

    all_chunk_ids = set(by_id.keys())
    mapped_chunk_ids = set(part_to_canonical.keys())
    mapping_validation = validate_canonical_part_mapping(
        canonical_to_parts,
        part_to_canonical,
        set(canonical_to_parts.keys()),
        all_chunk_ids,
    )
    # Explicit missing-canonical-identity errors for unmapped input chunks.
    missing_identity_errors = []
    for cid in all_chunk_ids:
        if cid not in mapped_chunk_ids:
            missing_identity_errors.append({
                "code": "missing_canonical_identity",
                "message": "retrieval part missing canonical identity/mapping",
                "chunk_id": cid,
            })
    if missing_identity_errors:
        existing = {(e.get("code"), e.get("chunk_id")) for e in mapping_validation.get("errors", [])}
        for e in missing_identity_errors:
            if (e["code"], e["chunk_id"]) not in existing:
                mapping_validation["errors"].append(e)
        mapping_validation["ok"] = len(mapping_validation.get("errors", [])) == 0

    graph = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "relationship_artifact_version": RELATIONSHIP_ARTIFACT_VERSION,
        "version": "hierarchical_clause_reference_v1",
        "chunk_count": len(chunks),
        "edge_count": len(deduped),
        "unresolved_reference_count": len(unresolved),
        "ambiguous_reference_count": len(ambiguous),
        "unresolved_references": unresolved,
        "ambiguous_references": ambiguous,
        "edges": deduped,  # compatibility flat view
        "clause_graph": {
            "authoritative_for": ["parent_child", "sibling", "previous_next", "explicit_cross_reference"],
            "node_id_type": "canonical_id",
            "edges": clause_edges,
        },
        "retrieval_part_graph": {
            "authoritative_for": ["continuation"],
            "node_id_type": "chunk_id",
            "edges": part_edges,
        },
        "canonical_to_parts": canonical_to_parts,
        "part_to_canonical": part_to_canonical,
        "mapping_validation": mapping_validation,
    }
    return graph


def save_relationship_graph(graph: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")


def load_relationship_graph(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_adjacency(graph: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    adj: Dict[str, List[Dict[str, Any]]] = {}
    for e in graph.get("edges", []):
        src = e.get("source_chunk_id")
        if not src:
            continue
        adj.setdefault(src, []).append(e)
    return adj


ALLOWED_RELATIONSHIP_TYPES = {"parent_child", "sibling", "continuation", "previous_next", "explicit_cross_reference"}


def validate_relationship_graph(graph: Dict[str, Any], chunk_ids: Optional[Set[str]] = None) -> Dict[str, Any]:
    """Validate graph invariants. Returns counts and example issues.

    Backward-compatible flat validation is preserved. If two-layer fields are present,
    clause graph, retrieval-part graph, and mapping are also validated.
    """
    edges = graph.get("edges", [])
    known = set(chunk_ids) if chunk_ids is not None else None
    issues = {
        "invalid_type": [],
        "self_edge": [],
        "missing_endpoint": [],
        "duplicate_edge": [],
        "invalid_continuation": [],
        "invalid_cross_reference": [],
    }
    seen = set()
    for e in edges:
        src = e.get("source_chunk_id")
        tgt = e.get("target_chunk_id")
        rtype = e.get("relationship_type")
        k = (src, tgt, rtype, e.get("normalized_reference"), e.get("resolution_status"), json.dumps(e.get("metadata") or {}, sort_keys=True))
        if k in seen:
            issues["duplicate_edge"].append({"source": src, "target": tgt, "type": rtype})
        seen.add(k)
        if rtype not in ALLOWED_RELATIONSHIP_TYPES:
            issues["invalid_type"].append({"source": src, "target": tgt, "type": rtype})
        if src and tgt and src == tgt:
            issues["self_edge"].append({"source": src, "target": tgt, "type": rtype})
        if known is not None:
            if src and src not in known:
                issues["missing_endpoint"].append({"endpoint": "source", "id": src, "type": rtype})
            if tgt and tgt not in known:
                # explicit_cross_reference may have unresolved target_chunk_id=None
                if not (rtype == "explicit_cross_reference" and tgt is None):
                    issues["missing_endpoint"].append({"endpoint": "target", "id": tgt, "type": rtype})
        if rtype == "continuation":
            meta = e.get("metadata") or {}
            if not meta.get("canonical_record_id") and not meta.get("canonical_id"):
                issues["invalid_continuation"].append({"source": src, "target": tgt, "reason": "missing_canonical_record_id"})
            if (meta.get("order") or meta.get("direction")) not in {"next", "previous"}:
                issues["invalid_continuation"].append({"source": src, "target": tgt, "reason": "invalid_order"})
        if rtype == "explicit_cross_reference":
            if not e.get("original_reference"):
                issues["invalid_cross_reference"].append({"source": src, "target": tgt, "reason": "missing_original_reference"})
            if e.get("resolution_status") not in {"resolved", "unresolved", "ambiguous", None}:
                issues["invalid_cross_reference"].append({"source": src, "target": tgt, "reason": "invalid_resolution_status"})
    counts = {k: len(v) for k, v in issues.items()}
    counts["total_issues"] = sum(counts.values())
    result = {"ok": counts["total_issues"] == 0, "counts": counts, "examples": {k: v[:10] for k, v in issues.items()}}

    # additive two-layer validation
    if "clause_graph" in graph or "retrieval_part_graph" in graph or "canonical_to_parts" in graph:
        c2p = graph.get("canonical_to_parts") or {}
        p2c = graph.get("part_to_canonical") or {}
        clause_known = set(c2p.keys()) if c2p else None
        mapping = validate_canonical_part_mapping(c2p, p2c, clause_known, known)
        clause = validate_clause_graph(graph.get("clause_graph") or {"edges": []}, clause_known)
        part = validate_retrieval_part_graph(graph.get("retrieval_part_graph") or {"edges": []}, known, p2c)
        result["mapping"] = mapping
        result["clause_graph"] = clause
        result["retrieval_part_graph"] = part
        result["ok"] = result["ok"] and mapping["ok"] and clause["ok"] and part["ok"]
    return result
