"""Deterministic benchmark metrics (Phase 1).

Implements contract-defined metrics without changing application runtime behavior.
No LLM-judged metrics here. nDCG requires a corpus manifest/snapshot-derived
relevance map; if unavailable, nDCG is reported unavailable (not approximated).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.rag_core.evaluation import overlap_chars

from .contract import (
    IDENTITY_NOTES,
    METRIC_ABSTENTION_ACCURACY,
    METRIC_CITATION_RECALL,
    METRIC_EVIDENCE_COVERAGE,
    METRIC_F1_AT_K,
    METRIC_FAILURE_RATE,
    METRIC_FALSE_ABSTENTION_RATE,
    METRIC_HIT_RATE_AT_K,
    METRIC_MRR_AT_K,
    METRIC_NDCG_AT_K,
    METRIC_PRECISION_AT_K,
    METRIC_RECALL_AT_K,
    METRIC_RETRIEVED_CONTEXT_PRECISION,
    METRIC_SELECTED_CITATION_PRECISION,
    METRIC_EXTRACTIVE_STATEMENT_SUPPORT,
    DataValidationError,
)


def _safe_div(num: float, den: float) -> Optional[float]:
    if den == 0:
        return None
    return num / den


def _round(v: Optional[float], nd: int = 4) -> Optional[float]:
    if v is None:
        return None
    return round(float(v), nd)


@dataclass
class MetricValue:
    value: Optional[float]
    applicable: bool = True
    reason: Optional[str] = None
    numerator: Optional[float] = None
    denominator: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _coerce_int(value: Any) -> Tuple[Optional[int], Optional[str]]:
    """Strict integer coercion for offsets. Rejects bools, non-numeric strings, None."""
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
        # strict: no arbitrary malformed strings; allow optional +/- integer
        if s.lstrip("+").isdigit() or (s.startswith("-") and s[1:].isdigit()):
            try:
                return int(s), None
            except Exception:
                return None, "invalid_format"
        return None, "invalid_format"
    return None, f"invalid_type:{type(value).__name__}"


def _validate_span(item: Any, *, source_attr="source", start_attr="start_offset", end_attr="end_offset") -> Dict[str, Any]:
    src = getattr(item, source_attr, None) if not isinstance(item, dict) else item.get(source_attr)
    raw_s = getattr(item, start_attr, None) if not isinstance(item, dict) else item.get(start_attr)
    raw_e = getattr(item, end_attr, None) if not isinstance(item, dict) else item.get(end_attr)
    s, s_reason = _coerce_int(raw_s)
    e, e_reason = _coerce_int(raw_e)
    if s is None or e is None:
        return {"valid": False, "source": src, "start_offset": raw_s, "end_offset": raw_e, "reason": s_reason or e_reason or "invalid_offset"}
    if s < 0 or e < 0:
        return {"valid": False, "source": src, "start_offset": s, "end_offset": e, "reason": "negative_offset"}
    if e < s:
        return {"valid": False, "source": src, "start_offset": s, "end_offset": e, "reason": "reversed_range"}
    # zero-length spans are invalid for overlap evidence mapping
    if e == s:
        return {"valid": False, "source": src, "start_offset": s, "end_offset": e, "reason": "empty_range"}
    return {"valid": True, "source": src, "start_offset": s, "end_offset": e, "reason": None}


def _evidence_dict(ev: Any) -> Dict[str, Any]:
    if isinstance(ev, dict):
        return ev
    if hasattr(ev, "to_dict"):
        return ev.to_dict()
    return {k: getattr(ev, k) for k in dir(ev) if not k.startswith("_")}


def validate_evidence_units(evidence: Sequence[Any], *, context: str = "evidence") -> None:
    errors = []
    for ev in evidence:
        d = _evidence_dict(ev)
        eid = d.get("evidence_id")
        qid = d.get("question_id")
        if "start_char" in d and d.get("start_offset") is None:
            errors.append({"question_id": qid, "evidence_id": eid, "errors": ["unmapped_page_relative_offset"]})
            continue
        s, sr = _coerce_int(d.get("start_offset"))
        e, er = _coerce_int(d.get("end_offset"))
        ev_errs = []
        if s is None:
            ev_errs.append(sr or "invalid_start_offset")
        if e is None:
            ev_errs.append(er or "invalid_end_offset")
        if isinstance(s, int) and isinstance(e, int) and e <= s:
            ev_errs.append("non_positive_span")
        if not d.get("source"):
            ev_errs.append("missing_source")
        if ev_errs:
            errors.append({"question_id": qid, "evidence_id": eid, "errors": ev_errs})
    if errors:
        raise DataValidationError(
            f"Invalid/unmapped canonical evidence in {context}; cannot compute metrics.",
            code="invalid_canonical_evidence",
            details={"errors": errors[:50], "error_count": len(errors), "context": context},
        )


def _get_item_source(item: Any, source_attr: str = "source") -> Any:
    src = getattr(item, source_attr, None) if not isinstance(item, dict) else item.get(source_attr)
    if isinstance(src, str) and src.strip():
        return src
    meta = getattr(item, "metadata", None) if not isinstance(item, dict) else item.get("metadata")
    if isinstance(meta, dict):
        msrc = meta.get(source_attr)
        if isinstance(msrc, str) and msrc.strip():
            return msrc
    return src


def _overlaps_any_evidence(item: Any, evidence: Sequence[Any], *, source_attr="source", start_attr="start_offset", end_attr="end_offset") -> Tuple[bool, List[str], Dict[str, Any]]:
    span = _validate_span(item, source_attr=source_attr, start_attr=start_attr, end_attr=end_attr)
    if not span["valid"]:
        return False, [], {"supported": False, "invalid": True, "invalid_reason": span["reason"], "evidence_ids": []}
    item_src = _get_item_source(item, source_attr=source_attr)
    item_s = span["start_offset"]
    item_e = span["end_offset"]
    ids: List[str] = []
    for ev in evidence:
        ev_src = getattr(ev, "source", None) if not isinstance(ev, dict) else ev.get("source")
        ev_s_raw = getattr(ev, "start_offset", None) if not isinstance(ev, dict) else ev.get("start_offset")
        ev_e_raw = getattr(ev, "end_offset", None) if not isinstance(ev, dict) else ev.get("end_offset")
        ev_id = getattr(ev, "evidence_id", None) if not isinstance(ev, dict) else ev.get("evidence_id")
        ev_s, _ = _coerce_int(ev_s_raw)
        ev_e, _ = _coerce_int(ev_e_raw)
        if ev_src != item_src or ev_s is None or ev_e is None:
            continue
        if int(item_s) < int(ev_e) and int(ev_s) < int(item_e):
            if ev_id:
                ids.append(str(ev_id))
    return bool(ids), sorted(set(ids)), {"supported": bool(ids), "invalid": False, "invalid_reason": None, "evidence_ids": sorted(set(ids))}


def dedupe_citations(citations: Sequence[Any]) -> List[Any]:
    seen = set()
    out = []
    for c in citations:
        src = getattr(c, "source", None) if not isinstance(c, dict) else c.get("source")
        cid = getattr(c, "chunk_id", None) if not isinstance(c, dict) else c.get("chunk_id")
        s_raw = getattr(c, "start_offset", None) if not isinstance(c, dict) else c.get("start_offset")
        e_raw = getattr(c, "end_offset", None) if not isinstance(c, dict) else c.get("end_offset")
        s, _ = _coerce_int(s_raw)
        e, _ = _coerce_int(e_raw)
        # preserve raw values in key when invalid so malformed duplicates don't collapse incorrectly
        key = (src, cid, s if s is not None else str(s_raw), e if e is not None else str(e_raw))
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def _dedupe_retrieved(retrieved: Sequence[Any]) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Deduplicate retrieved results by chunk_id, preserving first occurrence and original rank."""
    seen: set[str] = set()
    out: List[Any] = []
    duplicates: List[Dict[str, Any]] = []
    for idx, item in enumerate(retrieved, start=1):
        cid = getattr(item, "chunk_id", None) if not isinstance(item, dict) else item.get("chunk_id")
        cid_str = str(cid) if cid is not None else f"__missing__:{idx}"
        if cid_str in seen:
            duplicates.append({"chunk_id": cid, "original_rank": idx})
            continue
        seen.add(cid_str)
        out.append(item)
    return out, duplicates


def compute_retrieval_metrics_for_question(
    retrieved: Sequence[Any],
    evidence: Sequence[Any],
    k: int = 5,
    corpus_relevance: Optional[Dict[str, Any]] = None,
    question_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministic retrieval metrics for one answerable question.

    Retrieval policy (B1/B5): deduplicate by chunk_id, preserve first occurrence
    and original rank, then take top-K unique chunks. Precision@K keeps fixed
    denominator K per contract even if fewer than K unique chunks remain.
    nDCG requires corpus-level relevance judgments; unavailable if missing.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if not evidence:
        raise ValueError("at least one evidence unit is required")
    validate_evidence_units(evidence, context=f"retrieval:{question_id or 'unknown'}")

    raw_top = list(retrieved[:k])
    deduped, duplicate_entries = _dedupe_retrieved(raw_top)
    top = deduped[:k]
    required_ids = []
    for ev in evidence:
        eid = getattr(ev, "evidence_id", None) if not isinstance(ev, dict) else ev.get("evidence_id")
        if eid:
            required_ids.append(str(eid))

    rel_flags: List[int] = []
    covered: set[str] = set()
    evidence_overlaps: List[Dict[str, Any]] = []
    for rank, hit in enumerate(top, start=1):
        supported, ev_ids, _detail = _overlaps_any_evidence(hit, evidence)
        rel_flags.append(1 if supported else 0)
        covered.update(ev_ids)
        if ev_ids:
            evidence_overlaps.append({
                "rank": rank,
                "chunk_id": getattr(hit, "chunk_id", None) if not isinstance(hit, dict) else hit.get("chunk_id"),
                "evidence_ids": ev_ids,
            })
    # fixed denominator K per contract
    padded_flags = rel_flags + [0] * max(0, k - len(rel_flags))

    recall = len(covered) / len(required_ids) if required_ids else 0.0
    precision = sum(padded_flags) / k
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mrr = 0.0
    for i, f in enumerate(rel_flags, start=1):
        if f:
            mrr = 1.0 / i
            break
    hit_rate = 1.0 if any(rel_flags) else 0.0

    # nDCG: requires corpus-level relevance judgments.
    ndcg_value: Optional[float] = None
    ndcg_reason = None
    n_rel = None
    relevant_chunk_ids: List[str] = []
    if corpus_relevance is not None and question_id and question_id in corpus_relevance:
        info = corpus_relevance[question_id] or {}
        n_rel = int(info.get("n_rel", 0))
        relevant_chunk_ids = list(info.get("relevant_chunk_ids") or [])
        rel_set = set(str(x) for x in relevant_chunk_ids)
        dcg = 0.0
        seen_gain_chunks: set[str] = set()
        for i, hit in enumerate(top, start=1):
            cid = str(getattr(hit, "chunk_id", None) if not isinstance(hit, dict) else hit.get("chunk_id"))
            gain = 1.0 if cid in rel_set and cid not in seen_gain_chunks else 0.0
            if gain > 0:
                seen_gain_chunks.add(cid)
            dcg += gain / math.log2(i + 1)
        m = min(k, n_rel)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, m + 1))
        if n_rel == 0:
            ndcg_value = None
            ndcg_reason = "no_relevant_chunks_in_corpus"
        elif idcg > 0:
            ndcg_value = min(1.0, dcg / idcg)
        else:
            ndcg_value = None
            ndcg_reason = "ndcg_idcg_zero_unexpected"
    else:
        ndcg_reason = "unavailable_missing_corpus_manifest_relevance"

    return {
        "question_id": question_id,
        "k": k,
        METRIC_RECALL_AT_K.replace("@k", f"@{k}"): _round(recall),
        METRIC_PRECISION_AT_K.replace("@k", f"@{k}"): _round(precision),
        METRIC_F1_AT_K.replace("@k", f"@{k}"): _round(f1),
        METRIC_MRR_AT_K.replace("@k", f"@{k}"): _round(mrr),
        METRIC_NDCG_AT_K.replace("@k", f"@{k}"): _round(ndcg_value),
        METRIC_HIT_RATE_AT_K.replace("@k", f"@{k}"): _round(hit_rate),
        METRIC_EVIDENCE_COVERAGE: _round(recall),
        METRIC_RETRIEVED_CONTEXT_PRECISION.replace("@k", f"@{k}"): _round(precision),
        "retrieved_count": len(top),
        "retrieved_count_raw": len(raw_top),
        "retrieved_count_deduped": len(top),
        "duplicate_retrieved_chunks": duplicate_entries,
        "required_evidence_ids": required_ids,
        "covered_evidence_ids": sorted(covered),
        "missing_evidence_ids": sorted(set(required_ids) - covered),
        "relevant_flags": rel_flags,
        "evidence_overlaps": evidence_overlaps,
        "ndcg": {
            "value": _round(ndcg_value),
            "applicable": ndcg_value is not None,
            "reason": ndcg_reason,
            "n_rel": n_rel,
            "relevant_chunk_ids_count": len(relevant_chunk_ids),
        },
        "identity_notes": IDENTITY_NOTES,
    }



def compute_expanded_context_metrics(
    initial_chunk_ids: Sequence[str],
    expanded_chunk_ids: Sequence[str],
    manifest_chunks: Sequence[Any],
    evidence: Sequence[Any],
) -> Dict[str, Any]:
    """Measure evidence coverage added by context expansion, separately from Recall@K.

    Initial retrieval and expanded-only chunks are reported independently. The
    assembled-context metrics describe evidence coverage after expansion; they
    do not change or replace the canonical top-K retrieval metrics.
    """
    validate_evidence_units(evidence, context="expanded_context")
    by_id = {
        str(getattr(chunk, "chunk_id", None) if not isinstance(chunk, dict) else chunk.get("chunk_id")): chunk
        for chunk in manifest_chunks
    }

    def _coverage(ids: Sequence[str]) -> Dict[str, Any]:
        covered: set[str] = set()
        relevant_ids: set[str] = set()
        missing_manifest_ids: List[str] = []
        for raw_id in ids:
            cid = str(raw_id)
            chunk = by_id.get(cid)
            if chunk is None:
                missing_manifest_ids.append(cid)
                continue
            chunk_source = getattr(chunk, "source", None) if not isinstance(chunk, dict) else chunk.get("source")
            chunk_start = getattr(chunk, "start_offset", None) if not isinstance(chunk, dict) else chunk.get("start_offset")
            chunk_end = getattr(chunk, "end_offset", None) if not isinstance(chunk, dict) else chunk.get("end_offset")
            for ev in evidence:
                ed = _evidence_dict(ev)
                if (ed.get("source") == chunk_source and isinstance(chunk_start, int)
                        and isinstance(chunk_end, int) and isinstance(ed.get("start_offset"), int)
                        and isinstance(ed.get("end_offset"), int)
                        and ed["start_offset"] < chunk_end and chunk_start < ed["end_offset"]):
                    eid = ed.get("evidence_id")
                    if eid:
                        covered.add(str(eid))
                    relevant_ids.add(cid)
        required = sorted({str(_evidence_dict(ev).get("evidence_id")) for ev in evidence if _evidence_dict(ev).get("evidence_id")})
        return {
            "chunk_count": len(set(str(x) for x in ids)),
            "relevant_chunk_count": len(relevant_ids),
            "evidence_coverage": _round(len(covered) / len(required)) if required else None,
            "covered_evidence_ids": sorted(covered),
            "missing_evidence_ids": sorted(set(required) - covered),
            "missing_manifest_chunk_ids": sorted(set(missing_manifest_ids)),
        }

    initial = list(dict.fromkeys(str(x) for x in initial_chunk_ids))
    expanded_only = [str(x) for x in expanded_chunk_ids if str(x) not in set(initial)]
    assembled = list(dict.fromkeys([*initial, *expanded_only]))
    initial_result = _coverage(initial)
    expanded_result = _coverage(expanded_only)
    assembled_result = _coverage(assembled)
    initial_covered = set(initial_result["covered_evidence_ids"])
    assembled_covered = set(assembled_result["covered_evidence_ids"])
    return {
        "initial_retrieval": initial_result,
        "expanded_only": expanded_result,
        "assembled_context": assembled_result,
        "additional_evidence_ids_covered": sorted(assembled_covered - initial_covered),
        "additional_evidence_unit_count": len(assembled_covered - initial_covered),
        "definition": "Diagnostic expanded-context coverage; canonical Recall@K remains based only on initial top-K retrieval.",
    }

def compute_selected_citation_precision(citations: Sequence[Any], evidence: Sequence[Any]) -> Dict[str, Any]:
    deduped = dedupe_citations(citations)
    if not deduped:
        return MetricValue(value=None, applicable=False, reason="no_selected_citations", numerator=0, denominator=0).to_dict()
    validate_evidence_units(evidence, context="selected_citation_precision")
    supported = 0
    invalid = 0
    details = []
    for c in deduped:
        ok, ev_ids, detail = _overlaps_any_evidence(c, evidence)
        if detail.get("invalid"):
            invalid += 1
        if ok:
            supported += 1
        details.append({
            "chunk_id": getattr(c, "chunk_id", None) if not isinstance(c, dict) else c.get("chunk_id"),
            "supported": ok,
            "evidence_ids": ev_ids,
            "invalid": bool(detail.get("invalid")),
            "invalid_reason": detail.get("invalid_reason"),
        })
    return {
        **MetricValue(value=supported / len(deduped), applicable=True, numerator=supported, denominator=len(deduped)).to_dict(),
        "deduped_citation_count": len(deduped),
        "raw_citation_count": len(citations),
        "supported_count": supported,
        "invalid_citation_count": invalid,
        "details": details,
    }


def compute_citation_recall(citations: Sequence[Any], evidence: Sequence[Any]) -> Dict[str, Any]:
    validate_evidence_units(evidence, context="citation_recall")
    deduped = dedupe_citations(citations)
    required_ids = []
    for ev in evidence:
        eid = getattr(ev, "evidence_id", None) if not isinstance(ev, dict) else ev.get("evidence_id")
        if eid:
            required_ids.append(str(eid))
    if not required_ids:
        return MetricValue(value=None, applicable=False, reason="no_required_evidence", numerator=0, denominator=0).to_dict()
    covered: set[str] = set()
    invalid = 0
    for c in deduped:
        _, ev_ids, detail = _overlaps_any_evidence(c, evidence)
        if detail.get("invalid"):
            invalid += 1
        covered.update(ev_ids)
    return {
        **MetricValue(value=len(covered) / len(required_ids), applicable=True, numerator=len(covered), denominator=len(required_ids)).to_dict(),
        "covered_evidence_ids": sorted(covered),
        "required_evidence_ids": required_ids,
        "invalid_citation_count": invalid,
    }


def compute_extractive_statement_support(statements: Sequence[Any], evidence: Sequence[Any]) -> Dict[str, Any]:
    if not statements:
        return MetricValue(value=None, applicable=False, reason="no_statements", numerator=0, denominator=0).to_dict()
    validate_evidence_units(evidence, context="extractive_statement_support")
    supported = 0
    invalid = 0
    details = []
    for s in statements:
        ok, ev_ids, detail = _overlaps_any_evidence(s, evidence)
        if detail.get("invalid"):
            invalid += 1
        if ok:
            supported += 1
        details.append({"supported": ok, "evidence_ids": ev_ids, "invalid": bool(detail.get("invalid")), "invalid_reason": detail.get("invalid_reason")})
    return {
        **MetricValue(value=supported / len(statements), applicable=True, numerator=supported, denominator=len(statements)).to_dict(),
        "statement_count": len(statements),
        "supported_count": supported,
        "invalid_statement_count": invalid,
        "details": details,
    }


def aggregate_macro(rows: Sequence[Dict[str, Any]], metric_key: str) -> Dict[str, Any]:
    vals = []
    non_applicable = 0
    for r in rows:
        v = r.get(metric_key)
        if isinstance(v, dict):
            if v.get("applicable") is False:
                non_applicable += 1
                continue
            v = v.get("value")
        if v is None:
            non_applicable += 1
            continue
        vals.append(float(v))
    if not vals:
        out = MetricValue(value=None, applicable=False, reason="no_applicable_values", denominator=0).to_dict()
        out.update({"applicable_count": 0, "non_applicable_count": non_applicable})
        return out
    out = MetricValue(value=sum(vals) / len(vals), applicable=True, numerator=sum(vals), denominator=len(vals)).to_dict()
    out.update({"applicable_count": len(vals), "non_applicable_count": non_applicable})
    return out


def _percentile_linear(sorted_vals: Sequence[float], p: float) -> float:
    """Linear interpolation percentile. idx=(n-1)*p; p in [0,1]."""
    if not sorted_vals:
        raise ValueError("empty values")
    if p <= 0:
        return float(sorted_vals[0])
    if p >= 1:
        return float(sorted_vals[-1])
    idx = (len(sorted_vals) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = idx - lo
    return float(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac)


def aggregate_latency(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    vals: List[float] = []
    missing_or_failed = 0
    for r in rows:
        v = r.get("total_ms")
        failed = (r.get("status") == "error" or bool(r.get("failed")))
        if failed or v is None:
            missing_or_failed += 1
            continue
        try:
            vals.append(float(v))
        except Exception:
            missing_or_failed += 1
    vals_sorted = sorted(vals)
    out: Dict[str, Any] = {
        "successful_observations": len(vals_sorted),
        "failed_or_missing_observations": missing_or_failed,
        "percentile_convention": "linear_interpolation_(n-1)*p_sorted_ascending",
    }
    if not vals_sorted:
        out.update({"mean_ms": None, "p50_ms": None, "p95_ms": None})
        return out
    out.update({
        "mean_ms": round(sum(vals_sorted) / len(vals_sorted), 4),
        "p50_ms": round(_percentile_linear(vals_sorted, 0.5), 4),
        "p95_ms": round(_percentile_linear(vals_sorted, 0.95), 4),
    })
    return out


def compute_deterministic_metrics(
    *,
    question_rows: Sequence[Dict[str, Any]],
    k: int = 5,
) -> Dict[str, Any]:
    """Aggregate deterministic metrics over per-question rows.

    Each row should contain precomputed per-question metrics or raw fields needed
    by the runner. This function is pure/side-effect free.
    """
    answerable = [r for r in question_rows if r.get("suite") == "A" or r.get("answerable") is True]
    unanswerable = [r for r in question_rows if r.get("suite") == "B" or r.get("answerable") is False]
    successful_answerable = [r for r in answerable if not (r.get("status") == "error" or bool(r.get("failed")))]
    failed_answerable = [r for r in answerable if (r.get("status") == "error" or bool(r.get("failed")))]
    successful_unanswerable = [r for r in unanswerable if not (r.get("status") == "error" or bool(r.get("failed")))]
    failed_unanswerable = [r for r in unanswerable if (r.get("status") == "error" or bool(r.get("failed")))]

    def _m(rows, key):
        return aggregate_macro(rows, key)

    krec = f"recall@{k}"; kprec = f"precision@{k}"; kf1 = f"f1@{k}"; kmrr = f"mrr@{k}"; kndcg = f"ndcg@{k}"; khit = f"hit_rate@{k}"; krcp = f"retrieved_context_precision@{k}"

    # False abstention rate on successful Suite A answerable only
    fa_num = sum(1 for r in successful_answerable if bool(r.get("abstained")))
    fa_den = len(successful_answerable)
    false_abstention = MetricValue(
        value=(fa_num / fa_den) if fa_den else None,
        applicable=fa_den > 0,
        reason=None if fa_den else "no_successful_answerable_questions",
        numerator=fa_num,
        denominator=fa_den,
    ).to_dict()
    false_abstention.update({
        "answerable_question_count": len(answerable),
        "successful_answerable_count": len(successful_answerable),
        "failed_answerable_count": len(failed_answerable),
        "false_abstention_numerator": fa_num,
        "false_abstention_denominator": fa_den,
        "false_abstention_rate": false_abstention.get("value"),
        "failed_question_ids_excluded": [r.get("question_id") for r in failed_answerable],
    })

    # Abstention accuracy on successful Suite B unanswerable only; failures are never successful abstentions
    aa_num = sum(1 for r in successful_unanswerable if bool(r.get("abstained")) or r.get("status") == "abstained")
    aa_den = len(successful_unanswerable)
    abstention_accuracy = MetricValue(
        value=(aa_num / aa_den) if aa_den else None,
        applicable=aa_den > 0,
        reason=None if aa_den else "no_successful_unanswerable_questions",
        numerator=aa_num,
        denominator=aa_den,
    ).to_dict()
    abstention_accuracy.update({
        "unanswerable_question_count": len(unanswerable),
        "successful_unanswerable_count": len(successful_unanswerable),
        "failed_unanswerable_count": len(failed_unanswerable),
        "failed_question_ids_excluded": [r.get("question_id") for r in failed_unanswerable],
    })

    # Failure rate over all rows in this run scope
    fail_num = sum(1 for r in question_rows if r.get("status") == "error" or bool(r.get("failed")))
    fail_den = len(question_rows)
    failure_rate = MetricValue(value=(fail_num / fail_den) if fail_den else None, applicable=fail_den > 0, reason=None if fail_den else "no_questions", numerator=fail_num, denominator=fail_den).to_dict()
    failure_rate.update({"failed_question_ids": [r.get("question_id") for r in question_rows if (r.get("status") == "error" or bool(r.get("failed")))]})

    return {
        "k": k,
        "counts": {
            "total": len(question_rows),
            "answerable": len(answerable),
            "successful_answerable": len(successful_answerable),
            "failed_answerable": len(failed_answerable),
            "unanswerable": len(unanswerable),
            "successful_unanswerable": len(successful_unanswerable),
            "failed_unanswerable": len(failed_unanswerable),
        },
        "latency": aggregate_latency(question_rows),
        "retrieval": {
            krec: _m(successful_answerable, krec),
            kprec: _m(successful_answerable, kprec),
            kf1: _m(successful_answerable, kf1),
            kmrr: _m(successful_answerable, kmrr),
            kndcg: _m(successful_answerable, kndcg),
            khit: _m(successful_answerable, khit),
            METRIC_EVIDENCE_COVERAGE: _m(successful_answerable, METRIC_EVIDENCE_COVERAGE),
            krcp: _m(successful_answerable, krcp),
            "identity_note": IDENTITY_NOTES["evidence_coverage_recall_at_k"],
            "denominator_policy": "successful_applicable_answerable_only",
        },
        "grounding": {
            METRIC_SELECTED_CITATION_PRECISION: _m(successful_answerable, METRIC_SELECTED_CITATION_PRECISION),
            METRIC_CITATION_RECALL: _m(successful_answerable, METRIC_CITATION_RECALL),
            METRIC_EXTRACTIVE_STATEMENT_SUPPORT: _m(successful_answerable, METRIC_EXTRACTIVE_STATEMENT_SUPPORT),
            "citation_alias_note": IDENTITY_NOTES["citation_precision_support_rate"],
            "denominator_policy": "successful_applicable_answerable_only",
        },
        "abstention": {
            METRIC_FALSE_ABSTENTION_RATE: false_abstention,
            METRIC_ABSTENTION_ACCURACY: abstention_accuracy,
            "denominator_policy": "successful_questions_only_failures_reported_separately",
        },
        "reliability": {
            METRIC_FAILURE_RATE: failure_rate,
        },
    }
