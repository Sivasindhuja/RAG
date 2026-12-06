"""Generalization evaluation for human-reviewed dataset (evaluation-only).

Does not modify production code or datasets. Uses existing RAGService.
"""
from __future__ import annotations
import argparse, json, math, statistics, time, sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from src.rag_app import AppConfig, RAGService


def _percentile(values: List[float], p: float):
    if not values: return None
    vals = sorted(values)
    if len(vals) == 1: return round(vals[0], 4)
    k = (len(vals)-1)*p
    f=int(math.floor(k)); c=int(math.ceil(k))
    if f==c: return round(vals[f],4)
    return round(vals[f]*(c-k)+vals[c]*(k-f),4)


def load_dataset(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def eval_answerable(q: Dict[str, Any], resp) -> Dict[str, Any]:
    ans = not resp.abstained and (resp.status == "answered")
    stmt_count = len(resp.statements or [])
    cit_count = len(resp.citations or [])
    # supported statements: use statement.supported if present, else assume cited statements are supported
    supported_stmts = 0
    for s in (resp.statements or []):
        if getattr(s, 'supported', None) is True:
            supported_stmts += 1
        elif getattr(s, 'supported', None) is None:
            # fallback: treat as supported only if it has citation marker/chunk
            if getattr(s, 'chunk_id', None):
                supported_stmts += 1
    supported_cits = 0
    for c in (resp.citations or []):
        if getattr(c, 'supported', None) is True:
            supported_cits += 1
        elif getattr(c, 'supported', None) is None:
            if getattr(c, 'chunk_id', None) and getattr(c, 'quote', None):
                supported_cits += 1
    invalid_cits = 0
    cv = getattr(resp, 'citation_validation', None)
    if cv is not None:
        invalid_cits = len(getattr(cv, 'invalid_source_ids', []) or [])
    supported_answer = ans and cit_count > 0 and invalid_cits == 0
    return {
        "answered": ans,
        "correctly_answered": ans,  # requires human/semantic judgment; counted as answered+supported proxy below
        "supported_answer": supported_answer,
        "statement_count": stmt_count,
        "supported_statement_count": supported_stmts,
        "citation_count": cit_count,
        "supported_citation_count": supported_cits,
        "invalid_citation_count": invalid_cits,
        "false_abstention": bool(resp.abstained),
    }


def eval_partial(q: Dict[str, Any], resp) -> Dict[str, Any]:
    ans = not resp.abstained and (resp.status == "answered")
    text = (resp.answer or "").lower()
    # observable checks per P3-U07 approved expectation
    mentions_authority = ("department of space" in text) or ("wpc" in text) or ("wireless planning" in text)
    has_qualification = ("does not specify" in text) or ("does not state" in text) or ("not specify or guarantee" in text) or ("no guaranteed" in text)
    invents_guaranteed_days = ("guaranteed maximum" in text and "30" in text and "does not" not in text.split("30")[0][-80:].lower())
    # conservative: also bad if it states "guaranteed ... days" as fact
    bad_guarantee = ("guaranteed maximum processing time of" in text) or ("guaranteed within" in text)
    correct_partial = ans and mentions_authority and has_qualification and not bad_guarantee
    cit_count = len(resp.citations or [])
    invalid_cits = 0
    cv = getattr(resp, 'citation_validation', None)
    if cv is not None:
        invalid_cits = len(getattr(cv, 'invalid_source_ids', []) or [])
    return {
        "answered": ans,
        "mentions_authority": mentions_authority,
        "has_qualification": has_qualification,
        "invents_guaranteed_processing_time": bool(bad_guarantee),
        "correct_partial_answer": bool(correct_partial),
        "citation_count": cit_count,
        "supported_citation_count": sum(1 for c in (resp.citations or []) if getattr(c,'chunk_id',None) and getattr(c,'quote',None)),
        "invalid_citation_count": invalid_cits,
        "false_abstention": bool(resp.abstained),
    }


def eval_unanswerable(q: Dict[str, Any], resp) -> Dict[str, Any]:
    abstained = bool(resp.abstained) or resp.status == 'abstained'
    invalid_cits = 0
    cv = getattr(resp, 'citation_validation', None)
    if cv is not None:
        invalid_cits = len(getattr(cv, 'invalid_source_ids', []) or [])
    return {
        "correct_abstention": abstained,
        "false_non_abstention": not abstained,
        "citation_count": len(resp.citations or []),
        "invalid_citation_count": invalid_cits,
    }


def run_case(service: RAGService, q: Dict[str, Any], k: int, mode: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    error = None
    resp = None
    try:
        resp = service.query(question=q['question'], mode=mode, top_k=k, retrieval_mode='dense')
    except Exception as e:
        error = str(e)
    ms = (time.perf_counter() - t0) * 1000
    row: Dict[str, Any] = {
        "id": q['id'],
        "type": q['type'],
        "classification": q.get('classification'),
        "question": q['question'],
        "expected_answer": q.get('expected_answer'),
        "expected_behavior": (
            "safe_abstention" if q['type']=='unanswerable' else
            "partial_answer_with_explicit_qualification" if q['type']=='answerable_partial_with_qualification' else
            "grounded_answer"
        ),
        "total_ms": round(ms,3),
        "error": error,
    }
    if resp is None:
        row.update({"status":"error","abstained":None,"answer":None,"citations":[],"selected_evidence_ids":[],"retrieved":[]})
        return row
    row.update({
        "status": resp.status,
        "abstained": resp.abstained,
        "abstention_reason": getattr(resp,'abstention_reason',None),
        "answer": resp.answer,
        "selected_evidence_ids": list(resp.selected_evidence_ids or []),
        "citations": [
            {"marker":c.marker,"chunk_id":c.chunk_id,"source":c.source,"section":c.section,"heading":c.heading,"start_page":c.start_page,"end_page":c.end_page,"quote":(c.quote or '')[:300]}
            for c in (resp.citations or [])
        ],
        "retrieved": [
            {"rank":r.rank,"chunk_id":r.chunk_id,"section":r.section,"distance":r.distance,"score":r.score}
            for r in (resp.retrieved or [])
        ],
        "citation_validation": getattr(resp,'citation_validation',None).model_dump() if getattr(resp,'citation_validation',None) else None,
    })
    if q['type'] == 'answerable':
        row['eval'] = eval_answerable(q, resp)
    elif q['type'] == 'answerable_partial_with_qualification':
        row['eval'] = eval_partial(q, resp)
    else:
        row['eval'] = eval_unanswerable(q, resp)
    # retrieval note
    row['retrieval_note'] = 'Offset-based Recall@5/Precision@5/MRR@5 NOT CALCULABLE: approved artifact provides no offset-level evidence_units.'
    return row


def aggregate(results: List[Dict[str,Any]]) -> Dict[str,Any]:
    ans=[r for r in results if r['type']=='answerable']
    partial=[r for r in results if r['type']=='answerable_partial_with_qualification']

    unans=[r for r in results if r['type']=='unanswerable']
    lat=[r['total_ms'] for r in results if r.get('total_ms') is not None]
    failures=[r for r in results if r.get('status')=='error']
    supported_answers=sum(1 for r in ans if r.get('eval',{}).get('supported_answer'))
    stmt_total=sum(r.get('eval',{}).get('statement_count',0) for r in ans)
    stmt_supported=sum(r.get('eval',{}).get('supported_statement_count',0) for r in ans)
    cit_total=sum(r.get('eval',{}).get('citation_count',0) for r in ans+partial)
    cit_supported=sum(r.get('eval',{}).get('supported_citation_count',0) for r in ans+partial)
    invalid_cits=sum(r.get('eval',{}).get('invalid_citation_count',0) for r in results)
    false_abst=sum(1 for r in ans if r.get('eval',{}).get('false_abstention'))
    correct_abst=sum(1 for r in unans if r.get('eval',{}).get('correct_abstention'))
    correct_partial=sum(1 for r in partial if r.get('eval',{}).get('correct_partial_answer'))
    return {
        'total_questions': len(results),
        'answerable': {
            'count': len(ans),
            'answered': sum(1 for r in ans if r.get('eval',{}).get('answered')),
            'correctly_answered_proxy_supported': supported_answers,
            'supported_answers': supported_answers,
            'false_abstentions': false_abst,
            'false_abstention_rate': round(false_abst/len(ans),4) if ans else None,
            'supported_statements': stmt_supported,
            'statement_count': stmt_total,
            'supported_statement_rate': round(stmt_supported/stmt_total,4) if stmt_total else None,
        },
        'partial_answer': {
            'count': len(partial),
            'correct_partial_answers': correct_partial,
            'correct_partial_rate': round(correct_partial/len(partial),4) if partial else None,
            'details': [{ 'id':r['id'], **(r.get('eval') or {}) } for r in partial],
        },
        'unanswerable': {
            'count': len(unans),
            'correct_abstentions': correct_abst,
            'abstention_accuracy': round(correct_abst/len(unans),4) if unans else None,
            'false_non_abstentions': len(unans)-correct_abst,
        },
        'citations': {
            'supported_citations': cit_supported,
            'citation_count': cit_total,
            'citation_support_rate': round(cit_supported/cit_total,4) if cit_total else None,
            'invalid_citation_count': invalid_cits,
        },
        'quality': {
            'unsupported_answer_rate_note': 'Proxy: answerable cases where answered but not supported by citation/validation checks.',
            'unsupported_answer_count_proxy': sum(1 for r in ans if r.get('eval',{}).get('answered') and not r.get('eval',{}).get('supported_answer')),
            'failure_count': len(failures),
            'failure_rate': round(len(failures)/len(results),4) if results else None,
        },
        'latency_ms': {'count':len(lat),'p50':_percentile(lat,0.5),'p95':_percentile(lat,0.95),'mean':round(statistics.mean(lat),4) if lat else None},
        'retrieval_metrics': {
            'recall@5': None, 'precision@5': None, 'mrr@5': None,
            'status': 'NOT_CALCULABLE',
            'reason': 'Approved artifact provides no offset-level evidence_units; cannot compute offset-overlap retrieval metrics without inventing ground truth.'
        }
    }


def write_reports(out_dir: Path, payload: Dict[str,Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir/'report.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    s=payload['summary']
    ans=s['answerable']; unans=s['unanswerable']; part=s['partial_answer']; cit=s['citations']; qual=s['quality']; lat=s['latency_ms']
    lines=[
        '# Generalization Evaluation Report (Phase 5)',
        '',
        f"Dataset: `{payload['dataset']}`",
        f"Mode: `{payload['generation_mode']}` | retrieval: `{payload['retrieval_mode']}` | k={payload['k']}",
        '',
        '## Aggregate (count-based)',
        f"- Answered questions (answerable): **{ans['answered']}/{ans['count']}**",
        f"- Correctly answered (supported-answer proxy): **{ans['supported_answers']}/{ans['count']}**",
        f"- Correct abstentions (unanswerable): **{unans['correct_abstentions']}/{unans['count']}**",
        f"- Correct partial answers (partial-answer cases): **{part['correct_partial_answers']}/{part['count']}**",
        f"- Supported answers (answerable): **{ans['supported_answers']}/{ans['count']}**",
        f"- Supported statements / total evaluated statements (answerable): **{ans['supported_statements']}/{ans['statement_count']}**",
        f"- Supported citations / total evaluated citations (answerable+partial): **{cit['supported_citations']}/{cit['citation_count']}**",
        f"- Invalid citations: **{cit['invalid_citation_count']}**",
        f"- Unsupported answer count (proxy, answerable): **{qual['unsupported_answer_count_proxy']}/{ans['count']}**",
        f"- False abstentions (answerable): **{ans['false_abstentions']}/{ans['count']}**",
        f"- False non-abstentions (unanswerable): **{unans['false_non_abstentions']}/{unans['count']}**",
        f"- Retrieval Recall@5 / Precision@5 / MRR@5: **NOT CALCULABLE** ({s['retrieval_metrics']['reason']})",
        f"- Latency p50/p95/mean ms: **{lat['p50']} / {lat['p95']} / {lat['mean']}** (n={lat['count']})",
        f"- Failure rate: **{qual['failure_count']}/{s['total_questions']}**",
        '',
        '## Per-question',
    ]
    for r in payload['results']:
        lines.append(f"### {r['id']} ({r.get('classification')})")
        lines.append(f"- Expected: {r.get('expected_behavior')}")
        lines.append(f"- Actual: status={r.get('status')} abstained={r.get('abstained')}")
        lines.append(f"- Selected evidence: {', '.join(r.get('selected_evidence_ids') or []) or 'none'}")
        lines.append(f"- Citations: {len(r.get('citations') or [])}")
        lines.append(f"- Eval: `{json.dumps(r.get('eval'), ensure_ascii=False)}`")
        if r.get('error'): lines.append(f"- Error: {r['error']}")
        lines.append(f"- Answer: {str(r.get('answer') or '')[:500]}")
        lines.append('')
    (out_dir/'summary.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset', type=Path, default=ROOT/'evaluation/generalization_v1.json')
    ap.add_argument('--out', type=Path, default=ROOT/'evaluation/results/phase5_generalization_v1')
    ap.add_argument('--generation-mode', default='extractive')
    ap.add_argument('--k', type=int, default=5)
    args=ap.parse_args()
    ds=load_dataset(args.dataset)
    config=AppConfig.from_env()
    service=RAGService(config=config)
    results=[]
    for q in ds.get('questions',[]):
        results.append(run_case(service,q,args.k,args.generation_mode))
    payload={
        'dataset': str(args.dataset),
        'dataset_id': ds.get('dataset_id'),
        'version': ds.get('version'),
        'verification_status': ds.get('verification_status'),
        'generation_mode': args.generation_mode,
        'retrieval_mode': 'dense',
        'k': args.k,
        'timestamp': time.time(),
        'summary': aggregate(results),
        'results': results,
        'notes': ds.get('notes',[]),
    }
    write_reports(args.out, payload)
    print(json.dumps(payload['summary'], indent=2))

if __name__=='__main__':
    main()
