"""Read-only Weaviate collection export + integrity audit (NO MUTATIONS).

Usage (PowerShell example):
  $env:WEAVIATE_URL="..."; $env:WEAVIATE_API_KEY="..."; $env:WEAVIATE_COLLECTION="SatcomNgpClauseRefExpV1"
  python scripts/weaviate_readonly_audit.py --out data/observability/weaviate_audit

Safety:
- Read-only: uses collection.iterator()/query.fetch_objects only. No create/update/delete/reindex.
- Does not print credentials.
- Writes local artifacts to --out (keep out of git).
"""
from __future__ import annotations
import argparse, csv, json, os, hashlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

def _load_dotenv_if_present() -> None:
    # Load .env for local inspection only; never print values.
    env_path = ROOT / '.env'
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv(env_path, override=False)
        return
    except Exception:
        pass
    try:
        for line in env_path.read_text(encoding='utf-8').splitlines():
            line=line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k,v=line.split('=',1)
            k=k.strip(); v=v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k]=v
    except Exception:
        return

def _env(name: str) -> str:
    return (os.getenv(name) or os.getenv(f"RAG_{name}") or "").strip()

def connect():
    import weaviate
    from weaviate.classes.init import Auth, AdditionalConfig, Timeout
    url = _env('WEAVIATE_URL'); key = _env('WEAVIATE_API_KEY')
    if not url or not key:
        raise SystemExit('Missing WEAVIATE_URL/WEAVIATE_API_KEY (or RAG_ prefixed). No credentials printed.')
    return weaviate.connect_to_weaviate_cloud(
        cluster_url=url,
        auth_credentials=Auth.api_key(key),
        additional_config=AdditionalConfig(timeout=Timeout(init=30, query=60, insert=60)),
        skip_init_checks=False,
    )

def sha256(t:str)->str: return hashlib.sha256(t.encode('utf-8')).hexdigest()

def fetch_all(client, collection_name: str) -> list[dict[str,Any]]:
    col = client.collections.get(collection_name)
    rows=[]
    # iterator is read-only paginated
    for obj in col.iterator(include_vector=False):
        props = dict(obj.properties or {})
        rows.append({
            'uuid': str(obj.uuid),
            'collection': collection_name,
            'properties': props,
        })
    return rows

def main():
    _load_dotenv_if_present()
    ap=argparse.ArgumentParser()
    ap.add_argument('--collection', default=_env('WEAVIATE_COLLECTION') or 'SatcomNgpClauseRefExpV1')
    ap.add_argument('--manifest', default='data/SatcomNgpClauseRefExpV1_corpus_manifest.json')
    ap.add_argument('--out', default='data/observability/weaviate_audit')
    args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True, exist_ok=True)

    client=connect()
    try:
        meta = client.collections.get(args.collection).config.get()
        schema = {
            'name': meta.name,
            'description': getattr(meta,'description',None),
            'vectorizer': str(getattr(meta,'vectorizer',None)),
            'properties': [
                {'name': p.name, 'data_type': str(p.data_type), 'tokenization': str(getattr(p,'tokenization',None)),
                 'index_filterable': getattr(p,'index_filterable',None), 'index_searchable': getattr(p,'index_searchable',None)}
                for p in (meta.properties or [])
            ],
        }
        (out/'schema.json').write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding='utf-8')
        rows = fetch_all(client, args.collection)
    finally:
        client.close()

    (out/'objects_full.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
    # CSV summary (no full text)
    with (out/'objects_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=['uuid','chunk_id','section','start_page','end_page','start_offset','end_offset','text_len','text_sha256'])
        w.writeheader()
        for r in rows:
            p=r['properties']; t=p.get('text') or ''
            w.writerow({'uuid':r['uuid'],'chunk_id':p.get('chunk_id'),'section':p.get('section'),'start_page':p.get('start_page'),'end_page':p.get('end_page'),'start_offset':p.get('start_offset'),'end_offset':p.get('end_offset'),'text_len':len(t),'text_sha256':sha256(t)})

    manifest=json.loads((ROOT/args.manifest).read_text(encoding='utf-8'))
    mchunks=manifest.get('chunks',[])
    by_id_manifest={c['chunk_id']:c for c in mchunks}
    by_id_weav={ (r['properties'].get('chunk_id')): r for r in rows }
    report={
        'collection': args.collection,
        'weaviate_object_count': len(rows),
        'manifest_chunk_count': len(mchunks),
        'missing_in_weaviate': [cid for cid in by_id_manifest if cid not in by_id_weav],
        'unexpected_in_weaviate': [cid for cid in by_id_weav if cid and cid not in by_id_manifest],
        'duplicate_chunk_ids_in_weaviate': [cid for cid in by_id_weav if cid and sum(1 for r in rows if r['properties'].get('chunk_id')==cid)>1],
        'text_mismatches': [],
        'metadata_mismatches': [],
    }
    for cid, mc in by_id_manifest.items():
        wr=by_id_weav.get(cid)
        if not wr: continue
        wp=wr['properties']
        wt=(wp.get('text') or '')
        mt=(mc.get('text') or '')
        if wt != mt:
            report['text_mismatches'].append({'chunk_id':cid,'manifest_len':len(mt),'weaviate_len':len(wt),'manifest_sha256':sha256(mt),'weaviate_sha256':sha256(wt)})
        mm={}
        for k in ['section','start_page','end_page','start_offset','end_offset','article','heading','source']:
            mv=mc.get(k); wv=wp.get(k)
            if mv!=wv and not (mv is None and wv in (None,'')):
                mm[k]={'manifest':mv,'weaviate':wv}
        if mm:
            report['metadata_mismatches'].append({'chunk_id':cid,'diffs':mm})
    (out/'comparison_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k:(len(v) if isinstance(v,list) else v) for k,v in report.items()}, indent=2))

if __name__=='__main__':
    main()
