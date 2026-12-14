import os, json
from pathlib import Path

import pytest


def _load_env():
    env_path = Path('.env')
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding='utf-8').splitlines():
        line=line.strip()
        if not line or line.startswith('#') or '=' not in line: continue
        k,v=line.split('=',1); k=k.strip(); v=v.strip().strip('"').strip("'")
        if k and k not in os.environ: os.environ[k]=v


def _require_weaviate_env():
    _load_env()
    if not (os.getenv('WEAVIATE_URL') and os.getenv('WEAVIATE_API_KEY')):
        pytest.skip('Live Weaviate credentials not configured (set WEAVIATE_URL/WEAVIATE_API_KEY or .env).')


def _run(question):
    _require_weaviate_env()
    from src.rag_app.config import AppConfig
    from src.rag_app.service import RAGService
    config=AppConfig.from_env()
    svc=RAGService(config)
    res=svc.weaviate_retriever.retrieve(question, k=5, search_mode='dense', alpha=0.5)
    hits=res.hits
    expanded,_=svc._expand_weaviate_hits(question,hits,5)
    context=list(hits)
    seen={h.chunk_id for h in context}
    for h in expanded:
        if h.chunk_id not in seen:
            seen.add(h.chunk_id); context.append(h)
    grounded=svc.pipeline.answer_from_hits(question,context)
    svc.weaviate_retriever.close()
    return grounded

def test_q04_list_intro_keeps_all_items():
    g=_run("What are the broad classifications of INSAT user sectors?")
    ids=[s.chunk_id for s in g.statements]
    assert 'satcom-ngp::ARTICLE-2::2.4.1::off4734' in ids
    text=' '.join(s.text for s in g.statements if '2.4.1' in s.chunk_id)
    for item in ['(a)', '(b)', '(c)', '(d)', 'Telecommunications', 'Broadcasting', 'Education and developmental communications', 'Security Communications']:
        assert item in text

def test_q10_selects_3_6_8_conflict_procedure():
    g=_run("What is the procedure when multiple applicants request the same orbit-spectrum in new or unplanned bands?")
    ids=[s.chunk_id for s in g.statements]
    assert any('3.6.8' in i for i in ids), ids
    text=' '.join(s.text for s in g.statements if '3.6.8' in s.chunk_id).lower()
    assert 'first come first served' in text
    assert 'government owned system shall have' in text or 'priority' in text
    assert 'discussions with the applicants' in text
    assert 'advanced publication of' in text or 'api' in text

def test_q12_prefers_4_2_over_3_2_definition():
    g=_run("How are international satellite communication services defined?")
    ids=[s.chunk_id for s in g.statements]
    assert any('4.2' in i for i in ids), ids
    # 4.2 should be the primary selected evidence
    assert '4.2' in ids[0]
    # complete relevant 4.2 content should be present (part_0 key elements + part_1)
    text=' '.join(s.text for s in g.statements if '4.2' in s.chunk_id).lower()
    assert 'international inter-governmental systems shall continue' in text
    assert 'private sector off-shoots' in text
    assert 'value added services' in text or 'programme exchange' in text
    assert any('part_1' in i for i in ids if '4.2' in i), ids

def test_q08_expansion_still_provides_3_4_children():
    g=_run("What authorisations or licenses are required to establish an Indian Satellite System?")
    ids=[s.chunk_id for s in g.statements]
    for sec in ['3.4.1','3.4.2','3.4.3']:
        assert any(sec in i for i in ids), (sec, ids)

def test_q13_expansion_still_provides_4_3_children():
    g=_run("What are the categories of domestic satellite communication services?")
    ids=[s.chunk_id for s in g.statements]
    for sec in ['4.3.1','4.3.2','4.3.3','4.3.4']:
        assert any(sec in i for i in ids), (sec, ids)
