import json
from src.rag_core.retrieval_types import RetrievedChunk
from src.rag_app.service import RAGService
from src.rag_app.config import AppConfig
from src.rag_core.document import extract_source_document


def _make_chunk(doc, by_id, cid, rank, score=0.9):
    x = by_id[cid]
    text = doc.text[x['start_offset']:x['end_offset']]
    return RetrievedChunk(rank=rank, chunk_id=cid, text=text, source=x.get('source','data/satcom-ngp.pdf'),
                          start_offset=x['start_offset'], end_offset=x['end_offset'], start_page=x.get('start_page'),
                          end_page=x.get('end_page'), article=x.get('article'), section=x.get('section'),
                          heading=x.get('heading'), distance=None,
                          metadata={'section':x.get('section'),'start_page':x.get('start_page'),'end_page':x.get('end_page'),
                                    'start_offset':x.get('start_offset'),'end_offset':x.get('end_offset'),'rrf_score':score})


def test_manifest_fallback_expands_parent_intro_to_children_when_graph_missing(tmp_path):
    cfg = AppConfig.from_env()
    svc = RAGService.__new__(RAGService)
    svc.config = cfg
    svc._relationship_graph = None
    svc._relationship_adjacency = None
    # point to non-existent graph so loader fails; provide manifest as sibling in tmp for cwd-independent CI
    manifest_src = json.load(open('data/SatcomNgpClauseRefExpV1_corpus_manifest.json', encoding='utf-8'))
    manifest_path = tmp_path / 'SatcomNgpClauseRefExpV1_corpus_manifest.json'
    manifest_path.write_text(json.dumps(manifest_src), encoding='utf-8')
    svc.config = cfg.__class__(**{**cfg.__dict__, 'relationship_graph_path': str(tmp_path / 'SatcomNgpClauseRefExpV1_relationships.json'), 'enable_context_expansion': True})

    doc = extract_source_document(cfg.pdf_path)
    manifest = manifest_src
    by_id = {x['chunk_id']: x for x in manifest['chunks']}

    class FakeWeaviate:
        def fetch_by_chunk_ids(self, chunk_ids):
            return [_make_chunk(doc, by_id, cid, 99, 0.0) for cid in chunk_ids if cid in by_id]

    svc._weaviate_retriever = FakeWeaviate()

    parent_id = 'satcom-ngp::ARTICLE-3::3.4::off11661'
    parent = _make_chunk(doc, by_id, parent_id, 1, 0.95)
    expanded, dbg = svc._expand_weaviate_hits('What authorisations or licenses are required to establish an Indian Satellite System?', [parent], 5)

    ids = [e.chunk_id for e in expanded]
    assert 'satcom-ngp::ARTICLE-3::3.4.1::off11800' in ids
    assert 'satcom-ngp::ARTICLE-3::3.4.2::off12338' in ids
    assert 'satcom-ngp::ARTICLE-3::3.4.3::off12565' in ids
    assert dbg.get('graph_missing') is True or dbg.get('enabled') is True
