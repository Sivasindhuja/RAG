import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.benchmark.corpus import (
    ChunkManifestEntry,
    CorpusManifest,
    compute_manifest_hash,
    corpus_relevance_from_manifest,
    export_chroma_chunk_manifest,
    export_weaviate_chunk_manifest,
    verify_manifest,
    write_manifest,
    load_manifest,
)
from evaluation.benchmark.datasets import load_suite_a, load_suite_b, validate_suite_a, validate_suite_b
from evaluation.benchmark.metrics import (
    compute_citation_recall,
    compute_deterministic_metrics,
    compute_extractive_statement_support,
    compute_retrieval_metrics_for_question,
    compute_selected_citation_precision,
)


def _ev(eid, qid, start, end, source="satcom-ngp.pdf"):
    return {"evidence_id": eid, "question_id": qid, "start_offset": start, "end_offset": end, "source": source}


def _hit(cid, start, end, rank=1, source="satcom-ngp.pdf"):
    return {"chunk_id": cid, "start_offset": start, "end_offset": end, "source": source, "rank": rank}


def _cit(cid, start, end, source="satcom-ngp.pdf"):
    return {"chunk_id": cid, "start_offset": start, "end_offset": end, "source": source, "marker": "[1]"}


def _stmt(start, end, source="satcom-ngp.pdf"):
    return {"start_offset": start, "end_offset": end, "source": source, "text": "stmt"}


def _build_synthetic_exp001_document(gt_path: str | Path = "tests/fixtures/exp001/exp001_ground_truth.json"):
    from src.rag_core.document import Page, SourceDocument
    payload = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    entries = payload.get("entries", payload) if isinstance(payload, dict) else payload
    by_page = {}
    for e in entries:
        by_page.setdefault(int(e["page"]), []).append(e)
    max_page = max(by_page.keys()) if by_page else 1
    pages = []
    offset = 0
    for page_num in range(1, max_page + 1):
        page_entries = by_page.get(page_num, [])
        needed = 0
        for e in page_entries:
            end = int(e["end_char"])
            needed = max(needed, end)
        # raw text with no leading/trailing spaces so stripped==raw, leading==0
        raw = list("x" * max(needed, 1))
        for e in page_entries:
            s = int(e["start_char"])
            excerpt = str(e["exact_supporting_excerpt"])
            raw[s:s + len(excerpt)] = list(excerpt)
        text = "".join(raw)
        # Ensure stripped coordinates are stable (no trailing whitespace in raw).
        if text and text[-1].isspace():
            text = text + "x"
        pages.append(Page(page_number=page_num, text=text, start_char=offset, end_char=offset + len(text)))
        offset += len(text)
    return SourceDocument(source="satcom-ngp.pdf", pages=pages)


def test_suite_a_loader_and_validator():
    doc = _build_synthetic_exp001_document()
    ds = load_suite_a(document=doc)
    errors = validate_suite_a(ds)
    assert errors == []
    assert ds.provenance.dataset_id == "exp001_primary_v1"
    assert ds.provenance.question_count == 15
    assert ds.provenance.evidence_unit_count == 20
    assert ds.provenance.unanswerable_count == 0
    assert ds.provenance.verification_status == "verified_fixture_exp001"


def test_suite_b_loader_and_validator_preserves_draft():
    ds = load_suite_b()
    errors = validate_suite_b(ds)
    assert errors == []
    assert ds.provenance.dataset_id == "ci_unanswerable_subset_v1_draft"
    assert ds.provenance.verification_status == "draft_not_independently_verified"
    assert ds.provenance.answerable_count == 0
    assert ds.provenance.unanswerable_count == 3
    assert all(q.abstention_expected for q in ds.questions)


def test_retrieval_metrics_f1_macro_and_identities():
    evidence = [_ev("E1", "Q1", 100, 200)]
    retrieved = [_hit("c1", 120, 180, 1), _hit("c2", 0, 10, 2), _hit("c3", 0, 10, 3), _hit("c4", 0, 10, 4), _hit("c5", 0, 10, 5)]
    m = compute_retrieval_metrics_for_question(retrieved, evidence, k=5, question_id="Q1")
    assert m["recall@5"] == 1.0
    assert m["precision@5"] == 0.2
    assert m["f1@5"] == pytest.approx(0.3333, abs=1e-4)
    assert m["mrr@5"] == 1.0
    assert m["hit_rate@5"] == 1.0
    assert m["evidence_coverage"] == m["recall@5"]
    assert m["retrieved_context_precision@5"] == m["precision@5"]


def test_ndcg_relevant_exists_but_none_retrieved():
    evidence = [_ev("E1", "Q1", 100, 200)]
    retrieved = [_hit("c2", 0, 10, 1), _hit("c3", 10, 20, 2), _hit("c4", 20, 30, 3), _hit("c5", 30, 40, 4), _hit("c6", 40, 50, 5)]
    corpus_relevance = {"Q1": {"n_rel": 1, "relevant_chunk_ids": ["c1"]}}  # relevant chunk exists in corpus, not retrieved
    m = compute_retrieval_metrics_for_question(retrieved, evidence, k=5, corpus_relevance=corpus_relevance, question_id="Q1")
    assert m["ndcg@5"] == 0.0
    assert m["ndcg"]["applicable"] is True
    assert m["ndcg"]["n_rel"] == 1
    assert m["hit_rate@5"] == 0.0


def test_ndcg_unavailable_without_corpus_manifest():
    evidence = [_ev("E1", "Q1", 100, 200)]
    retrieved = [_hit("c1", 120, 180, 1)]
    m = compute_retrieval_metrics_for_question(retrieved, evidence, k=5, question_id="Q1")
    assert m["ndcg@5"] is None
    assert m["ndcg"]["applicable"] is False
    assert m["ndcg"]["reason"] == "unavailable_missing_corpus_manifest_relevance"


def test_selected_citation_precision_dedup_and_zero_denominator():
    evidence = [_ev("E1", "Q1", 100, 200)]
    citations = [
        _cit("c1", 120, 180),
        _cit("c1", 120, 180),  # duplicate key
        _cit("c2", 0, 10),
    ]
    r = compute_selected_citation_precision(citations, evidence)
    assert r["deduped_citation_count"] == 2
    assert r["raw_citation_count"] == 3
    assert r["supported_count"] == 1
    assert r["value"] == 0.5

    zero = compute_selected_citation_precision([], evidence)
    assert zero["value"] is None
    assert zero["applicable"] is False
    assert zero["reason"] == "no_selected_citations"


def test_citation_recall_and_statement_support_zero_cases():
    evidence = [_ev("E1", "Q1", 100, 200), _ev("E2", "Q1", 300, 400)]
    citations = [_cit("c1", 120, 180)]
    cr = compute_citation_recall(citations, evidence)
    assert cr["value"] == 0.5
    ss = compute_extractive_statement_support([], evidence)
    assert ss["value"] is None
    assert ss["reason"] == "no_statements"


def test_abstention_metrics_separated_by_suite():
    rows = [
        {"suite": "A", "answerable": True, "abstained": False, "status": "answered", "recall@5": 1.0, "precision@5": 0.2, "f1@5": 0.3333, "mrr@5": 1.0, "ndcg@5": 1.0, "hit_rate@5": 1.0, "evidence_coverage": 1.0, "retrieved_context_precision@5": 0.2, "selected_citation_precision": {"value": 1.0, "applicable": True}, "citation_recall": {"value": 1.0, "applicable": True}, "extractive_statement_support": {"value": 1.0, "applicable": True}},
        {"suite": "A", "answerable": True, "abstained": True, "status": "abstained"},
        {"suite": "B", "answerable": False, "abstained": True, "status": "abstained"},
        {"suite": "B", "answerable": False, "abstained": False, "status": "answered"},
    ]
    agg = compute_deterministic_metrics(question_rows=rows, k=5)
    assert agg["abstention"]["false_abstention_rate"]["value"] == 0.5
    assert agg["abstention"]["false_abstention_rate"]["denominator"] == 2
    assert agg["abstention"]["abstention_accuracy"]["value"] == 0.5
    assert agg["abstention"]["abstention_accuracy"]["denominator"] == 2


def test_chroma_manifest_export_and_hash(tmp_path):
    import chromadb

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    col = client.get_or_create_collection("test_col")
    col.add(ids=["c1", "c2"], documents=["doc one", "doc two"], metadatas=[
        {"source": "satcom-ngp.pdf", "start_offset": 0, "end_offset": 7, "start_page": 1, "end_page": 1, "chunk_sequence": 0},
        {"source": "satcom-ngp.pdf", "start_offset": 8, "end_offset": 15, "start_page": 1, "end_page": 1, "chunk_sequence": 1},
    ])
    manifest = export_chroma_chunk_manifest(tmp_path / "chroma", "test_col", chunking_config={"strategy": "fixed", "chunk_size": 800, "chunk_overlap": 160}, embedding_model="test")
    assert manifest.chunk_count == 2
    assert verify_manifest(manifest) == []
    out = tmp_path / "manifest.json"
    write_manifest(manifest, out)
    loaded = load_manifest(out)
    assert verify_manifest(loaded) == []
    assert loaded.manifest_sha256 == compute_manifest_hash(loaded)


class _FakeWeaviateObj:
    def __init__(self, uuid, props):
        self.uuid = uuid
        self.properties = props


class _FakeWeaviateCollection:
    def __init__(self, objs):
        self._objs = objs

    def iterator(self, include_vector=False):
        return iter(self._objs)


class _FakeWeaviateCollections:
    def __init__(self, objs):
        self._objs = objs

    def use(self, name):
        return _FakeWeaviateCollection(self._objs)


class _FakeWeaviateClient:
    def __init__(self, objs):
        self.collections = _FakeWeaviateCollections(objs)


def test_weaviate_manifest_export_capability_mock():
    objs = [
        _FakeWeaviateObj("u1", {"chunk_id": "c1", "text": "doc one", "source": "satcom-ngp.pdf", "start_offset": 0, "end_offset": 7, "start_page": 1, "end_page": 1, "chunking_strategy": "structure_aware", "chunking_version": "hierarchical_clause_reference_v1"}),
        _FakeWeaviateObj("u2", {"chunk_id": "c2", "text": "doc two", "source": "satcom-ngp.pdf", "start_offset": 8, "end_offset": 15, "start_page": 1, "end_page": 1, "chunking_strategy": "structure_aware", "chunking_version": "hierarchical_clause_reference_v1"}),
    ]
    client = _FakeWeaviateClient(objs)
    manifest = export_weaviate_chunk_manifest(client, "TestCollection", chunking_config={"strategy": "fixed"}, embedding_model="snowflake")
    assert manifest.backend == "weaviate"
    assert manifest.chunk_count == 2
    # Stored chunk metadata is authoritative; current AppConfig defaults must
    # not overwrite the actual ingestion strategy recorded on the objects.
    assert manifest.chunking_config["strategy"] == "structure_aware"
    assert manifest.chunking_config["chunk_size"] is None
    assert manifest.notes["chunking_config_provenance"] == "observed_from_weaviate_object_metadata"
    assert manifest.notes["observed_chunking_strategy_counts"] == {"structure_aware": 2}
    assert manifest.notes["observed_chunking_version_counts"] == {"hierarchical_clause_reference_v1": 2}
    assert verify_manifest(manifest) == []
    rel = corpus_relevance_from_manifest(manifest, [_ev("E1", "Q1", 0, 7)])
    assert rel["Q1"]["n_rel"] == 1


# --- B1/B5 regression tests ---

def test_b1_ndcg_never_exceeds_one_with_duplicate_relevant_chunks():
    evidence = [_ev("E1", "Q1", 100, 200)]
    retrieved = [_hit("c1", 120, 180, 1), _hit("c1", 120, 180, 2)]
    corpus_relevance = {"Q1": {"n_rel": 1, "relevant_chunk_ids": ["c1"]}}
    m = compute_retrieval_metrics_for_question(retrieved, evidence, k=2, corpus_relevance=corpus_relevance, question_id="Q1")
    assert m["ndcg@2"] is not None
    assert 0.0 <= m["ndcg@2"] <= 1.0
    assert m["duplicate_retrieved_chunks"] == [{"chunk_id": "c1", "original_rank": 2}]


def test_b5_duplicate_retrieval_dedup_preserves_first_rank():
    evidence = [_ev("E1", "Q1", 100, 200)]
    retrieved = [_hit("c1", 120, 180, 1), _hit("c1", 120, 180, 2), _hit("x", 0, 10, 3), _hit("x", 0, 10, 4), _hit("x", 0, 10, 5)]
    m = compute_retrieval_metrics_for_question(retrieved, evidence, k=5, question_id="Q1")
    assert m["retrieved_count_raw"] == 5
    assert m["retrieved_count_deduped"] == 2
    assert m["precision@5"] == 0.2  # fixed denominator K
    assert m["recall@5"] == 1.0
    assert m["hit_rate@5"] == 1.0
    assert m["mrr@5"] == 1.0


# --- B3/B8 invalid citation/statement offsets ---

@pytest.mark.parametrize("bad_offset", ["bad", None, -1, "3.5", {}])
def test_b3_invalid_citation_offsets_do_not_crash(bad_offset):
    evidence = [_ev("E1", "Q1", 100, 200)]
    citations = [{"chunk_id": "c1", "source": "satcom-ngp.pdf", "start_offset": bad_offset, "end_offset": 180, "marker": "[1]"}]
    r = compute_selected_citation_precision(citations, evidence)
    assert r["applicable"] is True
    assert r["value"] == 0.0
    assert r["invalid_citation_count"] == 1
    assert r["details"][0]["invalid"] is True


def test_b3_reversed_range_citation_invalid():
    evidence = [_ev("E1", "Q1", 100, 200)]
    citations = [{"chunk_id": "c1", "source": "satcom-ngp.pdf", "start_offset": 180, "end_offset": 120, "marker": "[1]"}]
    r = compute_selected_citation_precision(citations, evidence)
    assert r["value"] == 0.0
    assert r["details"][0]["invalid_reason"] == "reversed_range"


def test_b8_invalid_statement_offsets_do_not_crash():
    evidence = [_ev("E1", "Q1", 100, 200)]
    statements = [{"source": "satcom-ngp.pdf", "start_offset": "bad", "end_offset": 10, "text": "x"}]
    r = compute_extractive_statement_support(statements, evidence)
    assert r["applicable"] is True
    assert r["value"] == 0.0
    assert r["invalid_statement_count"] == 1


# --- B4 corpus relevance fallback ---

def test_b4_corpus_relevance_from_evidence_dicts():
    from evaluation.benchmark.corpus import CorpusManifest, ChunkManifestEntry, compute_manifest_hash
    import hashlib
    text = "abcdefghij"
    m = CorpusManifest(corpus_snapshot_id='x', backend='chroma', index_id='x', collection_name='x', chunking_config={}, embedding_model=None, chunk_count=1, created_at_utc='now', chunks=[ChunkManifestEntry(chunk_id='c1', source='satcom-ngp.pdf', text=text, text_hash=hashlib.sha256(text.encode()).hexdigest(), start_offset=0, end_offset=10, start_page=1, end_page=1)])
    m.manifest_sha256 = compute_manifest_hash(m)
    ev = [{"question_id": "EXP001-Q01", "evidence_id": "E1", "source": "satcom-ngp.pdf", "start_offset": 0, "end_offset": 10}]
    rel = corpus_relevance_from_manifest(m, ev)
    assert rel["EXP001-Q01"]["n_rel"] == 1


# --- B2/B6 runner failure handling ---

class _FakeServiceOK:
    class config:
        retriever_backend = "chroma"
    def query(self, question, mode="extractive", top_k=5, retrieval_mode=None):
        class R:
            def model_dump(self):
                return {
                    "status": "answered", "abstained": False, "timings_ms": {"total": 1.0},
                    "retrieved": [{"chunk_id": "c1", "source": "satcom-ngp.pdf", "start_offset": 338, "end_offset": 638, "rank": 1}],
                    "citations": [{"chunk_id": "c1", "source": "satcom-ngp.pdf", "start_offset": 338, "end_offset": 638}],
                    "statements": [{"source": "satcom-ngp.pdf", "start_offset": 338, "end_offset": 638, "text": "x"}],
                }
        return R()


class _FakeServiceFail:
    class config:
        retriever_backend = "chroma"
    def query(self, question, mode="extractive", top_k=5, retrieval_mode=None):
        raise TimeoutError("simulated timeout")


def test_b2_runner_records_per_question_exception_and_continues(tmp_path):
    from evaluation.benchmark.datasets import load_suite_b
    from evaluation.benchmark.runner import run_suite_b_abstention
    ds = load_suite_b()
    report = run_suite_b_abstention(service=_FakeServiceFail(), dataset=ds, out_dir=tmp_path / "out", run_id="r1", k=5)
    rows = report["per_question"]
    assert len(rows) == 3
    assert all(r["status"] == "error" and r["failed"] is True for r in rows)
    assert report["summary"]["reliability"]["failure_rate"]["value"] == 1.0
    assert report["summary"]["reliability"]["failure_rate"]["denominator"] == 3


def test_b6_runner_missing_evidence_units_records_data_error(tmp_path):
    from evaluation.benchmark.datasets import load_suite_a
    from evaluation.benchmark.runner import run_suite_a_deterministic
    doc = _build_synthetic_exp001_document()
    ds = load_suite_a(document=doc)
    # remove evidence units from first question to simulate data error
    ds.questions[0].evidence_units = []
    ds.raw_evidence = [e for e in ds.raw_evidence if e.question_id != ds.questions[0].question_id]
    report = run_suite_a_deterministic(service=_FakeServiceOK(), dataset=ds, out_dir=tmp_path / "out", run_id="r2", k=5)
    rows = report["per_question"]
    err_rows = [r for r in rows if r.get("data_error") == "missing_evidence_units"]
    assert len(err_rows) == 1
    assert err_rows[0]["status"] == "error"
    assert err_rows[0]["failed"] is True


# --- B7 manifest validation ---

def test_b7_manifest_missing_required_fields_reported(tmp_path):
    import chromadb
    from evaluation.benchmark.corpus import export_chroma_chunk_manifest, verify_manifest
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    col = client.get_or_create_collection("test_col")
    # missing start_page/end_page/start_offset/end_offset
    col.add(ids=["c1"], documents=["doc one"], metadatas=[{"source": "satcom-ngp.pdf"}])
    manifest = export_chroma_chunk_manifest(tmp_path / "chroma", "test_col")
    errs = verify_manifest(manifest)
    assert any("missing start_offset" in e for e in errs)
    assert any("missing start_page" in e for e in errs)
    assert manifest.chunks[0].start_offset is None
    assert manifest.chunks[0].start_page is None


# --- Phase 1.9 text-inclusion and deterministic snapshot hardening ---


def _mk_manifest(texts, *, include_text=True, snapshot_id="snapshot:test", schema="1.1"):
    import hashlib
    from evaluation.benchmark.corpus import (
        ChunkManifestEntry, CorpusManifest, TEXT_INCLUSION_INCLUDED, TEXT_INCLUSION_OMITTED,
        compute_manifest_hash, compute_snapshot_id,
    )
    chunks = []
    for i, t in enumerate(texts):
        chunks.append(ChunkManifestEntry(
            chunk_id=f"c{i}", source="satcom-ngp.pdf", text=t if include_text else "",
            text_hash=hashlib.sha256(t.encode("utf-8")).hexdigest(),
            start_offset=i * 10, end_offset=i * 10 + 5, start_page=1, end_page=1,
        ))
    m = CorpusManifest(
        corpus_snapshot_id=snapshot_id, backend="chroma", index_id="idx", collection_name="col",
        chunking_config={"strategy": "fixed"}, embedding_model="m", chunk_count=len(chunks),
        created_at_utc="2026-01-01T00:00:00+00:00", chunks=chunks,
        manifest_schema_version=schema,
        text_inclusion=TEXT_INCLUSION_INCLUDED if include_text else TEXT_INCLUSION_OMITTED,
    )
    if snapshot_id == "auto":
        m.corpus_snapshot_id = compute_snapshot_id(m)
    m.manifest_sha256 = compute_manifest_hash(m)
    return m


def test_phase19_text_included_manifest_validates():
    from evaluation.benchmark.corpus import verify_manifest, verify_manifest_report
    m = _mk_manifest(["hello", "world"], include_text=True)
    assert verify_manifest(m) == []
    rep = verify_manifest_report(m)
    assert rep["ok"] is True
    assert rep["text_inclusion"] == "text_included"
    assert rep["text_hash_status_counts"]["verified_from_included_text"] == 2


def test_phase19_text_omitted_manifest_validates_without_recompute():
    from evaluation.benchmark.corpus import verify_manifest, verify_manifest_report
    m = _mk_manifest(["hello", "world"], include_text=False)
    assert verify_manifest(m) == []
    rep = verify_manifest_report(m)
    assert rep["ok"] is True
    assert rep["text_inclusion"] == "text_omitted"
    assert rep["text_hash_status_counts"]["present_not_independently_verifiable_text_omitted"] == 2
    assert any("cannot be independently recomputed" in w for w in rep["warnings"])


def test_phase19_missing_text_hash_rejected():
    from evaluation.benchmark.corpus import verify_manifest
    m = _mk_manifest(["hello"], include_text=True)
    m.chunks[0].text_hash = ""
    m.manifest_sha256 = __import__("evaluation.benchmark.corpus", fromlist=["compute_manifest_hash"]).compute_manifest_hash(m)
    errs = verify_manifest(m)
    assert any("missing text_hash" in e for e in errs)


def test_phase19_malformed_text_hash_rejected():
    from evaluation.benchmark.corpus import verify_manifest, compute_manifest_hash
    m = _mk_manifest(["hello"], include_text=False)
    m.chunks[0].text_hash = "not-a-hash"
    m.manifest_sha256 = compute_manifest_hash(m)
    errs = verify_manifest(m)
    assert any("malformed text_hash" in e for e in errs)


def test_phase19_incorrect_hash_when_text_included_rejected():
    from evaluation.benchmark.corpus import verify_manifest, compute_manifest_hash
    m = _mk_manifest(["hello"], include_text=True)
    m.chunks[0].text_hash = "0" * 64
    m.manifest_sha256 = compute_manifest_hash(m)
    errs = verify_manifest(m)
    assert any("text_hash mismatch" in e for e in errs)


def test_phase19_identical_exports_same_snapshot_and_hash(tmp_path):
    import chromadb
    from evaluation.benchmark.corpus import export_chroma_chunk_manifest
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    col = client.get_or_create_collection("test_col")
    col.add(
        ids=["c2", "c1"],
        documents=["doc two", "doc one"],
        metadatas=[
            {"source": "s.pdf", "start_offset": 10, "end_offset": 20, "start_page": 2, "end_page": 2, "chunk_sequence": 2},
            {"source": "s.pdf", "start_offset": 0, "end_offset": 10, "start_page": 1, "end_page": 1, "chunk_sequence": 1},
        ],
    )
    m1 = export_chroma_chunk_manifest(tmp_path / "chroma", "test_col", include_text=False)
    m2 = export_chroma_chunk_manifest(tmp_path / "chroma", "test_col", include_text=False)
    assert m1.corpus_snapshot_id == m2.corpus_snapshot_id
    assert m1.manifest_sha256 == m2.manifest_sha256
    assert m1.created_at_utc != m2.created_at_utc or True  # timestamps may differ; hashes still equal


def test_phase19_changed_chunk_hash_changes_snapshot_id():
    from evaluation.benchmark.corpus import compute_snapshot_id
    m1 = _mk_manifest(["hello"], include_text=False, snapshot_id="auto")
    m2 = _mk_manifest(["world"], include_text=False, snapshot_id="auto")
    assert compute_snapshot_id(m1) != compute_snapshot_id(m2)


def test_phase19_changed_offsets_change_snapshot_id():
    from evaluation.benchmark.corpus import compute_snapshot_id
    m1 = _mk_manifest(["hello"], include_text=False, snapshot_id="auto")
    m2 = _mk_manifest(["hello"], include_text=False, snapshot_id="auto")
    m2.chunks[0].end_offset = 999
    assert compute_snapshot_id(m1) != compute_snapshot_id(m2)


def test_phase19_timestamps_do_not_change_snapshot_id():
    from evaluation.benchmark.corpus import compute_snapshot_id
    m1 = _mk_manifest(["hello"], include_text=False, snapshot_id="auto")
    m2 = _mk_manifest(["hello"], include_text=False, snapshot_id="auto")
    m2.created_at_utc = "2099-01-01T00:00:00+00:00"
    assert compute_snapshot_id(m1) == compute_snapshot_id(m2)
    # manifest hash also excludes created_at
    from evaluation.benchmark.corpus import compute_manifest_hash
    m1.corpus_snapshot_id = compute_snapshot_id(m1)
    m2.corpus_snapshot_id = compute_snapshot_id(m2)
    m1.manifest_sha256 = compute_manifest_hash(m1)
    m2.manifest_sha256 = compute_manifest_hash(m2)
    assert m1.manifest_sha256 == m2.manifest_sha256


def test_phase19_object_ordering_does_not_change_snapshot_id():
    from evaluation.benchmark.corpus import compute_snapshot_id, compute_manifest_hash
    m1 = _mk_manifest(["a", "b", "c"], include_text=False, snapshot_id="auto")
    m2 = _mk_manifest(["a", "b", "c"], include_text=False, snapshot_id="auto")
    m2.chunks = list(reversed(m2.chunks))
    m2.corpus_snapshot_id = compute_snapshot_id(m2)
    m1.corpus_snapshot_id = compute_snapshot_id(m1)
    assert m1.corpus_snapshot_id == m2.corpus_snapshot_id
    m1.manifest_sha256 = compute_manifest_hash(m1)
    m2.manifest_sha256 = compute_manifest_hash(m2)
    assert m1.manifest_sha256 == m2.manifest_sha256


def test_phase19_duplicate_ids_and_invalid_offsets_still_rejected():
    from evaluation.benchmark.corpus import verify_manifest, compute_manifest_hash
    m = _mk_manifest(["a", "b"], include_text=True)
    m.chunks[1].chunk_id = m.chunks[0].chunk_id
    m.manifest_sha256 = compute_manifest_hash(m)
    errs = verify_manifest(m)
    assert any("duplicate chunk_ids" in e for e in errs)
    m2 = _mk_manifest(["a"], include_text=True)
    m2.chunks[0].start_offset = 10
    m2.chunks[0].end_offset = 5
    m2.manifest_sha256 = compute_manifest_hash(m2)
    errs2 = verify_manifest(m2)
    assert any("end_offset < start_offset" in e for e in errs2)


# --- Phase 2.2 evaluation correctness hardening ---


def test_phase22_suite_a_maps_all_20_evidence_units_with_global_offsets():
    doc = _build_synthetic_exp001_document()
    ds = load_suite_a(document=doc)
    errs = validate_suite_a(ds)
    assert errs == []
    assert ds.provenance.evidence_unit_count == 20
    all_evs = [ev for q in ds.questions for ev in q.evidence_units]
    assert len(all_evs) == 20
    for ev in all_evs:
        assert isinstance(ev["start_offset"], int)
        assert isinstance(ev["end_offset"], int)
        assert ev["end_offset"] > ev["start_offset"]
        assert "start_char" not in ev or isinstance(ev.get("start_offset"), int)


def test_phase22_suite_a_without_document_fails_structured():
    from evaluation.benchmark.contract import DataValidationError
    with pytest.raises(DataValidationError) as ei:
        load_suite_a()
    err = ei.value
    assert err.code == "missing_source_document_for_evidence_mapping"
    assert "page-relative" in str(err).lower()


def test_phase22_missing_or_invalid_evidence_offsets_raise_data_error():
    from evaluation.benchmark.contract import DataValidationError
    bad_evidence = [{"question_id": "Q1", "evidence_id": "E1", "source": "s.pdf", "start_offset": None, "end_offset": 10}]
    with pytest.raises(DataValidationError) as ei:
        compute_retrieval_metrics_for_question([_hit("c1", 0, 10, source="s.pdf")], bad_evidence, k=5)
    assert ei.value.code == "invalid_canonical_evidence"


def test_phase22_unmapped_evidence_cannot_yield_valid_zero_metrics():
    from evaluation.benchmark.contract import DataValidationError
    # unmapped page-relative shape
    unmapped = [{"question_id": "Q1", "evidence_id": "E1", "source": "satcom-ngp.pdf", "start_char": 338, "end_char": 638, "page": 1}]
    with pytest.raises(DataValidationError):
        compute_retrieval_metrics_for_question([_hit("c1", 338, 638)], unmapped, k=5)
    with pytest.raises(DataValidationError):
        corpus_relevance_from_manifest(
            CorpusManifest(corpus_snapshot_id='x', backend='chroma', index_id='x', collection_name='x', chunking_config={}, embedding_model=None, chunk_count=1, created_at_utc='now', chunks=[ChunkManifestEntry(chunk_id='c1', source='satcom-ngp.pdf', text='', text_hash='0'*64, start_offset=338, end_offset=638, start_page=1, end_page=1)], manifest_schema_version='1.1', text_inclusion='text_omitted'),
            unmapped,
        )


def test_phase22_valid_corpus_zero_relevant_chunks_is_not_applicable():
    evidence = [_ev("E1", "Q1", 0, 10, source="s.pdf")]
    manifest = CorpusManifest(corpus_snapshot_id='x', backend='chroma', index_id='x', collection_name='x', chunking_config={}, embedding_model=None, chunk_count=1, created_at_utc='now', chunks=[ChunkManifestEntry(chunk_id='c1', source='s.pdf', text='', text_hash='0'*64, start_offset=100, end_offset=110, start_page=1, end_page=1)], manifest_schema_version='1.1', text_inclusion='text_omitted')
    rel = corpus_relevance_from_manifest(manifest, evidence)
    assert rel["Q1"]["n_rel"] == 0
    res = compute_retrieval_metrics_for_question([_hit("c1", 100, 110, source="s.pdf")], evidence, k=5, corpus_relevance=rel, question_id="Q1")
    assert res["ndcg@5"] is None
    assert res["ndcg"]["applicable"] is False
    assert res["ndcg"]["reason"] == "no_relevant_chunks_in_corpus"


def test_phase22_invalid_evidence_distinguished_from_zero_relevant_chunks():
    from evaluation.benchmark.contract import DataValidationError
    # invalid evidence -> data error
    bad_evidence = [_ev("E1", "Q1", 10, 10, source="s.pdf")]  # non-positive span
    manifest = CorpusManifest(corpus_snapshot_id='x', backend='chroma', index_id='x', collection_name='x', chunking_config={}, embedding_model=None, chunk_count=1, created_at_utc='now', chunks=[ChunkManifestEntry(chunk_id='c1', source='s.pdf', text='', text_hash='0'*64, start_offset=100, end_offset=110, start_page=1, end_page=1)], manifest_schema_version='1.1', text_inclusion='text_omitted')
    with pytest.raises(DataValidationError) as ei:
        corpus_relevance_from_manifest(manifest, bad_evidence)
    assert ei.value.code == "invalid_canonical_evidence_for_corpus_relevance"
    # valid evidence but no overlap -> not applicable, not data error
    good_evidence = [_ev("E1", "Q1", 0, 10, source="s.pdf")]
    rel = corpus_relevance_from_manifest(manifest, good_evidence)
    assert rel["Q1"]["n_rel"] == 0


def test_phase22_failed_answerable_excluded_from_retrieval_and_false_abstention_denoms():
    rows = [
        {"suite": "A", "answerable": True, "abstained": False, "failed": False, "status": "answered", "recall@5": 1.0, "precision@5": 0.2, "f1@5": 0.3333, "mrr@5": 1.0, "ndcg@5": 1.0, "hit_rate@5": 1.0, "evidence_coverage": 1.0, "retrieved_context_precision@5": 0.2, "selected_citation_precision": {"value": 1.0, "applicable": True}, "citation_recall": {"value": 1.0, "applicable": True}, "extractive_statement_support": {"value": 1.0, "applicable": True}},
        {"suite": "A", "answerable": True, "abstained": False, "failed": True, "status": "error"},
        {"suite": "A", "answerable": True, "abstained": True, "failed": False, "status": "abstained"},
    ]
    agg = compute_deterministic_metrics(question_rows=rows, k=5)
    assert agg["counts"]["answerable"] == 3
    assert agg["counts"]["successful_answerable"] == 2
    assert agg["counts"]["failed_answerable"] == 1
    # retrieval macro over successful answerable only; the abstained successful row has no metrics so only 1 applicable
    assert agg["retrieval"]["recall@5"]["denominator"] == 1
    # false abstention over successful answerable only: 1 abstained out of 2 successful
    fa = agg["abstention"]["false_abstention_rate"]
    assert fa["denominator"] == 2
    assert fa["numerator"] == 1
    assert fa["value"] == 0.5
    assert fa["failed_answerable_count"] == 1


def test_phase22_suite_b_failures_not_counted_as_successful_abstentions():
    rows = [
        {"suite": "B", "answerable": False, "abstained": True, "failed": False, "status": "abstained"},
        {"suite": "B", "answerable": False, "abstained": False, "failed": True, "status": "error"},
    ]
    agg = compute_deterministic_metrics(question_rows=rows, k=5)
    aa = agg["abstention"]["abstention_accuracy"]
    assert aa["denominator"] == 1  # only successful unanswerable
    assert aa["numerator"] == 1
    assert aa["value"] == 1.0
    assert aa["failed_unanswerable_count"] == 1


def test_phase22_latency_aggregation_percentiles_and_exclusions():
    from evaluation.benchmark.metrics import aggregate_latency
    # sorted successful: [10,20,30,40] -> mean 25, p50 linear idx=1.5 => 25, p95 idx=2.85 => 38.5
    rows = [
        {"status": "answered", "failed": False, "total_ms": 10},
        {"status": "answered", "failed": False, "total_ms": 20},
        {"status": "answered", "failed": False, "total_ms": 30},
        {"status": "answered", "failed": False, "total_ms": 40},
        {"status": "error", "failed": True, "total_ms": 9999},
        {"status": "answered", "failed": False, "total_ms": None},
    ]
    lat = aggregate_latency(rows)
    assert lat["successful_observations"] == 4
    assert lat["failed_or_missing_observations"] == 2
    assert lat["mean_ms"] == 25.0
    assert lat["p50_ms"] == 25.0
    assert lat["p95_ms"] == 38.5
    assert "linear_interpolation" in lat["percentile_convention"]

# --- Phase 2.4 preflight/execution wrapper ---


def _write_synthetic_manifest(path: Path, *, collection="col", backend="chroma", snapshot="snapshot:test", chunk_count=2):
    from evaluation.benchmark.corpus import CorpusManifest, ChunkManifestEntry, compute_manifest_hash, compute_snapshot_id
    chunks = []
    for i in range(chunk_count):
        chunks.append(ChunkManifestEntry(
            chunk_id=f"c{i}", source="satcom-ngp.pdf", text="t", text_hash=hashlib.sha256(b"t").hexdigest(),
            start_offset=i * 10, end_offset=i * 10 + 5, start_page=1, end_page=1,
        ))
    m = CorpusManifest(
        corpus_snapshot_id=snapshot, backend=backend, index_id=collection, collection_name=collection,
        chunking_config={"strategy": "fixed_character", "chunk_size": 800, "chunk_overlap": 160},
        embedding_model="emb", chunk_count=len(chunks), created_at_utc="2026-01-01T00:00:00+00:00", chunks=chunks,
        manifest_schema_version="1.1", text_inclusion="text_included",
    )
    m.corpus_snapshot_id = compute_snapshot_id(m) if snapshot == "auto" else snapshot
    m.manifest_sha256 = compute_manifest_hash(m)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(m.to_dict(), indent=2), encoding="utf-8")
    return m


def _base_preflight_cfg(tmp_path, manifest_path, **overrides):
    from evaluation.benchmark.preflight import PreflightConfig
    cfg = PreflightConfig(
        pdf_path="tests/fixtures/exp001/exp001_questions.csv",
        corpus_manifest_path=str(manifest_path),
        requested_backend="chroma",
        requested_collection="col",
        report_output_path=str(tmp_path / "out" / "report.json"),
        snapshot_assurance_mode="operator_asserted",
        operator_assertion_text="I assert manifest matches run corpus",
        retrieval_mode="hybrid",
        generation_mode="extractive",
        top_k=5,
        reranker_enabled=False,
        gemini_enabled=False,
        cohere_enabled=False,
        langfuse_enabled=False,
        external_tracing_enabled=False,
        allow_external_model_calls=False,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_phase24_preflight_missing_pdf_blocks(tmp_path):
    from evaluation.benchmark.preflight import run_preflight
    mpath = tmp_path / "m.json"; _write_synthetic_manifest(mpath)
    cfg = _base_preflight_cfg(tmp_path, mpath, pdf_path=str(tmp_path / "missing.pdf"))
    res = run_preflight(cfg)
    assert not res.ok
    assert any(e["code"] == "missing_pdf" for e in res.errors)


def test_phase24_preflight_missing_manifest_blocks(tmp_path):
    from evaluation.benchmark.preflight import run_preflight
    doc = _build_synthetic_exp001_document()
    cfg = _base_preflight_cfg(tmp_path, tmp_path / "missing.json")
    res = run_preflight(cfg, document=doc)
    assert not res.ok
    assert any(e["code"] == "missing_manifest" for e in res.errors)


def test_phase24_preflight_invalid_manifest_blocks(tmp_path):
    from evaluation.benchmark.preflight import run_preflight
    doc = _build_synthetic_exp001_document()
    mpath = tmp_path / "m.json"; _write_synthetic_manifest(mpath)
    d = json.loads(mpath.read_text(encoding="utf-8"))
    d["chunk_count"] = 999
    mpath.write_text(json.dumps(d), encoding="utf-8")
    cfg = _base_preflight_cfg(tmp_path, mpath)
    res = run_preflight(cfg, document=doc)
    assert not res.ok
    assert any(e["code"] == "manifest_integrity_failed" for e in res.errors)


def test_phase24_preflight_backend_collection_mismatch_blocks(tmp_path):
    from evaluation.benchmark.preflight import run_preflight
    doc = _build_synthetic_exp001_document()
    mpath = tmp_path / "m.json"; _write_synthetic_manifest(mpath, collection="actual", backend="chroma")
    cfg = _base_preflight_cfg(tmp_path, mpath, requested_collection="expected")
    res = run_preflight(cfg, document=doc)
    assert not res.ok
    assert any(e["code"] == "manifest_collection_mismatch" for e in res.errors)


def test_phase24_preflight_unverified_snapshot_blocks(tmp_path):
    from evaluation.benchmark.preflight import run_preflight
    doc = _build_synthetic_exp001_document()
    mpath = tmp_path / "m.json"; _write_synthetic_manifest(mpath)
    cfg = _base_preflight_cfg(tmp_path, mpath, snapshot_assurance_mode="unverified", operator_assertion_text=None)
    res = run_preflight(cfg, document=doc)
    assert not res.ok
    assert any(e["code"] == "snapshot_assurance_unverified" for e in res.errors)


def test_phase24_operator_assertion_required_and_recorded(tmp_path):
    from evaluation.benchmark.preflight import run_preflight
    doc = _build_synthetic_exp001_document()
    mpath = tmp_path / "m.json"; _write_synthetic_manifest(mpath)
    cfg = _base_preflight_cfg(tmp_path, mpath, snapshot_assurance_mode="operator_asserted", operator_assertion_text=None)
    res = run_preflight(cfg, document=doc)
    assert any(e["code"] == "missing_operator_assertion_text" for e in res.errors)
    cfg2 = _base_preflight_cfg(tmp_path, mpath, snapshot_assurance_mode="operator_asserted", operator_assertion_text="I confirm manifest matches corpus")
    res2 = run_preflight(cfg2, document=doc)
    assert res2.ok
    assert res2.snapshot_assurance.operator_assertion_text == "I confirm manifest matches corpus"
    assert res2.snapshot_assurance.operator_assertion_timestamp


def test_phase24_verified_live_cannot_be_claimed_without_supported_result(tmp_path):
    from evaluation.benchmark.preflight import run_preflight
    doc = _build_synthetic_exp001_document()
    mpath = tmp_path / "m.json"; _write_synthetic_manifest(mpath)
    cfg = _base_preflight_cfg(tmp_path, mpath, snapshot_assurance_mode="verified_live", operator_assertion_text=None, live_verification=None)
    res = run_preflight(cfg, document=doc)
    assert not res.ok
    assert any(e["code"] == "missing_or_invalid_live_verification" for e in res.errors)


def test_phase24_missing_evidence_mapping_blocks(tmp_path):
    from evaluation.benchmark.preflight import run_preflight
    mpath = tmp_path / "m.json"; _write_synthetic_manifest(mpath)
    cfg = _base_preflight_cfg(tmp_path, mpath, pdf_path=str(tmp_path / "no.pdf"))
    res = run_preflight(cfg)
    assert not res.ok
    assert any(e["code"] in ("missing_pdf", "pdf_load_failed") for e in res.errors)


def test_phase24_gemini_enabled_blocks_track_a(tmp_path):
    from evaluation.benchmark.preflight import run_preflight
    doc = _build_synthetic_exp001_document()
    mpath = tmp_path / "m.json"; _write_synthetic_manifest(mpath)
    cfg = _base_preflight_cfg(tmp_path, mpath, gemini_enabled=True)
    res = run_preflight(cfg, document=doc)
    assert not res.ok
    assert any(e["code"] == "external_model_calls_enabled" for e in res.errors)


def test_phase24_cohere_rerank_blocks_track_a(tmp_path):
    from evaluation.benchmark.preflight import run_preflight
    doc = _build_synthetic_exp001_document()
    mpath = tmp_path / "m.json"; _write_synthetic_manifest(mpath)
    cfg = _base_preflight_cfg(tmp_path, mpath, reranker_enabled=True, rerank_model="rerank-english-v3.0")
    res = run_preflight(cfg, document=doc)
    assert not res.ok
    assert any(e["code"] == "reranker_enabled" for e in res.errors)


def test_phase24_langfuse_blocks_track_a(tmp_path):
    from evaluation.benchmark.preflight import run_preflight
    doc = _build_synthetic_exp001_document()
    mpath = tmp_path / "m.json"; _write_synthetic_manifest(mpath)
    cfg = _base_preflight_cfg(tmp_path, mpath, langfuse_enabled=True)
    res = run_preflight(cfg, document=doc)
    assert not res.ok
    assert any(e["code"] == "external_tracing_enabled" for e in res.errors)


def test_phase24_unknown_config_fields_remain_unknown(tmp_path):
    from evaluation.benchmark.preflight import run_preflight
    doc = _build_synthetic_exp001_document()
    mpath = tmp_path / "m.json"; _write_synthetic_manifest(mpath)
    cfg = _base_preflight_cfg(tmp_path, mpath, hybrid_alpha=None, rerank_model=None)
    res = run_preflight(cfg, document=doc)
    assert res.ok
    assert res.run_plan["config"]["hybrid_alpha"] is None
    assert res.run_plan["config"]["rerank_model"] is None


def test_phase24_preflight_failure_prevents_runner_invocation(tmp_path):
    from evaluation.benchmark.preflight import run_preflight, require_preflight_ok, PreflightError
    mpath = tmp_path / "m.json"; _write_synthetic_manifest(mpath)
    cfg = _base_preflight_cfg(tmp_path, mpath, pdf_path=str(tmp_path / "missing.pdf"))
    res = run_preflight(cfg)
    called = {"run": False}
    with pytest.raises(PreflightError) as ei:
        require_preflight_ok(res)
    assert ei.value.code == "preflight_failed"
    assert called["run"] is False


def test_phase24_successful_preflight_constructs_run_plan_no_execution(tmp_path):
    from evaluation.benchmark.preflight import run_preflight
    doc = _build_synthetic_exp001_document()
    mpath = tmp_path / "m.json"; _write_synthetic_manifest(mpath)
    cfg = _base_preflight_cfg(tmp_path, mpath)
    res = run_preflight(cfg, document=doc)
    assert res.ok
    assert res.run_plan["track"] == "A_deterministic"
    assert res.run_plan["suite_id"] == "exp001_primary_v1"
    assert res.run_plan["provenance"]["manifest_sha256"]
    assert res.run_plan["snapshot_assurance"]["mode"] == "operator_asserted"


def test_phase24_non_applicable_metric_counts_in_report(tmp_path):
    from evaluation.benchmark.metrics import compute_deterministic_metrics
    rows = [
        {"suite": "A", "answerable": True, "abstained": False, "failed": False, "status": "answered",
         "recall@5": 1.0, "precision@5": 0.2, "f1@5": 0.33, "mrr@5": 1.0, "ndcg@5": 1.0, "hit_rate@5": 1.0,
         "evidence_coverage": 1.0, "retrieved_context_precision@5": 0.2,
         "selected_citation_precision": {"value": 1.0, "applicable": True},
         "citation_recall": {"value": 1.0, "applicable": True},
         "extractive_statement_support": {"value": None, "applicable": False, "reason": "no_statements"}},
    ]
    agg = compute_deterministic_metrics(question_rows=rows, k=5)
    ss = agg["grounding"]["extractive_statement_support"]
    assert ss["applicable_count"] == 0
    assert ss["non_applicable_count"] == 1

# --- Phase 2.5 runtime config consistency ---


class _FakeAppConfig:
    def __init__(self, **kw):
        defaults = dict(
            retriever_backend="chroma", collection_name="col", embedding_model="emb",
            chunk_strategy="fixed_character", chunk_size=800, chunk_overlap=160,
            retrieval_mode="hybrid", top_k=5, weaviate_alpha=0.5,
            dense_k=20, bm25_k=20, rrf_k=60, rerank_model="rerank-english-v3.0", rerank_candidate_k=20,
            default_generation_mode="extractive", gemini_model="gemini-flash-lite-latest",
            gemini_temperature=0.0, gemini_max_output_tokens=1024, allow_gemini=False,
            langfuse_enabled=False,
        )
        defaults.update(kw)
        for k,v in defaults.items():
            setattr(self,k,v)


def _p25_preflight_cfg(tmp_path, manifest, **overrides):
    from evaluation.benchmark.preflight import PreflightConfig
    cc = manifest.chunking_config or {}
    cfg = PreflightConfig(
        pdf_path="data/satcom-ngp.pdf",
        corpus_manifest_path=str(tmp_path/"m.json"),
        requested_backend=manifest.backend,
        requested_collection=manifest.collection_name,
        report_output_path=str(tmp_path/"out/report.json"),
        snapshot_assurance_mode="operator_asserted",
        operator_assertion_text="ok",
        retrieval_mode="hybrid",
        generation_mode="extractive",
        top_k=5,
        reranker_enabled=False,
        gemini_enabled=False,
        cohere_enabled=False,
        langfuse_enabled=False,
        external_tracing_enabled=False,
        allow_external_model_calls=False,
        expected_embedding_model=manifest.embedding_model,
        extra_runtime_config={"chunking_strategy": cc.get("strategy"), "chunk_size": cc.get("chunk_size"), "chunk_overlap": cc.get("chunk_overlap"), "dense_k":20, "bm25_k":20, "rrf_k":60},
    )
    for k,v in overrides.items():
        setattr(cfg,k,v)
    return cfg


def test_phase25_matching_preflight_and_runtime_pass(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_runtime_matches_preflight
    mpath=tmp_path/"m.json"; manifest=_write_synthetic_manifest(mpath, collection="col", backend="chroma")
    cfg=_p25_preflight_cfg(tmp_path, manifest)
    snap=snapshot_runtime(config=_FakeAppConfig(), service=None)
    cmp=enforce_runtime_matches_preflight(cfg, snap, manifest=manifest)
    assert cmp["ok"]


def test_phase25_backend_mismatch_blocks(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_runtime_matches_preflight, RuntimeConfigMismatchError
    mpath=tmp_path/"m.json"; manifest=_write_synthetic_manifest(mpath, collection="col", backend="chroma")
    cfg=_p25_preflight_cfg(tmp_path, manifest)
    snap=snapshot_runtime(config=_FakeAppConfig(retriever_backend="weaviate", weaviate_collection="col"), service=None)
    with pytest.raises(RuntimeConfigMismatchError) as ei:
        enforce_runtime_matches_preflight(cfg, snap, manifest=manifest)
    assert any(m["field"]=="backend" for m in ei.value.details["mismatches"])


def test_phase25_collection_mismatch_blocks(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_runtime_matches_preflight, RuntimeConfigMismatchError
    mpath=tmp_path/"m.json"; manifest=_write_synthetic_manifest(mpath, collection="col", backend="chroma")
    cfg=_p25_preflight_cfg(tmp_path, manifest)
    snap=snapshot_runtime(config=_FakeAppConfig(collection_name="other"), service=None)
    with pytest.raises(RuntimeConfigMismatchError) as ei:
        enforce_runtime_matches_preflight(cfg, snap, manifest=manifest)
    assert any(m["field"]=="collection" for m in ei.value.details["mismatches"])


def test_phase25_embedding_model_mismatch_blocks(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_runtime_matches_preflight, RuntimeConfigMismatchError
    mpath=tmp_path/"m.json"; manifest=_write_synthetic_manifest(mpath, collection="col", backend="chroma")
    cfg=_p25_preflight_cfg(tmp_path, manifest)
    snap=snapshot_runtime(config=_FakeAppConfig(embedding_model="other-emb"), service=None)
    with pytest.raises(RuntimeConfigMismatchError) as ei:
        enforce_runtime_matches_preflight(cfg, snap, manifest=manifest)
    assert any(m["field"]=="embedding_model" for m in ei.value.details["mismatches"])


def test_phase25_retrieval_mode_mismatch_blocks(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_runtime_matches_preflight, RuntimeConfigMismatchError
    mpath=tmp_path/"m.json"; manifest=_write_synthetic_manifest(mpath, collection="col", backend="chroma")
    cfg=_p25_preflight_cfg(tmp_path, manifest)
    snap=snapshot_runtime(config=_FakeAppConfig(retrieval_mode="dense"), service=None)
    with pytest.raises(RuntimeConfigMismatchError) as ei:
        enforce_runtime_matches_preflight(cfg, snap, manifest=manifest)
    assert any(m["field"]=="retrieval.retrieval_mode" for m in ei.value.details["mismatches"])


def test_phase25_top_k_mismatch_blocks(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_runtime_matches_preflight, RuntimeConfigMismatchError
    mpath=tmp_path/"m.json"; manifest=_write_synthetic_manifest(mpath, collection="col", backend="chroma")
    cfg=_p25_preflight_cfg(tmp_path, manifest)
    snap=snapshot_runtime(config=_FakeAppConfig(top_k=9), service=None)
    with pytest.raises(RuntimeConfigMismatchError) as ei:
        enforce_runtime_matches_preflight(cfg, snap, manifest=manifest)
    assert any(m["field"]=="retrieval.top_k" for m in ei.value.details["mismatches"])


def test_phase25_hybrid_alpha_mismatch_blocks_when_relevant(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_runtime_matches_preflight, RuntimeConfigMismatchError
    mpath=tmp_path/"m.json"; manifest=_write_synthetic_manifest(mpath, collection="col", backend="weaviate")
    cfg=_p25_preflight_cfg(tmp_path, manifest, requested_backend="weaviate", hybrid_alpha=0.5)
    snap=snapshot_runtime(config=_FakeAppConfig(retriever_backend="weaviate", weaviate_collection="col", weaviate_embedding_model="emb", weaviate_alpha=0.9), service=None)
    with pytest.raises(RuntimeConfigMismatchError) as ei:
        enforce_runtime_matches_preflight(cfg, snap, manifest=manifest)
    assert any(m["field"]=="retrieval.hybrid_alpha" for m in ei.value.details["mismatches"])


def test_phase25_chunking_mismatch_blocks(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_runtime_matches_preflight, RuntimeConfigMismatchError
    mpath=tmp_path/"m.json"; manifest=_write_synthetic_manifest(mpath, collection="col", backend="chroma")
    cfg=_p25_preflight_cfg(tmp_path, manifest)
    snap=snapshot_runtime(config=_FakeAppConfig(chunk_size=999), service=None)
    with pytest.raises(RuntimeConfigMismatchError) as ei:
        enforce_runtime_matches_preflight(cfg, snap, manifest=manifest)
    assert any(m["field"]=="chunking.chunk_size" for m in ei.value.details["mismatches"])


def test_phase25_gemini_enabled_blocks_runtime(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_track_a_runtime, RuntimeConfigMismatchError
    snap=snapshot_runtime(config=_FakeAppConfig(allow_gemini=True, default_generation_mode="extractive"), service=None)
    with pytest.raises(RuntimeConfigMismatchError) as ei:
        enforce_track_a_runtime(snap)
    assert ei.value.code == "runtime_track_a_external_models_enabled"


def test_phase25_reranker_enabled_blocks_runtime(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_track_a_runtime, RuntimeConfigMismatchError
    snap=snapshot_runtime(config=_FakeAppConfig(retrieval_mode="hybrid_rerank"), service=None)
    with pytest.raises(RuntimeConfigMismatchError) as ei:
        enforce_track_a_runtime(snap)
    assert ei.value.code in {"runtime_track_a_reranker_enabled", "runtime_track_a_retrieval_mode_invalid"}


def test_phase25_langfuse_enabled_blocks_runtime(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_track_a_runtime, RuntimeConfigMismatchError
    snap=snapshot_runtime(config=_FakeAppConfig(langfuse_enabled=True), service=None)
    with pytest.raises(RuntimeConfigMismatchError) as ei:
        enforce_track_a_runtime(snap)
    assert ei.value.code == "runtime_track_a_external_tracing_enabled"


def test_phase25_unknown_critical_config_blocks(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_runtime_matches_preflight, RuntimeConfigMismatchError
    mpath=tmp_path/"m.json"; manifest=_write_synthetic_manifest(mpath, collection="col", backend="chroma")
    # omit embedding model from manifest/preflight expectation by forcing unknown
    cfg=_p25_preflight_cfg(tmp_path, manifest, expected_embedding_model=None)
    manifest.embedding_model = None
    snap=snapshot_runtime(config=_FakeAppConfig(embedding_model=None), service=None)
    with pytest.raises(RuntimeConfigMismatchError) as ei:
        enforce_runtime_matches_preflight(cfg, snap, manifest=manifest)
    assert ei.value.code == "runtime_unknown_critical_fields" or ei.value.details.get("unknown_count",0) > 0


def test_phase25_secret_values_never_in_mismatch_diagnostics(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_runtime_matches_preflight, RuntimeConfigMismatchError
    mpath=tmp_path/"m.json"; manifest=_write_synthetic_manifest(mpath, collection="col", backend="chroma")
    cfg=_p25_preflight_cfg(tmp_path, manifest)
    # simulate secret on config object (should not be in snapshot/mismatch)
    c=_FakeAppConfig(collection_name="other", weaviate_api_key="SUPERSECRET", langfuse_secret_key="LSK")
    snap=snapshot_runtime(config=c, service=None)
    with pytest.raises(RuntimeConfigMismatchError) as ei:
        enforce_runtime_matches_preflight(cfg, snap, manifest=manifest)
    text = str(ei.value.details)
    assert "SUPERSECRET" not in text
    assert "LSK" not in text


def test_phase25_runtime_mismatch_prevents_runner_invocation(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, enforce_runtime_matches_preflight, RuntimeConfigMismatchError
    mpath=tmp_path/"m.json"; manifest=_write_synthetic_manifest(mpath, collection="col", backend="chroma")
    cfg=_p25_preflight_cfg(tmp_path, manifest)
    snap=snapshot_runtime(config=_FakeAppConfig(top_k=99), service=None)
    called={"run":False}
    with pytest.raises(RuntimeConfigMismatchError):
        enforce_runtime_matches_preflight(cfg, snap, manifest=manifest)
    assert called["run"] is False


def test_phase25_successful_validation_records_snapshots_and_comparison(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime, compare_preflight_to_runtime
    mpath=tmp_path/"m.json"; manifest=_write_synthetic_manifest(mpath, collection="col", backend="chroma")
    cfg=_p25_preflight_cfg(tmp_path, manifest)
    snap=snapshot_runtime(config=_FakeAppConfig(), service=None)
    cmp=compare_preflight_to_runtime(cfg, snap, manifest=manifest)
    assert cmp["ok"] is True
    assert cmp["mismatch_count"] == 0
    assert "expected" in cmp and "actual" in cmp

# --- Phase 2.6 single-source runtime config ---


def test_phase26_execute_track_a_uses_same_config_object_identity(tmp_path):
    from evaluation.benchmark.execution import execute_track_a
    from evaluation.benchmark.preflight import PreflightResult
    doc = _build_synthetic_exp001_document()
    from evaluation.benchmark.datasets import load_suite_a
    ds = load_suite_a(document=doc)
    mpath = tmp_path / "m.json"; manifest = _write_synthetic_manifest(mpath, collection="col", backend="chroma")
    from evaluation.benchmark.preflight import PreflightConfig, run_preflight
    cfg = PreflightConfig(
        pdf_path="tests/fixtures/exp001/exp001_questions.csv", corpus_manifest_path=str(mpath),
        requested_backend="chroma", requested_collection="col", report_output_path=str(tmp_path/"out/report.json"),
        snapshot_assurance_mode="operator_asserted", operator_assertion_text="ok",
        retrieval_mode="hybrid", generation_mode="extractive", top_k=5,
        expected_embedding_model=manifest.embedding_model,
        extra_runtime_config={"chunking_strategy":"fixed_character","chunk_size":800,"chunk_overlap":160,"dense_k":20,"bm25_k":20,"rrf_k":60},
    )
    pre = run_preflight(cfg, document=doc, manifest=manifest)
    assert pre.ok
    app_cfg = _FakeAppConfig()
    seen = {}
    class FakeService:
        def __init__(self, config):
            self.config = config
            self.closed = False
        def close(self):
            self.closed = True
    def factory(c):
        seen['factory_cfg'] = c
        return FakeService(c)
    def fake_runner(**kwargs):
        seen['runner_service'] = kwargs['service']
        return {"manifest": {"run_id": "r"}, "summary": {}, "per_question": [], "diagnostics": {}, "limitations": []}
    report = execute_track_a(preflight_result=pre, preflight_cfg=cfg, app_config=app_cfg, out_dir=tmp_path/"out", run_id="r1", service_factory=factory, runner=fake_runner)
    assert seen['factory_cfg'] is app_cfg
    assert seen['runner_service'].config is app_cfg
    assert seen['runner_service'].closed is True
    assert report["diagnostics"]["runtime_config"]["resolved_config_object_id"] == id(app_cfg)
    assert report["diagnostics"]["runtime_config"]["service_config_object_id"] == id(app_cfg)


def test_phase26_execute_track_a_mismatch_blocks_service_and_runner(tmp_path):
    from evaluation.benchmark.execution import execute_track_a
    from evaluation.benchmark.runtime_config import RuntimeConfigMismatchError
    from evaluation.benchmark.datasets import load_suite_a
    doc = _build_synthetic_exp001_document(); ds = load_suite_a(document=doc)
    mpath = tmp_path / "m.json"; manifest = _write_synthetic_manifest(mpath, collection="col", backend="chroma")
    from evaluation.benchmark.preflight import PreflightConfig, run_preflight
    cfg = PreflightConfig(
        pdf_path="tests/fixtures/exp001/exp001_questions.csv", corpus_manifest_path=str(mpath),
        requested_backend="chroma", requested_collection="col", report_output_path=str(tmp_path/"out/report.json"),
        snapshot_assurance_mode="operator_asserted", operator_assertion_text="ok",
        retrieval_mode="hybrid", generation_mode="extractive", top_k=5,
        expected_embedding_model=manifest.embedding_model,
        extra_runtime_config={"chunking_strategy":"fixed_character","chunk_size":800,"chunk_overlap":160,"dense_k":20,"bm25_k":20,"rrf_k":60},
    )
    pre = run_preflight(cfg, document=doc, manifest=manifest)
    app_cfg = _FakeAppConfig(top_k=99)
    called = {"factory": 0, "runner": 0}
    def factory(c):
        called["factory"] += 1
        class S: pass
        s=S(); s.config=c; return s
    def runner(**kwargs):
        called["runner"] += 1
        return {}
    with pytest.raises(RuntimeConfigMismatchError):
        execute_track_a(preflight_result=pre, preflight_cfg=cfg, app_config=app_cfg, out_dir=tmp_path/"out", run_id="r1", service_factory=factory, runner=runner)
    assert called["factory"] == 0
    assert called["runner"] == 0


def test_phase26_script_resolves_from_env_once_and_passes_same_object(tmp_path, monkeypatch):
    import json, sys, types
    from evaluation.benchmark.preflight import PreflightResult, SnapshotAssurance
    from evaluation.benchmark.datasets import load_suite_a
    doc = _build_synthetic_exp001_document(); ds = load_suite_a(document=doc)
    mpath = tmp_path / "m.json"; manifest = _write_synthetic_manifest(mpath, collection="col", backend="chroma")
    from evaluation.benchmark.preflight import PreflightConfig
    pre_cfg = PreflightConfig(
        pdf_path="tests/fixtures/exp001/exp001_questions.csv", corpus_manifest_path=str(mpath),
        requested_backend="chroma", requested_collection="col", report_output_path=str(tmp_path/"out/report.json"),
        snapshot_assurance_mode="operator_asserted", operator_assertion_text="ok",
        retrieval_mode="hybrid", generation_mode="extractive", top_k=5,
        expected_embedding_model=manifest.embedding_model,
        extra_runtime_config={"chunking_strategy":"fixed_character","chunk_size":800,"chunk_overlap":160,"dense_k":20,"bm25_k":20,"rrf_k":60},
    )
    fake_pre = PreflightResult(ok=True, errors=[], warnings=[], dataset=ds, manifest=manifest, snapshot_assurance=SnapshotAssurance(mode="operator_asserted", manifest_path=str(mpath), manifest_sha256=manifest.manifest_sha256, snapshot_id=manifest.corpus_snapshot_id, collection=manifest.collection_name, operator_assertion_text="ok", operator_assertion_timestamp="now"), run_plan={"config": {}, "suite_id":"exp001_primary_v1"})
    calls = {"from_env": 0}
    app_cfg = _FakeAppConfig()
    class FakeAppConfig:
        @classmethod
        def from_env(cls):
            calls["from_env"] += 1
            return app_cfg
    class FakeService:
        def __init__(self, config):
            self.config = config
    import evaluation.benchmark.preflight as preflight_mod
    monkeypatch.setattr(preflight_mod, "run_preflight", lambda *a, **k: fake_pre)
    import src.rag_app.config as cfg_mod
    monkeypatch.setattr(cfg_mod, "AppConfig", FakeAppConfig)
    import src.rag_app.service as svc_mod
    monkeypatch.setattr(svc_mod, "RAGService", FakeService)
    seen = {}
    def fake_runner(**kwargs):
        seen['service_config'] = kwargs['service'].config
        return {"manifest": {"run_id": "r"}, "summary": {}, "per_question": [], "diagnostics": {}, "limitations": []}
    import evaluation.benchmark.execution as exec_mod
    real_execute = exec_mod.execute_track_a
    def wrapped_execute(*args, **kwargs):
        kwargs.setdefault('runner', fake_runner)
        return real_execute(*args, **kwargs)
    monkeypatch.setattr(exec_mod, "execute_track_a", wrapped_execute)
    from scripts import benchmark_track_a as cli
    argv = ["benchmark_track_a.py","--manifest-path",str(mpath),"--backend","chroma","--collection","col","--report-out",str(tmp_path/"out"),"--run-id","r1","--snapshot-assurance","operator_asserted","--operator-assertion","ok","--execute"]
    monkeypatch.setattr(sys, "argv", argv)
    rc = cli.main()
    assert rc == 0
    assert calls["from_env"] == 1
    assert seen['service_config'] is app_cfg



def test_weaviate_runtime_chunking_provenance_comes_from_manifest_not_env(tmp_path):
    from evaluation.benchmark.runtime_config import snapshot_runtime

    manifest_path = tmp_path / "weaviate_manifest.json"
    manifest = _write_synthetic_manifest(
        manifest_path, collection="col", backend="weaviate"
    )
    manifest.chunking_config = {
        "strategy": "structure_aware",
        "chunk_size": 1200,
        "chunk_overlap": None,
    }
    manifest.notes = {
        "chunking_config_provenance": "observed_from_weaviate_object_metadata",
        "observed_chunking_strategy_counts": {"structure_aware": 2},
        "observed_chunking_version_counts": {"hierarchical_clause_reference_v1": 2},
        "observed_chunk_size_values": [1200],
        "observed_chunk_overlap_values": [],
    }
    app_config = _FakeAppConfig(
        retriever_backend="weaviate",
        weaviate_collection="col",
        weaviate_embedding_model="emb",
        chunk_strategy="fixed_character",
        chunk_size=800,
        chunk_overlap=160,
    )

    snapshot = snapshot_runtime(config=app_config, manifest=manifest)

    assert snapshot["chunking"] == {
        "strategy": "structure_aware",
        "chunk_size": 1200,
        "chunk_overlap": None,
    }
    assert snapshot["chunking_provenance"]["source"] == (
        "observed_from_weaviate_object_metadata"
    )
    assert snapshot["chunking_provenance"]["observed_version_counts"] == {
        "hierarchical_clause_reference_v1": 2
    }


def test_weaviate_runtime_chunking_does_not_fall_back_to_env_without_manifest():
    from evaluation.benchmark.runtime_config import snapshot_runtime

    app_config = _FakeAppConfig(
        retriever_backend="weaviate",
        weaviate_collection="col",
        weaviate_embedding_model="emb",
        chunk_strategy="fixed_character",
        chunk_size=800,
        chunk_overlap=160,
    )

    snapshot = snapshot_runtime(config=app_config)

    assert snapshot["chunking"] == {
        "strategy": None,
        "chunk_size": None,
        "chunk_overlap": None,
    }
    assert snapshot["chunking_provenance"]["source"] == (
        "not_available_manifest_required"
    )


def test_weaviate_manifest_export_reports_mixed_observed_chunking_metadata():
    objs = [
        _FakeWeaviateObj("u1", {"chunk_id": "c1", "text": "one", "source": "s.pdf", "start_offset": 0, "end_offset": 3, "start_page": 1, "end_page": 1, "chunking_strategy": "structure_aware", "chunking_version": "v1"}),
        _FakeWeaviateObj("u2", {"chunk_id": "c2", "text": "two", "source": "s.pdf", "start_offset": 4, "end_offset": 7, "start_page": 1, "end_page": 1, "chunking_strategy": "fixed_character", "chunking_version": "v2"}),
    ]
    manifest = export_weaviate_chunk_manifest(
        _FakeWeaviateClient(objs), "MixedCollection",
        chunking_config={"strategy": "must_not_be_used", "chunk_size": 800, "chunk_overlap": 160},
    )
    assert manifest.chunking_config == {
        "strategy": None, "version": None, "chunk_size": None, "chunk_overlap": None,
    }
    assert manifest.notes["chunking_config_provenance"] == "mixed_observed_from_weaviate_object_metadata"
    assert manifest.notes["observed_chunking_strategy_counts"] == {"fixed_character": 1, "structure_aware": 1}
    assert manifest.notes["chunking_metadata_object_coverage"]["chunking_strategy"] == {"present": 2, "missing": 0}


def test_weaviate_manifest_export_does_not_infer_chunking_when_metadata_missing():
    objs = [
        _FakeWeaviateObj("u1", {"chunk_id": "c1", "text": "one", "source": "s.pdf", "start_offset": 0, "end_offset": 3, "start_page": 1, "end_page": 1}),
    ]
    manifest = export_weaviate_chunk_manifest(
        _FakeWeaviateClient(objs), "UnknownCollection",
        chunking_config={"strategy": "fixed_character", "chunk_size": 800, "chunk_overlap": 160},
    )
    assert manifest.chunking_config == {
        "strategy": None, "version": None, "chunk_size": None, "chunk_overlap": None,
    }
    assert manifest.notes["chunking_config_provenance"] == "not_stored_in_weaviate_object_metadata"
    assert manifest.notes["chunking_metadata_object_coverage"]["chunking_strategy"] == {"present": 0, "missing": 1}


def test_expanded_context_metrics_separate_initial_and_added_evidence_coverage():
    from types import SimpleNamespace
    from evaluation.benchmark.metrics import compute_expanded_context_metrics

    chunks = [
        SimpleNamespace(chunk_id="initial", source="s.pdf", start_offset=0, end_offset=10),
        SimpleNamespace(chunk_id="expanded", source="s.pdf", start_offset=10, end_offset=20),
        SimpleNamespace(chunk_id="irrelevant", source="s.pdf", start_offset=30, end_offset=40),
    ]
    evidence = [
        {"evidence_id": "E1", "question_id": "Q1", "source": "s.pdf", "start_offset": 2, "end_offset": 5},
        {"evidence_id": "E2", "question_id": "Q1", "source": "s.pdf", "start_offset": 12, "end_offset": 15},
    ]
    result = compute_expanded_context_metrics(["initial"], ["expanded", "irrelevant"], chunks, evidence)
    assert result["initial_retrieval"]["evidence_coverage"] == 0.5
    assert result["expanded_only"]["evidence_coverage"] == 0.5
    assert result["assembled_context"]["evidence_coverage"] == 1.0
    assert result["additional_evidence_ids_covered"] == ["E2"]
    assert result["assembled_context"]["relevant_chunk_count"] == 2


def test_weaviate_runtime_comparison_does_not_require_unstored_chunk_size_or_overlap():
    from evaluation.benchmark.runtime_config import execution_critical_fields

    expected = {
        "backend": "weaviate",
        "retrieval": {"retrieval_mode": "hybrid"},
    }
    actual = {"backend": "weaviate", "retrieval": {"retrieval_mode": "hybrid"}}
    fields = execution_critical_fields(expected, actual)
    assert "chunking.strategy" in fields
    assert "chunking.chunk_size" not in fields
    assert "chunking.chunk_overlap" not in fields
