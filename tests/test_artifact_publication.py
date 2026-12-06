import json
import os
from pathlib import Path

import pytest

from src.rag_core.chunker import StructureAwareChunker
from src.rag_core.document import Page, SourceDocument
from src.rag_core.ingestion_artifacts import (
    ALLOWED_S3_STATUSES,
    ARTIFACT_ENVELOPE_SCHEMA_VERSION_V1,
    DETERMINISTIC_ORDERING_VERSION_V1,
    INGESTION_CONTRACT_VERSION,
    INGESTION_MANIFEST_SCHEMA_VERSION_V1,
    INGESTION_STATUS_ARTIFACTS_GENERATED,
    INGESTION_STATUS_ARTIFACTS_VALIDATED,
    INGESTION_STATUS_FAILED,
    INGESTION_STATUS_INTERRUPTED,
    INGESTION_STATUS_PENDING,
    PAYLOAD_HASH_RULE_CANONICAL_LOGICAL_PAYLOAD,
    RECORD_FORMAT_JSONL,
    REQUIRED_ARTIFACT_FILES,
    RUN_CONTRACT_PAYLOAD_VERSION_V1,
    S3ValidationError,
    build_canonical_logical_payload,
    build_relationship_logical_payload,
    build_retrieval_part_logical_payload,
    build_run_contract_payload_v3,
    compare_run_contract_deterministic_fields,
    compute_artifact_content_hash,
    compute_run_contract_hash_v3,
    prehash_validate_artifacts,
    validate_manifest_artifact_refs,
    validate_reconstruction,
    validate_reconstruction_metadata_only,
)
from src.rag_core.artifact_publication import (
    ArtifactConflictError,
    ArtifactPublicationError,
    acquire_publish_lock,
    atomic_write_json,
    atomic_write_jsonl,
    generate_local_ingestion_artifacts,
    publish_temp_run_dir_atomic,
    verify_existing_run,
)
from src.rag_core.ingestion_identity import (
    ID_SCHEME_VERSION,
    UUID_SCHEME_VERSION,
    build_source_fingerprint,
)
from src.rag_core.relationships import build_relationship_graph


def _doc():
    text = (
        "ARTICLE-1: TEST\n\n"
        "1.1 First clause.\n\n"
        "Body paragraph one. " + ("alpha " * 40) + "\n\n"
        "1.1.1 Child clause.\n\n"
        "Child body. " + ("beta " * 20) + "\n\n"
        "1.2 Second clause refers to 1.1.1.\n\n"
        "Second body. " + ("gamma " * 20)
    )
    return SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])


def _canonical_records(result):
    recs = []
    for cc in result.canonical_clauses:
        recs.append({
            "artifact_schema_version": "1.0.0-s1",
            "canonical_id": cc.canonical_id,
            "canonical_record_id": cc.canonical_id,
            "canonical_clause_id": cc.clause_id,
            "clause_id": cc.clause_id,
            "source": cc.source,
            "heading": cc.heading,
            "heading_ancestry": cc.heading_ancestry,
            "start_offset": cc.start_offset,
            "end_offset": cc.end_offset,
            "start_page": cc.start_page,
            "end_page": cc.end_page,
            "text": cc.text,
            "text_hash": cc.text_hash,
            "retrieval_part_ids": list(cc.retrieval_chunk_ids),
            "part_count": cc.part_count,
            "split_reason": cc.split_reason,
            "embedding_limit_exceeded": cc.embedding_limit_exceeded,
        })
    return recs


def _retrieval_records(result):
    recs = []
    for p in result.retrieval_chunks:
        recs.append({
            "artifact_schema_version": "1.0.0-s1",
            "chunk_id": p.chunk_id,
            "canonical_id": p.canonical_record_id,
            "canonical_record_id": p.canonical_record_id,
            "canonical_clause_id": p.canonical_clause_id or p.clause_id,
            "clause_id": p.clause_id,
            "source": p.source,
            "text": p.text,
            "start_offset": p.start_offset,
            "end_offset": p.end_offset,
            "start_page": p.start_page,
            "end_page": p.end_page,
            "continuation_index": p.continuation_index,
            "continuation_count": p.continuation_count,
            "heading_ancestry": p.heading_ancestry,
            "split_reason": p.split_reason,
            "embedding_limit_exceeded": p.embedding_limit_exceeded,
            "text_hash": p.text_hash,
        })
    return recs


def _base_inputs(max_chars=200):
    doc = _doc()
    result = StructureAwareChunker(max_chars=max_chars).chunk(doc)
    canon = _canonical_records(result)
    parts = _retrieval_records(result)
    graph = build_relationship_graph(list(result))
    sf = build_source_fingerprint(corpus_id="satcom-ngp", document_id="LAW-INS-004-v1.1", source_sha256="a" * 64, source_size_bytes=len(doc.text.encode("utf-8")))
    return {
        "doc": doc,
        "result": result,
        "canonical_records": canon,
        "retrieval_records": parts,
        "relationship_graph": graph,
        "source_fingerprint": sf,
        "chunker_config": {"strategy": "structure_aware", "max_chars": max_chars, "chunking_version": "hierarchical_clause_reference_v1"},
        "embedding_config": {"provider": "local", "model": "test-embed", "dimension": 384},
        "vectorizer_config": {"provider": "none", "source_properties": ["embedding_text", "heading_ancestry", "heading", "section", "article", "text"]},
        "target_collection_name": "SatcomNgpS3Test",
        "weaviate_schema_version": "weaviate_schema:v1",
        "artifact_schema_version": "1.0.0-s1",
        "relationship_artifact_version": "2.0.0-s1",
        "contract_version": INGESTION_CONTRACT_VERSION,
        "run_contract_payload_version": RUN_CONTRACT_PAYLOAD_VERSION_V1,
        "id_scheme_version": ID_SCHEME_VERSION,
        "uuid_scheme_version": UUID_SCHEME_VERSION,
        "artifact_envelope_schema_version": ARTIFACT_ENVELOPE_SCHEMA_VERSION_V1,
        "ingestion_manifest_schema_version": INGESTION_MANIFEST_SCHEMA_VERSION_V1,
        "record_format": RECORD_FORMAT_JSONL,
        "payload_hash_rule": PAYLOAD_HASH_RULE_CANONICAL_LOGICAL_PAYLOAD,
        "deterministic_ordering_version": DETERMINISTIC_ORDERING_VERSION_V1,
        "created_at": "2026-11-27T00:00:00Z",
        "producer": "s3-test",
    }


def _split_inputs(max_chars=120):
    body = "\n\n".join(["Paragraph %d. %s" % (i, "word " * 25) for i in range(6)])
    text = "ARTICLE-1: TEST\n\n1.1 Long clause.\n\n" + body
    doc = SourceDocument(source="synthetic.pdf", pages=[Page(page_number=1, text=text, start_char=0, end_char=len(text))])
    result = StructureAwareChunker(max_chars=max_chars).chunk(doc)
    canon = _canonical_records(result)
    parts = _retrieval_records(result)
    graph = build_relationship_graph(list(result))
    sf = build_source_fingerprint(corpus_id="satcom-ngp", document_id="LAW-INS-004-v1.1", source_sha256="b" * 64, source_size_bytes=len(doc.text.encode("utf-8")))
    return {
        "doc": doc, "result": result, "canonical_records": canon, "retrieval_records": parts, "relationship_graph": graph,
        "source_fingerprint": sf,
        "chunker_config": {"strategy": "structure_aware", "max_chars": max_chars, "chunking_version": "hierarchical_clause_reference_v1"},
        "embedding_config": {"provider": "local", "model": "test-embed", "dimension": 384},
        "vectorizer_config": {"provider": "none", "source_properties": ["embedding_text", "heading_ancestry", "heading", "section", "article", "text"]},
        "target_collection_name": "SatcomNgpS3Test",
        "weaviate_schema_version": "weaviate_schema:v1",
        "artifact_schema_version": "1.0.0-s1",
        "relationship_artifact_version": "2.0.0-s1",
        "contract_version": INGESTION_CONTRACT_VERSION,
        "run_contract_payload_version": RUN_CONTRACT_PAYLOAD_VERSION_V1,
        "id_scheme_version": ID_SCHEME_VERSION,
        "uuid_scheme_version": UUID_SCHEME_VERSION,
        "artifact_envelope_schema_version": ARTIFACT_ENVELOPE_SCHEMA_VERSION_V1,
        "ingestion_manifest_schema_version": INGESTION_MANIFEST_SCHEMA_VERSION_V1,
        "record_format": RECORD_FORMAT_JSONL,
        "payload_hash_rule": PAYLOAD_HASH_RULE_CANONICAL_LOGICAL_PAYLOAD,
        "deterministic_ordering_version": DETERMINISTIC_ORDERING_VERSION_V1,
        "created_at": "2026-11-27T00:00:00Z",
        "producer": "s3-test",
    }


def _publish(base, tmp_path, run_id="run1", **overrides):
    kwargs = {
        "runs_root": tmp_path / "runs",
        "run_id": run_id,
        "document_text": base["doc"].text,
        "canonical_records": base["canonical_records"],
        "retrieval_records": base["retrieval_records"],
        "relationship_graph": base["relationship_graph"],
        "source_fingerprint": base["source_fingerprint"],
        "chunker_config": base["chunker_config"],
        "embedding_config": base["embedding_config"],
        "vectorizer_config": base["vectorizer_config"],
        "target_collection_name": base["target_collection_name"],
        "weaviate_schema_version": base["weaviate_schema_version"],
        "artifact_schema_version": base["artifact_schema_version"],
        "relationship_artifact_version": base["relationship_artifact_version"],
        "contract_version": base["contract_version"],
        "run_contract_payload_version": base["run_contract_payload_version"],
        "id_scheme_version": base["id_scheme_version"],
        "uuid_scheme_version": base["uuid_scheme_version"],
        "artifact_envelope_schema_version": base["artifact_envelope_schema_version"],
        "ingestion_manifest_schema_version": base["ingestion_manifest_schema_version"],
        "record_format": base["record_format"],
        "payload_hash_rule": base["payload_hash_rule"],
        "deterministic_ordering_version": base["deterministic_ordering_version"],
        "created_at": base["created_at"],
        "producer": base["producer"],
    }
    kwargs.update(overrides)
    return generate_local_ingestion_artifacts(**kwargs)


def test_deterministic_output_across_repeated_equivalent_inputs(tmp_path):
    base = _base_inputs(max_chars=200)
    r1 = _publish(base, tmp_path / "a", run_id="run1")
    r2 = _publish(base, tmp_path / "b", run_id="run1")
    assert r1["ok"] and r1["published"]
    assert r2["ok"] and r2["published"]
    assert r1["run_contract_hash"] == r2["run_contract_hash"]
    assert r1["artifact_hashes"] == r2["artifact_hashes"]
    # compare logical artifact content hashes and manifest/run_contract hashes
    for k in ["canonical_clauses.jsonl", "retrieval_parts.jsonl", "relationship_graph.json", "run_contract.json"]:
        a = (Path(r1["final_dir"]) / k).read_text(encoding="utf-8")
        b = (Path(r2["final_dir"]) / k).read_text(encoding="utf-8")
        # JSONL formatting may be incidental, but our writer is deterministic; logical hashes must match
        assert a == b
    # envelope hashes equal
    for k in ["canonical_clauses.envelope.json", "retrieval_parts.envelope.json", "relationship_graph.envelope.json", "run_contract.envelope.json"]:
        ea = json.loads((Path(r1["final_dir"]) / k).read_text(encoding="utf-8"))
        eb = json.loads((Path(r2["final_dir"]) / k).read_text(encoding="utf-8"))
        assert ea["content_hash"] == eb["content_hash"]
        assert ea["run_contract_hash"] == eb["run_contract_hash"]


def test_canonical_logical_payload_hash_independent_of_jsonl_formatting(tmp_path):
    base = _base_inputs(max_chars=200)
    logical = build_canonical_logical_payload(records=base["canonical_records"], artifact_schema_version="1.0.0-s1")
    h1 = compute_artifact_content_hash(logical)
    # write JSONL in different formatting
    p1 = tmp_path / "a.jsonl"
    p2 = tmp_path / "b.jsonl"
    with p1.open("w", encoding="utf-8") as f:
        for r in logical["records"]:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(", ", ": ")) + "\n")
    with p2.open("w", encoding="utf-8") as f:
        for r in logical["records"]:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    recs1 = [json.loads(line) for line in p1.read_text(encoding="utf-8").splitlines() if line.strip()]
    recs2 = [json.loads(line) for line in p2.read_text(encoding="utf-8").splitlines() if line.strip()]
    h2 = compute_artifact_content_hash(build_canonical_logical_payload(records=recs1, artifact_schema_version="1.0.0-s1"))
    h3 = compute_artifact_content_hash(build_canonical_logical_payload(records=recs2, artifact_schema_version="1.0.0-s1"))
    assert h1 == h2 == h3


def test_contract_hash_reproducible_and_sensitive(tmp_path):
    base = _base_inputs(max_chars=200)
    r1 = _publish(base, tmp_path / "a", run_id="run1")
    r2 = _publish(base, tmp_path / "b", run_id="run1")
    assert r1["run_contract_hash"] == r2["run_contract_hash"]

    base2 = _base_inputs(max_chars=200)
    base2["chunker_config"] = {**base2["chunker_config"], "max_chars": 201}
    r3 = _publish(base2, tmp_path / "c", run_id="run1")
    assert r3["ok"]
    assert r3["run_contract_hash"] != r1["run_contract_hash"]


def test_source_fingerprint_reconstruction_including_optional_uri(tmp_path):
    base = _base_inputs(max_chars=200)
    sf = build_source_fingerprint(
        corpus_id="satcom-ngp",
        document_id="LAW-INS-004-v1.1",
        source_sha256="a" * 64,
        source_size_bytes=len(base["doc"].text.encode("utf-8")),
        source_uri="s3://bucket/satcom-ngp/LAW-INS-004-v1.1.pdf",
    )
    r = _publish(base, tmp_path, run_id="run1", source_fingerprint=sf)
    assert r["ok"]
    rc = json.loads((Path(r["final_dir"]) / "run_contract.json").read_text(encoding="utf-8"))
    assert rc["source_fingerprint_schema_version"] == "source_fingerprint:v1"
    assert rc["source_uri"] == "s3://bucket/satcom-ngp/LAW-INS-004-v1.1.pdf"
    # recompute
    from src.rag_core.ingestion_artifacts import compute_source_fingerprint_digest_from_fields
    assert compute_source_fingerprint_digest_from_fields(rc) == rc["source_fingerprint"]


def test_successful_atomic_publication_creates_required_files(tmp_path):
    base = _base_inputs(max_chars=200)
    r = _publish(base, tmp_path, run_id="run1")
    assert r["ok"]
    assert r["published"] is True
    assert r["verified_existing"] is False
    assert r["status"] == INGESTION_STATUS_ARTIFACTS_VALIDATED
    final = Path(r["final_dir"])
    for name in REQUIRED_ARTIFACT_FILES.values():
        assert (final / name).exists()
    manifest = json.loads((final / "ingestion_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == INGESTION_STATUS_ARTIFACTS_VALIDATED
    assert manifest["run_contract_hash"] == r["run_contract_hash"]
    # lock retained
    assert (tmp_path / "runs" / ".publish_run1.lock").exists()
    # no temp dir remains as temp name? publish renames temp to final; temp dir should not exist
    assert not any(p.name.startswith(".tmp_ingestion_run_run1_") for p in (tmp_path / "runs").iterdir() if p.is_dir())


def test_full_document_reconstruction(tmp_path):
    base = _base_inputs(max_chars=200)
    recon = validate_reconstruction(
        canonical_records=base["canonical_records"],
        retrieval_records=base["retrieval_records"],
        document_text=base["doc"].text,
    )
    assert recon["ok"]
    assert recon["full_validation_performed"] is True


def test_metadata_only_validation_cannot_publish(tmp_path):
    base = _base_inputs(max_chars=200)
    # metadata-only flag
    r = _publish(base, tmp_path, run_id="run1", allow_metadata_only_reconstruction=True)
    assert r["published"] is False
    assert r["status"] == INGESTION_STATUS_FAILED
    assert r["diagnostic_only"] is True
    assert not (tmp_path / "runs" / "run1").exists()
    assert not (tmp_path / "runs" / ".publish_run1.lock").exists()
    # missing document_text
    r2 = _publish(base, tmp_path / "b", run_id="run2", document_text=None)
    assert r2["published"] is False
    assert r2["status"] != INGESTION_STATUS_ARTIFACTS_VALIDATED
    assert not (tmp_path / "b" / "runs" / "run2").exists()


def test_missing_orphaned_reordered_incorrectly_mapped_parts_fail(tmp_path):
    base = _split_inputs(max_chars=120)
    # missing part
    bad = [r for r in base["retrieval_records"] if r != base["retrieval_records"][0]]
    pre = prehash_validate_artifacts(
        canonical_records=base["canonical_records"], retrieval_records=bad,
        relationship_graph=base["relationship_graph"], document_text=base["doc"].text,
    )
    assert not pre["ok"]
    # duplicated part id
    dup = list(base["retrieval_records"]) + [dict(base["retrieval_records"][0])]
    pre = prehash_validate_artifacts(
        canonical_records=base["canonical_records"], retrieval_records=dup,
        relationship_graph=base["relationship_graph"], document_text=base["doc"].text,
    )
    assert not pre["ok"]
    # orphaned part / incorrect mapping
    bad2 = [dict(r) for r in base["retrieval_records"]]
    bad2[0]["canonical_id"] = "bogus"
    bad2[0]["canonical_record_id"] = "bogus"
    pre = prehash_validate_artifacts(
        canonical_records=base["canonical_records"], retrieval_records=bad2,
        relationship_graph=base["relationship_graph"], document_text=base["doc"].text,
    )
    assert not pre["ok"]
    # reordered continuation index mismatch
    bad3 = [dict(r) for r in base["retrieval_records"]]
    tampered = False
    for c in base["canonical_records"]:
        if c["part_count"] > 1:
            ids = c["retrieval_part_ids"]
            for r in bad3:
                if r["chunk_id"] == ids[0]:
                    r["continuation_index"] = 1
                if r["chunk_id"] == ids[1]:
                    r["continuation_index"] = 0
            tampered = True
            break
    assert tampered, "test fixture must include split canonical"
    pre = prehash_validate_artifacts(
        canonical_records=base["canonical_records"], retrieval_records=bad3,
        relationship_graph=base["relationship_graph"], document_text=base["doc"].text,
    )
    assert not pre["ok"]


def test_continuation_and_offset_errors_fail(tmp_path):
    base = _split_inputs(max_chars=120)
    bad = [dict(r) for r in base["retrieval_records"]]
    tampered = False
    for c in base["canonical_records"]:
        if c["part_count"] > 1:
            cid = c["canonical_id"]
            cparts = sorted([r for r in bad if r["canonical_id"] == cid], key=lambda x: x["continuation_index"])
            cparts[1]["start_offset"] = cparts[1]["start_offset"] + 1
            cparts[1]["text"] = base["doc"].text[cparts[1]["start_offset"]:cparts[1]["end_offset"]]
            cparts[1]["text_hash"] = __import__("hashlib").sha256(cparts[1]["text"].encode("utf-8")).hexdigest()
            tampered = True
            break
    assert tampered, "test fixture must include split canonical"
    recon = validate_reconstruction(canonical_records=base["canonical_records"], retrieval_records=bad, document_text=base["doc"].text)
    assert not recon["ok"]


def test_relationship_edge_ordering_dedupe_and_conflict(tmp_path):
    base = _base_inputs(max_chars=200)
    rel = build_relationship_logical_payload(relationship_graph=base["relationship_graph"], artifact_schema_version="1.0.0-s1")
    rel2 = build_relationship_logical_payload(relationship_graph=dict(base["relationship_graph"]), artifact_schema_version="1.0.0-s1")
    assert compute_artifact_content_hash(rel) == compute_artifact_content_hash(rel2)
    # conflicting duplicate semantic edge in flat edges
    g = json.loads(json.dumps(base["relationship_graph"]))
    if g.get("edges"):
        e = dict(g["edges"][0])
        e2 = dict(e)
        e2["metadata"] = {**(e.get("metadata") or {}), "conflict": True}
        g["edges"] = g["edges"] + [e2]
        with pytest.raises(S3ValidationError):
            build_relationship_logical_payload(relationship_graph=g, artifact_schema_version="1.0.0-s1")


def test_invalid_noncanonicalizable_metadata_fails(tmp_path):
    base = _base_inputs(max_chars=200)
    g = json.loads(json.dumps(base["relationship_graph"]))
    if g.get("edges"):
        g["edges"][0].setdefault("metadata", {})["bad"] = {1, 2}
        with pytest.raises(Exception):
            build_relationship_logical_payload(relationship_graph=g, artifact_schema_version="1.0.0-s1")


def test_identity_collision_detected(tmp_path):
    base = _base_inputs(max_chars=200)
    bad = [dict(r) for r in base["canonical_records"]]
    if len(bad) >= 2:
        bad[1] = dict(bad[1])
        bad[1]["canonical_id"] = bad[0]["canonical_id"]
        bad[1]["canonical_record_id"] = bad[0]["canonical_id"]
        pre = prehash_validate_artifacts(
            canonical_records=bad, retrieval_records=base["retrieval_records"],
            relationship_graph=base["relationship_graph"], document_text=base["doc"].text,
        )
        assert not pre["ok"]


def test_envelope_manifest_hash_consistency(tmp_path):
    base = _base_inputs(max_chars=200)
    r = _publish(base, tmp_path, run_id="run1")
    assert r["ok"]
    final = Path(r["final_dir"])
    manifest = json.loads((final / "ingestion_manifest.json").read_text(encoding="utf-8"))
    rc = json.loads((final / "run_contract.json").read_text(encoding="utf-8"))
    rc_hash = compute_run_contract_hash_v3(rc)
    assert manifest["run_contract_hash"] == rc_hash
    for env_name in ["canonical_clauses.envelope.json", "retrieval_parts.envelope.json", "relationship_graph.envelope.json", "run_contract.envelope.json"]:
        env = json.loads((final / env_name).read_text(encoding="utf-8"))
        assert env["run_contract_hash"] == rc_hash


def test_existing_final_dir_never_overwritten(tmp_path):
    base = _base_inputs(max_chars=200)
    r1 = _publish(base, tmp_path, run_id="run1")
    assert r1["ok"]
    final = Path(r1["final_dir"])
    marker = final / "marker.txt"
    marker.write_text("keep", encoding="utf-8")
    # try publish again without verify_existing
    with pytest.raises(ArtifactConflictError):
        _publish(base, tmp_path, run_id="run1")
    assert marker.read_text(encoding="utf-8") == "keep"


def test_concurrent_lock_acquisition_fails_closed(tmp_path):
    runs_root = tmp_path / "runs"
    runs_root.mkdir(parents=True)
    lock1 = acquire_publish_lock(runs_root=runs_root, run_id="run1", metadata={"run_id": "run1"})
    assert lock1.exists()
    with pytest.raises(ArtifactConflictError):
        acquire_publish_lock(runs_root=runs_root, run_id="run1", metadata={"run_id": "run1"})


def test_failure_before_publication_leaves_no_final_dir_and_retains_diagnostics(tmp_path):
    base = _base_inputs(max_chars=200)
    # break reconstruction by tampering part text/hash
    bad_parts = [dict(r) for r in base["retrieval_records"]]
    bad_parts[0]["text"] = bad_parts[0]["text"] + "X"
    bad_parts[0]["text_hash"] = __import__("hashlib").sha256(bad_parts[0]["text"].encode("utf-8")).hexdigest()
    r = _publish(base, tmp_path, run_id="run1", retrieval_records=bad_parts)
    assert r["ok"] is False
    assert r["published"] is False
    assert not (tmp_path / "runs" / "run1").exists()
    # temp dir and lock retained
    assert (tmp_path / "runs" / ".publish_run1.lock").exists()
    tmp_dirs = [p for p in (tmp_path / "runs").iterdir() if p.is_dir() and p.name.startswith(".tmp_ingestion_run_run1_")]
    assert len(tmp_dirs) >= 1
    # diagnostics retained
    diag = tmp_dirs[0] / "failure_diagnostics.json"
    assert diag.exists() or (tmp_dirs[0] / "validation_report.json").exists()


def test_verify_existing_accepts_identical_inputs_without_writing(tmp_path):
    base = _base_inputs(max_chars=200)
    r1 = _publish(base, tmp_path, run_id="run1")
    assert r1["ok"]
    final = Path(r1["final_dir"])
    before = {p.name: p.stat().st_mtime_ns for p in final.iterdir()}
    r2 = _publish(base, tmp_path, run_id="run1", verify_existing=True)
    assert r2["ok"]
    assert r2["published"] is True
    assert r2["verified_existing"] is True
    assert r2["status"] == INGESTION_STATUS_ARTIFACTS_VALIDATED
    after = {p.name: p.stat().st_mtime_ns for p in final.iterdir()}
    assert before == after
    # lock still retained
    assert (tmp_path / "runs" / ".publish_run1.lock").exists()


def test_verify_existing_rejects_altered_inputs_and_metadata_only(tmp_path):
    base = _base_inputs(max_chars=200)
    r1 = _publish(base, tmp_path, run_id="run1")
    assert r1["ok"]
    # altered input
    base2 = _base_inputs(max_chars=200)
    base2["chunker_config"] = {**base2["chunker_config"], "max_chars": 201}
    with pytest.raises(ArtifactConflictError):
        _publish(base2, tmp_path, run_id="run1", verify_existing=True)
    # metadata-only verify not accepted
    r3 = _publish(base, tmp_path, run_id="run1", verify_existing=True, allow_metadata_only_reconstruction=True)
    assert r3["published"] is False
    assert r3["status"] != INGESTION_STATUS_ARTIFACTS_VALIDATED
    r4 = _publish(base, tmp_path, run_id="run1", verify_existing=True, document_text=None)
    assert r4["published"] is False
    assert r4["status"] != INGESTION_STATUS_ARTIFACTS_VALIDATED


def test_run_contract_builder_strictness(tmp_path):
    base = _base_inputs(max_chars=200)
    # build a valid payload through normal path first
    r = _publish(base, tmp_path, run_id="run1")
    assert r["ok"]
    rc = json.loads((Path(r["final_dir"]) / "run_contract.json").read_text(encoding="utf-8"))

    # missing required field
    bad = dict(rc)
    bad.pop("deterministic_ordering_version")
    with pytest.raises(S3ValidationError):
        compute_run_contract_hash_v3(bad)

    # excluded field
    bad2 = dict(rc)
    bad2["run_id"] = "should-not-be-here"
    with pytest.raises(S3ValidationError):
        compute_run_contract_hash_v3(bad2)

    # builder missing required arg
    kwargs = dict(
        contract_version=base["contract_version"],
        run_contract_payload_version=base["run_contract_payload_version"],
        id_scheme_version=base["id_scheme_version"],
        uuid_scheme_version=base["uuid_scheme_version"],
        artifact_envelope_schema_version=base["artifact_envelope_schema_version"],
        ingestion_manifest_schema_version=base["ingestion_manifest_schema_version"],
        source_fingerprint=base["source_fingerprint"],
        chunker_config=base["chunker_config"],
        embedding_config=base["embedding_config"],
        vectorizer_config=base["vectorizer_config"],
        weaviate_schema_version=base["weaviate_schema_version"],
        target_collection_name=base["target_collection_name"],
        artifact_schema_version=base["artifact_schema_version"],
        relationship_artifact_version=base["relationship_artifact_version"],
        canonical_content_hash="a" * 64,
        retrieval_part_content_hash="b" * 64,
        relationship_content_hash="c" * 64,
        expected_canonical_count=1,
        expected_retrieval_part_count=1,
        expected_clause_edge_count=0,
        expected_continuation_edge_count=0,
        record_format=base["record_format"],
        payload_hash_rule=base["payload_hash_rule"],
        deterministic_ordering_version=base["deterministic_ordering_version"],
    )
    kwargs.pop("deterministic_ordering_version")
    with pytest.raises(TypeError):
        build_run_contract_payload_v3(**kwargs)


def test_orchestration_api_requires_explicit_contract_fields(tmp_path):
    base = _base_inputs(max_chars=200)
    with pytest.raises(TypeError):
        generate_local_ingestion_artifacts(
            runs_root=tmp_path / "runs",
            run_id="run1",
            document_text=base["doc"].text,
            canonical_records=base["canonical_records"],
            retrieval_records=base["retrieval_records"],
            relationship_graph=base["relationship_graph"],
            source_fingerprint=base["source_fingerprint"],
            chunker_config=base["chunker_config"],
            embedding_config=base["embedding_config"],
            vectorizer_config=base["vectorizer_config"],
            target_collection_name=base["target_collection_name"],
            weaviate_schema_version=base["weaviate_schema_version"],
            artifact_schema_version=base["artifact_schema_version"],
            relationship_artifact_version=base["relationship_artifact_version"],
            # missing deterministic contract fields intentionally
            created_at=base["created_at"],
            producer=base["producer"],
        )


def test_publish_fails_closed_when_no_overwrite_not_guaranteed(tmp_path, monkeypatch):
    import src.rag_core.artifact_publication as ap
    base = _base_inputs(max_chars=200)

    def boom(*args, **kwargs):
        raise ArtifactPublicationError("no-overwrite not guaranteed")

    monkeypatch.setattr(ap, "_no_overwrite_rename_dir", boom)
    r = _publish(base, tmp_path, run_id="run1")
    assert r["ok"] is False
    assert r["published"] is False
    assert not (tmp_path / "runs" / "run1").exists()
    # lock/temp retained
    assert (tmp_path / "runs" / ".publish_run1.lock").exists()


def test_windows_dir_fsync_does_not_overclaim_crash_durability(tmp_path):
    from src.rag_core.artifact_publication import fsync_dir_best_effort
    res = fsync_dir_best_effort(tmp_path)
    assert "crash_durability_claimed" in res
    assert res["crash_durability_claimed"] is False


def test_metadata_only_prehash_reports_not_publication_eligible(tmp_path):
    base = _base_inputs(max_chars=200)
    pre = prehash_validate_artifacts(
        canonical_records=base["canonical_records"],
        retrieval_records=base["retrieval_records"],
        relationship_graph=base["relationship_graph"],
        document_text=None,
        allow_metadata_only_reconstruction=True,
    )
    assert pre["full_validation_performed"] is False
    assert pre["successful_publication_allowed"] is False
    assert pre["metadata_only_requested"] is True

def test_verify_existing_rejects_non_final_manifest_statuses(tmp_path):
    base = _base_inputs(max_chars=200)
    r1 = _publish(base, tmp_path, run_id="run1")
    assert r1["ok"]
    final = Path(r1["final_dir"])
    manifest_path = final / "ingestion_manifest.json"
    original = manifest_path.read_text(encoding="utf-8")
    before = {p.name: p.stat().st_mtime_ns for p in final.iterdir()}

    bad_statuses = [
        INGESTION_STATUS_PENDING,
        INGESTION_STATUS_ARTIFACTS_GENERATED,
        INGESTION_STATUS_FAILED,
        INGESTION_STATUS_INTERRUPTED,
        "unknown_status",
        None,
        "",
    ]
    for bad in bad_statuses:
        m = json.loads(original)
        if bad is None:
            m.pop("status", None)
        else:
            m["status"] = bad
        manifest_path.write_text(json.dumps(m, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(ArtifactConflictError):
            _publish(base, tmp_path, run_id="run1", verify_existing=True)
        after = {p.name: p.stat().st_mtime_ns for p in final.iterdir()}
        # only manifest changed by this test tamper; restore and verify others unchanged
        after.pop("ingestion_manifest.json", None)
        before_wo = dict(before)
        before_wo.pop("ingestion_manifest.json", None)
        assert after == before_wo
        manifest_path.write_text(original, encoding="utf-8")


def test_manifest_artifact_refs_validation_rejects_tampering(tmp_path):
    base = _base_inputs(max_chars=200)
    r1 = _publish(base, tmp_path, run_id="run1")
    assert r1["ok"]
    final = Path(r1["final_dir"])
    manifest_path = final / "ingestion_manifest.json"
    original = json.loads(manifest_path.read_text(encoding="utf-8"))

    def _tamper_and_expect_failure(mutator):
        m = json.loads(json.dumps(original))
        mutator(m)
        manifest_path.write_text(json.dumps(m, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(ArtifactConflictError):
            _publish(base, tmp_path, run_id="run1", verify_existing=True)
        manifest_path.write_text(json.dumps(original, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # missing artifact reference
    _tamper_and_expect_failure(lambda m: m["artifact_refs"].pop(0))
    # duplicate artifact type
    _tamper_and_expect_failure(lambda m: m["artifact_refs"].append(dict(m["artifact_refs"][0])))
    # incorrect artifact path
    _tamper_and_expect_failure(lambda m: m["artifact_refs"].__setitem__(0, {**m["artifact_refs"][0], "path": "wrong.jsonl"}))
    # altered content hash
    _tamper_and_expect_failure(lambda m: m["artifact_refs"].__setitem__(0, {**m["artifact_refs"][0], "content_hash": "0" * 64}))
    # altered envelope reference
    _tamper_and_expect_failure(lambda m: m["artifact_refs"].__setitem__(0, {**m["artifact_refs"][0], "envelope": "wrong.envelope.json"}))
    # unexpected reference
    _tamper_and_expect_failure(lambda m: m["artifact_refs"].append({"type": "unexpected", "path": "u.json", "envelope": "u.env.json", "content_hash": "1" * 64}))
    # malformed artifact reference
    _tamper_and_expect_failure(lambda m: m["artifact_refs"].__setitem__(0, "bad"))
    # manifest run-contract hash mismatch
    _tamper_and_expect_failure(lambda m: m.__setitem__("run_contract_hash", "f" * 64))


def test_manifest_artifact_refs_missing_files_rejected(tmp_path):
    base = _base_inputs(max_chars=200)
    r1 = _publish(base, tmp_path, run_id="run1")
    assert r1["ok"]
    final = Path(r1["final_dir"])
    # missing artifact file
    target = final / "canonical_clauses.jsonl"
    backup = target.read_text(encoding="utf-8")
    target.unlink()
    try:
        with pytest.raises(ArtifactConflictError):
            _publish(base, tmp_path, run_id="run1", verify_existing=True)
    finally:
        target.write_text(backup, encoding="utf-8")
    # missing envelope file
    target = final / "canonical_clauses.envelope.json"
    backup = target.read_text(encoding="utf-8")
    target.unlink()
    try:
        with pytest.raises(ArtifactConflictError):
            _publish(base, tmp_path, run_id="run1", verify_existing=True)
    finally:
        target.write_text(backup, encoding="utf-8")


def _build_valid_run_contract(base):
    norm_canon = build_canonical_logical_payload(records=base["canonical_records"], artifact_schema_version=base["artifact_schema_version"])
    norm_parts = build_retrieval_part_logical_payload(records=base["retrieval_records"], artifact_schema_version=base["artifact_schema_version"])
    norm_rel = build_relationship_logical_payload(relationship_graph=base["relationship_graph"], artifact_schema_version=base["artifact_schema_version"])
    return build_run_contract_payload_v3(
        contract_version=base["contract_version"],
        run_contract_payload_version=base["run_contract_payload_version"],
        id_scheme_version=base["id_scheme_version"],
        uuid_scheme_version=base["uuid_scheme_version"],
        artifact_envelope_schema_version=base["artifact_envelope_schema_version"],
        ingestion_manifest_schema_version=base["ingestion_manifest_schema_version"],
        source_fingerprint=base["source_fingerprint"],
        chunker_config=base["chunker_config"],
        embedding_config=base["embedding_config"],
        vectorizer_config=base["vectorizer_config"],
        weaviate_schema_version=base["weaviate_schema_version"],
        target_collection_name=base["target_collection_name"],
        artifact_schema_version=base["artifact_schema_version"],
        relationship_artifact_version=base["relationship_artifact_version"],
        canonical_content_hash=compute_artifact_content_hash(norm_canon),
        retrieval_part_content_hash=compute_artifact_content_hash(norm_parts),
        relationship_content_hash=compute_artifact_content_hash(norm_rel),
        expected_canonical_count=norm_canon["record_count"],
        expected_retrieval_part_count=norm_parts["record_count"],
        expected_clause_edge_count=len((norm_rel.get("clause_graph") or {}).get("edges") or []),
        expected_continuation_edge_count=len((norm_rel.get("retrieval_part_graph") or {}).get("edges") or []),
        record_format=base["record_format"],
        payload_hash_rule=base["payload_hash_rule"],
        deterministic_ordering_version=base["deterministic_ordering_version"],
    )


def test_compare_run_contract_deterministic_fields_detects_mismatches(tmp_path):
    base = _base_inputs(max_chars=200)
    expected = _build_valid_run_contract(base)
    stored = json.loads(json.dumps(expected))
    assert compare_run_contract_deterministic_fields(stored, expected) == []

    # nested config changes
    s = json.loads(json.dumps(expected)); s["chunker_config"]["max_chars"] = 999
    assert any(e["field"] == "chunker_config" for e in compare_run_contract_deterministic_fields(s, expected))
    s = json.loads(json.dumps(expected)); s["embedding_config"]["model"] = "other"
    assert any(e["field"] == "embedding_config" for e in compare_run_contract_deterministic_fields(s, expected))
    s = json.loads(json.dumps(expected)); s["vectorizer_config"]["provider"] = "other"
    assert any(e["field"] == "vectorizer_config" for e in compare_run_contract_deterministic_fields(s, expected))

    # representative other field groups
    s = json.loads(json.dumps(expected)); s["contract_version"] = "x"
    assert any(e["field"] == "contract_version" for e in compare_run_contract_deterministic_fields(s, expected))
    s = json.loads(json.dumps(expected)); s["target_collection_name"] = "Other"
    assert any(e["field"] == "target_collection_name" for e in compare_run_contract_deterministic_fields(s, expected))
    s = json.loads(json.dumps(expected)); s["canonical_content_hash"] = "0" * 64
    assert any(e["field"] == "canonical_content_hash" for e in compare_run_contract_deterministic_fields(s, expected))
    s = json.loads(json.dumps(expected)); s["expected_canonical_count"] = expected["expected_canonical_count"] + 1
    assert any(e["field"] == "expected_canonical_count" for e in compare_run_contract_deterministic_fields(s, expected))
    s = json.loads(json.dumps(expected)); s["record_format"] = "json"
    assert any(e["field"] == "record_format" for e in compare_run_contract_deterministic_fields(s, expected))
    s = json.loads(json.dumps(expected)); s["source_fingerprint_schema_version"] = "source_fingerprint:v999"
    assert any(e["field"] == "source_fingerprint_schema_version" for e in compare_run_contract_deterministic_fields(s, expected))

    # optional source_uri presence/absence
    s = json.loads(json.dumps(expected)); s["source_uri"] = "s3://bucket/doc.pdf"
    e2 = json.loads(json.dumps(expected)); e2.pop("source_uri", None)
    errs = compare_run_contract_deterministic_fields(s, e2)
    assert any(e["field"] == "source_uri" for e in errs)

    # missing/extra/excluded
    s = json.loads(json.dumps(expected)); s.pop("deterministic_ordering_version")
    assert any(e["code"] == "missing_deterministic_field" for e in compare_run_contract_deterministic_fields(s, expected))
    s = json.loads(json.dumps(expected)); s["unexpected"] = "x"
    assert any(e["code"] == "unexpected_deterministic_field" for e in compare_run_contract_deterministic_fields(s, expected))
    s = json.loads(json.dumps(expected)); s["run_id"] = "x"
    assert any(e["code"] == "excluded_field_present" for e in compare_run_contract_deterministic_fields(s, expected))


@pytest.mark.skipif(os.name != "nt", reason="Windows-specific guarantee reporting")
def test_windows_publication_reports_residual_toctou_limitation(tmp_path):
    base = _base_inputs(max_chars=200)
    r = _publish(base, tmp_path, run_id="run1")
    assert r["ok"]
    pub = r.get("publication") or {}
    rename = pub.get("rename") or {}
    assert rename.get("method") == "windows_os_rename"
    assert rename.get("no_overwrite_guaranteed") is False
    assert rename.get("s3_lock_protocol_protection") is True
    assert rename.get("residual_external_toctou") is True


def test_verify_existing_run_requires_expected_run_contract(tmp_path):
    base = _base_inputs(max_chars=200)
    r1 = _publish(base, tmp_path, run_id="run1")
    assert r1["ok"]
    final = Path(r1["final_dir"])
    runs_root = tmp_path / "runs"
    lock_path = runs_root / ".publish_run1.lock"
    assert lock_path.exists()

    before_files = {str(p.relative_to(runs_root)): p.read_bytes() for p in runs_root.rglob("*") if p.is_file()}
    before_mtimes = {str(p.relative_to(runs_root)): p.stat().st_mtime_ns for p in runs_root.rglob("*")}

    expected_versions = {
        "contract_version": base["contract_version"],
        "run_contract_payload_version": base["run_contract_payload_version"],
        "id_scheme_version": base["id_scheme_version"],
        "uuid_scheme_version": base["uuid_scheme_version"],
        "artifact_envelope_schema_version": base["artifact_envelope_schema_version"],
        "ingestion_manifest_schema_version": base["ingestion_manifest_schema_version"],
        "weaviate_schema_version": base["weaviate_schema_version"],
        "artifact_schema_version": base["artifact_schema_version"],
        "relationship_artifact_version": base["relationship_artifact_version"],
    }
    common = dict(
        final_dir=final,
        expected_run_contract_hash=r1["run_contract_hash"],
        expected_artifact_content_hashes=r1["artifact_hashes"],
        expected_source_fingerprint=base["source_fingerprint"],
        expected_counts={
            "expected_canonical_count": len(base["canonical_records"]),
            "expected_retrieval_part_count": len(base["retrieval_records"]),
            "expected_clause_edge_count": len((base["relationship_graph"].get("clause_graph") or {}).get("edges") or []),
            "expected_continuation_edge_count": len((base["relationship_graph"].get("retrieval_part_graph") or {}).get("edges") or []),
        },
        expected_versions=expected_versions,
        expected_target_collection_name=base["target_collection_name"],
        expected_record_format=base["record_format"],
        expected_payload_hash_rule=base["payload_hash_rule"],
        expected_deterministic_ordering_version=base["deterministic_ordering_version"],
    )

    with pytest.raises(ArtifactConflictError):
        verify_existing_run(**common)

    after_files = {str(p.relative_to(runs_root)): p.read_bytes() for p in runs_root.rglob("*") if p.is_file()}
    after_mtimes = {str(p.relative_to(runs_root)): p.stat().st_mtime_ns for p in runs_root.rglob("*")}
    assert before_files == after_files
    assert before_mtimes == after_mtimes
    assert lock_path.exists()

    # Valid expected contract still succeeds
    contract = json.loads((final / "run_contract.json").read_text(encoding="utf-8"))
    ok = verify_existing_run(**common, expected_run_contract=contract)
    assert ok["ok"] is True
    assert ok["verified_existing"] is True
    assert ok["status"] == INGESTION_STATUS_ARTIFACTS_VALIDATED

    # Normal orchestration verify-existing path remains functional
    r2 = _publish(base, tmp_path, run_id="run1", verify_existing=True)
    assert r2["ok"] is True
    assert r2["verified_existing"] is True
    assert r2["status"] == INGESTION_STATUS_ARTIFACTS_VALIDATED
