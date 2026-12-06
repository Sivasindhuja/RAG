import json
import re

import pytest

from src.rag_core.ingestion_identity import (
    CANONICAL_ID_SCHEME_V1,
    PART_ID_SCHEME_V1,
    RUN_CONTRACT_VERSION,
    UNRESOLVED_FUTURE_INDEXED_PROPERTIES,
    VERIFIED_WEAVIATE_INDEXED_PROPERTIES_41,
    VERIFIED_WEAVIATE_VECTORIZER_SOURCE_PROPERTIES,
    CanonicalizationError,
    IdentityCollisionError,
    IdentityRegistry,
    build_canonical_id_v1,
    build_object_fingerprint_payload,
    build_part_id_v1,
    build_run_contract_payload,
    build_source_fingerprint,
    build_weaviate_object_uuid,
    canonical_identity_payload,
    canonical_json_dumps,
    compute_object_fingerprint,
    compute_run_contract_hash,
    detect_identity_collision,
    is_legacy_canonical_id,
    is_legacy_chunk_id,
    normalize_canonical_clause_key,
    normalize_corpus_id,
    normalize_document_id,
    part_identity_payload,
    parse_deterministic_id,
    serialize_references_json_canonical,
    serialize_references_json_runtime,
    sha256_canonical_json,
    validate_canonical_json_value,
)


def _fp():
    return build_source_fingerprint(
        corpus_id="Satcom-NGP",
        document_id="LAW-INS-004-v1.1",
        source_sha256="a" * 64,
        source_size_bytes=12345,
    )


# --- Canonical serialization ---

def test_canonical_serialization_rules():
    obj = {"b": 1, "a": {"z": [3, 2], "y": "café"}, "c": None, "d": True}
    s = canonical_json_dumps(obj)
    assert s == '{"a":{"y":"café","z":[3,2]},"b":1,"c":null,"d":true}'
    assert s.encode("utf-8") == canonical_json_dumps(obj).encode("utf-8")
    # array order preserved
    assert canonical_json_dumps([3, 1, 2]) == "[3,1,2]"


def test_canonical_serialization_rejects_unsupported():
    with pytest.raises(CanonicalizationError):
        canonical_json_dumps({"a": float("nan")})
    with pytest.raises(CanonicalizationError):
        canonical_json_dumps({"a": float("inf")})
    with pytest.raises(CanonicalizationError):
        canonical_json_dumps({"a": 1.5})  # floats rejected by default
    with pytest.raises(CanonicalizationError):
        canonical_json_dumps({1: "a"})
    with pytest.raises(CanonicalizationError):
        canonical_json_dumps({"a": {1, 2}})
    with pytest.raises(CanonicalizationError):
        canonical_json_dumps({"a": b"x"})


def test_canonical_serialization_no_nfc_nfd_normalization():
    # composed vs decomposed e + accent
    composed = "caf\u00e9"
    decomposed = "cafe\u0301"
    assert composed != decomposed
    assert canonical_json_dumps({"k": composed}) != canonical_json_dumps({"k": decomposed})
    assert sha256_canonical_json({"k": composed}) != sha256_canonical_json({"k": decomposed})


# --- Source fingerprint ---

def test_source_fingerprint_normalization_and_determinism():
    fp1 = build_source_fingerprint(corpus_id="Satcom-NGP", document_id="LAW-INS-004-v1.1", source_sha256="A" * 64, source_size_bytes=100)
    fp2 = build_source_fingerprint(corpus_id="satcom-ngp", document_id="LAW-INS-004-v1.1", source_sha256="a" * 64, source_size_bytes=100)
    assert fp1.fingerprint_hex() == fp2.fingerprint_hex()
    assert fp1.corpus_id == "satcom-ngp"
    assert fp1.document_id == "LAW-INS-004-v1.1"  # case preserved by default


def test_source_fingerprint_document_id_case_policy():
    with pytest.raises(ValueError):
        normalize_document_id("DocA", case_policy="corpus_case_insensitive", corpus_case_insensitive_declared=False)
    v = normalize_document_id("DocA", case_policy="corpus_case_insensitive", corpus_case_insensitive_declared=True)
    assert v == "doca"
    assert normalize_document_id("DocA", case_policy="preserve") == "DocA"


def test_source_fingerprint_rejects_local_paths_and_times():
    with pytest.raises(ValueError):
        build_source_fingerprint(corpus_id="c", document_id="d", source_sha256="a" * 64, source_size_bytes=1, source_uri="C:\\Users\\x\\doc.pdf")
    with pytest.raises(ValueError):
        build_source_fingerprint(corpus_id="c", document_id="d", source_sha256="a" * 64, source_size_bytes=1, source_uri="file:///tmp/doc.pdf")
    # modtime is not a field; payload must not include it
    fp = _fp()
    assert "modification_time" not in fp.payload()
    assert "mtime" not in fp.payload()


def test_source_fingerprint_changes_with_content():
    a = build_source_fingerprint(corpus_id="c", document_id="d", source_sha256="a" * 64, source_size_bytes=1)
    b = build_source_fingerprint(corpus_id="c", document_id="d", source_sha256="b" * 64, source_size_bytes=1)
    assert a.fingerprint_hex() != b.fingerprint_hex()


# --- Canonical clause key normalization ---

def test_canonical_clause_key_preserves_original_none():
    payload = canonical_identity_payload(
        source_fingerprint=_fp(),
        canonical_clause_id_original=None,
        source_start_offset=14391,
        source_end_offset=15978,
        canonical_text_hash="b" * 64,
    )
    assert payload["canonical_clause_id_original"] is None
    assert payload["canonical_clause_key_normalized"] == "UNLABELED@14391"


def test_canonical_clause_key_length_128_no_truncation():
    raw_128 = "A" * 128
    out = normalize_canonical_clause_key(raw_128, source_start_offset=0)
    assert len(out) == 128
    assert out == raw_128
    assert not re.search(r"_h[0-9a-f]{8}$", out)


def test_canonical_clause_key_length_129_truncates_with_suffix():
    raw_129 = "A" * 129
    out = normalize_canonical_clause_key(raw_129, source_start_offset=0)
    assert len(out) <= 128
    assert len(out) == 128
    assert out[:118] == "A" * 118
    assert re.fullmatch(r"A{118}_h[0-9a-f]{8}", out)


def test_canonical_clause_key_substantially_longer_truncates_deterministically():
    raw_long = "Clause-" + ("X" * 300)
    out1 = normalize_canonical_clause_key(raw_long, source_start_offset=42)
    out2 = normalize_canonical_clause_key(raw_long, source_start_offset=42)
    assert out1 == out2
    assert len(out1) <= 128
    assert re.fullmatch(r".{118}_h[0-9a-f]{8}", out1)


def test_canonical_clause_key_truncation_suffix_collision_resistant():
    a = ("A" * 118) + "BBB"
    b = ("A" * 118) + "CCC"
    oa = normalize_canonical_clause_key(a, source_start_offset=0)
    ob = normalize_canonical_clause_key(b, source_start_offset=0)
    assert oa[:118] == ob[:118] == "A" * 118
    assert oa != ob
    assert len(oa) <= 128 and len(ob) <= 128
    # full identity payload still differs because original differs
    fp = _fp()
    pa = canonical_identity_payload(source_fingerprint=fp, canonical_clause_id_original=a, source_start_offset=0, source_end_offset=10, canonical_text_hash="c" * 64)
    pb = canonical_identity_payload(source_fingerprint=fp, canonical_clause_id_original=b, source_start_offset=0, source_end_offset=10, canonical_text_hash="c" * 64)
    assert pa["canonical_clause_id_original"] != pb["canonical_clause_id_original"]
    assert pa != pb


# --- ID v1 ---

def test_canonical_id_v1_deterministic_and_format():
    fp = _fp()
    a = build_canonical_id_v1(source_fingerprint=fp, canonical_clause_id_original="3.6.8", source_start_offset=100, source_end_offset=200, canonical_text_hash="c" * 64)
    b = build_canonical_id_v1(source_fingerprint=fp, canonical_clause_id_original="3.6.8", source_start_offset=100, source_end_offset=200, canonical_text_hash="c" * 64)
    assert a == b
    assert a.startswith(CANONICAL_ID_SCHEME_V1 + ":")
    parts = a.split(":")
    assert len(parts) == 4  # canon, v1, source_fp, digest
    assert parts[0] == "canon" and parts[1] == "v1"
    assert re.fullmatch(r"[0-9a-f]{64}", parts[2])
    assert re.fullmatch(r"[0-9a-f]{64}", parts[3])
    parsed = parse_deterministic_id(a)
    assert parsed["scheme"] == CANONICAL_ID_SCHEME_V1
    assert parsed["legacy"] is False


def test_canonical_id_changes_when_identity_defining_fields_change():
    fp = _fp()
    base = dict(source_fingerprint=fp, canonical_clause_id_original="3.6.8", source_start_offset=100, source_end_offset=200, canonical_text_hash="c" * 64)
    a = build_canonical_id_v1(**base)
    assert a != build_canonical_id_v1(**{**base, "canonical_clause_id_original": "3.6.9"})
    assert a != build_canonical_id_v1(**{**base, "source_start_offset": 101, "source_end_offset": 201})
    assert a != build_canonical_id_v1(**{**base, "canonical_text_hash": "d" * 64})
    fp2 = build_source_fingerprint(corpus_id="satcom-ngp", document_id="LAW-INS-004-v1.1", source_sha256="b" * 64, source_size_bytes=12345)
    assert a != build_canonical_id_v1(**{**base, "source_fingerprint": fp2})


def test_part_id_v1_deterministic_and_distinguishes_parts():
    fp = _fp()
    canon = build_canonical_id_v1(source_fingerprint=fp, canonical_clause_id_original="3.6.8", source_start_offset=100, source_end_offset=300, canonical_text_hash="c" * 64)
    p0 = build_part_id_v1(source_fingerprint=fp, canonical_id=canon, continuation_index=0, part_start_offset=100, part_end_offset=200, part_text_hash="d" * 64)
    p1 = build_part_id_v1(source_fingerprint=fp, canonical_id=canon, continuation_index=1, part_start_offset=200, part_end_offset=300, part_text_hash="e" * 64)
    assert p0 != p1
    assert p0.startswith(PART_ID_SCHEME_V1 + ":")
    assert p0 == build_part_id_v1(source_fingerprint=fp, canonical_id=canon, continuation_index=0, part_start_offset=100, part_end_offset=200, part_text_hash="d" * 64)
    parsed = parse_deterministic_id(p0)
    assert parsed["scheme"] == PART_ID_SCHEME_V1


# --- Collision registry ---

def test_identity_registry_collision_validation():
    reg = IdentityRegistry()
    payload = {"a": 1}
    reg.register(id_value="id1", payload=payload)
    reg.validate(id_value="id1", payload={"a": 1})  # same payload ok
    detect_identity_collision(reg, id_value="id1", payload={"a": 1})
    with pytest.raises(IdentityCollisionError):
        reg.register(id_value="id1", payload={"a": 2})


# --- Legacy IDs ---

def test_legacy_id_acceptance():
    assert is_legacy_canonical_id("doc::CANON::3.1::off10")
    assert is_legacy_chunk_id("doc::ARTICLE-1::3.1::off10")
    assert parse_deterministic_id("doc::CANON::3.1::off10")["legacy"] is True
    assert parse_deterministic_id("doc::ARTICLE-1::3.1::off10")["legacy"] is True


# --- UUID ---

def test_uuid_v5_formula():
    u = build_weaviate_object_uuid(collection_name="SatcomNgpExp", run_contract_hash="f" * 64, chunk_id="part:v1:abc:def")
    import uuid
    expected = str(uuid.uuid5(uuid.NAMESPACE_URL, f"weaviate:SatcomNgpExp:{'f'*64}:part:v1:abc:def"))
    assert u == expected
    assert u != build_weaviate_object_uuid(collection_name="Other", run_contract_hash="f" * 64, chunk_id="part:v1:abc:def")


# --- references_json ---

def test_references_json_runtime_vs_canonical():
    refs = [{"b": 2, "a": 1}]
    runtime = serialize_references_json_runtime(refs)
    canonical = serialize_references_json_canonical(refs)
    assert runtime == json.dumps(refs, ensure_ascii=False)
    assert canonical == canonical_json_dumps(refs)
    assert runtime != canonical  # key order differs in this case
    assert serialize_references_json_runtime([]) is None
    assert serialize_references_json_canonical([]) is None


# --- Run contract hash ---

def _run_contract_payload(**overrides):
    base = dict(
        corpus_id="satcom-ngp",
        document_id="LAW-INS-004-v1.1",
        document_id_case_policy="preserve",
        source_fingerprint="a" * 64,
        source_sha256="b" * 64,
        source_size_bytes=100,
        chunker_config={"strategy": "structure_aware", "max_chars": 1000},
        embedding_config={"model": "Snowflake/snowflake-arctic-embed-l-v2.0"},
        vectorizer_config={"provider": "text2vec_weaviate", "model": "Snowflake/snowflake-arctic-embed-l-v2.0", "source_properties": ["embedding_text"], "vector_name": "default"},
        weaviate_schema_version="v1",
        artifact_schema_version="1.0.0-s1",
        relationship_artifact_version="2.0.0-s1",
        canonical_content_hash="c" * 64,
        retrieval_part_content_hash="d" * 64,
        relationship_content_hash="e" * 64,
        expected_canonical_count=10,
        expected_retrieval_part_count=12,
        expected_clause_edge_count=20,
        expected_continuation_edge_count=2,
        target_collection_name="SatcomNgpExp",
    )
    base.update(overrides)
    return build_run_contract_payload(**base)


def test_run_contract_hash_deterministic_and_excludes_mutable():
    p = _run_contract_payload()
    h1 = compute_run_contract_hash(p)
    h2 = compute_run_contract_hash(p)
    assert h1 == h2
    assert re.fullmatch(r"[0-9a-f]{64}", h1)
    p2 = dict(p)
    p2["target_collection_name"] = "Other"
    assert compute_run_contract_hash(p2) != h1
    with pytest.raises(ValueError):
        compute_run_contract_hash({**p, "manifest_final_hash": "x" * 64})


# --- Object fingerprint ---

def test_object_fingerprint_41_properties_and_vectorizer_subset():
    assert len(VERIFIED_WEAVIATE_INDEXED_PROPERTIES_41) == 41
    names = [n for n, _ in VERIFIED_WEAVIATE_INDEXED_PROPERTIES_41]
    assert len(names) == len(set(names))
    # vectorizer source_properties is subset of indexed properties
    assert set(VERIFIED_WEAVIATE_VECTORIZER_SOURCE_PROPERTIES).issubset(set(names))
    assert set(VERIFIED_WEAVIATE_VECTORIZER_SOURCE_PROPERTIES) != set(names)


def test_object_fingerprint_rejects_unresolved_future_properties():
    schema = list(VERIFIED_WEAVIATE_INDEXED_PROPERTIES_41) + [("canonical_id", "TEXT")]
    with pytest.raises(ValueError, match="UNRESOLVED future indexed properties"):
        build_object_fingerprint_payload(
            run_contract_hash="f" * 64,
            corpus_id="satcom-ngp",
            document_id="doc1",
            source_fingerprint="a" * 64,
            indexed_property_schema=schema,
            indexed_properties={},
            vectorizer_config={"provider": "text2vec_weaviate", "model": "m", "vector_name": "default", "source_properties": list(VERIFIED_WEAVIATE_VECTORIZER_SOURCE_PROPERTIES)},
        )


def test_object_fingerprint_current_behavior_references_json_runtime():
    refs = [{"b": 2, "a": 1}]
    payload = build_object_fingerprint_payload(
        run_contract_hash="f" * 64,
        corpus_id="satcom-ngp",
        document_id="doc1",
        source_fingerprint="a" * 64,
        indexed_property_schema=VERIFIED_WEAVIATE_INDEXED_PROPERTIES_41,
        indexed_properties={"chunk_id": "c1", "text": "t", "embedding_text": "e", "source": "s", "references_json": refs},
        vectorizer_config={"provider": "text2vec_weaviate", "model": "m", "vector_name": "default", "source_properties": list(VERIFIED_WEAVIATE_VECTORIZER_SOURCE_PROPERTIES)},
        references_serialization="runtime",
    )
    assert payload["indexed_properties"]["references_json"] == json.dumps(refs, ensure_ascii=False)
    fp = compute_object_fingerprint(payload)
    assert re.fullmatch(r"[0-9a-f]{64}", fp)
