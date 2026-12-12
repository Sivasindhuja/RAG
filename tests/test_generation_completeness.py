from src.rag_core.generation import (
    _coverage_missing_source_ids,
    assemble_generated_answer,
    build_gemini_evidence_prompt,
)
from src.rag_core.pipeline import AnswerStatement


def _stmt(i, chunk_id, text, marker=None):
    return AnswerStatement(text=text, marker=marker or f"[{i}]", chunk_id=chunk_id, start_offset=0, end_offset=len(text))


def test_prompt_requires_completeness_and_no_three_sentence_cap():
    statements = [_stmt(1, 'c1', 'Fact one'), _stmt(2, 'c2', 'Fact two')]
    prompt = build_gemini_evidence_prompt('Q?', statements)
    assert 'Do not omit relevant list items, categories, conditions, exceptions, or procedural steps' in prompt
    assert 'Use as few sentences as needed for a complete, grounded answer' in prompt
    assert 'at most 3 sentences' not in prompt.lower()


def test_coverage_detects_missing_same_chunk_procedure_sentences():
    # Q10-like: 3.6.8 has 4 statements [3-6], model cited only 5,6
    statements = [
        _stmt(1, 'satcom-ngp::ARTICLE-3::3.6.7::off17315', '(a) for new orbit-spectrum...', '[1]'),
        _stmt(2, 'satcom-ngp::ARTICLE-3::3.6.10::off18994', '3.6.10 For 3.6.7(e)...', '[2]'),
        _stmt(3, 'satcom-ngp::ARTICLE-3::3.6.8::off17796', '3.6.8 first come first served...', '[3]'),
        _stmt(4, 'satcom-ngp::ARTICLE-3::3.6.8::off17796', 'Government owned system shall have priority.', '[4]'),
        _stmt(5, 'satcom-ngp::ARTICLE-3::3.6.8::off17796', 'Administration shall hold discussions...', '[5]'),
        _stmt(6, 'satcom-ngp::ARTICLE-3::3.6.8::off17796', 'may file a common Advanced Publication...', '[6]'),
    ]
    raw = '{"sentences":[{"text":"Discussions shall be held.","sources":[5]},{"text":"API may be filed.","sources":[6]}]}'
    result = assemble_generated_answer('q', statements, [], raw, model='m', latency_ms=1.0)
    missing = _coverage_missing_source_ids(result, statements)
    assert 3 in missing
    assert 4 in missing
    # should not force unrelated different chunks just because same parent
    assert 1 not in missing
    assert 2 not in missing


def test_coverage_detects_missing_sibling_category_list():
    # Q13-like: 4 sibling categories, only 2 cited
    statements = [
        _stmt(1, 'satcom-ngp::ARTICLE-4::4.3.3::off32452', '4.3.3 Value Added Services (domestic)', '[1]'),
        _stmt(2, 'satcom-ngp::ARTICLE-4::4.3.1::off31777', '4.3.1 Broadcasting...', '[2]'),
        _stmt(3, 'satcom-ngp::ARTICLE-4::4.3.2::off32168', '4.3.2 Public Switched Telephone Network (domestic)', '[3]'),
        _stmt(4, 'satcom-ngp::ARTICLE-4::4.3.4::off32783', '4.3.4 Land Mobile Satellite Services...', '[4]'),
    ]
    raw = '{"sentences":[{"text":"Broadcasting.","sources":[2]},{"text":"Value added services.","sources":[1]}]}'
    result = assemble_generated_answer('q', statements, [], raw, model='m', latency_ms=1.0)
    missing = _coverage_missing_source_ids(result, statements)
    assert set(missing) == {3, 4}


def test_coverage_detects_missing_same_section_parts_q12_like():
    # Q12-like: part_0 and part_1 same section; cited only last two
    statements = [
        _stmt(1, 'satcom-ngp::ARTICLE-4::4.2::part_0::off30381', '4.2 INTERNATIONAL COMMUNICATION SERVICES', '[1]'),
        _stmt(2, 'satcom-ngp::ARTICLE-4::4.2::part_0::off30381', 'Existing practice of using International Inter-Governmental Systems shall continue.', '[2]'),
        _stmt(3, 'satcom-ngp::ARTICLE-4::4.2::part_0::off30381', 'Private sector off-shoots eligible.', '[3]'),
        _stmt(4, 'satcom-ngp::ARTICLE-4::4.2::part_0::off30381', 'Use allowed subject to International Agreements.', '[4]'),
        _stmt(5, 'satcom-ngp::ARTICLE-4::4.2::part_0::off30381', 'Provider shall actively promote this use.', '[5]'),
        _stmt(6, 'satcom-ngp::ARTICLE-4::4.2::part_0::off30381', 'Will include PSTN, GMPCS, Value Added Services...', '[6]'),
        _stmt(7, 'satcom-ngp::ARTICLE-4::4.2::part_1::off31255', 'MMSS and AMSS may be treated as International communications...', '[7]'),
    ]
    raw = '{"sentences":[{"text":"Includes PSTN etc.","sources":[6]},{"text":"MMSS/AMSS treated as international.","sources":[7]}]}'
    result = assemble_generated_answer('q', statements, [], raw, model='m', latency_ms=1.0)
    missing = _coverage_missing_source_ids(result, statements)
    # missing from part_0 same chunk as cited [6]
    for i in [1,2,3,4,5]:
        assert i in missing
    # [7] was cited
    assert 7 not in missing


def test_coverage_does_not_flag_complete_answer():
    statements = [
        _stmt(1, 'satcom-ngp::ARTICLE-4::4.3.1::off31777', '4.3.1 Broadcasting...', '[1]'),
        _stmt(2, 'satcom-ngp::ARTICLE-4::4.3.2::off32168', '4.3.2 PSTN...', '[2]'),
        _stmt(3, 'satcom-ngp::ARTICLE-4::4.3.3::off32452', '4.3.3 Value Added...', '[3]'),
        _stmt(4, 'satcom-ngp::ARTICLE-4::4.3.4::off32783', '4.3.4 LMSS...', '[4]'),
    ]
    raw = '{"sentences":[{"text":"a","sources":[1]},{"text":"b","sources":[2]},{"text":"c","sources":[3]},{"text":"d","sources":[4]}]}'
    result = assemble_generated_answer('q', statements, [], raw, model='m', latency_ms=1.0)
    assert _coverage_missing_source_ids(result, statements) == []
