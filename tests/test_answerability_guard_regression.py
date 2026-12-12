import json
from types import SimpleNamespace

from src.rag_app.service import _selected_lexical_support


def _stmt(chunk_id, text):
    return SimpleNamespace(chunk_id=chunk_id, text=text)


def test_short_titles_do_not_false_abstain_when_selected_evidence_supports_query():
    # Reproduction from docs/RAG_DIAGNOSTIC_AUDIT.md (Q B)
    question = "What are the different categories of domestic satellite communication services in India?"
    statements = [
        _stmt("c1", "4.3.1 Broadcasting (moving images (TV) a nd associated sound; and audio (radio))"),
        _stmt("c2", "4.3.2 Public Switched Telephone Network (domestic)"),
        _stmt("c3", "4.3.3 Value Added Services (domestic) \n 13 \nThis includes VSATs..."),
        _stmt("c4", "4.3.4 Land Mobile Satellite Services (Domestic and Coastal Waters):"),
    ]
    evidence_texts = [
        "4.3 Following different categories of Satellite based communication services are permitted to be established/provided under these norms/guidelines:",
        "4.3.1 Broadcasting (moving images (TV) a nd associated sound; and audio (radio)) ...",
        "4.3.2 Public Switched Telephone Network (domestic) ...",
        "4.3.3 Value Added Services (domestic) ...",
        "4.3.4 Land Mobile Satellite Services (Domestic and Coastal Waters): ...",
    ]
    title_only = _selected_lexical_support(question, statements)
    with_evidence = _selected_lexical_support(question, statements, evidence_texts=evidence_texts)
    assert title_only < 0.5  # confirms the original failure mode
    assert with_evidence >= 0.5
    assert with_evidence > title_only


def test_indian_satellite_system_question_remains_supported():
    question = "What authorisations or licenses are required to establish an Indian Satellite System?"
    statements = [
        _stmt("a", "3.4.1 Authorisation from Department of Space to own and operate an Indian registered satellite system..."),
        _stmt("b", "3.4.2 Authorisation by the Wireless Planning and Coordination Wing (WPC)..."),
        _stmt("c", "3.4.3 Operating licenses for the services to be provided by the system/network."),
    ]
    score = _selected_lexical_support(question, statements)
    assert score >= 0.5


def test_genuinely_insufficient_evidence_still_abstains_low_support():
    question = "What is the launch vehicle reentry insurance requirement for foreign satellites?"
    statements = [
        _stmt("x", "4.3.1 Broadcasting (moving images (TV) a nd associated sound; and audio (radio))"),
        _stmt("y", "4.3.2 Public Switched Telephone Network (domestic)"),
    ]
    evidence_texts = [s.text for s in statements]
    score = _selected_lexical_support(question, statements, evidence_texts=evidence_texts)
    assert score < 0.5


def test_distinctive_token_guard_still_blocks_lexical_trap():
    # from existing behavior: "speed limit on Indian highways" must not be supported by
    # unrelated "time-limit / Indian satellite" evidence
    question = "What is the speed limit on Indian highways?"
    statements = [
        _stmt("x", "Time limit for Indian satellite services shall apply as specified."),
    ]
    evidence_texts = ["Time limit for Indian satellite services shall apply as specified under this article."]
    score = _selected_lexical_support(question, statements, evidence_texts=evidence_texts)
    assert score == 0.0


def test_unselected_context_not_counted_when_not_passed():
    question = "What are the different categories of domestic satellite communication services in India?"
    selected_statements = [
        _stmt("c1", "4.3.1 Broadcasting (moving images (TV) a nd associated sound; and audio (radio))"),
    ]
    # unrelated unselected chunk text should not be passed; function only sees what caller gives
    score = _selected_lexical_support(question, selected_statements, evidence_texts=["4.3.1 Broadcasting ..."])
    assert score < 0.5


def test_real_manifest_qb_selected_chunks_support_query():
    manifest = json.load(open('data/SatcomNgpClauseRefExpV1_corpus_manifest.json', encoding='utf-8'))
    by = {c['chunk_id']: c['text'] for c in manifest['chunks']}
    question = "What are the different categories of domestic satellite communication services in India?"
    selected_ids = [
        'satcom-ngp::ARTICLE-4::4.3.1::off31777',
        'satcom-ngp::ARTICLE-4::4.3.2::off32168',
        'satcom-ngp::ARTICLE-4::4.3.3::off32452',
        'satcom-ngp::ARTICLE-4::4.3.4::off32783',
    ]
    statements = [_stmt(cid, by[cid][:120]) for cid in selected_ids]  # short/title-like extracts
    evidence_texts = [by[cid] for cid in selected_ids]
    # Without full selected evidence text, short statements can under-represent support.
    # The fix uses full selected evidence chunk texts and passes the guard threshold.
    score_titles = _selected_lexical_support(question, statements)
    score_evidence = _selected_lexical_support(question, statements, evidence_texts=evidence_texts)
    assert score_evidence >= 0.5
    assert score_evidence >= score_titles

def test_unans_p1_exact_fee_amount_missing_triggers_specific_fact_gap():
    from src.rag_app.service import _specific_fact_gap_reason
    question = "What exact amount does the SATCOM NGP specify for the fee charged by the Department of Space for issuing an Indian Satellite System license?"
    evidence_texts = [
        "3.7.2.2 Department of Space may charge a re asonable fee for issuing a license for establishing and operating an Indian Satellite System.",
        "3.4.1 Authorisation from Department of Space to own and operate an Indian registered satellite system, including the spacecraft control centre.",
        "Department of  Space may also levy a reasonable processing fee for providing the license.",
    ]
    reason = _specific_fact_gap_reason(question, evidence_texts)
    assert reason is not None
    assert "requested_exact_value_not_in_evidence" in reason


def test_unans_p2_specific_5g_bands_missing_triggers_specific_fact_gap():
    from src.rag_app.service import _specific_fact_gap_reason
    question = "Which specific frequency bands are allocated to 5G mobile services in India?"
    evidence_texts = [
        "3.6.7 The authorisation to operate and the orbit-spectrum notification/registration may be done for all satellite communications services: (a) for new orbit-spectrum as per requirements (b) in the unplanned bands (c) in the planned bands as per the ITU established Plans",
        "2.5.7 Identification of new frequency bands for the satcom services by DoS in the FSS (Satellite to Earth: 3400-3700 MHz and Earth to Satellite: 6425-7075 MHz in S-band and Ka-band).",
    ]
    reason = _specific_fact_gap_reason(question, evidence_texts)
    assert reason is not None
    assert "requested_entity_not_in_evidence" in reason


def test_specific_fact_gap_does_not_block_normal_answerable_questions():
    from src.rag_app.service import _specific_fact_gap_reason
    # Q08-style (no specificity cue)
    q1 = "What authorisations or licenses are required to establish an Indian Satellite System?"
    ev1 = ["3.4.1 Authorisation from Department of Space to own and operate an Indian registered satellite system..."]
    assert _specific_fact_gap_reason(q1, ev1) is None
    # FDI policy (no specificity cue)
    q2 = "What is the FDI policy for the satellite communications sector?"
    ev2 = ["FDI in the satellite communications sector shall be as per the Government policy."]
    assert _specific_fact_gap_reason(q2, ev2) is None


def test_specific_entity_question_not_blocked_when_anchor_present():
    from src.rag_app.service import _specific_fact_gap_reason
    # If a question asked for a specific named thing and evidence contains that anchor, do not block.
    question = "Which specific frequency bands are allocated to 5G mobile services in India?"
    evidence_texts = ["5G mobile services may use spectrum in 3.5 GHz as allocated by the Government."]
    assert _specific_fact_gap_reason(question, evidence_texts) is None

