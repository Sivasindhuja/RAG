from src.rag_core import GroundedPipeline, RetrievedChunk


def _hit(chunk_id, text, section, rank=1, distance=0.4, metadata=None):
    return RetrievedChunk(
        rank=rank,
        chunk_id=chunk_id,
        text=text,
        source="satcom-ngp.pdf",
        start_offset=0,
        end_offset=len(text),
        start_page=1,
        end_page=1,
        article="ARTICLE-3",
        section=section,
        heading=section,
        distance=distance,
        metadata=metadata or {},
    )


class _FakeIndex:
    def __init__(self, hits):
        self._hits = hits

    def search(self, question, k=5):
        return list(self._hits)[:k]


def test_q08_authorisation_enumeration_selects_3_4_children_not_generic_3_x():
    # Simulates Q08: group 3 (3.1-3.5 headings) is larger but group 3.4 children
    # are the specific authorisation clauses. The 3.4 children are recovered by
    # expansion (present after top-5) and must be selected over generic 3.x headings.
    hits = [
        _hit("p34", "3.4 LICENSES REQUIRED", "3.4", 1),
        _hit("p33", "3.3 ADMINISTRATIVE MINISTRY/DEPARTMENT", "3.3", 2),
        _hit("p31", "3.1 The Satellite Communications Policy Framework for India as approved by Government of India states:", "3.1", 3),
        _hit("p32", "3.2 DEFINITION OF INDIAN SATELLITES", "3.2", 4),
        _hit("p35", "3.5 RESPONSIBLE AUTHORITY FOR ISSUE OF LICENSES", "3.5", 5),
        _hit("a341", "3.4.1 Authorisation from Department of Space to own and operate an Indian registered satellite system, including the spacecraft control centre.", "3.4.1", 6, metadata={"expansion_reason": "parent_child"}),
        _hit("a342", "3.4.2 Authorisation by the Wireless Planning and Coordination Wing (WPC) to establish and operate a Space Station in accordance with ITU Radio Regulations for the Indian satellite system.", "3.4.2", 7, metadata={"expansion_reason": "parent_child"}),
        _hit("a343", "3.4.3 Operating licenses for the services to be provided by the system/network.", "3.4.3", 8, metadata={"expansion_reason": "parent_child"}),
    ]
    ans = GroundedPipeline(_FakeIndex(hits), top_k=8, max_answer_sentences=3, max_answer_chunks=8).answer(
        "What authorisations or licenses are required to establish an Indian Satellite System?"
    )
    selected = " ".join(s.text for s in ans.statements)
    assert not ans.abstained
    assert "3.4.1" in selected
    assert "3.4.2" in selected
    assert "3.4.3" in selected
    assert "3.1 The Satellite Communications Policy Framework" not in selected


def test_q13_categories_selects_4_3_children_not_4_4_norms():
    # Simulates Q13: 4.4 has more siblings but is less relevant than 4.3 categories.
    # 4.3.1/4.3.4 recovered by expansion must be selected with 4.3.2/4.3.3.
    hits = [
        _hit("p43", "4.3 DOMESTIC COMMUNICATION  SERVICES CLASSIFICATION", "4.3", 1),
        _hit("p41", "4.1 The Satellite Communication Services could be broadly classified as", "4.1", 2),
        _hit("c433", "4.3.3 Value Added Services (domestic) This includes VSATs for closed user groups.", "4.3.3", 3),
        _hit("c432", "4.3.2 Public Switched Telephone Network (domestic)", "4.3.2", 4),
        _hit("p44", "4.4 NORMS, GUIDELINES AND PROCEDURES FOR DOMESTIC SATELLITE SERVICES", "4.4", 5),
        _hit("c431", "4.3.1 Broadcasting (moving images (TV) and associated sound; and audio (radio)) domestic satellite communication services category", "4.3.1", 6, metadata={"expansion_reason": "parent_child"}),
        _hit("c434", "4.3.4 Land Mobile Satellite Services (Domestic and Coastal Waters): domestic satellite communication services", "4.3.4", 7, metadata={"expansion_reason": "parent_child"}),
        _hit("n441", "4.4.1 The Administrative Ministry shall consult the Department of Space.", "4.4.1", 8, metadata={"expansion_reason": "parent_child"}),
        _hit("n442", "4.4.2 For services listed under item 4.4.1 above, the procedure prescribed shall apply.", "4.4.2", 9, metadata={"expansion_reason": "parent_child"}),
        _hit("n443", "4.4.3 For services listed from 4.4.2 to 4.4.4 wherever capacity exists.", "4.4.3", 10, metadata={"expansion_reason": "parent_child"}),
        _hit("n444", "4.4.4 While examining a proposal for permitting a service to operate through a foreign satellite.", "4.4.4", 11, metadata={"expansion_reason": "parent_child"}),
        _hit("n445", "4.4.5 While authorising foreign satellite operations preference shall be given.", "4.4.5", 12, metadata={"expansion_reason": "parent_child"}),
        _hit("n446", "4.4.6 The process of giving operating license must ensure coordination.", "4.4.6", 13, metadata={"expansion_reason": "parent_child"}),
    ]
    ans = GroundedPipeline(_FakeIndex(hits), top_k=13, max_answer_sentences=10, max_answer_chunks=13).answer(
        "What are the categories of domestic satellite communication services?"
    )
    selected = " ".join(s.text for s in ans.statements)
    assert not ans.abstained
    assert "4.3.1" in selected
    assert "4.3.2" in selected
    assert "4.3.3" in selected
    assert "4.3.4" in selected
    assert "4.4.1" not in selected


def test_unans11_highway_speed_limit_abstains_on_unrelated_policy_evidence():
    # Safety regression: unrelated "time-limit" / "Indian satellite" evidence must not
    # be treated as lexical support for a highway-speed-limit question.
    from src.rag_app.service import _selected_lexical_support

    class _Stmt:
        def __init__(self, text):
            self.text = text

    stmts = [
        _Stmt("3.7.2.1 The authorisation shall also prescribe a reasonable time-limit, but not less than three years for the commencement of service."),
        _Stmt("3.6.1 Only Indian registered Companies may be allowed to establish and operate an Indian Satellite System."),
    ]
    support = _selected_lexical_support("What is the speed limit on Indian highways?", stmts)
    assert support == 0.0


def test_sb05_multipart_fdi_question_keeps_limit_and_exception():
    # Repro for SB-05 false abstention: multi-part question needs the 74% limit,
    # the CAISS 100% exception, and the 5-year condition. With default 3-sentence
    # budget the 74% limit/exception were dropped and lexical support fell below threshold.
    hits = [
        _hit("fdi1", "The Foreign Direct Investment (FDI) in such a Company shall not exceed 74 per cent.", "3.6.1", 1),
        _hit("fdi2", "However, CAISS may license Indian registered companies with 100 per cent foreign direct investment to establish Indian Satellite Systems with the condition that over a period of five years after the issue of license for the establishment of the Satellite System the foreign direct investment should be brought down to the extent of 74 per cent or less.", "3.6.1", 2),
        _hit("fdi3", "The CAISS may also consider authorizing the registration of systems/networks of foreign companies as Indian Satellite Systems/Networks in the interest of attracting advanced services or foreign investment.", "3.6.1", 3),
        _hit("fdi4", "The application for notifying, registering and operating an Indian Satellite System/Network must be on behalf of a company registered in India (Applicant).", "3.6.1", 4),
        _hit("noise", "(c) Satellite broadcasting including Direct to Home (DTH) TV broadcasting, may be licensed by the Licensing Authority constituted under the relevant statute, on Indian Satellite Systems or any other satellite system.", "4.2", 5),
    ]
    ans = GroundedPipeline(_FakeIndex(hits), top_k=5, max_answer_sentences=3, max_answer_chunks=5).answer(
        "Is the 74% foreign direct investment limit for an Indian Satellite System applicant absolute? If not, what exception and approval conditions apply?"
    )
    joined = " ".join(s.text for s in ans.statements)
    assert not ans.abstained
    assert "74 per cent" in joined
    assert "100 per cent foreign direct investment" in joined
    assert "five years" in joined


def test_partial_answer_helpers_split_and_qualify():
    from src.rag_app.service import _split_question_components, _partial_answer_qualification

    comps = _split_question_components(
        "Which authority issues satellite authorisations, and what is the maximum processing time in days guaranteed by the policy?"
    )
    assert len(comps) == 2
    assert "authority" in comps[0].lower()
    assert "maximum processing time" in comps[1].lower()
    qual = _partial_answer_qualification(["what is the maximum processing time in days guaranteed by the policy"])
    assert "does not specify or guarantee" in qual
    assert "maximum processing time in days guaranteed by the policy" in qual


def test_partial_answer_component_support_distinguishes_supported_and_unsupported():
    from src.rag_app.service import _component_support

    class _Stmt:
        def __init__(self, text):
            self.text = text

    stmts = [
        _Stmt("3.4.1 Authorisation from Department of Space to own and operate an Indian registered satellite system, including the spacecraft control centre."),
        _Stmt("After the CAISS approval the authorisations/licenses for the establishment and operation of the Satellite System shall be issued by Department of Space following its normal procedures."),
    ]
    supported = _component_support("Which authority issues satellite authorisations?", stmts)
    unsupported = _component_support("what is the maximum processing time in days guaranteed by the policy?", stmts)
    assert supported >= 0.5
    assert unsupported < 0.5


def test_sb08_special_cases_setup_sentence_pulls_following_enumeration():
    # Repro for SB-08: "special cases to be notified" setup sentence was selected,
    # but the following sentence containing the actual enumerated cases scored low
    # and was dropped. The setup-sentence completion should pull it in.
    hits = [
        _hit("a4a", "(a) Operation from Indian soil with foreign satellites may be allowed only in special cases to be notified.", "4.2", 1),
        _hit("a4a_cases", "These may be in the case of overseas services using international inter-governmental systems, systems owned and operated by Indian Parties but registered in other countries before rules for registrations have been formulated in India, international private systems where there is a substantial Indian participation by way of equity or in kind contribution.", "4.2", 2),
        _hit("a4b", "(b) While operations from Indian soil may be allowed with both Indian and foreign Satellites, proposals envisaging use of the Indian satellites will be accorded preferential treatment.", "4.2", 3),
        _hit("noise", "4.4.4 While examining a proposal for permitting a service to operate through a foreign satellite, the need aspect should be considered.", "4.4.4", 4),
    ]
    ans = GroundedPipeline(_FakeIndex(hits), top_k=4, max_answer_sentences=3, max_answer_chunks=4).answer(
        "Under Article 4(a), what special cases may permit the operation of foreign satellites from Indian soil?"
    )
    joined = " ".join(s.text for s in ans.statements)
    assert not ans.abstained
    assert "special cases to be notified" in joined
    assert "overseas services" in joined
    assert "Indian Parties" in joined
    assert "international private systems" in joined
