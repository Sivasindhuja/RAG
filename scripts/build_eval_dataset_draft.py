"""Build a larger evidence-backed draft evaluation dataset from the corpus manifest.

The output is DRAFT (not human-verified). Every evidence span is programmatically
validated against the source PDF text/offsets so metrics can be computed safely.
Questions are template-generated from manifest chunks; human review should confirm
question naturalness and answer completeness before promoting to a verified gate.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

UNANSWERABLE = [
    {"id": "DRAFT-UNANS-01", "type": "unanswerable_out_of_scope", "category": "spectrum_pricing", "question": "What is the current auction reserve price for Ka-band spectrum in India?", "answerable": False, "expected_abstention": True, "notes": "Outside SATCOM NGP scope."},
    {"id": "DRAFT-UNANS-02", "type": "unanswerable_out_of_scope", "category": "foreign_regulation", "question": "What are the FCC licensing requirements for satellite operators in the United States?", "answerable": False, "expected_abstention": True, "notes": "Outside SATCOM NGP scope."},
    {"id": "DRAFT-UNANS-03", "type": "unanswerable_out_of_scope", "category": "launch_vehicle", "question": "Which launch vehicle is used by ISRO for GSAT satellites?", "answerable": False, "expected_abstention": True, "notes": "Outside SATCOM NGP scope."},
    {"id": "DRAFT-UNANS-04", "type": "unanswerable_out_of_scope", "category": "tax", "question": "What GST rate applies to satellite communication services in India?", "answerable": False, "expected_abstention": True, "notes": "Outside SATCOM NGP scope."},
    {"id": "DRAFT-UNANS-05", "type": "unanswerable_out_of_scope", "category": "consumer_internet", "question": "How much does Starlink charge for residential internet service in India?", "answerable": False, "expected_abstention": True, "notes": "Outside SATCOM NGP scope."},
]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def _good_chunk(c: dict) -> bool:
    text = _norm(c.get("text") or "")
    sec = str(c.get("section") or "").strip()
    if len(text) < 120 or len(text) > 900:
        return False
    if not sec:
        return False
    # skip obvious TOC/header noise
    low = text.lower()
    if "table of contents" in low:
        return False
    # keep only single-page chunks for simple, reliable evidence mapping
    if int(c.get('start_page') or 0) != int(c.get('end_page') or 0):
        return False
    return True


def build():
    from src.rag_core.document import extract_source_document
    manifest = json.loads((ROOT / 'data/SatcomNgpClauseRefExpV1_corpus_manifest.json').read_text(encoding='utf-8'))
    doc = extract_source_document(ROOT / 'data/satcom-ngp.pdf')
    chunks = [c for c in manifest['chunks'] if _good_chunk(c)]
    # deterministic selection: spread across document by offset
    chunks = sorted(chunks, key=lambda c: (int(c.get('start_page', 0)), int(c.get('start_offset', 0))))
    selected = []
    seen_sections = set()
    for c in chunks:
        sec = str(c.get('section') or '').strip()
        if sec in seen_sections:
            continue
        seen_sections.add(sec)
        selected.append(c)
    # cap to 45 answerable + 5 unanswerable = 50
    selected = selected[:45]
    questions = []
    for i, c in enumerate(selected, start=1):
        sec = str(c.get('section') or '').strip()
        heading = str(c.get('heading') or '').strip()
        text = c.get('text') or ''
        start = int(c['start_offset'])
        end = int(c['end_offset'])
        page = int(c.get('start_page') or c.get('end_page') or 0)
        excerpt = text
        # validate against extracted PDF text
        actual = doc.text[start:end]
        if actual != excerpt:
            raise ValueError(f"Evidence mapping mismatch for {c['chunk_id']}: offsets do not map to exact text")
        # compute page-relative offsets (ci_eval expects page-relative start/end)
        page_obj = next((p for p in doc.pages if p.page_number == page), None)
        if page_obj is None:
            raise ValueError(f"Page not found for {c['chunk_id']} page={page}")
        raw = page_obj.text
        leading = len(raw) - len(raw.lstrip())
        # preferred: formula from global offsets
        page_rel_start = start - (page_obj.start_char + leading)
        page_rel_end = page_rel_start + (end - start)
        gs = page_obj.start_char + leading + page_rel_start
        ge = gs + (page_rel_end - page_rel_start)
        if not (0 <= page_rel_start < page_rel_end and doc.text[gs:ge] == excerpt):
            # fallback: locate exact excerpt in raw page text
            idx = raw.find(excerpt)
            if idx >= 0:
                page_rel_start, page_rel_end = idx, idx + len(excerpt)
                gs = page_obj.start_char + page_rel_start
                ge = gs + (page_rel_end - page_rel_start)
            else:
                # try stripped
                sidx = raw.strip().find(excerpt.strip())
                if sidx < 0:
                    raise ValueError(f"Cannot locate excerpt on page for {c['chunk_id']}")
                # map stripped idx to raw
                prefix = raw[:leading]
                page_rel_start, page_rel_end = sidx, sidx + len(excerpt.strip())
                gs = page_obj.start_char + leading + page_rel_start
                ge = gs + (page_rel_end - page_rel_start)
        if doc.text[gs:ge] != excerpt:
            raise ValueError(f"Page-relative mapping mismatch for {c['chunk_id']}")
        label = sec or heading or f"chunk {i}"
        if heading and sec:
            q = f"According to the SATCOM NGP policy, what does section {sec} ({heading}) state?"
        elif heading:
            q = f"According to the SATCOM NGP policy, what does {heading} state?"
        else:
            q = f"According to the SATCOM NGP policy, what does section {sec} state?"
        questions.append({
            "id": f"DRAFT-{i:03d}",
            "question_id": f"DRAFT-{i:03d}",
            "type": "answerable",
            "question": q,
            "answerable": True,
            "expected_behavior": "answer",
            "review_status": "draft_needs_human_review",
            "relevant_clause_ids": [sec] if sec else [],
            "relevant_source_pages": [page],
            "evidence_units": [{
                "question_id": f"DRAFT-{i:03d}",
                "evidence_id": f"DRAFT-{i:03d}-E01",
                "source": "satcom-ngp.pdf",
                "page": page,
                "clause_id": sec,
                "start_char": page_rel_start,
                "end_char": page_rel_end,
                "exact_supporting_excerpt": excerpt,
                "status": "draft_programmatically_verified"
            }],
            "abstention_expected": False,
            "source_chunk_id": c['chunk_id'],
        })
    questions.extend(UNANSWERABLE)
    out = {
        "dataset_id": "satcom_ngp_draft_eval_v1",
        "version": "1.0",
        "verification_status": "draft_generated_needs_human_review",
        "description": "Template-generated draft evaluation set from corpus manifest. Evidence spans are programmatically validated against source PDF offsets; question wording/completeness requires human review before use as a verified quality gate.",
        "source_pdf": "data/satcom-ngp.pdf",
        "questions": questions,
        "counts": {
            "total": len(questions),
            "answerable": sum(1 for q in questions if q.get('answerable')),
            "unanswerable": sum(1 for q in questions if not q.get('answerable')),
        }
    }
    out_path = ROOT / 'evaluation/eval_dataset_draft_50.json'
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(out['counts']))
    print('wrote', out_path)

if __name__ == '__main__':
    build()
