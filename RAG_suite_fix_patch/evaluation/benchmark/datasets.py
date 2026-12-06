"""Dataset loaders/validators for Phase 1 benchmark suites.

Suite A: EXP-001 primary benchmark (15 answerable questions, 20 verified evidence units).
Suite B: CI golden unanswerable subset (draft, preserved as-is).

This module reads canonical artifacts; it never modifies them.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.rag_core.evaluation import EvidenceUnit, Question, load_exp001_evidence, load_questions

from .contract import (
    SUITE_A_DEFAULT_GROUND_TRUTH,
    SUITE_A_DEFAULT_QUESTIONS,
    SUITE_A_ID,
    SUITE_A_VERIFICATION_STATUS,
    SUITE_B_DEFAULT_DATASET,
    SUITE_B_ID,
    SUITE_B_VERIFICATION_STATUS,
    SUITE_B_ANSWERABLE_DEFAULT_DATASET,
    SUITE_B_ANSWERABLE_ID,
    SUITE_C_DEFAULT_DATASET,
    SUITE_C_ID,
    DataValidationError,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class DatasetProvenance:
    dataset_id: str
    dataset_version: str
    dataset_path: str
    dataset_sha256: str
    ground_truth_path: Optional[str]
    ground_truth_sha256: Optional[str]
    question_count: int
    answerable_count: int
    unanswerable_count: int
    evidence_unit_count: int
    verification_status: str
    source_pdf_path: Optional[str] = None
    source_pdf_sha256: Optional[str] = None
    notes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SuiteAQuestion:
    question_id: str
    question: str
    expected_answer: str
    relevant_clause_ids: List[str]
    relevant_source_pages: List[int]
    evidence_units: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SuiteADataset:
    provenance: DatasetProvenance
    questions: List[SuiteAQuestion]
    raw_questions: List[Question]
    raw_evidence: List[Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provenance": self.provenance.to_dict(),
            "questions": [q.to_dict() for q in self.questions],
        }


@dataclass
class SuiteBQuestion:
    id: str
    type: str
    question: str
    expected_answer: Optional[str]
    abstention_expected: bool
    evidence_units: List[Dict[str, Any]]
    category: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SuiteBDataset:
    provenance: DatasetProvenance
    questions: List[SuiteBQuestion]
    source_dataset_id: Optional[str] = None
    source_dataset_version: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provenance": self.provenance.to_dict(),
            "source_dataset_id": self.source_dataset_id,
            "source_dataset_version": self.source_dataset_version,
            "questions": [q.to_dict() for q in self.questions],
        }


@dataclass
class SuiteBAnswerableQuestion:
    """Answerable edge-case question with its source evidence and draft lineage."""

    question_id: str
    question: str
    expected_answer: str
    evidence_clause_ids: List[str]
    required_evidence_units: List[Dict[str, Any]]
    category_tags: List[str] = field(default_factory=list)
    retrieval_challenge: Optional[str] = None
    verification_status: str = "draft_not_independently_verified"
    notes: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SuiteBAnswerableDataset:
    provenance: DatasetProvenance
    questions: List[SuiteBAnswerableQuestion]
    source_dataset_id: Optional[str] = None
    source_dataset_version: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provenance": self.provenance.to_dict(),
            "source_dataset_id": self.source_dataset_id,
            "source_dataset_version": self.source_dataset_version,
            "questions": [q.to_dict() for q in self.questions],
        }


@dataclass
class SuiteCQuestion:
    question_id: str
    question: str
    category: Optional[str]
    expected_answer: Optional[str]
    abstention_expected: bool
    evidence_units: List[Dict[str, Any]]
    question_type: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SuiteCDataset:
    provenance: DatasetProvenance
    questions: List[SuiteCQuestion]
    source_dataset_id: Optional[str] = None
    source_dataset_version: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provenance": self.provenance.to_dict(),
            "source_dataset_id": self.source_dataset_id,
            "source_dataset_version": self.source_dataset_version,
            "questions": [q.to_dict() for q in self.questions],
        }


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _validate_mapped_evidence_unit(ev: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    for f in ("question_id", "evidence_id", "source"):
        if not ev.get(f):
            errs.append(f"missing_{f}")
    for f in ("start_offset", "end_offset"):
        v = ev.get(f)
        if v is None or isinstance(v, bool) or not isinstance(v, int):
            errs.append(f"invalid_{f}")
    s = ev.get("start_offset")
    e = ev.get("end_offset")
    if isinstance(s, int) and isinstance(e, int):
        if s < 0 or e < 0:
            errs.append("negative_offset")
        if e <= s:
            errs.append("non_positive_span")
    if "start_char" in ev and "start_offset" not in ev:
        errs.append("unmapped_page_relative_offset")
    return errs


def load_suite_a(
    questions_path: str | Path = SUITE_A_DEFAULT_QUESTIONS,
    ground_truth_path: str | Path = SUITE_A_DEFAULT_GROUND_TRUTH,
    document: Any = None,
    source_pdf_path: str | Path | None = None,
) -> SuiteADataset:
    """Load Suite A (EXP-001 primary) with verified global offsets.

    Requires a SourceDocument for page-relative -> global offset mapping and excerpt verification.
    Raw page-relative offsets are never accepted as global offsets.
    """
    qpath = Path(questions_path)
    gpath = Path(ground_truth_path)
    raw_questions = load_questions(qpath)
    evidence_by_q: Dict[str, List[Dict[str, Any]]] = {q.question_id: [] for q in raw_questions}

    if document is None:
        payload = json.loads(gpath.read_text(encoding="utf-8"))
        entries = payload.get("entries", payload) if isinstance(payload, dict) else payload
        raw_has_page_relative = any(("start_char" in e or "end_char" in e) for e in entries)
        raise DataValidationError(
            "Suite A requires a valid source document for page-relative evidence mapping; raw page-relative offsets cannot be scored as global offsets.",
            code="missing_source_document_for_evidence_mapping",
            details={
                "questions_path": str(qpath.as_posix()),
                "ground_truth_path": str(gpath.as_posix()),
                "evidence_entries": len(entries),
                "raw_has_page_relative_offsets": raw_has_page_relative,
            },
        )

    raw_evidence, problems = load_exp001_evidence(gpath, document)
    if problems:
        raise DataValidationError(
            "Suite A evidence verification failed during offset mapping/excerpt verification.",
            code="evidence_mapping_verification_failed",
            details={"problems": problems[:20], "problem_count": len(problems)},
        )

    for ev in raw_evidence:
        evd = ev.to_dict()
        errs = _validate_mapped_evidence_unit(evd)
        if errs:
            raise DataValidationError(
                f"Mapped evidence unit invalid: {evd.get('evidence_id')}",
                code="invalid_mapped_evidence_unit",
                details={"evidence_id": evd.get("evidence_id"), "errors": errs},
            )
        evidence_by_q.setdefault(ev.question_id, []).append(evd)

    evidence_count = len(raw_evidence)
    questions: List[SuiteAQuestion] = []
    for q in raw_questions:
        q_evs = evidence_by_q.get(q.question_id, [])
        if not q_evs:
            raise DataValidationError(
                f"Question has no mapped evidence units: {q.question_id}",
                code="missing_mapped_evidence_units",
                details={"question_id": q.question_id},
            )
        questions.append(
            SuiteAQuestion(
                question_id=q.question_id,
                question=q.question,
                expected_answer=q.expected_answer,
                relevant_clause_ids=list(q.relevant_clause_ids),
                relevant_source_pages=list(q.relevant_source_pages),
                evidence_units=q_evs,
            )
        )

    pdf_sha = sha256_file(Path(source_pdf_path)) if source_pdf_path and Path(source_pdf_path).exists() else None
    prov = DatasetProvenance(
        dataset_id=SUITE_A_ID,
        dataset_version="v1",
        dataset_path=str(qpath.as_posix()),
        dataset_sha256=sha256_file(qpath),
        ground_truth_path=str(gpath.as_posix()),
        ground_truth_sha256=sha256_file(gpath),
        question_count=len(questions),
        answerable_count=len(questions),
        unanswerable_count=0,
        evidence_unit_count=evidence_count,
        verification_status=SUITE_A_VERIFICATION_STATUS,
        source_pdf_path=str(Path(source_pdf_path).as_posix()) if source_pdf_path else None,
        source_pdf_sha256=pdf_sha,
        notes={"evidence_verified_against_document": True, "verification_problems": []},
    )
    return SuiteADataset(provenance=prov, questions=questions, raw_questions=raw_questions, raw_evidence=raw_evidence)


def validate_suite_a(dataset: SuiteADataset, expected_questions: int = 15, expected_evidence: int = 20) -> List[str]:
    errors: List[str] = []
    p = dataset.provenance
    if p.dataset_id != SUITE_A_ID:
        errors.append(f"unexpected dataset_id: {p.dataset_id}")
    if p.question_count != expected_questions:
        errors.append(f"question_count {p.question_count} != {expected_questions}")
    if p.evidence_unit_count != expected_evidence:
        errors.append(f"evidence_unit_count {p.evidence_unit_count} != {expected_evidence}")
    if p.unanswerable_count != 0:
        errors.append("Suite A must have zero unanswerable questions")
    if not p.notes.get("evidence_verified_against_document"):
        errors.append("evidence_not_verified_against_source_document")
    ids = [q.question_id for q in dataset.questions]
    if len(ids) != len(set(ids)):
        errors.append("duplicate question IDs")
    for q in dataset.questions:
        if not q.evidence_units:
            errors.append(f"{q.question_id}: missing evidence units")
        for ev in q.evidence_units:
            evd = ev if isinstance(ev, dict) else (ev.to_dict() if hasattr(ev, "to_dict") else dict(ev.__dict__))
            if "start_char" in evd and ("start_offset" not in evd or evd.get("start_offset") is None):
                errors.append(f"{q.question_id}:{evd.get('evidence_id')}: unmapped_page_relative_offset")
            for f in ("start_offset", "end_offset"):
                v = evd.get(f)
                if v is None or isinstance(v, bool) or not isinstance(v, int):
                    errors.append(f"{q.question_id}:{evd.get('evidence_id')}: invalid_{f}")
            s, e = evd.get("start_offset"), evd.get("end_offset")
            if isinstance(s, int) and isinstance(e, int) and e <= s:
                errors.append(f"{q.question_id}:{evd.get('evidence_id')}: non_positive_span")
    return errors


def load_suite_b(
    dataset_path: str | Path = SUITE_B_DEFAULT_DATASET,
    include_types: Optional[Sequence[str]] = None,
) -> SuiteBDataset:
    """Load Suite B as unanswerable subset from CI golden dataset. Draft status preserved."""
    path = Path(dataset_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    questions_raw = payload.get("questions", [])
    selected: List[SuiteBQuestion] = []
    for q in questions_raw:
        qtype = str(q.get("type") or "")
        is_unanswerable = qtype != "answerable"
        if include_types is not None and qtype not in include_types:
            continue
        if include_types is None and not is_unanswerable:
            continue
        selected.append(
            SuiteBQuestion(
                id=str(q.get("id") or ""),
                type=qtype,
                question=str(q.get("question") or ""),
                expected_answer=q.get("expected_answer"),
                abstention_expected=bool(q.get("abstention_expected", True)),
                evidence_units=list(q.get("evidence_units") or []),
                category=q.get("category"),
            )
        )

    prov = DatasetProvenance(
        dataset_id=SUITE_B_ID,
        dataset_version="v1_draft",
        dataset_path=str(path.as_posix()),
        dataset_sha256=sha256_file(path),
        ground_truth_path=str(path.as_posix()),
        ground_truth_sha256=sha256_file(path),
        question_count=len(selected),
        answerable_count=0,
        unanswerable_count=len(selected),
        evidence_unit_count=sum(len(q.evidence_units) for q in selected),
        verification_status=SUITE_B_VERIFICATION_STATUS,
        notes={
            "source_dataset_id": payload.get("dataset_id"),
            "source_dataset_version": payload.get("version"),
            "source_verification_status": payload.get("verification_status"),
            "selection": "unanswerable_only",
        },
    )
    return SuiteBDataset(
        provenance=prov,
        questions=selected,
        source_dataset_id=payload.get("dataset_id"),
        source_dataset_version=payload.get("version"),
    )


def validate_suite_b(dataset: SuiteBDataset) -> List[str]:
    errors: List[str] = []
    p = dataset.provenance
    if p.dataset_id != SUITE_B_ID:
        errors.append(f"unexpected dataset_id: {p.dataset_id}")
    if "draft" not in p.verification_status:
        errors.append("Suite B must preserve draft verification status")
    if p.answerable_count != 0:
        errors.append("Suite B must contain no answerable questions")
    for q in dataset.questions:
        if q.type == "answerable":
            errors.append(f"{q.id}: answerable question in Suite B")
        if not q.abstention_expected:
            errors.append(f"{q.id}: abstention_expected must be true")
        # unanswerables may have empty evidence units; that's expected
    return errors


def load_suite_b_answerable(
    dataset_path: str | Path = SUITE_B_ANSWERABLE_DEFAULT_DATASET,
) -> SuiteBAnswerableDataset:
    """Load the draft answerable edge-case suite without changing its source schema.

    Page-relative offsets and global offsets are both retained with their original
    field names. The adapter does not claim independent verification.
    """
    path = Path(dataset_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("questions"), list):
        raise DataValidationError("Suite B answerable dataset must contain a questions array", code="invalid_suite_b_answerable_shape")

    questions: List[SuiteBAnswerableQuestion] = []
    for raw in payload["questions"]:
        qid = str(raw.get("question_id") or "").strip()
        answerability = raw.get("expected_answerability")
        answer = raw.get("expected_answer")
        evidence = raw.get("required_evidence_units") or []
        if not qid or not str(raw.get("question") or "").strip():
            raise DataValidationError("Suite B question is missing its ID or question text", code="invalid_suite_b_answerable_question", details={"question_id": qid})
        if answerability != "answerable" or not isinstance(answer, str) or not answer.strip():
            raise DataValidationError("Suite B answerable item must have answerable status and a non-empty expected answer", code="invalid_suite_b_answerable_semantics", details={"question_id": qid})
        if not isinstance(evidence, list) or not evidence:
            raise DataValidationError("Suite B answerable item must include required evidence units", code="missing_suite_b_evidence", details={"question_id": qid})
        normalized_evidence = []
        for ev in evidence:
            if not isinstance(ev, dict):
                raise DataValidationError("Evidence unit must be an object", code="invalid_suite_b_evidence", details={"question_id": qid})
            required = ("question_id", "evidence_id", "source", "page", "clause_id", "start_offset", "end_offset", "exact_supporting_excerpt")
            missing = [key for key in required if ev.get(key) is None or ev.get(key) == ""]
            if missing:
                raise DataValidationError("Evidence unit is missing required provenance fields", code="incomplete_suite_b_evidence", details={"question_id": qid, "missing": missing})
            start, end = ev.get("start_offset"), ev.get("end_offset")
            if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start:
                raise DataValidationError("Evidence unit has invalid global offsets", code="invalid_suite_b_global_offsets", details={"question_id": qid, "evidence_id": ev.get("evidence_id")})
            page = ev.get("page")
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                raise DataValidationError("Evidence unit has an invalid 1-based source page", code="invalid_suite_b_page", details={"question_id": qid, "evidence_id": ev.get("evidence_id")})
            for offset_key in ("start_char", "end_char"):
                if offset_key in ev and (isinstance(ev[offset_key], bool) or not isinstance(ev[offset_key], int) or ev[offset_key] < 0):
                    raise DataValidationError("Evidence unit has an invalid page-relative offset", code="invalid_suite_b_page_relative_offsets", details={"question_id": qid, "evidence_id": ev.get("evidence_id"), "field": offset_key})
            if not isinstance(ev.get("exact_supporting_excerpt"), str) or not ev["exact_supporting_excerpt"].strip():
                raise DataValidationError("Evidence unit must preserve its exact supporting excerpt", code="missing_suite_b_excerpt", details={"question_id": qid, "evidence_id": ev.get("evidence_id")})
            if ev.get("question_id") != qid:
                raise DataValidationError("Evidence question_id does not match its parent question", code="suite_b_evidence_question_mismatch", details={"question_id": qid, "evidence_id": ev.get("evidence_id")})
            normalized_evidence.append(dict(ev))
        evidence_ids = [str(ev.get("evidence_id")) for ev in normalized_evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise DataValidationError("Suite B question contains duplicate evidence IDs", code="duplicate_suite_b_evidence_ids", details={"question_id": qid})
        questions.append(SuiteBAnswerableQuestion(
            question_id=qid, question=str(raw["question"]), expected_answer=answer,
            evidence_clause_ids=list(raw.get("evidence_clause_ids") or []),
            required_evidence_units=normalized_evidence,
            category_tags=list(raw.get("category_tags") or []),
            retrieval_challenge=raw.get("retrieval_challenge"),
            verification_status=str(raw.get("verification_status") or payload.get("verification_status") or "draft_not_independently_verified"),
            notes=raw.get("notes"),
        ))
    ids = [q.question_id for q in questions]
    if len(ids) != len(set(ids)):
        raise DataValidationError("Suite B contains duplicate question IDs", code="duplicate_suite_b_question_ids")
    prov = DatasetProvenance(
        dataset_id=SUITE_B_ANSWERABLE_ID, dataset_version=str(payload.get("version") or "unknown"),
        dataset_path=path.as_posix(), dataset_sha256=sha256_file(path),
        ground_truth_path=path.as_posix(), ground_truth_sha256=sha256_file(path),
        question_count=len(questions), answerable_count=len(questions), unanswerable_count=0,
        evidence_unit_count=sum(len(q.required_evidence_units) for q in questions),
        verification_status=str(payload.get("status") or "draft_not_independently_verified"),
        source_pdf_path=payload.get("source_pdf"),
        source_pdf_sha256=payload.get("source_pdf_sha256"),
        notes={"source_dataset_id": payload.get("dataset_id"), "source_dataset_version": payload.get("version"), "source_status": payload.get("status"), "suite": "answerable_edge_cases", "evidence_offsets": "global offsets retained; page-relative offsets retained separately", "source_audit": "evaluation/drafts/suite_b_edge_case_answerable_draft_v4_source_audit.json"},
    )
    return SuiteBAnswerableDataset(provenance=prov, questions=questions, source_dataset_id=payload.get("dataset_id"), source_dataset_version=payload.get("version"))


def validate_suite_b_answerable(dataset: SuiteBAnswerableDataset) -> List[str]:
    errors: List[str] = []
    if dataset.provenance.dataset_id != SUITE_B_ANSWERABLE_ID:
        errors.append("unexpected Suite B answerable dataset_id")
    if "draft" not in dataset.provenance.verification_status:
        errors.append("Suite B answerable verification status must remain draft")
    if dataset.provenance.unanswerable_count != 0:
        errors.append("Suite B answerable must contain no unanswerable questions")
    for q in dataset.questions:
        if not q.expected_answer.strip() or not q.required_evidence_units:
            errors.append(f"{q.question_id}: expected answer and evidence are required")
    return errors


def validate_suite_b_answerable_source(dataset: SuiteBAnswerableDataset, document: Any) -> List[str]:
    """Verify Suite B evidence offsets and exact excerpts against a SourceDocument.

    Suite B stores page-relative offsets into each page's stripped pypdf text and
    global offsets into SourceDocument.text. This validator checks the mapping
    and the exact source slice; it does not certify semantic correctness of the
    expected answer or independent human review.
    """
    errors: List[str] = []
    pages = getattr(document, "pages", None)
    full_text = getattr(document, "text", None)
    if not isinstance(pages, list) or not isinstance(full_text, str):
        return ["invalid_source_document"]

    for question in dataset.questions:
        clause_ids = set(question.evidence_clause_ids)
        evidence_clause_ids = set()
        for ev in question.required_evidence_units:
            evidence_id = str(ev.get("evidence_id") or "<missing>")
            page_number = ev.get("page")
            if isinstance(page_number, bool) or not isinstance(page_number, int) or not (1 <= page_number <= len(pages)):
                errors.append(f"{question.question_id}:{evidence_id}: invalid_page")
                continue
            page = pages[page_number - 1]
            start_char, end_char = ev.get("start_char"), ev.get("end_char")
            if any(isinstance(v, bool) or not isinstance(v, int) for v in (start_char, end_char)):
                errors.append(f"{question.question_id}:{evidence_id}: missing_page_relative_offsets")
                continue
            leading = len(page.text) - len(page.text.lstrip())
            page_text_without_leading = page.text[leading:]
            if not (0 <= start_char < end_char <= len(page_text_without_leading)):
                errors.append(f"{question.question_id}:{evidence_id}: page_relative_span_out_of_bounds")
                continue
            expected_start = page.start_char + leading + start_char
            expected_end = page.start_char + leading + end_char
            if (ev.get("start_offset"), ev.get("end_offset")) != (expected_start, expected_end):
                errors.append(f"{question.question_id}:{evidence_id}: global_offset_mapping_mismatch")
                continue
            excerpt = ev.get("exact_supporting_excerpt")
            if not isinstance(excerpt, str) or full_text[expected_start:expected_end] != excerpt:
                errors.append(f"{question.question_id}:{evidence_id}: exact_excerpt_mismatch")
            clause_id = ev.get("clause_id")
            if clause_id:
                evidence_clause_ids.add(str(clause_id))
        if not evidence_clause_ids.issubset(clause_ids):
            errors.append(f"{question.question_id}: evidence_clause_ids_missing_source_clause_ids")
    return errors


def load_suite_c_unanswerable(dataset_path: str | Path = SUITE_C_DEFAULT_DATASET) -> SuiteCDataset:
    """Load the dedicated unanswerable suite, preserving categories and draft status."""
    path = Path(dataset_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("questions"), list):
        raise DataValidationError("Suite C dataset must contain a questions array", code="invalid_suite_c_shape")
    questions: List[SuiteCQuestion] = []
    for raw in payload["questions"]:
        qid = str(raw.get("id") or raw.get("question_id") or "").strip()
        qtext = str(raw.get("question") or "").strip()
        evidence = raw.get("evidence_units") or []
        if not qid or not qtext:
            raise DataValidationError("Suite C question is missing its ID or question text", code="invalid_suite_c_question")
        if raw.get("abstention_expected") is not True or raw.get("expected_answer") is not None or evidence:
            raise DataValidationError("Suite C items must be unanswerable, expect abstention, and contain no evidence units", code="invalid_suite_c_semantics", details={"question_id": qid})
        questions.append(SuiteCQuestion(qid, qtext, raw.get("category"), None, True, [], str(raw.get("type") or "unanswerable")))
    ids = [q.question_id for q in questions]
    if len(ids) != len(set(ids)):
        raise DataValidationError("Suite C contains duplicate question IDs", code="duplicate_suite_c_question_ids")
    prov = DatasetProvenance(
        dataset_id=SUITE_C_ID, dataset_version=str(payload.get("version") or "unknown"),
        dataset_path=path.as_posix(), dataset_sha256=sha256_file(path),
        ground_truth_path=path.as_posix(), ground_truth_sha256=sha256_file(path),
        question_count=len(questions), answerable_count=0, unanswerable_count=len(questions),
        evidence_unit_count=0, verification_status=str(payload.get("verification_status") or "draft_not_independently_verified"),
        source_pdf_path=payload.get("source_pdf"), source_pdf_sha256=payload.get("source_pdf_sha256"),
        notes={"source_dataset_id": payload.get("dataset_id"), "source_dataset_version": payload.get("version"), "description": payload.get("description"), "suite": "unanswerable_abstention", "source_audit": "evaluation/drafts/suite_c_unanswerable_draft_v1_source_audit.json"},
    )
    return SuiteCDataset(provenance=prov, questions=questions, source_dataset_id=payload.get("dataset_id"), source_dataset_version=payload.get("version"))


def validate_suite_c_unanswerable(dataset: SuiteCDataset) -> List[str]:
    errors: List[str] = []
    if dataset.provenance.dataset_id != SUITE_C_ID:
        errors.append("unexpected Suite C dataset_id")
    if "draft" not in dataset.provenance.verification_status:
        errors.append("Suite C verification status must remain draft")
    if dataset.provenance.answerable_count != 0 or dataset.provenance.evidence_unit_count != 0:
        errors.append("Suite C must contain only unanswerable questions without evidence")
    for q in dataset.questions:
        if not q.abstention_expected or q.expected_answer is not None or q.evidence_units:
            errors.append(f"{q.question_id}: invalid unanswerable semantics")
    return errors
