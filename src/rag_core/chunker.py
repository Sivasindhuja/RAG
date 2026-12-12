"""Structure-aware chunker for regulatory policy documents (canonical core).

Primary segmentation unit: the numbered policy clause (for example ``3.6.7`` or
``4.3.2``), introduced by an ``ARTICLE-N`` heading block.

Design notes:

- Heading blocks are scanned per PDF page, so a trailing page number cannot fuse
  with the next page's first clause id (``2`` + ``2.4`` must never become ``22.4``).
- Heading blocks may wrap across extracted lines (article titles and some clause
  titles are split by the PDF extractor). Upper-case continuation lines are
  absorbed; ordinary body prose is not treated as part of the heading.
- Content of one heading runs until the start of the next heading or the end of
  the document; heading context is retained in chunk metadata.
- Oversized clauses are kept whole by default. When a technical soft limit is
  exceeded, splitting is attempted only at safe structural boundaries
  (subclauses, enumerated items with intro, independent paragraphs, then safe
  sentences). If no safe boundary exists, the clause is kept whole and flagged.
- No arbitrary character-boundary splitting is performed.
- Malformed / unrecognised headings do not cause content loss: unlabelled body
  text is emitted as an unsectioned chunk instead of being dropped.
- No source text is silently discarded; chunk source ranges are exact slices of
  the extracted document text.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .document import SourceDocument

ARTICLE_RE = re.compile(r"^[ \t]*ARTICLE[-\s]*\d+[ \t]*:", re.IGNORECASE)
CLAUSE_RE = re.compile(r"^[ \t]*(\d+(?:\.\d+)+)[ \t]+([A-Z])")

MAX_CHUNK_CHARS = 1000  # soft target (chars), not a hard model limit
DEFAULT_EMBEDDING_MAX_TOKENS = 8192  # Snowflake Arctic Embed L v2.0 tokenizer/model max length
STRATEGY_NAME = "structure_aware"

_TOKENIZER_CACHE: dict[str, Any] = {}


def get_embedding_tokenizer(model_name: str = "Snowflake/snowflake-arctic-embed-l-v2.0"):
    """Lazy-load tokenizer associated with embedding model. Cached per process."""
    tok = _TOKENIZER_CACHE.get(model_name)
    if tok is not None:
        return tok
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    _TOKENIZER_CACHE[model_name] = tok
    return tok


def count_embedding_tokens(text: str, model_name: str = "Snowflake/snowflake-arctic-embed-l-v2.0", tokenizer: Any = None) -> int:
    """Count tokens using the model tokenizer, including special tokens."""
    tok = tokenizer or get_embedding_tokenizer(model_name)
    return len(tok.encode(text, add_special_tokens=True))


def effective_embedding_token_limit(model_name: str = "Snowflake/snowflake-arctic-embed-l-v2.0", tokenizer: Any = None) -> int:
    """Effective max sequence length from tokenizer/model config."""
    tok = tokenizer or get_embedding_tokenizer(model_name)
    max_len = getattr(tok, 'model_max_length', None)
    if isinstance(max_len, int) and 0 < max_len < 1_000_000:
        return max_len
    return DEFAULT_EMBEDDING_MAX_TOKENS
HIERARCHICAL_CLAUSE_REFERENCE_STRATEGY = "hierarchical_clause_reference_v1"
FIXED_CHARACTER_STRATEGY = "fixed_character"

_REF_TOKEN_RE = re.compile(
    r"\b(?P<id>\d+(?:\.\d+){1,5}(?:\([a-zA-Z0-9]+\))*|ARTICLE\s*[- ]?\d+|Section\s*\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)
_REF_RANGE_RE = re.compile(
    r"\b(?P<a>\d+(?:\.\d+){1,5}(?:\([a-zA-Z0-9]+\))*)\s*(?:to|-|–|—)\s*(?P<b>\d+(?:\.\d+){1,5}(?:\([a-zA-Z0-9]+\))*)\b",
    re.IGNORECASE,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_reference(ref: str) -> str:
    r = " ".join(ref.strip().split())
    r = re.sub(r"\bARTICLE\s*[- ]?", "ARTICLE-", r, flags=re.IGNORECASE)
    r = re.sub(r"\bSection\s*", "", r, flags=re.IGNORECASE)
    r = r.replace(" ", "")
    # normalize subclause case (a) -> (a)
    r = re.sub(r"\(([A-Za-z0-9]+)\)", lambda m: f"({m.group(1).lower()})", r)
    return r


def extract_cross_references(text: str) -> List[Dict[str, Any]]:
    """Conservative explicit reference extraction. Does not resolve targets."""
    refs: List[Dict[str, Any]] = []
    seen = set()
    # ranges first
    for m in _REF_RANGE_RE.finditer(text):
        orig = m.group(0)
        norm = _normalize_reference(orig)
        key = ("range", norm, m.start(), m.end())
        if key in seen:
            continue
        seen.add(key)
        refs.append({
            "original_reference": orig,
            "normalized_reference": norm,
            "reference_type": "range",
            "start_char_in_chunk": m.start(),
            "end_char_in_chunk": m.end(),
            "resolved_target_id": None,
            "resolution_status": "unresolved",
            "relationship_type": "explicit_cross_reference",
        })
    for m in _REF_TOKEN_RE.finditer(text):
        orig = m.group(0)
        # skip if inside a range match already captured (simple overlap check)
        if any(r["start_char_in_chunk"] <= m.start() and m.end() <= r["end_char_in_chunk"] for r in refs if r["reference_type"] == "range"):
            continue
        norm = _normalize_reference(orig)
        key = ("ref", norm, m.start(), m.end())
        if key in seen:
            continue
        seen.add(key)
        refs.append({
            "original_reference": orig,
            "normalized_reference": norm,
            "reference_type": "single",
            "start_char_in_chunk": m.start(),
            "end_char_in_chunk": m.end(),
            "resolved_target_id": None,
            "resolution_status": "unresolved",
            "relationship_type": "explicit_cross_reference",
        })
    refs.sort(key=lambda r: (r["start_char_in_chunk"], r["end_char_in_chunk"]))
    return refs


def resolve_cross_references(references: List[Dict[str, Any]], known_ids: Dict[str, str]) -> List[Dict[str, Any]]:
    """Resolve references against known structural IDs. Conservative: no guessing."""
    out = []
    for r in references:
        rr = dict(r)
        norm = rr.get("normalized_reference", "")
        rtype = rr.get("reference_type")
        if rtype == "range":
            # resolve endpoints; mark ambiguous if not both resolvable to same parent or clear
            a, b = None, None
            m = _REF_RANGE_RE.match(rr.get("original_reference", ""))
            if m:
                a = _normalize_reference(m.group("a"))
                b = _normalize_reference(m.group("b"))
            ra = known_ids.get(a) if a else None
            rb = known_ids.get(b) if b else None
            if ra and rb:
                rr["resolved_target_id"] = ra
                rr["resolution_status"] = "ambiguous"  # range targets multiple; keep conservative
                rr["resolved_target_ids"] = [ra, rb]
            elif ra or rb:
                rr["resolved_target_id"] = ra or rb
                rr["resolution_status"] = "ambiguous"
                rr["resolved_target_ids"] = [x for x in [ra, rb] if x]
            else:
                rr["resolution_status"] = "unresolved"
            out.append(rr)
            continue

        # strip subclause for base lookup: 3.6.7(a) -> 3.6.7
        base = re.sub(r"\([a-zA-Z0-9]+\)+$", "", norm)
        candidates = []
        if norm in known_ids:
            candidates.append(known_ids[norm])
        if base in known_ids and known_ids[base] not in candidates:
            candidates.append(known_ids[base])
        # article refs
        if norm.upper().startswith("ARTICLE-"):
            art = norm.upper()
            if art in known_ids:
                candidates = [known_ids[art]]
        if len(candidates) == 1:
            rr["resolved_target_id"] = candidates[0]
            rr["resolution_status"] = "resolved"
        elif len(candidates) > 1:
            rr["resolved_target_id"] = candidates[0]
            rr["resolved_target_ids"] = candidates
            rr["resolution_status"] = "ambiguous"
        else:
            rr["resolution_status"] = "unresolved"
        out.append(rr)
    return out


@dataclass(frozen=True)
class Heading:
    """A detected heading block within the source document."""

    kind: str  # "article" | "clause"
    start: int
    article_id: Optional[str]
    section_id: Optional[str]
    hierarchy: Optional[Tuple[str, ...]]
    heading_text: str


@dataclass
class Chunk:
    """One retrievable chunk with traceable source metadata."""

    chunk_id: str
    source: str
    article: Optional[str]
    section: Optional[str]
    section_hierarchy: Optional[Tuple[str, ...]]
    heading: Optional[str]
    start_page: int
    end_page: int
    start_offset: int
    end_offset: int
    text: str
    chunking_strategy: str
    chunk_sequence: int
    part: int = 0
    start_page_char: int = 0
    end_page_char: int = 0
    # Hierarchical/reference-aware metadata (additive; defaults preserve compatibility)
    article_id: Optional[str] = None
    article_title: Optional[str] = None
    section_id: Optional[str] = None
    section_title: Optional[str] = None
    subsection_id: Optional[str] = None
    subsection_title: Optional[str] = None
    clause_id: Optional[str] = None
    parent_clause_id: Optional[str] = None
    paragraph_index: Optional[int] = None
    subclause_id: Optional[str] = None
    chunk_type: str = "clause"
    continuation_index: int = 0
    continuation_count: int = 1
    previous_chunk_id: Optional[str] = None
    next_chunk_id: Optional[str] = None
    parent_id: Optional[str] = None
    heading_ancestry: Optional[str] = None
    references: List[Dict[str, Any]] = field(default_factory=list)
    text_hash: Optional[str] = None
    chunking_version: Optional[str] = None
    source_page_start: Optional[int] = None
    source_page_end: Optional[int] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    embedding_text: Optional[str] = None
    split_reason: Optional[str] = None
    embedding_limit_exceeded: bool = False
    canonical_clause_id: Optional[str] = None
    canonical_clause_text_hash: Optional[str] = None
    canonical_start_offset: Optional[int] = None
    canonical_end_offset: Optional[int] = None
    canonical_id: Optional[str] = None  # machine identity of canonical clause record
    canonical_record_id: Optional[str] = None  # compatibility alias of canonical_id

    def __setattr__(self, name: str, value: Any) -> None:
        # Keep canonical_id and canonical_record_id as exact aliases.
        if name in {"canonical_id", "canonical_record_id"}:
            other = "canonical_record_id" if name == "canonical_id" else "canonical_id"
            other_val = self.__dict__.get(other)
            if value is None:
                if other_val is not None:
                    # Allow dataclass init/default assignment when alias already synced;
                    # reject explicit user clearing to keep identity stable.
                    if self.__dict__.get(name) == other_val:
                        try:
                            import sys
                            caller = sys._getframe(1).f_code.co_name
                        except Exception:
                            caller = ""
                        if caller == "__init__":
                            object.__setattr__(self, name, other_val)
                            return
                    raise ValueError(
                        f"Cannot clear {name} while {other} is non-None; "
                        "canonical_id and canonical_record_id must remain equal aliases."
                    )
                object.__setattr__(self, "canonical_id", None)
                object.__setattr__(self, "canonical_record_id", None)
                return
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string or None")
            if other_val is not None and other_val != value:
                # Allow reassignment when aliases are already synced (normal case).
                # Reject conflicting non-None constructor arguments.
                if self.__dict__.get(name) == other_val:
                    try:
                        import sys
                        frame = sys._getframe(1)
                        if frame.f_code.co_name == "__init__":
                            init_id = frame.f_locals.get("canonical_id")
                            init_rec = frame.f_locals.get("canonical_record_id")
                            if init_id is not None and init_rec is not None and init_id != init_rec:
                                raise ValueError(
                                    f"Conflicting canonical identity: canonical_id={init_id!r} != canonical_record_id={init_rec!r}. "
                                    "canonical_id and canonical_record_id must be equal when both populated."
                                )
                    except ValueError:
                        raise
                    except Exception:
                        pass
                    # synced reassignment - update both
                    object.__setattr__(self, "canonical_id", value)
                    object.__setattr__(self, "canonical_record_id", value)
                    return
                raise ValueError(
                    f"Conflicting canonical identity: {name}={value!r} != {other}={other_val!r}. "
                    "canonical_id and canonical_record_id must be equal when both populated."
                )
            object.__setattr__(self, "canonical_id", value)
            object.__setattr__(self, "canonical_record_id", value)
            return
        object.__setattr__(self, name, value)


@dataclass
class CanonicalClause:
    """Complete logical clause record. Retrieval parts link to this record."""

    canonical_id: str
    source: str
    article: Optional[str]
    section: Optional[str]
    clause_id: Optional[str]
    heading: Optional[str]
    heading_ancestry: Optional[str]
    start_offset: int
    end_offset: int
    start_page: int
    end_page: int
    text: str
    text_hash: str
    retrieval_chunk_ids: List[str] = field(default_factory=list)
    part_count: int = 1
    split_reason: Optional[str] = None
    embedding_limit_exceeded: bool = False


class ChunkingResult(list):
    """Backward-compatible list of retrieval chunks with canonical clause records."""

    def __init__(self, retrieval_chunks: List[Chunk], canonical_clauses: List[CanonicalClause]):
        super().__init__(retrieval_chunks)
        self.retrieval_chunks = self  # alias for explicit access; keep in sync
        self.canonical_clauses = canonical_clauses


@dataclass
class _OpenHeading:
    heading: Heading
    lines: List[str] = field(default_factory=list)
    absorb: bool = True


def _iter_lines(text: str) -> List[Tuple[int, str]]:
    """Return ``(start_offset, line_text)`` pairs for every line in ``text``."""
    result: List[Tuple[int, str]] = []
    offset = 0
    for raw in text.split("\n"):
        result.append((offset, raw))
        offset += len(raw) + 1
    return result


def _iter_page_lines(document: SourceDocument) -> List[Tuple[int, int, str]]:
    """Return ``(page_number, start_offset, line_text)`` in document order.

    Lines are split per page rather than across the concatenated document text.
    This is essential: joining pages without a separator otherwise fuses a
    trailing page number (for example ``2`` at the bottom of page 2) with the
    first clause heading of the next page (``2.4``), producing a false clause id
    such as ``22.4`` and a chunk that starts on the wrong page.
    """
    result: List[Tuple[int, int, str]] = []
    for page in document.pages:
        offset = page.start_char
        for raw in page.text.split("\n"):
            result.append((page.page_number, offset, raw))
            offset += len(raw) + 1
    return result


def _is_page_furniture(stripped: str, page_number: int) -> bool:
    """True for a standalone page-number line belonging to the current page."""
    return stripped.isdigit() and int(stripped) == page_number


def _heading_like(text: str) -> bool:
    """Heuristic: an extracted heading line rather than ordinary body prose.

    The SATCOM NGP headings are predominantly upper-case.  Requiring a high
    upper-case ratio prevents a heading from swallowing the following body
    paragraph when the PDF extractor omitted a blank line.
    """
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return False
    upper = sum(1 for char in letters if char.isupper())
    return (upper / len(letters)) >= 0.75


def _finalise(open_heading: _OpenHeading, fallback_article: Optional[str]) -> Heading:
    heading = open_heading.heading
    resolved_article = heading.article_id if heading.article_id is not None else fallback_article
    return Heading(
        kind=heading.kind,
        start=heading.start,
        article_id=resolved_article,
        section_id=heading.section_id,
        hierarchy=heading.hierarchy,
        heading_text=" ".join(
            line.strip() for line in open_heading.lines if line and line.strip()
        ),
    )


def _article_number(article_id: Optional[str]) -> Optional[str]:
    """Extract the numeric part of an ``ARTICLE-N`` identifier."""
    if not article_id:
        return None
    match = re.search(r"(\d+)\s*$", article_id)
    return match.group(1) if match else None


def _normalise_section_id(
    section_id: str,
    page_number: Optional[int],
    article_id: Optional[str] = None,
) -> str:
    """Remove a trailing-page-number artefact from a numbered clause id.

    The extractor can place the page number immediately before the next page's
    first clause (for example ``22.4`` where ``2`` is the page footer and ``2.4``
    is the clause, or ``124.1`` where ``12`` is the footer and ``4.1`` is the
    clause).  Stripping is deliberately conservative:

    * the original identifier must not already agree with the current article;
    * the remainder must be a valid dotted numeric path; and
    * the first component of the remainder must equal the current article
      number.

    The article check is what prevents the helper from corrupting a genuine
    clause such as ``12.4.1`` inside Article 12.
    """
    if page_number is None:
        return section_id
    article_number = _article_number(article_id)
    if article_number is None:
        return section_id
    first_component = section_id.split(".", 1)[0]
    if first_component == article_number:
        return section_id

    prefix = str(page_number)
    if not section_id.startswith(prefix) or len(section_id) <= len(prefix):
        return section_id
    remainder = section_id[len(prefix) :]
    parts = remainder.split(".")
    if not remainder or not all(part.isdigit() and part for part in parts):
        return section_id
    if parts[0] != article_number:
        return section_id
    return remainder


def _find_headings(document: SourceDocument) -> List[Heading]:
    """Scan the document page by page and return heading blocks in source order."""
    headings: List[Heading] = []
    current_article: Optional[str] = None
    open_heading: Optional[_OpenHeading] = None

    def close_open() -> None:
        nonlocal open_heading
        if open_heading is not None:
            headings.append(_finalise(open_heading, current_article))
            open_heading = None

    for page_number, start, raw in _iter_page_lines(document):
        stripped = raw.strip()
        if not stripped or _is_page_furniture(stripped, page_number):
            close_open()
            continue

        if ARTICLE_RE.match(stripped) is not None:
            close_open()
            article_id = ARTICLE_RE.match(stripped).group().strip().rstrip(":").strip()
            open_heading = _OpenHeading(
                heading=Heading(
                    kind="article",
                    start=start,
                    article_id=article_id,
                    section_id=None,
                    hierarchy=None,
                    heading_text="",
                ),
                lines=[stripped],
                absorb=True,
            )
            current_article = article_id
            continue

        clause_match = CLAUSE_RE.match(stripped)
        if clause_match is not None:
            close_open()
            section_id = clause_match.group(1)
            normalised = _normalise_section_id(section_id, page_number, current_article)
            open_heading = _OpenHeading(
                heading=Heading(
                    kind="section",
                    start=start,
                    article_id=current_article,
                    section_id=normalised,
                    hierarchy=tuple(normalised.split(".")) if normalised else None,
                    heading_text="",
                ),
                lines=[stripped],
                absorb=_heading_like(stripped),
            )
            continue

        if open_heading is not None and open_heading.absorb and _heading_like(stripped):
            open_heading.lines.append(stripped)
        else:
            close_open()

    close_open()
    return headings


def _paragraphs(content: str) -> List[Tuple[str, int]]:
    """Split trimmed content into ``(text, start_offset)`` paragraphs."""
    segments: List[Tuple[str, int]] = []
    previous_end = 0
    for match in re.finditer(r"\n[ \t]*\n", content):
        segments.append((content[previous_end : match.start()], previous_end))
        previous_end = match.end()
    segments.append((content[previous_end:], previous_end))
    return [(text, start) for text, start in segments if text.strip()]


_LIST_ITEM_START_RE = re.compile(r"^(?:\(?[a-zA-Z0-9ivxIVX]{1,4}[.)]\s+|[•\-\u2013\u2014]\s+)")
_SUBCLAUSE_START_RE = re.compile(r"^(\d+(?:\.\d+)+)\s+")
_HEADING_BLOCK_RE = re.compile(r"^(?:ARTICLE[-\s]*\d+\b|\d+(?:\.\d+)+\s+)", re.IGNORECASE)
_CONDITION_START_RE = re.compile(
    r"^(?:provided\s+that|provided\s+further\s+that|subject\s+to|except\s+that|except\s+where|unless|where\s+|notwithstanding)\b",
    re.IGNORECASE,
)
_CONTRAST_EXCEPTION_START_RE = re.compile(
    r"^(?:however|nevertheless|nonetheless|notwithstanding|on\s+the\s+other\s+hand|in\s+contrast|conversely|instead)\b",
    re.IGNORECASE,
)
_BACKWARD_DEP_RE = re.compile(
    r"^(?:the\s+authorisation|this\s+authorisation|that\s+authorisation|such\s+conditions?|such\s+authorisation|such\s+licen[cs]e|the\s+above|the\s+said|these\s+conditions?|those\s+conditions?|such\s+approval)\b",
    re.IGNORECASE,
)
_FORWARD_REF_TAIL_RE = re.compile(
    r"\b(provided that|subject to|except that|except where|unless|where|if|when|which|as follows)\s*$",
    re.IGNORECASE,
)


def _block_kind(text: str) -> str:
    s = text.lstrip()
    if _SUBCLAUSE_START_RE.match(s):
        return "subclause"
    if _LIST_ITEM_START_RE.match(s):
        return "list_item"
    return "paragraph"


def _is_list_intro(text: str) -> bool:
    t = text.rstrip()
    if not t:
        return False
    if t.endswith(":"):
        return True
    return bool(re.search(r"\b(the\s+following|as\s+follows|includes?|including)\b", t, re.IGNORECASE)) and len(t) < 220


def _starts_condition_or_exception(text: str) -> bool:
    return bool(_CONDITION_START_RE.match(text.lstrip()))


def _is_heading_only_block(text: str, index: int) -> bool:
    s = text.strip()
    if not s:
        return False
    # first block in a clause often contains heading line
    if index == 0 and _HEADING_BLOCK_RE.match(s):
        # short heading-only block (no substantial body) must stay attached
        if len(s) <= 120:
            # if it contains sentence body after heading, not heading-only
            # heuristic: heading-only if few words after number or all-caps/short title
            rest = _SUBCLAUSE_START_RE.sub('', s).strip() if _SUBCLAUSE_START_RE.match(s) else re.sub(r'^ARTICLE[-\s]*\d+\b[:\s]*', '', s, flags=re.IGNORECASE).strip()
            if len(rest) <= 100 and not re.search(r'[.!?]\s+[A-Z]', rest):
                return True
        # multi-line block where first line is heading and block is still short
        first_line = s.splitlines()[0].strip()
        if _HEADING_BLOCK_RE.match(first_line) and len(s) <= 160 and len(s.splitlines()) <= 2:
            rest = _SUBCLAUSE_START_RE.sub('', first_line).strip() if _SUBCLAUSE_START_RE.match(first_line) else first_line
            if len(rest) <= 120 and not re.search(r'[.!?]\s+[A-Z]', rest):
                return True
    return False


def _is_right_dependent(right_text: str, left_text: str) -> bool:
    """Conservative dependency signal: right side depends on preceding content."""
    rs = right_text.lstrip()
    if not rs:
        return False
    if _starts_condition_or_exception(rs):
        return True
    if _CONTRAST_EXCEPTION_START_RE.match(rs):
        return True
    if _BACKWARD_DEP_RE.match(rs):
        return True
    lt = left_text.rstrip()
    if lt.endswith((":",";")):
        return True
    if _FORWARD_REF_TAIL_RE.search(lt):
        return True
    return False


def _has_unresolved_condition(text: str) -> bool:
    """Heuristic: text contains condition/exception/qualification that should stay with governing provision."""
    t = text.strip()
    if not t:
        return False
    if t.endswith((":",";")):
        return True
    if _FORWARD_REF_TAIL_RE.search(t):
        return True
    if _starts_condition_or_exception(t):
        return True
    return False


def _subdivide_block(text: str, start: int) -> List[Tuple[str, int, str]]:
    """Subdivide a paragraph block into list-item/subclause sub-blocks when present."""
    lines = []
    off = 0
    for raw in text.split("\n"):
        lines.append((raw, off))
        off += len(raw) + 1
    # find split points at lines that start a new list item or subclause
    split_idxs = []
    for idx, (raw, loff) in enumerate(lines):
        s = raw.lstrip()
        if not s:
            continue
        if idx == 0:
            continue
        if _LIST_ITEM_START_RE.match(s) or _SUBCLAUSE_START_RE.match(s):
            split_idxs.append(idx)
    if not split_idxs:
        return [(text, start, _block_kind(text))]
    parts = []
    boundaries = [0] + split_idxs + [len(lines)]
    for bi in range(len(boundaries)-1):
        a,b = boundaries[bi], boundaries[bi+1]
        chunk_start = lines[a][1]
        chunk_end = lines[b-1][1] + len(lines[b-1][0])
        chunk_text = text[chunk_start:chunk_end]
        if chunk_text.strip():
            parts.append((chunk_text, start + chunk_start, _block_kind(chunk_text)))
    return parts if parts else [(text, start, _block_kind(text))]


def _split_content_into_blocks(content: str) -> List[Dict[str, Any]]:
    """Split content into paragraph/list/subclause blocks preserving exact offsets."""
    paragraphs = _paragraphs(content)
    blocks: List[Dict[str, Any]] = []
    for i, (text, start) in enumerate(paragraphs):
        is_heading = _is_heading_only_block(text, i)
        if is_heading:
            subparts = [(text, start, "heading")]
        else:
            subparts = _subdivide_block(text, start)
        for sp_text, sp_start, sp_kind in subparts:
            blocks.append({
                "text": sp_text,
                "start": sp_start,
                "end": sp_start + len(sp_text),
                "kind": sp_kind,
                "is_list_intro": _is_list_intro(sp_text),
                "starts_condition": _starts_condition_or_exception(sp_text),
                "is_heading_only": (sp_kind == "heading"),
                "unsafe_before": False,
                "unsafe_after": False,
            })

    # mark heading-only blocks as inseparable from following body
    for i, b in enumerate(blocks):
        if b["is_heading_only"]:
            b["unsafe_after"] = True
            if i + 1 < len(blocks):
                blocks[i + 1]["unsafe_before"] = True
        # list intro must stay with following list/group
        if b["is_list_intro"]:
            b["unsafe_after"] = True
            if i + 1 < len(blocks):
                blocks[i + 1]["unsafe_before"] = True
        # condition/exception/qualification starts bind to previous
        if b["starts_condition"] or _CONTRAST_EXCEPTION_START_RE.match(b["text"].lstrip()) or _BACKWARD_DEP_RE.match(b["text"].lstrip()):
            b["unsafe_before"] = True
            if i - 1 >= 0:
                blocks[i - 1]["unsafe_after"] = True
        # forward dependency tail in previous block
        if i - 1 >= 0:
            prev = blocks[i - 1]["text"].rstrip()
            if prev.endswith((":",";")) or _FORWARD_REF_TAIL_RE.search(prev):
                blocks[i - 1]["unsafe_after"] = True
                b["unsafe_before"] = True

    # Keep enumerated lists intact by default: intro + contiguous list items form atomic group.
    i = 0
    while i < len(blocks):
        if blocks[i]["kind"] == "list_item":
            j = i
            while j + 1 < len(blocks) and blocks[j + 1]["kind"] == "list_item":
                j += 1
            # include preceding intro in atomic group if present
            group_start = i
            if i - 1 >= 0 and blocks[i - 1]["is_list_intro"]:
                group_start = i - 1
            # mark all internal boundaries unsafe
            for k in range(group_start, j):
                blocks[k]["unsafe_after"] = True
                blocks[k + 1]["unsafe_before"] = True
            i = j + 1
        else:
            i += 1
    return blocks


def _is_meaningful_standalone(text: str) -> bool:
    s = re.sub(r"\s+", " ", text).strip()
    if len(s) < 40:
        return False
    # must contain some alphabetic content
    if sum(ch.isalpha() for ch in s) < 20:
        return False
    return True


def _safe_boundary_priority(left: Dict[str, Any], right: Dict[str, Any]) -> Optional[int]:
    """Return priority 1-4 for boundary between left and right block, or None if unsafe."""
    if left.get("unsafe_after") or right.get("unsafe_before"):
        return None
    if left.get("is_heading_only") or right.get("is_heading_only"):
        return None
    # never split dependent right side from preceding content
    if _is_right_dependent(right["text"], left["text"]):
        return None
    # do not create tiny/meaningless parts
    if not _is_meaningful_standalone(left["text"]) or not _is_meaningful_standalone(right["text"]):
        return None

    # Priority 1: nested numbered subclauses
    if right["kind"] == "subclause":
        return 1
    # Priority 2: enumerated list items - only allowed when list group integrity is preserved.
    # By default lists are kept intact; this only applies if boundary wasn't marked unsafe.
    if right["kind"] == "list_item" or left["kind"] == "list_item":
        return 2
    # Priority 3: independent paragraphs
    if left["kind"] in {"paragraph", "heading"} and right["kind"] == "paragraph":
        if left.get("is_list_intro") or _has_unresolved_condition(left["text"]):
            return None
        # allow independent examples/paragraphs when both meaningful
        return 3
    return 3


def _pack_blocks_by_boundaries(content: str, blocks: List[Dict[str, Any]], max_chars: int) -> List[Tuple[str, int]]:
    if not blocks:
        return [(content, 0)] if content else []
    # identify candidate boundaries between blocks
    candidates = []  # (index_between, priority) boundary after block i
    for i in range(len(blocks)-1):
        pr = _safe_boundary_priority(blocks[i], blocks[i+1])
        if pr is not None:
            candidates.append((i, pr))
    if not candidates:
        return [(content, 0)]

    # Greedy packing: accumulate blocks until adding next would exceed max and there is a safe boundary
    parts: List[Tuple[str, int]] = []
    buf_start_block = 0
    buf_end_block = 0  # inclusive
    buf_chars = len(blocks[0]["text"])
    def span_text(sbi, ebi):
        s = blocks[sbi]["start"]
        e = blocks[ebi]["end"]
        return content[s:e], s

    for i in range(1, len(blocks)):
        b = blocks[i]
        sep = content[blocks[i-1]["end"]:b["start"]]
        added = len(sep) + len(b["text"])
        boundary_pr = _safe_boundary_priority(blocks[i-1], b)
        # if over limit and there is any safe boundary at or before i-1 in current buffer, split at best boundary
        if buf_chars + added > max_chars and boundary_pr is not None:
            # try to find best boundary within buffer..i-1 preferring higher priority (lower number) then later
            best = None
            for j in range(buf_end_block, i):
                pr = _safe_boundary_priority(blocks[j], blocks[j+1])
                if pr is None:
                    continue
                # prefer boundary that keeps current buf >= reasonable size or just any safe boundary
                if best is None or pr < best[1] or (pr == best[1] and j > best[0]):
                    best = (j, pr)
            if best is not None:
                s = blocks[buf_start_block]["start"]
                e = blocks[best[0]+1]["start"]  # include separator between parts
                parts.append((content[s:e], s))
                buf_start_block = best[0]+1
                buf_end_block = i
                t2,s2 = span_text(buf_start_block, buf_end_block)
                buf_chars = len(t2)
                continue
        buf_end_block = i
        buf_chars += added

    s = blocks[buf_start_block]["start"]
    e = blocks[buf_end_block]["end"]
    if buf_end_block == len(blocks) - 1:
        e = len(content)
    if buf_start_block == 0 and e == len(content):
        # whole content
        pass
    parts.append((content[s:e], s))
    if len(parts) == 1:
        return [(content, 0)]
    return parts


def _split_by_sentences_safe(content: str, max_chars: int) -> List[Tuple[str, int]]:
    """Priority 4: sentence boundaries only when independently meaningful and safe."""
    # conservative sentence split
    spans = []
    start = 0
    for m in re.finditer(r"(?<=[.!?])\s+", content):
        end = m.start()+1  # include punctuation
        seg = content[start:end]
        if seg.strip():
            spans.append((seg, start))
        start = m.end()
    tail = content[start:]
    if tail.strip():
        spans.append((tail, start))
    if len(spans) <= 1:
        return [(content, 0)]
    safe_idxs = []
    for i in range(len(spans)-1):
        left = spans[i][0]
        right = spans[i+1][0]
        # reject heading-only left part
        if i == 0 and _is_heading_only_block(left, 0):
            continue
        # reject dependency-based unsafe boundaries
        if _is_right_dependent(right, left):
            continue
        # keep enumerated lists intact by default
        rs = right.lstrip()
        if _LIST_ITEM_START_RE.match(rs):
            continue
        if _is_list_intro(left):
            continue
        # avoid very short/meaningless fragments
        if not _is_meaningful_standalone(left) or not _is_meaningful_standalone(right):
            continue
        # do not create a part that is only heading + tiny fragment; conservative
        if i == 0 and len(left.strip()) < 80:
            continue
        safe_idxs.append(i)
    if not safe_idxs:
        return [(content, 0)]
    # pack by safe sentence boundaries
    parts=[]
    buf_start=0
    buf_end=0
    buf_len=len(spans[0][0])
    for i in range(1,len(spans)):
        seg,off = spans[i]
        sep = content[spans[i-1][1]+len(spans[i-1][0]):off]
        added=len(sep)+len(seg)
        if buf_len+added > max_chars and (i-1) in safe_idxs:
            # emit up to i-1, include separator before i
            s=spans[buf_start][1]
            e=spans[i][1]
            parts.append((content[s:e], s))
            buf_start=i
            buf_end=i
            buf_len=len(seg)
        else:
            buf_end=i
            buf_len+=added
    s=spans[buf_start][1]
    e=spans[buf_end][1]+len(spans[buf_end][0])
    # extend to content end if this is the final segment
    if buf_end == len(spans)-1:
        e=len(content)
    parts.append((content[s:e], s))
    return parts if len(parts)>1 else [(content,0)]


def _split_at_safe_boundaries(content: str, max_chars: int) -> List[Tuple[str, int]]:
    """Split content only at safe structural boundaries. Never at arbitrary char positions.

    Priority: 1 nested subclauses, 2 enumerated items (intro kept with list),
    3 independent paragraphs, 4 safe sentence boundaries. If no safe boundary exists,
    returns full content as single part (caller flags oversized).
    """
    if len(content) <= max_chars:
        return [(content, 0)]

    blocks = _split_content_into_blocks(content)
    if len(blocks) > 1:
        parts = _pack_blocks_by_boundaries(content, blocks, max_chars)
        if len(parts) > 1:
            return parts

    # Priority 4 fallback: safe sentence boundaries within single block/paragraph
    parts = _split_by_sentences_safe(content, max_chars)
    if len(parts) > 1:
        return parts

    return [(content, 0)]


def _plan_parts(content: str, max_chars: int) -> List[Tuple[str, int]]:
    """Backward-compatible wrapper: safe-boundary splitting only, no char hard-splits."""
    return _split_at_safe_boundaries(content, max_chars)


def audit_source_coverage(
    document: SourceDocument,
    chunks: List[Chunk],
    max_chars: Optional[int] = None,
    allow_overlap: bool = False,
    embedding_model_name: Optional[str] = None,
    max_embedding_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Audit source fidelity, complete coverage, ordering and traceability.

    The audit is intentionally stricter than checking that every chunk is a
    slice of the source.  It also verifies that the union of chunk intervals
    covers every non-whitespace source character, that chunks are in source
    order, that ids are unique, that page metadata is derivable from the
    offsets, and that no chunk exceeds the configured size.

    ``allow_overlap`` exists for the accepted fixed-character sliding-window
    chunker, whose 200-character overlap is intentional.  It suppresses only the
    overlap *issue*; overlap counts are still reported.
    """
    canonical_clauses = getattr(chunks, "canonical_clauses", None)
    retrieval_chunks = getattr(chunks, "retrieval_chunks", None)
    if retrieval_chunks is not None:
        chunks = retrieval_chunks
    text = document.text
    total_chars = len(text)

    fidelity_errors: List[Dict[str, Any]] = []
    bound_errors: List[Dict[str, Any]] = []
    for chunk in chunks:
        if not (0 <= chunk.start_offset <= chunk.end_offset <= total_chars):
            bound_errors.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "start_offset": chunk.start_offset,
                    "end_offset": chunk.end_offset,
                }
            )
            continue
        if text[chunk.start_offset : chunk.end_offset] != chunk.text:
            fidelity_errors.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "start_offset": chunk.start_offset,
                    "end_offset": chunk.end_offset,
                }
            )

    intervals = sorted((chunk.start_offset, chunk.end_offset) for chunk in chunks)
    within_bounds = not bound_errors

    overlaps: List[Dict[str, int]] = []
    uncovered_regions: List[Dict[str, Any]] = []
    covered_chars = 0
    overlap_chars = 0
    merged_end = 0
    for start, end in intervals:
        if start < merged_end:
            overlaps.append({"start": start, "end": min(end, merged_end)})
            overlap_chars += max(0, min(end, merged_end) - start)
        if start > merged_end:
            uncovered_regions.append({"start": merged_end, "end": start, "text": text[merged_end:start]})
        merged_end = max(merged_end, end)
        covered_chars += end - start
    if merged_end < total_chars:
        uncovered_regions.append({"start": merged_end, "end": total_chars, "text": text[merged_end:total_chars]})

    uncovered_non_whitespace = [
        {"start": region["start"], "end": region["end"], "text": region["text"]}
        for region in uncovered_regions
        if not region["text"].isspace()
    ]
    uncovered_non_whitespace_chars = sum(
        1 for region in uncovered_non_whitespace for char in region["text"] if not char.isspace()
    )
    total_non_whitespace_chars = sum(1 for char in text if not char.isspace())
    covered_non_whitespace_chars = total_non_whitespace_chars - uncovered_non_whitespace_chars
    coverage_percent = (
        (covered_non_whitespace_chars / total_non_whitespace_chars) * 100.0
        if total_non_whitespace_chars
        else 100.0
    )
    uncovered_whitespace_chars = sum(
        1
        for region in uncovered_regions
        if region["text"].isspace()
        for char in region["text"]
        if char.isspace()
    )

    ids = [chunk.chunk_id for chunk in chunks]
    duplicate_ids = sorted({chunk_id for chunk_id in ids if ids.count(chunk_id) > 1})
    sequence_order_ok = [chunk.chunk_sequence for chunk in chunks] == list(range(len(chunks)))
    source_order_ok = all(
        chunks[i].start_offset <= chunks[i + 1].start_offset for i in range(len(chunks) - 1)
    )

    page_mapping_errors: List[Dict[str, Any]] = []
    for chunk in chunks:
        if not (0 <= chunk.start_offset <= chunk.end_offset <= total_chars):
            continue
        start_page = document.page_for_offset(chunk.start_offset)
        end_page = document.page_for_offset(max(chunk.end_offset - 1, chunk.start_offset))
        expected_start = start_page.page_number if start_page else 0
        expected_end = end_page.page_number if end_page else 0
        expected_start_char = chunk.start_offset - start_page.start_char if start_page else 0
        expected_end_char = chunk.end_offset - end_page.start_char if end_page else 0
        if (
            chunk.start_page != expected_start
            or chunk.end_page != expected_end
            or chunk.start_page_char != expected_start_char
            or chunk.end_page_char != expected_end_char
        ):
            page_mapping_errors.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "expected": {
                        "start_page": expected_start,
                        "end_page": expected_end,
                        "start_page_char": expected_start_char,
                        "end_page_char": expected_end_char,
                    },
                    "actual": {
                        "start_page": chunk.start_page,
                        "end_page": chunk.end_page,
                        "start_page_char": chunk.start_page_char,
                        "end_page_char": chunk.end_page_char,
                    },
                }
            )

    empty_chunks = [chunk.chunk_id for chunk in chunks if not chunk.text.strip()]
    oversized_chunks = [chunk.chunk_id for chunk in chunks if max_chars is not None and len(chunk.text) > max_chars]
    unsplittable_oversized_chunks = [
        {"chunk_id": c.chunk_id, "clause_id": getattr(c, "clause_id", None), "length": len(c.text), "reason": getattr(c, "split_reason", None)}
        for c in chunks
        if getattr(c, "split_reason", None) == "no_safe_boundary_keep_whole"
    ]
    # Model-aware token validation (hard limit). Character max is a soft target only.
    token_limit = max_embedding_tokens
    token_counts: Dict[str, int] = {}
    token_over_limit: List[Dict[str, Any]] = []
    tokenizer_used = None
    if embedding_model_name:
        try:
            tok = get_embedding_tokenizer(embedding_model_name)
            tokenizer_used = embedding_model_name
            if token_limit is None:
                token_limit = effective_embedding_token_limit(embedding_model_name, tok)
            for c in chunks:
                n = count_embedding_tokens(c.text, embedding_model_name, tok)
                token_counts[c.chunk_id] = n
                if token_limit is not None and n > token_limit:
                    token_over_limit.append({"chunk_id": c.chunk_id, "tokens": n, "token_limit": token_limit, "chars": len(c.text)})
        except Exception as e:
            token_over_limit.append({"chunk_id": "__tokenizer_error__", "error": str(e)})

    issues: List[str] = []
    if not within_bounds:
        issues.append("chunk offsets are outside the source bounds")
    if fidelity_errors:
        issues.append("one or more chunks are not exact source slices")
    if overlaps and not allow_overlap:
        issues.append("one or more chunk source ranges overlap")
    if uncovered_non_whitespace:
        issues.append("non-whitespace source characters are not covered")
    if duplicate_ids:
        issues.append("chunk ids are not unique")
    if not sequence_order_ok:
        issues.append("chunk_sequence is not a contiguous document-order sequence")
    if not source_order_ok:
        issues.append("chunks are not emitted in source order")
    if page_mapping_errors:
        issues.append("chunk page metadata does not match the source offsets")
    if empty_chunks:
        issues.append("one or more chunks are empty")
    # char limit is soft target only; do not hard-fail ingestion for it.
    if token_over_limit:
        issues.append("one or more chunks exceed the embedding model token limit")

    split_reason_counts: Dict[str, int] = {}
    for c in chunks:
        sr = getattr(c, "split_reason", None)
        if sr:
            split_reason_counts[sr] = split_reason_counts.get(sr, 0) + 1
    split_clauses = []
    if canonical_clauses is not None:
        for cc in canonical_clauses:
            if cc.part_count > 1:
                split_clauses.append({"canonical_id": cc.canonical_id, "clause_id": cc.clause_id, "parts": cc.part_count, "split_reason": cc.split_reason, "length": len(cc.text)})
    else:
        seen_cc=set()
        for c in chunks:
            ccid=getattr(c,"canonical_record_id",None)
            if ccid and ccid not in seen_cc and getattr(c,"continuation_count",1)>1:
                seen_cc.add(ccid)
                split_clauses.append({"canonical_id":ccid,"clause_id":getattr(c,"clause_id",None),"parts":getattr(c,"continuation_count",1),"split_reason":getattr(c,"split_reason",None)})
    return {
        "source": document.source,
        "ok": not issues,
        "issues": issues,
        "total_chars": total_chars,
        "covered_chars": covered_chars,
        "overlap_chars": overlap_chars,
        "overlaps": overlaps,
        "within_bounds": within_bounds,
        "bound_errors": bound_errors,
        "fidelity_errors": fidelity_errors,
        "duplicate_ids": duplicate_ids,
        "sequence_order_ok": sequence_order_ok,
        "source_order_ok": source_order_ok,
        "page_mapping_errors": page_mapping_errors,
        "empty_chunks": empty_chunks,
        "oversized_chunks": oversized_chunks,
        "unsplittable_oversized_chunks": unsplittable_oversized_chunks,
        "uncovered_regions": uncovered_regions,
        "uncovered_non_whitespace_regions": uncovered_non_whitespace,
        "uncovered_non_whitespace_chars": uncovered_non_whitespace_chars,
        "uncovered_whitespace_chars": uncovered_whitespace_chars,
        "total_non_whitespace_chars": total_non_whitespace_chars,
        "covered_non_whitespace_chars": covered_non_whitespace_chars,
        "coverage_percent": coverage_percent,
        "total_canonical_clauses": len(canonical_clauses) if canonical_clauses is not None else None,
        "total_retrieval_parts": len(chunks),
        "split_clause_count": len(split_clauses),
        "split_clauses": split_clauses,
        "split_reason_counts": split_reason_counts,
        "embedding_model_name": embedding_model_name,
        "tokenizer_used": tokenizer_used,
        "token_limit": token_limit,
        "token_counts": token_counts,
        "token_over_limit": token_over_limit,
        "max_chars_soft_target": max_chars,
    }


@dataclass
class StructureAwareChunker:
    """Structure-aware chunker producing clause-anchored chunks.

    `max_chars` is an optional technical soft limit (e.g. embedding model limit).
    It is NOT a semantic chunk boundary. Clauses are never hard-split at arbitrary
    character positions. If exceeded and no safe boundary exists, the clause is kept
    whole and flagged in metadata.
    """

    max_chars: Optional[int] = None
    strategy: str = STRATEGY_NAME

    def _article_title_from_heading(self, heading_text: Optional[str]) -> Optional[str]:
        if not heading_text:
            return None
        m = re.match(r"^(ARTICLE[-\s]*\d+\s*:)\s*(.*)$", heading_text.strip(), re.IGNORECASE)
        if m:
            return m.group(2).strip() or heading_text.strip()
        return heading_text.strip()

    def _section_title_from_heading(self, heading_text: Optional[str], section_id: Optional[str]) -> Optional[str]:
        if not heading_text:
            return None
        t = heading_text.strip()
        if section_id and t.startswith(section_id):
            rest = t[len(section_id):].strip(" \t:-")
            return rest or t
        return t

    def chunk(self, document: SourceDocument) -> "ChunkingResult":
        text = document.text
        headings = _find_headings(document)
        boundaries = [heading.start for heading in headings] + [len(text)]

        chunks: List[Chunk] = []
        canonical_clauses: List[CanonicalClause] = []
        sequence = 0
        article_titles: Dict[str, str] = {}
        for h in headings:
            if h.kind == "article" and h.article_id:
                article_titles[h.article_id] = self._article_title_from_heading(h.heading_text) or h.article_id

        def emit(content_start: int, content_end: int, context: Tuple) -> None:
            nonlocal sequence
            article, section, hierarchy, heading_text = context
            raw = text[content_start:content_end]
            stripped = raw.strip()
            if not stripped:
                return
            start = content_start + (len(raw) - len(raw.lstrip()))
            content = text[start : start + len(stripped)]
            plans = [(content, start)]
            split_reason = None
            embedding_limit_exceeded = False
            if self.max_chars is not None and len(content) > self.max_chars:
                embedding_limit_exceeded = True
                candidate = _split_at_safe_boundaries(content, self.max_chars)
                if len(candidate) > 1:
                    plans = [(part, start + offset) for part, offset in candidate]
                    split_reason = "safe_structural_boundary_due_to_technical_limit"
                else:
                    plans = [(content, start)]
                    split_reason = "no_safe_boundary_keep_whole"
            total_parts = len(plans)
            canonical_clause_id = section or article or f"BODY@{start}"
            canonical_record_id = f"{document.source.replace('.pdf', '')}::CANON::{canonical_clause_id}::off{start}"
            part_ids: List[str] = []
            clause_start_page = document.page_for_offset(start)
            clause_end_page = document.page_for_offset(max(start + len(content) - 1, start))
            for part_index, (part_text, part_start) in enumerate(plans):
                part_end = part_start + len(part_text)
                page_start = document.page_for_offset(part_start)
                page_end = document.page_for_offset(max(part_end - 1, part_start))
                start_page_number = page_start.page_number if page_start else 0
                end_page_number = page_end.page_number if page_end else 0
                base_id = (
                    f"{document.source.replace('.pdf', '')}::"
                    f"{article or 'PREAMBLE'}::"
                    f"{section or 'BODY'}"
                    + (f"::part_{part_index}" if total_parts > 1 else "")
                )
                art_title = article_titles.get(article) if article else None
                sec_title = self._section_title_from_heading(heading_text, section) if section else (heading_text if article else None)
                ancestry_parts = [p2 for p2 in [article, art_title, section, sec_title] if p2]
                seen_a=set(); ancestry_clean=[]
                for ap in ancestry_parts:
                    k=str(ap).strip()
                    if not k or k in seen_a: continue
                    seen_a.add(k); ancestry_clean.append(k)
                heading_ancestry = " > ".join(ancestry_clean) if ancestry_clean else None
                embedding_text = part_text
                if heading_ancestry:
                    embedding_text = f"{heading_ancestry}\n\n{part_text}"
                refs = extract_cross_references(part_text)
                chunk_id = f"{base_id}::off{part_start}"
                part_ids.append(chunk_id)
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        source=document.source,
                        article=article,
                        section=section,
                        section_hierarchy=hierarchy,
                        heading=heading_text,
                        start_page=start_page_number,
                        end_page=end_page_number,
                        start_offset=part_start,
                        end_offset=part_end,
                        text=part_text,
                        chunking_strategy=self.strategy,
                        chunk_sequence=sequence,
                        part=part_index,
                        start_page_char=(part_start - page_start.start_char) if page_start else 0,
                        end_page_char=(part_end - page_end.start_char) if page_end else 0,
                        article_id=article,
                        article_title=art_title,
                        section_id=section,
                        section_title=sec_title,
                        subsection_id=section if section and section.count('.') >= 2 else None,
                        subsection_title=sec_title if section and section.count('.') >= 2 else None,
                        clause_id=section or article,
                        parent_clause_id=".".join(section.split(".")[:-1]) if section and "." in section else article,
                        paragraph_index=part_index if total_parts > 1 else 0,
                        subclause_id=None,
                        chunk_type="clause_continuation" if total_parts > 1 else ("clause" if section else "article_heading"),
                        continuation_index=part_index,
                        continuation_count=total_parts,
                        previous_chunk_id=None,
                        next_chunk_id=None,
                        parent_id=article,
                        heading_ancestry=heading_ancestry,
                        references=refs,
                        text_hash=_sha256_text(part_text),
                        chunking_version=HIERARCHICAL_CLAUSE_REFERENCE_STRATEGY if self.strategy == STRATEGY_NAME else self.strategy,
                        source_page_start=start_page_number,
                        source_page_end=end_page_number,
                        start_char=part_start,
                        end_char=part_end,
                        embedding_text=embedding_text,
                        split_reason=split_reason,
                        embedding_limit_exceeded=embedding_limit_exceeded,
                        canonical_clause_id=canonical_clause_id,
                        canonical_clause_text_hash=_sha256_text(content),
                        canonical_start_offset=start,
                        canonical_end_offset=start + len(content),
                        canonical_record_id=canonical_record_id,
                    )
                )
                sequence += 1

            canonical_clauses.append(CanonicalClause(
                canonical_id=canonical_record_id,
                source=document.source,
                article=article,
                section=section,
                clause_id=section or article,
                heading=heading_text,
                heading_ancestry=chunks[-1].heading_ancestry if chunks else None,
                start_offset=start,
                end_offset=start + len(content),
                start_page=clause_start_page.page_number if clause_start_page else 0,
                end_page=clause_end_page.page_number if clause_end_page else 0,
                text=content,
                text_hash=_sha256_text(content),
                retrieval_chunk_ids=list(part_ids),
                part_count=total_parts,
                split_reason=split_reason,
                embedding_limit_exceeded=embedding_limit_exceeded,
            ))

        if not headings or headings[0].start > 0:
            first_start = headings[0].start if headings else len(text)
            emit(0, first_start, (None, None, None, None))

        for index, heading in enumerate(headings):
            context = (
                heading.article_id,
                heading.section_id,
                heading.hierarchy,
                heading.heading_text,
            )
            emit(heading.start, boundaries[index + 1], context)

        for i, c in enumerate(chunks):
            c.previous_chunk_id = chunks[i-1].chunk_id if i > 0 else None
            c.next_chunk_id = chunks[i+1].chunk_id if i + 1 < len(chunks) else None

        known_ids: Dict[str, str] = {}
        for c in chunks:
            if c.clause_id:
                known_ids[_normalize_reference(c.clause_id)] = c.clause_id
            if c.article_id:
                known_ids[_normalize_reference(c.article_id)] = c.article_id
                known_ids[_normalize_reference(c.article_id.replace('-', ''))] = c.article_id
        for c in chunks:
            if c.references:
                c.references = resolve_cross_references(c.references, known_ids)
        return ChunkingResult(chunks, canonical_clauses)


@dataclass
class FixedCharacterChunker:

    """Canonical fixed-character sliding-window chunker.

    Reproduces the accepted EXP-001 configuration:

    - 1000-character windows with 200-character overlap (step 800);
    - chunks never cross a PDF page boundary;
    - each page is stripped before windowing, exactly as the frozen EXP-001
      runner did, and offsets are mapped back to global document coordinates;
    - empty windows are skipped without losing coverage.

    This class exists so production ingestion can use the *accepted* retrieval
    strategy without depending on the frozen experiment script.
    """

    chunk_size: int = MAX_CHUNK_CHARS
    overlap: int = 200
    strategy: str = FIXED_CHARACTER_STRATEGY

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.overlap < 0:
            raise ValueError("overlap must not be negative")
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")

    @staticmethod
    def _metadata(
        headings: List[Heading],
        start: int,
        end: int,
    ) -> Tuple[Optional[str], Optional[str], Optional[Tuple[str, ...]], Optional[str]]:
        """Return chunk-level context metadata.

        Fixed-character windows may start mid-clause or span multiple clauses. Use
        the governing heading at the chunk start (last heading with start <= chunk
        start) when available; fall back to the first heading inside the chunk.
        This avoids labeling a chunk by a later clause that appears only at its end.
        """
        inside = [heading for heading in headings if start <= heading.start < end]
        before_or_at = [heading for heading in headings if heading.start <= start]
        governing = before_or_at[-1] if before_or_at else (inside[0] if inside else None)
        if governing is None:
            return (None, None, None, None)

        # Prefer most specific governing section/clause; article heading provides
        # article context when chunk starts at/past article and before any clause.
        if governing.kind == "section":
            return (
                governing.article_id,
                governing.section_id,
                governing.hierarchy,
                governing.heading_text or None,
            )

        # Article governing: keep article, but if a clause starts inside the chunk,
        # expose that clause as chunk metadata (common for chunks beginning at
        # article boundary) only when chunk start is at/after article and before
        # clause? No - clause inside is fine to mention if chunk starts at article.
        first_section_inside = next((h for h in inside if h.kind == "section"), None)
        if first_section_inside is not None and start <= first_section_inside.start:
            return (
                first_section_inside.article_id or governing.article_id,
                first_section_inside.section_id,
                first_section_inside.hierarchy,
                first_section_inside.heading_text or None,
            )

        return (
            governing.article_id,
            None,
            None,
            governing.heading_text or None,
        )

    def chunk(self, document: SourceDocument) -> List[Chunk]:
        headings = _find_headings(document)
        chunks: List[Chunk] = []
        sequence = 0
        step = self.chunk_size - self.overlap

        for page in document.pages:
            raw = page.text
            stripped = raw.strip()
            if not stripped:
                continue
            leading = len(raw) - len(raw.lstrip())
            length = len(stripped)
            start = 0
            index = 0
            while start < length:
                end = min(start + self.chunk_size, length)
                text = stripped[start:end]
                if text.strip():
                    global_start = page.start_char + leading + start
                    global_end = page.start_char + leading + end
                    article, section, hierarchy, heading_text = self._metadata(
                        headings, global_start, global_end
                    )
                    chunks.append(
                        Chunk(
                            chunk_id=(
                                f"{document.source.replace('.pdf', '')}::"
                                f"page_{page.page_number}::chunk_{index}::off{global_start}"
                            ),
                            source=document.source,
                            article=article,
                            section=section,
                            section_hierarchy=hierarchy,
                            heading=heading_text,
                            start_page=page.page_number,
                            end_page=page.page_number,
                            start_offset=global_start,
                            end_offset=global_end,
                            text=text,
                            chunking_strategy=self.strategy,
                            chunk_sequence=sequence,
                            part=0,
                            start_page_char=global_start - page.start_char,
                            end_page_char=global_end - page.start_char,
                        )
                    )
                    sequence += 1
                if end >= length:
                    break
                start += step
                index += 1

        return chunks
