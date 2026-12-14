from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence

from src.rag_core.retrieval_types import RetrievedChunk, RetrievalResult

if TYPE_CHECKING:
    from src.rag_core import (
        DenseIndex,
        DenseIndexConfig,
        GeminiGenerator,
        GroundedPipeline,
        HybridRetriever,
    )

from .config import AppConfig
from .langfuse_tracing import LangfuseTracer
from .metrics import RequestRecord, get_metrics_collector
from .observability import RequestTrace
from .prompts import get_prompt_registry
from .schemas import (
    CitationModel,
    CitationValidationModel,
    GenerationModel,
    HealthResponse,
    QueryResponse,
    RetrievedChunkModel,
    StatementModel,
)


def _citation_model(c: Any) -> CitationModel:
    d = c.to_dict() if hasattr(c, "to_dict") else dict(c)
    return CitationModel(**d)


def _statement_model(s: Any) -> StatementModel:
    d = s.to_dict() if hasattr(s, "to_dict") else dict(s)
    return StatementModel(**d)


def _retrieved_model(h: RetrievedChunk) -> RetrievedChunkModel:
    meta = h.metadata or {}
    # Diagnostic metadata: exclude bulky/sensitive text; keep scores and identifiers.
    diag_meta = {}
    for k, v in meta.items():
        if k in {"text", "chunk_text", "content"}:
            continue
        diag_meta[k] = v
    retrieval_scores = {}
    for key in ("rrf_score", "rerank_score", "bm25_score", "dense_distance", "_weaviate_score", "_weaviate_distance"):
        if key in meta and meta.get(key) is not None:
            retrieval_scores[key.lstrip("_")] = meta.get(key)
    score = retrieval_scores.get("rerank_score") or retrieval_scores.get("rrf_score") or retrieval_scores.get("weaviate_score")
    if score is None and h.distance is not None:
        # distance is not a similarity score; keep as distance only.
        pass
    return RetrievedChunkModel(
        rank=h.rank,
        chunk_id=h.chunk_id,
        section=h.section,
        start_page=h.start_page,
        end_page=h.end_page,
        start_offset=h.start_offset,
        end_offset=h.end_offset,
        distance=h.distance,
        score=score,
        retrieval_scores=retrieval_scores,
        metadata=diag_meta,
    )


_AMBIGUOUS_SUPPORT_TOKENS = frozenset({
    "limit", "limits", "limited", "time", "year", "years", "indian", "india",
    "service", "services", "system", "systems", "provide", "provided",
    "including", "under", "within", "shall", "may", "required",
})


def _norm_token(tok: str) -> str:
    """Lightweight singularization for lexical support comparison (no external deps)."""
    t = (tok or "").lower()
    if len(t) <= 4:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("ses") and len(t) > 4:
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 4:
        return t[:-1]
    return t


_SPECIFIC_VALUE_CUES = (
    "exact amount", "exact fee", "exact price", "exact cost", "how much", "what amount",
    "exact number", "precise amount", "specific amount",
)
_SPECIFIC_ENTITY_CUES = (
    "which specific", "specific frequency", "specific band", "specific bands", "allocated to",
)

def _specific_fact_gap_reason(question: str, evidence_texts: Sequence[str] | None = None) -> str | None:
    """Conservative pre-generation sufficiency check for requested specific facts.

    Returns a reason string when the question asks for a specific value/entity that is not
    evidenced by selected evidence. Returns None when no gap is detected.
    """
    import re as _re
    q = (question or "").lower()
    blob = " \n ".join((t or "").lower() for t in (evidence_texts or []))
    if not blob.strip():
        return None

    # Specific numeric/value request: require a concrete numeric/currency value in evidence.
    if any(cue in q for cue in _SPECIFIC_VALUE_CUES):
        # Ignore clause numbers by looking for currency/percent/amount-like numeric tokens.
        has_value = bool(_re.search(r"(?:rs\.?|inr|₹|rupees?|crores?|lakhs?|%|\b\d[\d,]*(?:\.\d+)?\s*(?:rs|inr|rupees|crore|lakh|percent|per\s*cent|mhz|ghz|khz|hz|gbps|mbps|kbps|years?|months?|days?)\b)", blob))
        if not has_value:
            return "specific_fact_missing:requested_exact_value_not_in_evidence"

    # Specific named entity/technology request: require distinctive anchors from question to appear.
    if any(cue in q for cue in _SPECIFIC_ENTITY_CUES):
        from src.rag_core.pipeline import content_tokens
        q_tokens = content_tokens(question)
        generic = {
            "which","specific","frequency","bands","band","allocated","allocation","services","service",
            "india","indian","satellite","communication","communications","policy","under","what","how",
            "does","provide","provided","for","the","and","with","that","are","there","any","list",
            "mobile","network","networks","use","used","using",
        }
        anchors = [t for t in q_tokens if t not in generic]
        strong = [t for t in anchors if any(ch.isdigit() for ch in t) or t in {"5g","4g","3g","2g","lte","gsm","umts","mmwave","uwb","iot","nr"}]
        # also catch alnum tokens like 5g that content_tokens may drop
        raw_anchors = _re.findall(r"\b\d+g\b|\b[24]g\b|\b5g\b|\blte\b|\bnr\b", q)
        for t in raw_anchors:
            if t not in strong:
                strong.append(t)
        missing = [t for t in strong if t not in blob]
        # abstain only when distinctive requested anchors are absent
        if strong and len(missing) == len(strong):
            return "specific_fact_missing:requested_entity_not_in_evidence"
    return None


def _selected_lexical_support(question: str, statements: Sequence[Any], evidence_texts: Sequence[str] | None = None) -> float:
    """Lexical support ratio for the question against selected evidence.

    Uses selected statement texts plus optional full texts of the selected evidence
    chunks. Full chunk texts prevent false abstention when short extracted statement
    titles omit query terms that are present in the actual selected evidence.
    Only caller-provided selected evidence is counted (no unselected context).
    """
    from src.rag_core.pipeline import content_tokens

    q = set(content_tokens(question))
    if not q:
        return 1.0
    s: set[str] = set()
    for stmt in statements:
        text = stmt.text if hasattr(stmt, "text") else str(stmt)
        s.update(content_tokens(text))
    for text in (evidence_texts or []):
        if text:
            s.update(content_tokens(str(text)))
    s_norm = {_norm_token(t) for t in s}
    overlap = {t for t in q if t in s or _norm_token(t) in s_norm}
    ratio = len(overlap) / len(q)

    # Safety guard: prevent lexical-trap false answers (e.g. "speed limit on
    # Indian highways" matching unrelated "time-limit" / "Indian satellite"
    # evidence). Require at least one distinctive question token (non-ambiguous,
    # length>=5) to be present in selected evidence.
    distinctive = {t for t in q if len(t) >= 5 and t not in _AMBIGUOUS_SUPPORT_TOKENS}
    if distinctive and not any((t in s or _norm_token(t) in s_norm) for t in distinctive):
        return 0.0
    return ratio


def _split_question_components(question: str) -> list[str]:
    """Split a mixed question into independently-evaluable components.

    Conservative heuristic: only split when there is an explicit second question
    clause. Returns [question] when no safe split is found.
    """
    import re
    q = (question or "").strip()
    if not q:
        return []
    # Split on explicit separators that usually introduce a second ask.
    parts = re.split(r"\?\s+|\s+and\s+(?=(?:what|which|when|how|where|who|is|are|does|do|can|will|whether)\b)", q, flags=re.IGNORECASE)
    parts = [p.strip(" ?.") for p in parts if p and p.strip(" ?.")]
    if len(parts) <= 1:
        return [q]
    # Keep only parts that look like a real question component.
    out = []
    for p in parts:
        toks = [t for t in re.findall(r"[A-Za-z0-9]+", p) if len(t) >= 3]
        if len(toks) >= 3:
            out.append(p)
    return out if len(out) >= 2 else [q]


def _component_support(component: str, statements: Sequence[Any], evidence_texts: Sequence[str] | None = None) -> float:
    return _selected_lexical_support(component, statements, evidence_texts=evidence_texts)


def _partial_answer_qualification(unsupported_components: list[str]) -> str:
    # Conservative, explicit qualification. Do not guess missing values.
    if not unsupported_components:
        return ""
    return (
        " The provided corpus does not specify or guarantee: "
        + "; ".join(unsupported_components)
        + "."
    )


class RAGService:
    """Single application service composing validated rag_core components."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        *,
        index: Optional[DenseIndex] = None,
        pipeline: Optional[GroundedPipeline] = None,
        gemini_generator: Optional[GeminiGenerator] = None,
        retriever: Optional[HybridRetriever] = None,
    ) -> None:
        self.config = config or AppConfig.from_env()
        self._index = index
        self._pipeline = pipeline
        self._gemini_generator = gemini_generator
        self._retriever = retriever
        self._weaviate_retriever = None
        self._relationship_graph = None
        self._relationship_adjacency = None
        self._model: Any = None
        # The project specification requires application-owned observability.
        # Keep the no-op compatibility adapter for historical call sites, but
        # never initialize or transmit data to an external tracing vendor.
        self._langfuse = LangfuseTracer(
            enabled=bool(getattr(config, "langfuse_enabled", False)),
            public_key=getattr(config, "langfuse_public_key", None),
            secret_key=getattr(config, "langfuse_secret_key", None),
            host=getattr(config, "langfuse_host", None),
        )

    def close(self) -> None:
        """Release service-owned external resources (safe to call repeatedly)."""
        retriever = self._weaviate_retriever
        self._weaviate_retriever = None
        if retriever is not None:
            try:
                retriever.close()
            except Exception:
                # Shutdown must not mask the request/benchmark result.
                pass
        try:
            self._langfuse.flush()
        except Exception:
            pass

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.config.embedding_model)
        return self._model

    @property
    def index(self) -> DenseIndex:
        if self._index is None:
            from src.rag_core import DenseIndex, DenseIndexConfig

            self._index = DenseIndex(
                DenseIndexConfig(
                    collection_name=self.config.collection_name,
                    persist_dir=self.config.persist_dir,
                    embedding_model=self.config.embedding_model,
                ),
                model=self.model,
            )
            self._ensure_index_ready(self._index)
        return self._index

    def _ensure_index_ready(self, index: DenseIndex) -> None:
        """Ensure the configured Chroma collection is available.

        Render Free and other ephemeral environments may not have a persistent
        prebuilt index on disk. If the index is missing/empty, rebuild it from the
        source PDF using the configured chunking strategy. This preserves the
        existing RAG/indexing behavior while enabling reliable recovery.
        """
        try:
            if index.count() > 0:
                return
        except Exception:
            # Fall through to rebuild attempt.
            pass

        pdf_path = Path(self.config.pdf_path)
        if not pdf_path.exists():
            return

        try:
            from src.rag_core import (
                FixedCharacterChunker,
                StructureAwareChunker,
                audit_source_coverage,
                extract_source_document,
            )

            doc = extract_source_document(pdf_path)
            strategy = (self.config.chunk_strategy or "fixed_character").lower()
            if strategy == "structure_aware":
                chunker = StructureAwareChunker(max_chars=self.config.chunk_size)
                chunks = chunker.chunk(doc)
                audit = audit_source_coverage(doc, chunks, max_chars=self.config.chunk_size, allow_overlap=False)
            else:
                chunker = FixedCharacterChunker(chunk_size=self.config.chunk_size, overlap=self.config.chunk_overlap)
                chunks = chunker.chunk(doc)
                audit = audit_source_coverage(doc, chunks, max_chars=self.config.chunk_size, allow_overlap=True)

            if not audit.get("ok"):
                return
            index.build(chunks, reset=True)
            # Retriever may cache corpus/collection state; reset so it rebuilds.
            self._retriever = None
        except Exception:
            # Do not crash service startup; health/query will surface availability issues.
            return

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            from src.rag_core import HybridRetriever

            self._retriever = HybridRetriever(
                dense_index=self.index,
                mode=self.config.retrieval_mode,
                dense_k=self.config.dense_k,
                bm25_k=self.config.bm25_k,
                rrf_k=self.config.rrf_k,
                rerank_model=self.config.rerank_model,
                rerank_candidate_k=self.config.rerank_candidate_k,
            )
        return self._retriever

    @property
    def weaviate_retriever(self):
        if self._weaviate_retriever is None:
            from src.rag_core.weaviate_retriever import WeaviateRetriever, WeaviateRetrieverConfig

            cfg = WeaviateRetrieverConfig(
                url=(self.config.weaviate_url or "").strip(),
                api_key=(self.config.weaviate_api_key or "").strip(),
                collection_name=(self.config.weaviate_collection or "").strip(),
                embedding_model=(self.config.weaviate_embedding_model or "Snowflake/snowflake-arctic-embed-l-v2.0").strip(),
                init_timeout_s=float(getattr(self.config, "weaviate_init_timeout_s", 2.0)),
                query_timeout_s=float(getattr(self.config, "weaviate_query_timeout_s", 30.0)),
                alpha=float(getattr(self.config, "weaviate_alpha", 0.5)),
                search_mode=str(getattr(self.config, "weaviate_search_mode", "hybrid") or "hybrid"),
            )
            # Validate explicitly; no silent fallback.
            missing = []
            if not cfg.url:
                missing.append("WEAVIATE_URL")
            if not cfg.api_key:
                missing.append("WEAVIATE_API_KEY")
            if not cfg.collection_name:
                missing.append("WEAVIATE_COLLECTION")
            if missing:
                raise ValueError(
                    "Weaviate backend selected but missing configuration: " + ", ".join(missing)
                )
            self._weaviate_retriever = WeaviateRetriever(cfg)
        return self._weaviate_retriever

    @property
    def pipeline(self) -> GroundedPipeline:
        if self._pipeline is None:
            from src.rag_core import GroundedPipeline
            from src.rag_core.pipeline import AbstentionPolicy

            backend = (getattr(self.config, "retriever_backend", "chroma") or "chroma").lower()
            idx = None if backend == "weaviate" else self.index
            policy = None
            if backend == "weaviate" and bool(getattr(self.config, "weaviate_abstention_experimental", False)):
                policy = AbstentionPolicy(
                    missing_distance_behavior=str(
                        getattr(self.config, "weaviate_abstention_missing_distance_behavior", "skip") or "skip"
                    ),
                    min_retrieval_score=getattr(self.config, "weaviate_abstention_min_retrieval_score", None),
                )
            self._pipeline = GroundedPipeline(
                index=idx,
                top_k=self.config.top_k,
                policy=policy,
                sibling_score_ratio=self.config.sibling_score_ratio,
                clause_body_units=self.config.clause_body_units,
                cross_reference_selection=self.config.cross_reference_selection,
                associated_heading_units=self.config.associated_heading_units,
                definition_intent_boost=self.config.definition_intent_boost,
            )
        return self._pipeline

    @property
    def gemini_generator(self) -> GeminiGenerator:
        if self._gemini_generator is None:
            from src.rag_core import GeminiGenerator

            self._gemini_generator = GeminiGenerator(
                model=self.config.gemini_model,
                temperature=self.config.gemini_temperature,
                max_output_tokens=self.config.gemini_max_output_tokens,
            )
        return self._gemini_generator

    def health(self) -> HealthResponse:
        # Lightweight by default: do NOT trigger SentenceTransformer loading,
        # Chroma initialization, index recovery, or embedding generation.
        # Deep index availability is reported only when the index has already
        # been initialized in this process.
        backend = (getattr(self.config, "retriever_backend", "chroma") or "chroma").lower()
        index_initialized = self._index is not None
        index_status = "unknown"
        index_available = False
        if backend == "weaviate":
            # Experimental backend: local chroma index is not used by this path.
            index_initialized = False
            index_status = "unknown"
            index_available = False
            collection_name = getattr(self.config, "weaviate_collection", "") or self.config.collection_name
        else:
            collection_name = self.config.collection_name
            if index_initialized:
                try:
                    index_available = bool(self._index.count() > 0)
                    index_status = "available" if index_available else "unavailable"
                except Exception:
                    index_available = False
                    index_status = "unavailable"
        gemini_configured = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
        return HealthResponse(
            status="ok",
            default_mode=self.config.default_generation_mode,
            retrieval_mode=self.config.retrieval_mode,
            retriever_backend=backend,
            collection_name=collection_name,
            top_k=self.config.top_k,
            index_available=index_available,
            index_status=index_status,
            index_initialized=index_initialized,
            gemini_configured=gemini_configured,
            langfuse=self._langfuse.status(),
        )

    @staticmethod
    def _parse_weaviate_mode(retrieval_mode: Optional[str], default_mode: str = "hybrid") -> tuple[str, Optional[float]]:
        raw = (retrieval_mode or default_mode or "hybrid").strip().lower()
        alpha: Optional[float] = None
        # Accept formats: hybrid, hybrid:0.25, hybrid@0.25, weaviate_hybrid_0.25
        for sep in (":", "@"):
            if sep in raw:
                raw, alpha_raw = raw.split(sep, 1)
                raw = raw.strip()
                try:
                    alpha = float(alpha_raw.strip())
                except Exception:
                    alpha = None
                break
        if raw.startswith("weaviate_"):
            raw = raw[len("weaviate_"):]
        # handle hybrid_0.25 / hybrid_a0.25
        if raw.startswith("hybrid_"):
            suffix = raw[len("hybrid_"):]
            if suffix.startswith("a"):
                suffix = suffix[1:]
            try:
                alpha = float(suffix)
                raw = "hybrid"
            except Exception:
                pass
        aliases = {"vector": "dense", "near_text": "dense"}
        raw = aliases.get(raw, raw)
        if raw not in {"dense", "bm25", "hybrid"}:
            raw = default_mode if default_mode in {"dense", "bm25", "hybrid"} else "hybrid"
        return raw, alpha

    def _load_relationship_graph(self):
        if self._relationship_graph is not None:
            return self._relationship_graph, self._relationship_adjacency
        path = getattr(self.config, "relationship_graph_path", None)
        if not path:
            return None, None
        pth = Path(path)
        if not pth.exists():
            return None, None
        try:
            from src.rag_core.relationships import load_relationship_graph, build_adjacency
            g = load_relationship_graph(pth)
            self._relationship_graph = g
            self._relationship_adjacency = build_adjacency(g)
        except Exception:
            self._relationship_graph = None
            self._relationship_adjacency = None
        return self._relationship_graph, self._relationship_adjacency

    def _manifest_child_lookup(self, initial_hits: list, initial_set: set[str], provenance: dict, max_extra: int) -> list[str]:
        """Fallback: discover child clauses by section prefix from corpus manifest.
        Addresses missing-graph/ID-mismatch cases for parent intro chunks (e.g. 3.4 -> 3.4.1..n)."""
        manifest_path = None
        gp = getattr(self.config, "relationship_graph_path", None)
        if gp:
            # convention: <Collection>_relationships.json -> <Collection>_corpus_manifest.json
            p = Path(gp)
            cand = p.with_name(p.name.replace("_relationships.json", "_corpus_manifest.json"))
            if cand.exists():
                manifest_path = cand
        if manifest_path is None:
            # try common location
            cand = Path("data") / f"{getattr(self.config, 'weaviate_collection', '')}_corpus_manifest.json"
            if cand.exists():
                manifest_path = cand
        if manifest_path is None or not manifest_path.exists():
            return []
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        rows = manifest.get("chunks", []) if isinstance(manifest, dict) else []
        by_id = {str(r.get("chunk_id")): r for r in rows if r.get("chunk_id")}
        # build parent->children by section prefix
        section_to_ids: dict[str, list[str]] = {}
        for r in rows:
            sec = str(r.get("section") or "").strip()
            cid = str(r.get("chunk_id") or "").strip()
            if sec and cid:
                section_to_ids.setdefault(sec, []).append(cid)
        out: list[str] = []
        for h in initial_hits:
            sec = str((h.metadata or {}).get("section") or getattr(h, "section", None) or "").strip()
            if not sec:
                continue
            prefix = sec + "."
            # include direct children only (one more dotted segment)
            children = []
            for child_sec, ids in section_to_ids.items():
                if not child_sec.startswith(prefix):
                    continue
                remainder = child_sec[len(prefix):]
                if "." in remainder:
                    continue
                for cid in ids:
                    if cid not in initial_set and cid not in provenance:
                        children.append((child_sec, cid))
            # stable order by section id
            def _sec_key(x):
                parts = []
                for p in x[0].replace("(", ".").replace(")", "").split('.'):
                    p=p.strip()
                    if p.isdigit(): parts.append((0,int(p),""))
                    else: parts.append((1,0,p))
                return parts
            for child_sec, cid in sorted(children, key=_sec_key):
                if cid in initial_set or cid in provenance:
                    continue
                out.append(cid)
                provenance[cid] = {"reason":"parent_child_manifest_fallback","source_chunk_id":h.chunk_id,"source_section":sec,"target_section":child_sec}
                if len(out) >= max_extra:
                    return out
        return out

    def _expand_weaviate_hits(self, question: str, initial_hits: list, top_k: int) -> tuple[list, dict]:
        """Selective 1-hop expansion for Weaviate hierarchical chunks. Returns (expanded_hits, debug)."""
        if not bool(getattr(self.config, "enable_context_expansion", False)):
            return [], {"enabled": False, "reason": "not_enabled"}
        graph, adj = self._load_relationship_graph()
        graph_missing = not graph or not adj
        if graph_missing:
            graph = graph or {"edges": []}
            adj = adj or {}
        max_extra = int(getattr(self.config, "expansion_max_extra_chunks", 8) or 8)
        initial_ids = [h.chunk_id for h in initial_hits]
        initial_set = set(initial_ids)
        candidate_ids=[]; provenance={}
        for h in initial_hits:
            for e in adj.get(h.chunk_id, []):
                if e.get("relationship_type") != "explicit_cross_reference":
                    continue
                if e.get("resolution_status") != "resolved":
                    continue
                tid=e.get("target_chunk_id")
                if not tid or tid in initial_set or tid in provenance:
                    continue
                candidate_ids.append(tid)
                provenance[tid]={"reason":"explicit_cross_reference","source_chunk_id":h.chunk_id,"source_clause_id":e.get("source_clause_id"),"target_clause_id":e.get("target_clause_id"),"reference":e.get("original_reference")}
        # Parent-child graph edges are stored child -> parent. When retrieval
        # finds a parent clause (e.g. 3.4 or 4.3), traverse incoming edges to
        # recover its child clauses. This is essential when a parent heading is
        # retrieved but the actual answer-bearing detail lives in 3.4.1-3.4.3.
        all_edges = graph.get("edges", []) if isinstance(graph, dict) else []
        for h in initial_hits:
            for e in all_edges:
                if e.get("relationship_type") != "parent_child":
                    continue
                if e.get("target_chunk_id") != h.chunk_id:
                    continue
                tid = e.get("source_chunk_id")
                if not tid or tid in initial_set or tid in provenance:
                    continue
                candidate_ids.append(tid)
                provenance[tid] = {
                    "reason": "parent_child",
                    "source_chunk_id": h.chunk_id,
                    "direction": "parent_to_child",
                    "source_clause_id": e.get("target_clause_id"),
                    "target_clause_id": e.get("source_clause_id"),
                }

        # Then add the existing outgoing sibling/adjacency relationships.
        for h in initial_hits:
            for e in adj.get(h.chunk_id, []):
                if e.get("relationship_type") not in {"sibling", "previous_next"}:
                    continue
                tid = e.get("target_chunk_id")
                if not tid or tid in initial_set or tid in provenance:
                    continue
                candidate_ids.append(tid)
                provenance[tid] = {
                    "reason": e.get("relationship_type"),
                    "source_chunk_id": h.chunk_id,
                }
        # Fallback: if graph missing or produced no parent-child additions, discover
        # direct children by section prefix from corpus manifest (read-only local file).
        has_parent_child = any((v or {}).get('reason') in {'parent_child','parent_child_manifest_fallback'} for v in provenance.values())
        if (graph_missing or not has_parent_child):
            for cid in self._manifest_child_lookup(initial_hits, initial_set, provenance, max_extra):
                if cid not in initial_set and cid not in candidate_ids:
                    candidate_ids.append(cid)
        seen=set(); deduped=[]
        for cid in candidate_ids:
            if cid in seen or cid in initial_set: continue
            seen.add(cid); deduped.append(cid)
        deduped=deduped[:max_extra]
        if not deduped:
            return [], {"enabled": True, "reason": "no_expansion_candidates", "initial_ids": initial_ids, "graph_missing": graph_missing}
        fetched = self.weaviate_retriever.fetch_by_chunk_ids(deduped)
        for f in fetched:
            prov=provenance.get(f.chunk_id,{})
            md=dict(f.metadata or {})
            md["expansion_reason"]=prov.get("reason")
            md["expansion_source_chunk_id"]=prov.get("source_chunk_id")
            md["expansion_provenance"]=prov
            f.metadata=md
        return fetched, {"enabled":True,"initial_count":len(initial_hits),"expanded_count":len(fetched),"expanded_chunk_ids":[f.chunk_id for f in fetched],"provenance":{f.chunk_id:provenance.get(f.chunk_id) for f in fetched},"max_extra":max_extra}

    def _retrieve(self, question: str, top_k: int, retrieval_mode: str, *, weaviate_alpha: Optional[float] = None) -> RetrievalResult:
        backend = (getattr(self.config, "retriever_backend", "chroma") or "chroma").lower()
        if backend == "weaviate":
            # Experimental opt-in path: do NOT initialize local Chroma/BM25/embedding model.
            # No silent fallback to chroma.
            mode, parsed_alpha = self._parse_weaviate_mode(retrieval_mode, default_mode=getattr(self.config, "weaviate_search_mode", "hybrid") or "hybrid")
            alpha = weaviate_alpha if weaviate_alpha is not None else parsed_alpha
            if alpha is None:
                alpha = float(getattr(self.config, "weaviate_alpha", 0.5))
            return self.weaviate_retriever.retrieve(question, k=top_k, search_mode=mode, alpha=alpha)

        mode = (retrieval_mode or "dense").lower()
        # Fast/simple path for dense retrieval and for indexes without corpus/collection support (tests, mocks).
        if mode == "dense":
            hits = list(self.index.search(question, k=top_k))
            for i, h in enumerate(hits, start=1):
                h.rank = i
            return RetrievalResult(hits=hits, debug={"mode": "dense", "k": top_k, "final": [h.chunk_id for h in hits]})
        # Use configured retriever when mode matches, else create a lightweight one.
        try:
            from src.rag_core import HybridRetriever

            if mode == self.config.retrieval_mode and self._retriever is not None:
                return self._retriever.retrieve(question, k=top_k)
            if mode == self.config.retrieval_mode and self._retriever is None:
                self._retriever = HybridRetriever(
                    dense_index=self.index,
                    mode=mode,
                    dense_k=self.config.dense_k,
                    bm25_k=self.config.bm25_k,
                    rrf_k=self.config.rrf_k,
                    rerank_model=self.config.rerank_model,
                    rerank_candidate_k=self.config.rerank_candidate_k,
                )
                return self._retriever.retrieve(question, k=top_k)
            temp = HybridRetriever(
                dense_index=self.index,
                mode=mode,
                dense_k=self.config.dense_k,
                bm25_k=self.config.bm25_k,
                rrf_k=self.config.rrf_k,
                rerank_model=self.config.rerank_model,
                rerank_candidate_k=self.config.rerank_candidate_k,
            )
            return temp.retrieve(question, k=top_k)
        except Exception as exc:  # noqa: BLE001
            # Fallback to dense retrieval to keep service robust.
            hits = list(self.index.search(question, k=top_k))
            for i, h in enumerate(hits, start=1):
                h.rank = i
            return RetrievalResult(hits=hits, debug={"mode": mode, "fallback": "dense", "error": f"{type(exc).__name__}: {exc}", "final": [h.chunk_id for h in hits]})

    def query(
        self,
        question: str,
        mode: Optional[str] = None,
        top_k: Optional[int] = None,
        retrieval_mode: Optional[str] = None,
        weaviate_alpha: Optional[float] = None,
        on_delta: Optional[callable] = None,
    ) -> QueryResponse:
        trace = RequestTrace()
        question = (question or "").strip()
        requested_mode = (mode or self.config.default_generation_mode or "gemini").lower()
        if requested_mode not in {"extractive", "gemini"}:
            requested_mode = "gemini"
        backend = (getattr(self.config, "retriever_backend", "chroma") or "chroma").lower()
        w_alpha: Optional[float] = weaviate_alpha
        if backend == "weaviate":
            w_mode, parsed_alpha = self._parse_weaviate_mode(
                retrieval_mode, default_mode=getattr(self.config, "weaviate_search_mode", "hybrid") or "hybrid"
            )
            if w_alpha is None:
                w_alpha = parsed_alpha
            if w_alpha is None:
                w_alpha = float(getattr(self.config, "weaviate_alpha", 0.5))
            req_retrieval_mode = f"weaviate_{w_mode}" if w_mode != "hybrid" else f"weaviate_hybrid_a{w_alpha:g}"
            # Keep legacy label for default hybrid 0.5 to avoid noisy diffs in existing reports.
            if w_mode == "hybrid" and abs(w_alpha - 0.5) < 1e-9:
                req_retrieval_mode = "weaviate_hybrid"
        else:
            req_retrieval_mode = (retrieval_mode or self.config.retrieval_mode or "dense").lower()
            if req_retrieval_mode not in {"dense", "hybrid", "hybrid_rerank"}:
                req_retrieval_mode = "dense"
        effective_top_k = int(top_k or self.config.top_k)

        from src.rag_core.pipeline import ABSTAINED, ANSWERED, ABSTENTION_MESSAGE

        prompt_version = None
        try:
            prompt_version = get_prompt_registry().generation_grounded().version
        except Exception:
            prompt_version = "grounded_json_v1"

        lf_trace = self._langfuse.start_trace(
            name="rag_request",
            input={"question": question, "mode": requested_mode, "retrieval_mode": req_retrieval_mode, "top_k": effective_top_k},
            metadata={"request_id": trace.request_id, "prompt_version": prompt_version},
        )

        if not question:
            resp = QueryResponse(
                request_id=trace.request_id,
                status="abstained",
                mode=requested_mode,
                retrieval_mode=req_retrieval_mode,
                question=question,
                answer="I cannot answer an empty question.",
                abstained=True,
                abstention_reason="empty question",
                timings_ms={},
                errors=[],
                debug={"prompt_version": prompt_version},
            )
            try:
                lf_trace.update(output={"status": resp.status, "abstained": True}, metadata={"request_id": trace.request_id})
            except Exception:
                pass
            self._langfuse.flush()
            return resp

        try:
            # 1-6 Retrieval stages (dense/bm25/fusion/rerank encapsulated but traced)
            with trace.stage("retrieval", top_k=effective_top_k, retrieval_mode=req_retrieval_mode):
                with self._langfuse.span(lf_trace, "retrieval", input={"question": question, "mode": req_retrieval_mode, "top_k": effective_top_k}) as span:
                    retrieval_result = self._retrieve(
                        question, effective_top_k, retrieval_mode or req_retrieval_mode, weaviate_alpha=w_alpha
                    )
                    hits = list(retrieval_result.hits)
                    try:
                        span.update(output={"hit_count": len(hits), "chunk_ids": [h.chunk_id for h in hits], "debug": retrieval_result.debug})
                    except Exception:
                        pass
            trace.add_detail("retrieval_debug", retrieval_result.debug)

            expansion_debug = {"enabled": False}
            context_hits = list(hits)
            if backend == "weaviate":
                try:
                    expanded_hits, expansion_debug = self._expand_weaviate_hits(question, hits, effective_top_k)
                    if expanded_hits:
                        seen_ids = {h.chunk_id for h in context_hits}
                        for eh in expanded_hits:
                            if eh.chunk_id not in seen_ids:
                                seen_ids.add(eh.chunk_id)
                                context_hits.append(eh)
                except Exception as exc:
                    expansion_debug = {"enabled": bool(getattr(self.config, "enable_context_expansion", False)), "error": f"{type(exc).__name__}: {exc}"}
            trace.add_detail("expansion_debug", expansion_debug)

            trace.add_detail(
                "retrieval",
                [
                    {
                        "rank": h.rank,
                        "chunk_id": h.chunk_id,
                        "section": h.section,
                        "start_page": h.start_page,
                        "end_page": h.end_page,
                        "start_offset": h.start_offset,
                        "end_offset": h.end_offset,
                        "distance": h.distance,
                        "rrf_score": (h.metadata or {}).get("rrf_score"),
                        "rerank_score": (h.metadata or {}).get("rerank_score"),
                    }
                    for h in hits
                ],
            )

            # 7-8 Selection and evidence sufficiency/abstention pre-check
            with trace.stage("selection_and_extractive", hit_count=len(context_hits)):
                with self._langfuse.span(lf_trace, "evidence_selection", input={"hit_ids": [h.chunk_id for h in context_hits], "initial_hit_ids": [h.chunk_id for h in hits]}) as span:
                    grounded = self.pipeline.answer_from_hits(question, context_hits)
                    try:
                        span.update(output={"status": grounded.status, "statement_count": len(grounded.statements), "citation_count": len(grounded.citations)})
                    except Exception:
                        pass

            selected_ids: list[str] = []
            seen_ids: set[str] = set()
            for stmt in grounded.statements:
                if stmt.chunk_id not in seen_ids:
                    seen_ids.add(stmt.chunk_id)
                    selected_ids.append(stmt.chunk_id)

            # Full text of selected evidence chunks only (prevents false abstention when
            # extracted statement titles are shorter than the supporting chunk text).
            selected_id_set = set(selected_ids)
            selected_evidence_texts = [h.text for h in context_hits if h.chunk_id in selected_id_set and h.text]

            selected_support = _selected_lexical_support(question, grounded.statements, evidence_texts=selected_evidence_texts)
            citations = [_citation_model(c) for c in grounded.citations]
            statements = [_statement_model(s) for s in grounded.statements]
            trace.add_detail(
                "selection",
                {
                    "selected_evidence_ids": selected_ids,
                    "statement_count": len(statements),
                    "citation_count": len(citations),
                    "selected_lexical_support": round(selected_support, 4),
                    "pipeline_status": grounded.status,
                    "pipeline_reason": grounded.reason,
                },
            )

            # Conservative answerability guard (application-level)
            guard_abstain = False
            guard_reason = grounded.reason
            if grounded.status == ANSWERED:
                if len(grounded.statements) == 0:
                    guard_abstain = True
                    guard_reason = "insufficient_selected_evidence:no_selected_statements"
                elif selected_support < self.config.gemini_sufficiency_threshold:
                    guard_abstain = True
                    guard_reason = (
                        "insufficient_selected_evidence:"
                        f"selected_lexical_support={selected_support:.4f}"
                        f"<threshold={self.config.gemini_sufficiency_threshold}"
                    )
                else:
                    gap_reason = _specific_fact_gap_reason(question, selected_evidence_texts)
                    if gap_reason:
                        guard_abstain = True
                        guard_reason = gap_reason

            with self._langfuse.span(
                lf_trace,
                "evidence_sufficiency",
                input={"pipeline_status": grounded.status, "selected_support": round(selected_support, 4)},
            ) as span:
                try:
                    span.update(output={"guard_abstain": guard_abstain, "guard_reason": guard_reason})
                except Exception:
                    pass

            partial_qualification = None
            # Partial-answerability: if the pipeline produced grounded statements but
            # overall lexical support is weak, answer supported components and
            # explicitly qualify unsupported components. Never invent missing facts.
            if guard_abstain and grounded.status == ANSWERED and grounded.statements:
                components = _split_question_components(question)
                if len(components) >= 2:
                    comp_support = [(c, _component_support(c, grounded.statements, evidence_texts=selected_evidence_texts)) for c in components]
                    supported = [(c, sc) for c, sc in comp_support if sc >= self.config.gemini_sufficiency_threshold]
                    unsupported = [c for c, sc in comp_support if sc < self.config.gemini_sufficiency_threshold]
                    if supported and unsupported:
                        partial_qualification = _partial_answer_qualification(unsupported)
                        guard_abstain = False
                        guard_reason = None
                        # keep grounded statements/citations; answer will be qualified below
                        trace.add_detail("partial_answerability", {
                            "components": [{"component": c, "support": round(sc, 4)} for c, sc in comp_support],
                            "supported_count": len(supported),
                            "unsupported_count": len(unsupported),
                        })

            authoritative_status = "abstained" if (grounded.status == ABSTAINED or guard_abstain) else "answered"
            authoritative_abstained = authoritative_status == "abstained"
            if authoritative_abstained:
                authoritative_reason = guard_reason or grounded.reason or "insufficient_evidence"
                authoritative_answer = grounded.text if grounded.status == ABSTAINED else ABSTENTION_MESSAGE
            else:
                authoritative_reason = None
                authoritative_answer = grounded.text
                if partial_qualification:
                    authoritative_answer = grounded.text.rstrip() + partial_qualification

            response = QueryResponse(
                request_id=trace.request_id,
                status=authoritative_status,
                mode=requested_mode,
                retrieval_mode=req_retrieval_mode,
                question=question,
                answer=authoritative_answer,
                abstained=authoritative_abstained,
                abstention_reason=authoritative_reason,
                citations=citations,
                statements=statements,
                retrieved=[_retrieved_model(h) for h in hits],
                selected_evidence_ids=selected_ids,
                citation_validation=CitationValidationModel(
                    app_resolved=True,
                    invalid_source_ids=[],
                    uncited_claims=0,
                    errors=[],
                ),
                generation=GenerationModel(
                    attempted=False,
                    mode="extractive",
                    status=authoritative_status,
                    text=authoritative_answer,
                    citations=citations,
                    claims=[
                        {"text": s.text, "markers": [s.marker], "chunk_id": s.chunk_id}
                        for s in grounded.statements
                    ],
                    fallback_to_extractive=False,
                    metadata={"prompt_version": prompt_version},
                ),
                timings_ms=dict(trace.timings_ms),
                errors=list(trace.errors),
                debug={
                    "retrieved_chunk_ids": [h.chunk_id for h in hits],
                    "assembled_chunk_ids": [h.chunk_id for h in grounded.retrieved],
                    "token_support": grounded.token_support,
                    "selected_lexical_support": round(selected_support, 4),
                    "best_distance": grounded.best_distance,
                    "answerability_guard_applied": guard_abstain,
                    "answerability_guard_reason": guard_reason if guard_abstain else None,
                    "pipeline_status": grounded.status,
                    "pipeline_reason": grounded.reason,
                    "retrieval_debug": retrieval_result.debug,
                    "expansion_debug": expansion_debug,
                    "retriever_backend": backend,
                    "prompt_version": prompt_version,
                    "langfuse": self._langfuse.status(),
                    "selection_defaults": {
                        "sibling_score_ratio": self.config.sibling_score_ratio,
                        "cross_reference_selection": self.config.cross_reference_selection,
                        "associated_heading_units": self.config.associated_heading_units,
                        "definition_intent_boost": self.config.definition_intent_boost,
                    },
                },
            )

            if requested_mode == "gemini":
                self._apply_gemini(response, question, grounded, selected_support, trace, lf_trace, prompt_version, on_delta=on_delta)
                response.timings_ms = dict(trace.timings_ms)
                merged = list(dict.fromkeys([*(response.errors or []), *(trace.errors or [])]))
                response.errors = merged

            # final citation validation stage trace
            with self._langfuse.span(lf_trace, "citation_validation", input={"answer_status": response.status}) as span:
                try:
                    span.update(output={
                        "app_resolved": response.citation_validation.app_resolved,
                        "invalid_source_ids": response.citation_validation.invalid_source_ids,
                        "uncited_claims": response.citation_validation.uncited_claims,
                        "errors": response.citation_validation.errors,
                        "citation_count": len(response.citations),
                    })
                except Exception:
                    pass

            response.debug["trace"] = trace.to_dict()
            self._record_metrics(response, trace)
            try:
                lf_trace.update(
                    output={
                        "status": response.status,
                        "abstained": response.abstained,
                        "abstention_reason": response.abstention_reason,
                        "answer": response.answer,
                        "citation_count": len(response.citations),
                        "retrieval_mode": response.retrieval_mode,
                    },
                    metadata={"request_id": response.request_id, "prompt_version": prompt_version},
                )
            except Exception:
                pass
            self._langfuse.flush()
            return response
        except Exception as exc:  # noqa: BLE001
            trace.errors.append(f"request: {type(exc).__name__}: {exc}")
            response = QueryResponse(
                request_id=trace.request_id,
                status="error",
                mode=requested_mode,
                retrieval_mode=req_retrieval_mode,
                question=question,
                answer="",
                abstained=False,
                abstention_reason=None,
                timings_ms=dict(trace.timings_ms),
                errors=list(trace.errors),
                debug={"error_type": type(exc).__name__, "trace": trace.to_dict(), "prompt_version": prompt_version, "langfuse": self._langfuse.status()},
            )
            self._record_metrics(response, trace)
            try:
                lf_trace.update(level="ERROR", status_message=str(exc), output={"status": "error", "errors": response.errors})
            except Exception:
                pass
            self._langfuse.flush()
            return response

    def _apply_gemini(
        self,
        response: QueryResponse,
        question: str,
        grounded: Any,
        selected_support: float,
        trace: RequestTrace,
        lf_trace: Any = None,
        prompt_version: Optional[str] = None,
        on_delta: Optional[callable] = None,
    ) -> None:
        from src.rag_core.pipeline import ABSTAINED, ANSWERED

        extractive_citations = [_citation_model(c) for c in grounded.citations]
        gen = GenerationModel(
            attempted=True,
            mode="gemini",
            text=response.answer,
            citations=extractive_citations,
            metadata={"prompt_version": prompt_version},
        )

        if not self.config.allow_gemini:
            gen.status = "skipped"
            gen.errors.append("Gemini generation disabled by configuration")
            gen.fallback_to_extractive = True
            response.generation = gen
            return

        no_selected = len(grounded.statements) == 0
        insufficient = (
            response.abstained
            or no_selected
            or selected_support < self.config.gemini_sufficiency_threshold
        )
        if response.abstained:
            insufficiency_reason = response.abstention_reason or grounded.reason or "abstained"
        elif no_selected:
            insufficiency_reason = "no_selected_evidence"
        else:
            insufficiency_reason = (
                f"selected_evidence_insufficient:{selected_support:.4f}"
                f"<{self.config.gemini_sufficiency_threshold}"
            )

        if insufficient:
            gen.status = "abstained_insufficient_evidence"
            gen.fallback_to_extractive = True
            gen.text = response.answer
            gen.metadata = {
                "insufficient_evidence": True,
                "reason": insufficiency_reason,
                "selected_lexical_support": round(selected_support, 4),
                "prompt_version": prompt_version,
            }
            response.generation = gen
            return

        try:
            with trace.stage("gemini_generation", model=self.config.gemini_model):
                with self._langfuse.span(
                    lf_trace,
                    "generation",
                    input={"question": question, "model": self.config.gemini_model, "prompt_version": prompt_version},
                    model=self.config.gemini_model,
                ) as span:
                    result = None
                    if on_delta is not None and hasattr(self.gemini_generator, "generate_stream"):
                        for ev in self.gemini_generator.generate_stream(
                            question,
                            grounded.statements,
                            grounded.citations,
                            evidence_sufficient=True,
                        ):
                            if ev.get("type") == "delta":
                                try:
                                    on_delta(ev.get("text") or "")
                                except Exception:
                                    pass
                            elif ev.get("type") == "result":
                                result = ev.get("answer")
                        if result is None:
                            raise RuntimeError("streaming_generation_no_result")
                    else:
                        result = self.gemini_generator.generate(
                            question,
                            grounded.statements,
                            grounded.citations,
                            evidence_sufficient=True,
                        )
                    try:
                        meta = result.metadata or {}
                        usage_details = None
                        pt = meta.get("prompt_token_count") or meta.get("input_tokens")
                        ct = meta.get("candidates_token_count") or meta.get("output_tokens")
                        tt = meta.get("total_token_count")
                        if any(v is not None for v in (pt, ct, tt)):
                            usage_details = {}
                            if pt is not None:
                                usage_details["input"] = int(pt)
                            if ct is not None:
                                usage_details["output"] = int(ct)
                            if tt is not None:
                                usage_details["total"] = int(tt)
                        span.update(
                            output={"status": result.status, "claim_count": len(result.claims), "model": result.model, "metadata": meta},
                            model=result.model or self.config.gemini_model,
                            usage_details=usage_details,
                        )
                    except Exception:
                        pass
        except Exception as exc:  # noqa: BLE001
            gen.status = "generation_error"
            gen.errors.append(f"{type(exc).__name__}: {exc}")
            gen.fallback_to_extractive = True
            response.generation = gen
            response.errors.append(f"gemini_generation: {type(exc).__name__}: {exc}")
            return

        gen.status = result.status
        gen.model = result.model
        gen.prompt_version = (result.metadata or {}).get("prompt_version") or prompt_version
        gen.latency_ms = result.latency_ms
        gen.errors = list(result.errors or [])
        gen.metadata = {**(result.metadata or {}), "prompt_version": gen.prompt_version}
        gen.claims = [
            {
                "text": c.text,
                "source_ids": list(c.source_ids),
                "markers": list(c.markers),
                "invalid_source_ids": list(c.invalid_source_ids),
            }
            for c in result.claims
        ]
        invalid_ids = sorted({i for c in result.claims for i in c.invalid_source_ids})
        uncited_claims = sum(1 for c in result.claims if not c.markers)
        gen_citations = [_citation_model(c) for c in result.citations]
        gen.citations = gen_citations
        response.citation_validation = CitationValidationModel(
            app_resolved=True,
            invalid_source_ids=invalid_ids,
            uncited_claims=uncited_claims,
            errors=list(result.errors or []),
        )

        trace.add_detail(
            "citation_validation",
            {
                "invalid_source_ids": invalid_ids,
                "uncited_claims": uncited_claims,
                "error_count": len(result.errors or []),
            },
        )

        if result.status == "answered" and result.text:
            response.answer = result.text
            response.citations = gen_citations
            response.status = "answered"
            response.abstained = False
            response.abstention_reason = None
            response.generation = gen
            return

        gen.fallback_to_extractive = True
        if not gen.citations:
            gen.citations = extractive_citations
        if not gen.text:
            gen.text = grounded.text
        response.generation = gen
        response.answer = grounded.text
        response.citations = extractive_citations
        response.status = "answered" if grounded.status == ANSWERED else "abstained"
        response.abstained = grounded.status == ABSTAINED
        response.abstention_reason = grounded.reason

    def _estimate_cost_usd(self, prompt_tokens: Any, completion_tokens: Any, metadata: Dict[str, Any]) -> tuple[Optional[float], str]:
        # Explicit provider-reported cost wins.
        for key in ("estimated_cost_usd", "cost_usd"):
            if metadata.get(key) is not None:
                try:
                    return float(metadata[key]), "provider_reported"
                except Exception:
                    break
        in_rate = getattr(self.config, "input_cost_per_1m_tokens", None)
        out_rate = getattr(self.config, "output_cost_per_1m_tokens", None)
        if in_rate is None and out_rate is None:
            return None, "unconfigured"
        try:
            pt = float(prompt_tokens) if prompt_tokens is not None else 0.0
            ct = float(completion_tokens) if completion_tokens is not None else 0.0
        except Exception:
            return None, "token_usage_unavailable"
        if prompt_tokens is None and completion_tokens is None:
            return None, "token_usage_unavailable"
        cost = 0.0
        if in_rate is not None:
            cost += pt * (float(in_rate) / 1_000_000.0)
        if out_rate is not None:
            cost += ct * (float(out_rate) / 1_000_000.0)
        return round(cost, 8), "estimated_from_configured_rates"

    def _record_metrics(self, response: QueryResponse, trace: RequestTrace) -> None:
        try:
            gen_meta = dict(response.generation.metadata or {})
            prompt_tokens = gen_meta.get("prompt_token_count") or gen_meta.get("input_tokens")
            completion_tokens = gen_meta.get("candidates_token_count") or gen_meta.get("output_tokens")
            total_tokens = gen_meta.get("total_token_count")
            if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
                try:
                    total_tokens = int(prompt_tokens) + int(completion_tokens)
                except Exception:
                    total_tokens = None
            estimated_cost_usd, cost_source = self._estimate_cost_usd(prompt_tokens, completion_tokens, gen_meta)
            # Make cost visible in stored traces/response metadata without overriding explicit provider values.
            if gen_meta.get("estimated_cost_usd") is None and estimated_cost_usd is not None:
                gen_meta["estimated_cost_usd"] = estimated_cost_usd
            gen_meta.setdefault("cost_source", cost_source)
            if response.generation is not None:
                response.generation.metadata = gen_meta
            rec = RequestRecord(
                request_id=response.request_id,
                ts=time.time(),
                status=response.status,
                abstained=bool(response.abstained),
                mode=response.mode,
                total_ms=trace.total_ms() if trace.timings_ms else None,
                stage_timings_ms=dict(response.timings_ms or {}),
                citation_count=len(response.citations or []),
                statement_count=len(response.statements or []),
                retrieved_count=len(response.retrieved or []),
                selected_count=len(response.selected_evidence_ids or []),
                citation_validation_errors=len((response.citation_validation.errors or [])) + len(response.citation_validation.invalid_source_ids or []),
                error_count=len(response.errors or []),
                failure=response.status == "error",
                generation_attempted=bool(response.generation.attempted),
                generation_status=response.generation.status,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=estimated_cost_usd,
            )
            get_metrics_collector().record(rec)
        except Exception:
            # Metrics must never break request handling.
            pass
