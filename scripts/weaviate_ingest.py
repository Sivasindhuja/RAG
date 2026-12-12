"""Experimental Weaviate Cloud ingestion for SATCOM NGP (isolated, opt-in).

SAFETY:
- Does NOT touch chroma_db_production or the default production index.
- Requires explicit Weaviate env vars.
- Uses existing chunking config (800/160 fixed-character by default).
- Writes only to the configured experimental Weaviate collection.
- Default execution NEVER deletes a collection.
- Existing collections are reported and ingestion stops unless --allow-existing is passed.
- Destructive deletion requires --recreate AND --confirm-delete-collection <exact-name>.

Usage:
  WEAVIATE_URL=... WEAVIATE_API_KEY=... WEAVIATE_COLLECTION=SatcomNgpExp800160     python scripts/weaviate_ingest.py --allow-existing

Destructive recreate (explicit authorization required):
  ... python scripts/weaviate_ingest.py --recreate --confirm-delete-collection SatcomNgpExp800160

Do not run without explicit user authorization when using live credentials.
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag_app.config import AppConfig
from src.rag_core import FixedCharacterChunker, StructureAwareChunker, audit_source_coverage, extract_source_document
from src.rag_core.index import chunk_to_metadata
from src.rag_core.relationships import build_relationship_graph, save_relationship_graph
from src.rag_core.chunker import Chunk
import json


def _require_env(name: str) -> str:
    val = (os.getenv(name) or os.getenv(f"RAG_{name}") or "").strip()
    if not val:
        raise SystemExit(f"Missing required env var: {name} (or RAG_{name})")
    return val


def deterministic_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"satcom-ngp-weaviate:{chunk_id}"))



def load_chunks_from_manifest(manifest_path: str) -> tuple[list[Chunk], dict[str, Any]]:
    data = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    chunks = []
    for item in data.get('chunks', []):
        meta = item.get('metadata') or {}
        section = item.get('section')
        hierarchy = tuple(section.split('.')) if section else None
        c = Chunk(
            chunk_id=item['chunk_id'],
            source=item.get('source',''),
            article=item.get('article'),
            section=section,
            section_hierarchy=hierarchy,
            heading=item.get('heading'),
            start_page=item.get('start_page',1),
            end_page=item.get('end_page',1),
            start_offset=item.get('start_offset',0),
            end_offset=item.get('end_offset',0),
            text=item.get('text',''),
            chunking_strategy=data.get('chunking_strategy') or item.get('chunk_strategy') or 'hierarchical_clause_reference_v1',
            chunk_sequence=item.get('chunk_sequence',0),
            part=item.get('part',0),
            start_page_char=item.get('start_page_char',0),
            end_page_char=item.get('end_page_char',0),
            article_id=meta.get('article_id') or item.get('article_id'),
            article_title=meta.get('article_title') or item.get('article_title'),
            section_id=meta.get('section_id'),
            section_title=meta.get('section_title'),
            subsection_id=meta.get('subsection_id'),
            subsection_title=meta.get('subsection_title'),
            clause_id=meta.get('clause_id'),
            parent_clause_id=meta.get('parent_clause_id'),
            paragraph_index=meta.get('paragraph_index'),
            subclause_id=meta.get('subclause_id'),
            chunk_type=meta.get('chunk_type') or 'clause',
            continuation_index=meta.get('continuation_index',0),
        )
        # attach extra attrs used by metadata builder
        for k in ['previous_chunk_id','next_chunk_id','parent_id','heading_ancestry','text_hash','chunking_version','embedding_text','continuation_count','source_page_start','source_page_end','start_char','end_char','references']:
            v = item.get(k)
            if v is None and k in meta:
                v = meta.get(k)
            if v is not None:
                setattr(c, k, v)
        if getattr(c, 'embedding_text', None) is None:
            setattr(c, 'embedding_text', item.get('text',''))
        if getattr(c, 'text_hash', None) is None:
            setattr(c, 'text_hash', item.get('text_hash'))
        if getattr(c, 'chunking_version', None) is None:
            setattr(c, 'chunking_version', data.get('chunking_strategy'))
        chunks.append(c)
    audit = {
        'ok': True,
        'issues': [],
        'source': 'manifest',
        'manifest_path': str(manifest_path),
        'manifest_chunk_count': data.get('chunk_count'),
        'manifest_embedding_model': data.get('embedding_model'),
    }
    return chunks, audit

def build_chunks(config: AppConfig):
    doc = extract_source_document(config.pdf_path)
    strategy = (config.chunk_strategy or "fixed_character").lower()
    if strategy in {"structure_aware", "hierarchical_clause_reference_v1"}:
        chunker = StructureAwareChunker(max_chars=config.chunk_size)
        chunks = chunker.chunk(doc)
        # structure-aware chunks are exact slices; no overlap
        audit = audit_source_coverage(
            doc, chunks, max_chars=config.chunk_size, allow_overlap=False,
            embedding_model_name=config.weaviate_embedding_model,
        )
    else:
        chunker = FixedCharacterChunker(chunk_size=config.chunk_size, overlap=config.chunk_overlap)
        chunks = chunker.chunk(doc)
        audit = audit_source_coverage(
            doc, chunks, max_chars=config.chunk_size, allow_overlap=True,
            embedding_model_name=config.weaviate_embedding_model,
        )
    if not audit.get("ok"):
        raise SystemExit(f"Ingestion audit failed; refusing to ingest: {audit.get('issues')}")
    return doc, chunks, audit


def connect():
    try:
        import weaviate
        from weaviate.classes.init import Auth, AdditionalConfig, Timeout
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "weaviate-client is required for this experiment. Install it in an isolated env: pip install weaviate-client"
        ) from exc
    url = _require_env("WEAVIATE_URL")
    api_key = _require_env("WEAVIATE_API_KEY")
    init_timeout = float(os.getenv("WEAVIATE_INIT_TIMEOUT_S") or os.getenv("RAG_WEAVIATE_INIT_TIMEOUT_S") or "30")
    query_timeout = float(os.getenv("WEAVIATE_QUERY_TIMEOUT_S") or os.getenv("RAG_WEAVIATE_QUERY_TIMEOUT_S") or "60")
    insert_timeout = float(os.getenv("WEAVIATE_INSERT_TIMEOUT_S") or os.getenv("RAG_WEAVIATE_INSERT_TIMEOUT_S") or "120")
    try:
        additional_config = AdditionalConfig(timeout=Timeout(init=init_timeout, query=query_timeout, insert=insert_timeout))
    except Exception:
        additional_config = None
    kwargs = dict(cluster_url=url, auth_credentials=Auth.api_key(api_key), skip_init_checks=True)
    if additional_config is not None:
        kwargs["additional_config"] = additional_config
    client = weaviate.connect_to_weaviate_cloud(**kwargs)
    return client


def _is_clearly_experimental_collection(name: str) -> bool:
    n = (name or "").strip().lower()
    return bool(n) and ("exp" in n or "experiment" in n or "test" in n or "sandbox" in n)


def _assert_safe_collection_name(name: str) -> None:
    n = (name or "").strip()
    if not n:
        raise SystemExit("WEAVIATE_COLLECTION must be set to a non-empty experimental collection name")
    lowered = n.lower()
    if "prod" in lowered or "production" in lowered:
        raise SystemExit(
            f"Refusing unsafe collection name '{n}': production-like names are not allowed for this experiment."
        )
    if not _is_clearly_experimental_collection(n):
        raise SystemExit(
            f"Refusing collection name '{n}': name must be clearly experimental (include 'exp', 'experiment', 'test', or 'sandbox')."
        )


def _get_collection_count(collection) -> Optional[int]:
    try:
        agg = collection.aggregate.over_all(total_count=True)
        return getattr(agg, "total_count", None)
    except Exception:
        return None


def ensure_collection(
    client,
    collection_name: str,
    embedding_model: str,
    recreate: bool = False,
    confirm_delete_collection: str = "",
    allow_existing: bool = False,
):
    try:
        from weaviate.classes.config import Configure, Property, DataType
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Unsupported weaviate-client version/API: {exc}") from exc

    _assert_safe_collection_name(collection_name)

    exists = False
    try:
        exists = client.collections.exists(collection_name)
    except Exception:
        # fallback for older clients
        try:
            client.collections.get(collection_name)
            exists = True
        except Exception:
            exists = False

    if exists and recreate:
        if not confirm_delete_collection:
            raise SystemExit(
                "Refusing destructive recreate: pass --confirm-delete-collection <exact-collection-name>."
            )
        if confirm_delete_collection.strip() != collection_name:
            raise SystemExit(
                "Refusing destructive recreate: --confirm-delete-collection must exactly match WEAVIATE_COLLECTION."
            )
        existing_collection = client.collections.get(collection_name)
        count = _get_collection_count(existing_collection)
        print(
            f"WARNING: DESTRUCTIVE OPERATION requested. Deleting experimental collection '{collection_name}'"
            + (f" (current object count: {count})" if count is not None else " (current object count: unknown)")
        )
        print("WARNING: This deletes only the explicitly confirmed experimental Weaviate collection. It does not touch chroma_db_production.")
        client.collections.delete(collection_name)
        exists = False

    if exists:
        collection = client.collections.get(collection_name)
        count = _get_collection_count(collection)
        print(f"Existing collection detected: {collection_name} (object_count={count})")
        if not allow_existing:
            raise SystemExit(
                "Collection already exists. Refusing to silently overwrite/upsert. "
                "Re-run with --allow-existing to ingest into the existing experimental collection, "
                "or use --recreate --confirm-delete-collection <exact-name> for an explicit destructive reset."
            )
        print("Proceeding because --allow-existing was explicitly provided.")
        return collection

    print(f"Creating experimental collection: {collection_name} (model={embedding_model})")
    # Explicit properties preserve citation-relevant metadata and hierarchical/reference metadata.
    properties = [
        Property(name="chunk_id", data_type=DataType.TEXT),
        Property(name="text", data_type=DataType.TEXT),
        Property(name="embedding_text", data_type=DataType.TEXT),
        Property(name="source", data_type=DataType.TEXT),
        Property(name="article", data_type=DataType.TEXT),
        Property(name="article_id", data_type=DataType.TEXT),
        Property(name="article_title", data_type=DataType.TEXT),
        Property(name="section", data_type=DataType.TEXT),
        Property(name="section_id", data_type=DataType.TEXT),
        Property(name="section_title", data_type=DataType.TEXT),
        Property(name="subsection_id", data_type=DataType.TEXT),
        Property(name="subsection_title", data_type=DataType.TEXT),
        Property(name="clause_id", data_type=DataType.TEXT),
        Property(name="parent_clause_id", data_type=DataType.TEXT),
        Property(name="subclause_id", data_type=DataType.TEXT),
        Property(name="section_hierarchy", data_type=DataType.TEXT),
        Property(name="heading", data_type=DataType.TEXT),
        Property(name="heading_ancestry", data_type=DataType.TEXT),
        Property(name="chunk_type", data_type=DataType.TEXT),
        Property(name="continuation_index", data_type=DataType.INT),
        Property(name="continuation_count", data_type=DataType.INT),
        Property(name="paragraph_index", data_type=DataType.INT),
        Property(name="previous_chunk_id", data_type=DataType.TEXT),
        Property(name="next_chunk_id", data_type=DataType.TEXT),
        Property(name="parent_id", data_type=DataType.TEXT),
        Property(name="references_json", data_type=DataType.TEXT),
        Property(name="start_page", data_type=DataType.INT),
        Property(name="end_page", data_type=DataType.INT),
        Property(name="source_page_start", data_type=DataType.INT),
        Property(name="source_page_end", data_type=DataType.INT),
        Property(name="start_offset", data_type=DataType.INT),
        Property(name="end_offset", data_type=DataType.INT),
        Property(name="start_char", data_type=DataType.INT),
        Property(name="end_char", data_type=DataType.INT),
        Property(name="chunk_sequence", data_type=DataType.INT),
        Property(name="part", data_type=DataType.INT),
        Property(name="chunking_strategy", data_type=DataType.TEXT),
        Property(name="chunking_version", data_type=DataType.TEXT),
        Property(name="text_hash", data_type=DataType.TEXT),
        Property(name="start_page_char", data_type=DataType.INT),
        Property(name="end_page_char", data_type=DataType.INT),
    ]
    vector_config = Configure.Vectors.text2vec_weaviate(
        name="default",
        model=embedding_model,
        source_properties=["embedding_text", "heading_ancestry", "heading", "section", "article", "text"],
    )
    try:
        collection = client.collections.create(
            name=collection_name,
            properties=properties,
            vector_config=vector_config,
        )
    except TypeError:
        # Compatibility fallback
        collection = client.collections.create(
            name=collection_name,
            vectorizer_config=Configure.Vectorizer.text2vec_weaviate(model=embedding_model),
            properties=properties,
        )
    return collection


def ingest(collection, chunks, batch_size: int = 50) -> Dict[str, Any]:
    total = 0
    errors = 0
    # v4 batch dynamic/fixed_size
    try:
        with collection.batch.fixed_size(batch_size=batch_size) as batch:
            for ch in chunks:
                meta = chunk_to_metadata(ch)
                props = {
                    **meta,
                    "text": ch.text,
                    "embedding_text": getattr(ch, "embedding_text", None) or ch.text,
                }
                uid = deterministic_uuid(ch.chunk_id)
                batch.add_object(properties=props, uuid=uid)
                total += 1
                if getattr(batch, "number_errors", 0) > 10:
                    print("Stopping due to excessive batch errors")
                    break
        failed = []
        try:
            failed = list(collection.batch.failed_objects)
        except Exception:
            failed = []
        errors = len(failed)
        if failed:
            print(f"Failed objects: {errors}; first={failed[0]}")
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Ingestion failed: {type(exc).__name__}: {exc}") from exc
    return {"objects_sent": total, "failed_objects": errors}


def main() -> None:
    ap = argparse.ArgumentParser(description="Experimental Weaviate ingestion (isolated, safe by default)")
    ap.add_argument("--recreate", action="store_true", help="Destructive: delete and recreate experimental collection (requires --confirm-delete-collection)")
    ap.add_argument("--confirm-delete-collection", default="", help="Required with --recreate: exact collection name to confirm destructive deletion")
    ap.add_argument("--allow-existing", action="store_true", help="Explicitly allow ingest/upsert into an existing experimental collection")
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0, help="Ingest only first N chunks (debug only; not for canonical eval)")
    ap.add_argument("--relationships-out", default="", help="Optional path to save relationship graph JSON")
    ap.add_argument("--manifest-in", default="", help="Load chunks from an existing manifest JSON instead of regenerating from PDF")
    ap.add_argument("--relationships-in", default="", help="Use an existing relationships JSON file (requires --manifest-in)")
    args = ap.parse_args()

    config = AppConfig.from_env()
    collection_name = _require_env("WEAVIATE_COLLECTION")
    _assert_safe_collection_name(collection_name)
    embedding_model = os.getenv("WEAVIATE_EMBEDDING_MODEL") or os.getenv("RAG_WEAVIATE_EMBEDDING_MODEL") or "Snowflake/snowflake-arctic-embed-l-v2.0"

    print("SAFETY: this script uses Weaviate experimental collection only; it does not touch chroma_db_production.")
    print(f"PDF: {config.pdf_path}")
    print(f"Chunking: {config.chunk_strategy} size={config.chunk_size} overlap={config.chunk_overlap}")
    print(f"Target collection: {collection_name}")
    if args.limit and args.limit > 0:
        print("WARNING: --limit is debug-only and invalidates canonical 15-question comparison.")

    if args.manifest_in:
        chunks, audit = load_chunks_from_manifest(args.manifest_in)
        doc = None
        print(f"MANIFEST INPUT: {args.manifest_in}")
        print(f"MANIFEST CHUNKS: {len(chunks)}")
        if args.relationships_in:
            print(f"RELATIONSHIPS INPUT: {args.relationships_in}")
    else:
        doc, chunks, audit = build_chunks(config)
    if args.limit and args.limit > 0:
        chunks = chunks[: args.limit]
        print(f"DEBUG LIMIT: ingesting only {len(chunks)} chunks")

    client = connect()
    try:
        collection = ensure_collection(
            client,
            collection_name,
            embedding_model,
            recreate=args.recreate,
            confirm_delete_collection=args.confirm_delete_collection,
            allow_existing=args.allow_existing,
        )
        stats = ingest(collection, chunks, batch_size=args.batch_size)
        # best-effort count
        count = _get_collection_count(collection)
        rel_path = args.relationships_out.strip() or str(ROOT / "data" / f"{collection_name}_relationships.json")
        if args.relationships_in:
            import shutil
            src = Path(args.relationships_in)
            dst = Path(rel_path)
            if src.resolve() != dst.resolve():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            graph = json.loads(Path(rel_path).read_text(encoding='utf-8'))
        else:
            graph = build_relationship_graph(chunks)
            save_relationship_graph(graph, rel_path)
        print({
            "status": "ok" if stats.get("failed_objects", 0) == 0 else "partial_failure",
            "chunks_selected": len(chunks),
            "audit_ok": audit.get("ok"),
            "ingest": stats,
            "collection_count": count,
            "relationship_graph": rel_path,
            "unresolved_reference_count": graph.get("unresolved_reference_count"),
            "ambiguous_reference_count": graph.get("ambiguous_reference_count"),
            "edge_count": graph.get("edge_count"),
        })
        if count is not None and stats.get("failed_objects", 0) == 0 and args.limit == 0 and count < len(chunks):
            print("WARNING: collection_count is lower than chunks_selected; verify idempotent upserts/schema compatibility before evaluation.")
    finally:
        try:
            client.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
