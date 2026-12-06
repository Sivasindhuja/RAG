#!/usr/bin/env python
"""Export a reproducible corpus manifest from the active Weaviate collection.

Read-only: connects to the configured Weaviate Cloud collection, fetches its
objects, and writes a local manifest. It never creates, deletes, or modifies a
Weaviate collection. Secrets are read from environment variables and never
written to the manifest.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.benchmark.corpus import (  # noqa: E402
    export_weaviate_chunk_manifest,
    verify_manifest,
    write_manifest,
)
from src.rag_app.config import AppConfig  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default=None, help="Defaults to WEAVIATE_COLLECTION")
    parser.add_argument(
        "--output",
        default="evaluation/results/weaviate_corpus_manifest.json",
    )
    parser.add_argument(
        "--omit-text",
        action="store_true",
        help="Omit chunk text (nDCG/evidence relevance reconstruction may then be unavailable)",
    )
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass

    cfg = AppConfig.from_env()
    url = (cfg.weaviate_url or "").strip()
    api_key = (cfg.weaviate_api_key or "").strip()
    collection_name = (args.collection or cfg.weaviate_collection or "").strip()
    missing = [name for name, value in (
        ("WEAVIATE_URL", url),
        ("WEAVIATE_API_KEY", api_key),
        ("WEAVIATE_COLLECTION", collection_name),
    ) if not value]
    if missing:
        print(json.dumps({"ok": False, "error": "missing_required_configuration", "missing": missing}, indent=2))
        return 2

    try:
        import weaviate
        from weaviate.classes.init import Auth, AdditionalConfig, Timeout
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": "weaviate_client_unavailable", "detail": str(exc)}, indent=2))
        return 2

    client = None
    try:
        timeout = Timeout(
            init=float(cfg.weaviate_init_timeout_s),
            query=float(cfg.weaviate_query_timeout_s),
            insert=30.0,
        )
        client = weaviate.connect_to_weaviate_cloud(
            cluster_url=url,
            auth_credentials=Auth.api_key(api_key),
            additional_config=AdditionalConfig(timeout=timeout),
        )
        if not client.collections.exists(collection_name):
            print(json.dumps({"ok": False, "error": "collection_not_found", "collection": collection_name}, indent=2))
            return 1
        manifest = export_weaviate_chunk_manifest(
            client,
            collection_name,
            chunking_config={
                "strategy": cfg.chunk_strategy,
                "chunk_size": cfg.chunk_size,
                "chunk_overlap": cfg.chunk_overlap,
            },
            embedding_model=cfg.weaviate_embedding_model,
            include_text=not args.omit_text,
        )
        errors = verify_manifest(manifest)
        if errors:
            print(json.dumps({"ok": False, "errors": errors}, indent=2))
            return 1
        output = write_manifest(manifest, args.output)
        print(json.dumps({
            "ok": True,
            "backend": manifest.backend,
            "collection": manifest.collection_name,
            "chunk_count": manifest.chunk_count,
            "snapshot_id": manifest.corpus_snapshot_id,
            "manifest_sha256": manifest.manifest_sha256,
            "manifest_path": str(output.as_posix()),
            "text_included": not args.omit_text,
        }, indent=2))
        return 0
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": type(exc).__name__, "detail": str(exc)}, indent=2))
        return 1
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
