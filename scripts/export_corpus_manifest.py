#!/usr/bin/env python
"""Export a reproducible manifest from the configured local Chroma collection.

This is read-only with respect to the database. The manifest is a separate file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.benchmark.corpus import export_chroma_chunk_manifest, verify_manifest, write_manifest  # noqa: E402
from src.rag_app.config import AppConfig  # noqa: E402


def main() -> int:
    cfg = AppConfig.from_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persist-dir", default=str(cfg.persist_dir))
    parser.add_argument("--collection", default=cfg.collection_name)
    parser.add_argument("--output", default="evaluation/results/chroma_corpus_manifest.json")
    parser.add_argument("--include-text", action="store_true", help="Include chunk text for independently reproducible text hashes")
    args = parser.parse_args()

    manifest = export_chroma_chunk_manifest(
        args.persist_dir,
        args.collection,
        chunking_config={
            "strategy": cfg.chunk_strategy,
            "chunk_size": cfg.chunk_size,
            "chunk_overlap": cfg.chunk_overlap,
        },
        embedding_model=cfg.embedding_model,
        include_text=args.include_text,
    )
    errors = verify_manifest(manifest)
    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        return 1
    output = write_manifest(manifest, args.output)
    print(json.dumps({
        "ok": True,
        "manifest_path": str(output.as_posix()),
        "backend": manifest.backend,
        "collection": manifest.collection_name,
        "chunk_count": manifest.chunk_count,
        "snapshot_id": manifest.corpus_snapshot_id,
        "manifest_sha256": manifest.manifest_sha256,
        "embedding_model_provenance": "configured_not_verified_from_chroma_metadata",
        "chunking_config_provenance": "configured_not_verified_from_chroma_metadata",
        "text_inclusion": manifest.text_inclusion,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
