"""Ingest every document in data/raw (or other folders) into Qdrant.

    python scripts/ingest.py            # add / update
    python scripts/ingest.py --reset    # wipe the collection first
    # the larger Week 2 benchmark corpus, in its own collection:
    python scripts/ingest.py --reset --collection nexora_docs_large --dir data/raw data/raw_extended
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# Windows consoles default to cp1252 when output is redirected; Arabic file names would crash print()
sys.stdout.reconfigure(encoding="utf-8")

from app.config import settings  # noqa: E402
from app.ingest import ingest_directory  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, nargs="+", default=[settings.raw_data_dir])
    parser.add_argument("--collection", default=None, help=f"default: {settings.collection}")
    parser.add_argument("--reset", action="store_true", help="delete the collection before ingesting")
    parser.add_argument("--if-empty", action="store_true",
                        help="do nothing if the collection already has chunks (container start-up)")
    parser.add_argument("--exclude-confidentiality", nargs="*", default=[], metavar="LEVEL",
                        help="skip documents at these confidentiality levels, e.g. restricted (public demo)")
    args = parser.parse_args()

    store = VectorStore(collection=args.collection)
    if args.if_empty and store.count() > 0:
        print(f"collection '{store.collection}' already has {store.count()} chunks: skipping ingestion")
        return
    if args.reset:
        store.reset()
        print(f"reset collection '{store.collection}'")

    started = time.perf_counter()
    excluded = set(args.exclude_confidentiality)
    if excluded:
        print(f"not indexing documents with confidentiality: {', '.join(sorted(excluded))}")
    reports = [r for d in args.dir for r in ingest_directory(d, store, excluded)]
    print(f"\n{'file':40} {'pages':>5} {'chunks':>6}")
    for r in reports:
        print(f"{r.source:40} {r.pages:>5} {r.chunks:>6}")
    total = sum(r.chunks for r in reports)
    print(f"\n{len(reports)} documents, {total} chunks in {time.perf_counter() - started:.1f}s "
          f"(model: {settings.embedding_model if settings.embedding_provider != 'hash' else 'hash'})")


if __name__ == "__main__":
    main()
