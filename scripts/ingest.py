"""Ingest every document in data/raw into Qdrant.

    python scripts/ingest.py            # add / update
    python scripts/ingest.py --reset    # wipe the collection first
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
    parser.add_argument("--dir", type=Path, default=settings.raw_data_dir)
    parser.add_argument("--reset", action="store_true", help="delete the collection before ingesting")
    args = parser.parse_args()

    store = VectorStore()
    if args.reset:
        store.reset()
        print(f"reset collection '{store.collection}'")

    started = time.perf_counter()
    reports = ingest_directory(args.dir, store)
    print(f"\n{'file':40} {'pages':>5} {'chunks':>6}")
    for r in reports:
        print(f"{r.source:40} {r.pages:>5} {r.chunks:>6}")
    total = sum(r.chunks for r in reports)
    print(f"\n{len(reports)} documents, {total} chunks in {time.perf_counter() - started:.1f}s "
          f"(model: {settings.embedding_model if settings.embedding_provider != 'hash' else 'hash'})")


if __name__ == "__main__":
    main()
