"""Ingestion pipeline: load -> chunk -> embed -> store."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.chunking import chunk_document
from app.config import settings
from app.embeddings import get_embedder
from app.loaders import LoadedDocument, load_directory, load_document, load_manifest
from app.vectorstore import VectorStore


@dataclass
class IngestReport:
    source: str
    doc_id: str
    pages: int
    chunks: int


def ingest_document(doc: LoadedDocument, store: VectorStore | None = None) -> IngestReport:
    store = store or VectorStore()
    embedder = get_embedder()
    chunks = chunk_document(doc, settings.chunk_size, settings.chunk_overlap)
    vectors = embedder.embed_documents([c.text for c in chunks])
    store.ensure_collection(embedder.dim)
    store.delete_document(doc.doc_id)  # re-ingest = replace, never duplicate
    store.upsert(chunks, vectors)
    return IngestReport(source=doc.source, doc_id=doc.doc_id, pages=len(doc.pages), chunks=len(chunks))


def ingest_file(path: Path, metadata: dict | None = None, store: VectorStore | None = None) -> IngestReport:
    if metadata is None:
        metadata = load_manifest(path.parent).get(path.name)
    return ingest_document(load_document(path, metadata), store)


def ingest_directory(directory: Path | None = None, store: VectorStore | None = None,
                     exclude_confidentiality: set[str] | frozenset[str] = frozenset()) -> list[IngestReport]:
    """exclude_confidentiality: documents at these levels (e.g. {"restricted"}) are not indexed at
    all. A public demo uses it, so restricted text isn't in the index for any role to reach."""
    directory = directory or settings.raw_data_dir
    store = store or VectorStore()
    return [ingest_document(doc, store) for doc in load_directory(directory)
            if doc.metadata.get("confidentiality") not in exclude_confidentiality]
