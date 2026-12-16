"""Qdrant wrapper: create the collection, upsert chunks, search.

Runs embedded (a local folder, no server) by default; set QDRANT_URL to use
the Docker server instead. Same code either way.
"""
from __future__ import annotations

import atexit
from dataclasses import dataclass
from functools import lru_cache

from qdrant_client import QdrantClient, models

from app.chunking import Chunk
from app.config import settings

# Payload fields we filter on; indexed when running against a Qdrant server
_INDEXED_FIELDS = ["doc_id", "department", "language", "allowed_roles", "confidentiality"]


@dataclass
class SearchHit:
    score: float
    text: str
    payload: dict
    id: str | None = None  # Qdrant point id: the key for fusing rankings from several retrievers


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(settings.qdrant_path))
    atexit.register(client.close)  # release the local folder lock cleanly
    return client


class VectorStore:
    def __init__(self, client: QdrantClient | None = None, collection: str | None = None):
        self.client = client or get_client()
        self.collection = collection or settings.collection

    def ensure_collection(self, dim: int) -> None:
        if self.client.collection_exists(self.collection):
            existing = self.client.get_collection(self.collection).config.params.vectors.size
            if existing != dim:
                raise ValueError(
                    f"Collection '{self.collection}' has vectors of size {existing}, but the embedder "
                    f"produces {dim}. Run `python scripts/ingest.py --reset` after changing the model."
                )
            return
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        if settings.qdrant_url:  # payload indexes are a server feature
            for name in _INDEXED_FIELDS:
                self.client.create_payload_index(self.collection, name, models.PayloadSchemaType.KEYWORD)

    def reset(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)

    def delete_document(self, doc_id: str) -> None:
        if not self.client.collection_exists(self.collection):
            return
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
            ])),
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        points = [
            models.PointStruct(
                id=chunk.id,
                vector=vector,
                payload={
                    **chunk.metadata,
                    "doc_id": chunk.doc_id,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                    "page": chunk.page,
                    "section": chunk.section,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for i in range(0, len(points), 128):
            self.client.upsert(self.collection, points=points[i:i + 128])

    def search(self, vector: list[float], top_k: int, query_filter: models.Filter | None = None) -> list[SearchHit]:
        result = self.client.query_points(
            self.collection, query=vector, limit=top_k, query_filter=query_filter, with_payload=True,
        )
        return [SearchHit(score=p.score, text=p.payload["text"], payload=p.payload, id=str(p.id))
                for p in result.points]

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection, exact=True).count

    def all_chunks(self) -> list[SearchHit]:
        """Every chunk (score 0). Feeds the in-memory BM25 index; fine at this corpus size."""
        if not self.client.collection_exists(self.collection):
            return []
        hits: list[SearchHit] = []
        offset = None
        while True:
            points, offset = self.client.scroll(self.collection, limit=256, offset=offset, with_payload=True)
            hits.extend(SearchHit(score=0.0, text=p.payload["text"], payload=p.payload, id=str(p.id))
                        for p in points)
            if offset is None:
                return sorted(hits, key=lambda h: (h.payload.get("source") or "", h.payload.get("chunk_index", 0)))

    def list_documents(self, allows=None) -> list[dict]:
        """allows: optional payload predicate (AccessScope.allows), so titles of documents the
        caller can't read are not listed either."""
        if not self.client.collection_exists(self.collection):
            return []
        docs: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(self.collection, limit=256, offset=offset, with_payload=True)
            for p in points:
                if allows is not None and not allows(p.payload):
                    continue
                d = docs.setdefault(p.payload["doc_id"], {
                    "doc_id": p.payload["doc_id"], "source": p.payload.get("source"),
                    "title": p.payload.get("title"), "language": p.payload.get("language"),
                    "department": p.payload.get("department"), "chunks": 0,
                })
                d["chunks"] += 1
            if offset is None:
                break
        return sorted(docs.values(), key=lambda d: d["source"] or "")
