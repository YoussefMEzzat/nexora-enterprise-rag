"""Embedding models behind one small interface.

multilingual-e5 handles Arabic and English in the same vector space, so an
Arabic question can find an English paragraph and the other way round. E5
models expect "query: " / "passage: " prefixes; we add them here.
"""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from typing import Protocol

from app.arabic import normalize_for_embedding
from app.config import settings


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # heavy import, load lazily

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        # sentence-transformers >= 5 renamed this method; support both
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()
        self._e5 = "e5" in model_name.lower()

    def _prefix(self, kind: str, texts: list[str]) -> list[str]:
        texts = [normalize_for_embedding(t) for t in texts]
        return [f"{kind}: {t}" for t in texts] if self._e5 else texts

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(self._prefix("passage", texts), normalize_embeddings=True,
                                    batch_size=16, show_progress_bar=len(texts) > 32)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(self._prefix("query", [text]), normalize_embeddings=True)[0].tolist()


class HashEmbedder:
    """Bag-of-words hashing. No model download: only for tests and offline smoke runs."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in normalize_for_embedding(text).lower().split():
            token = token.strip(".,:;!?؟،()«»\"'")
            if not token:
                continue
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    if settings.embedding_provider == "hash":
        return HashEmbedder()
    if settings.embedding_provider == "sentence-transformers":
        return SentenceTransformerEmbedder(settings.embedding_model)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider}")
