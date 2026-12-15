"""BM25, Reciprocal Rank Fusion and hybrid retrieval (offline: hash embedder, in-memory Qdrant)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["EMBEDDING_PROVIDER"] = "hash"

import pytest  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw"

from app.ingest import ingest_directory  # noqa: E402
from app.retrieval import BM25, CONFIGS, reciprocal_rank_fusion, retrieve, tokenize  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402


# --------------------------------------------------------------------------- BM25

def test_tokenize_normalizes_arabic_like_the_embedder():
    # alef / taa marbuta variants and the "ال" / "وال" prefixes all reduce to the same token
    assert tokenize("الإجازة") == tokenize("اجازه") == tokenize("والاجازة") == ["اجازه"]
    assert tokenize("٢١ يوماً") == ["21", "يوما"]
    assert tokenize("What is the L3 band?") == ["l3", "band"]  # stopwords dropped, codes kept


def test_bm25_ranks_exact_terms_and_rewards_rare_terms():
    corpus = [tokenize(t) for t in [
        "Senior AI Engineer (L3): 70,000 - 100,000 EGP",
        "AI Engineer (L2): 40,000 - 60,000 EGP",
        "Annual leave is 21 working days",
    ]]
    bm25 = BM25(corpus)
    top = bm25.top_k(tokenize("L3 salary"), 3)
    assert top[0][0] == 0
    assert all(i != 2 for i, _ in top)  # no shared term -> not returned at all
    # a rare term outweighs a common one
    assert bm25.idf["l3"] > bm25.idf["engineer"]


def test_bm25_length_normalization():
    bm25 = BM25([["leave"], ["leave"] + ["filler"] * 50])
    short, long_ = bm25.scores(["leave"])
    assert short > long_ > 0


# ---------------------------------------------------------------------------- RRF

def test_rrf_rewards_agreement_and_uses_ranks_only():
    dense = ["a", "b", "c"]
    bm25 = ["c", "a", "d"]
    fused = reciprocal_rank_fusion([dense, bm25], k=60)
    ids = [d for d, _ in fused]
    assert ids[0] == "a"                       # ranks 1 + 2 beats 3 + 1
    assert set(ids) == {"a", "b", "c", "d"}    # union of both lists
    assert dict(fused)["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert ids.index("c") < ids.index("b")     # found by both > found by one


def test_rrf_is_deterministic_on_ties():
    assert [d for d, _ in reciprocal_rank_fusion([["x", "y"], ["y", "x"]])] == ["x", "y"]


# ---------------------------------------------------------------- hybrid retrieval

@pytest.fixture(scope="module")
def store():
    s = VectorStore(client=QdrantClient(":memory:"), collection="test_week2")
    ingest_directory(RAW, s)
    return s


def test_hybrid_retrieval_returns_top_k_unique_chunks(store):
    result = retrieve("Senior AI Engineer L3 salary", top_k=5, store=store, config=CONFIGS["B"])
    ids = [h.id for h in result.hits]
    assert len(ids) == 5 and len(set(ids)) == 5
    assert result.hits[0].payload["source"] == "salary_bands_2026_en.pdf"


def test_dense_config_keeps_week1_behaviour(store):
    from app import rag
    assert [h.id for h in rag.retrieve("annual leave", 3, store)] == \
           [h.id for h in retrieve("annual leave", 3, store, CONFIGS["A"]).hits]
