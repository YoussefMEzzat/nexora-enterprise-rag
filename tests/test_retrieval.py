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

from app.access import UNRESTRICTED  # noqa: E402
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
    result = retrieve("Senior AI Engineer L3 salary", top_k=5, store=store, config=CONFIGS["B"], access=UNRESTRICTED)
    ids = [h.id for h in result.hits]
    assert len(ids) == 5 and len(set(ids)) == 5
    assert result.hits[0].payload["source"] == "salary_bands_2026_en.pdf"


def test_dense_config_keeps_week1_behaviour(store):
    from app import rag
    assert [h.id for h in rag.retrieve("annual leave", 3, store, access=UNRESTRICTED)] == \
           [h.id for h in retrieve("annual leave", 3, store, CONFIGS["A"], access=UNRESTRICTED).hits]


# ------------------------------------------------- E: language balance, F: authority

@pytest.fixture(scope="module")
def large_store():
    s = VectorStore(client=QdrantClient(":memory:"), collection="test_large")
    for d in (RAW, ROOT / "data" / "raw_extended"):
        ingest_directory(d, s)
    return s


def _capture_rerank(monkeypatch, scores: dict[str, float] | None = None):
    """Replace the cross-encoder (a model download) with a recorder; optional fixed scores by doc_type."""
    from app import retrieval
    seen: list = []

    def fake(queries, hits, top_k=None):
        seen.extend(hits)
        scored = [retrieval.SearchHit(score=(scores or {}).get(h.payload.get("doc_type"), (scores or {}).get("*", 0.5)), text=h.text,
                                      payload=h.payload, id=h.id) for h in hits]
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k or len(scored)]
    monkeypatch.setattr(retrieval, "rerank", fake)
    return seen


def test_language_balanced_pool_has_both_languages(large_store, monkeypatch):
    seen = _capture_rerank(monkeypatch)
    retrieve("ما مدة إجازة الأمومة؟", 5, large_store, CONFIGS["E"], access=UNRESTRICTED)
    langs = [h.payload["language"] for h in seen]
    assert langs.count("ar") == 10 and langs.count("en") == 10  # an Arabic question still gets 10 English candidates
    assert len({h.id for h in seen}) == 20


def test_authority_config_drops_superseded_documents(large_store, monkeypatch):
    seen = _capture_rerank(monkeypatch)
    retrieve("annual leave days 2024 policy superseded", 5, large_store, CONFIGS["F"], access=UNRESTRICTED)
    assert seen and not any(h.payload.get("status") == "superseded" for h in seen)
    seen.clear()
    retrieve("annual leave days 2024 policy superseded", 5, large_store, CONFIGS["E"], access=UNRESTRICTED)
    assert any(h.payload.get("status") == "superseded" for h in seen)  # E still sees them


def test_authority_boost_only_breaks_near_ties(large_store, monkeypatch):
    from app.config import settings
    # meeting notes slightly above the policy: x1.1 flips the order (0.75 x 1.1 > 0.80) ...
    _capture_rerank(monkeypatch, {"meeting_notes": 0.80, "policy": 0.75})
    hits = retrieve("remote work days per week", 5, large_store, CONFIGS["F"], access=UNRESTRICTED).hits
    assert hits[0].payload["doc_type"] == "policy" and hits[0].payload["status"] == "active"
    # ... but a clearly better match keeps its place
    _capture_rerank(monkeypatch, {"meeting_notes": 0.95, "policy": 0.40})
    hits = retrieve("remote work days per week", 5, large_store, CONFIGS["F"], access=UNRESTRICTED).hits
    assert hits[0].payload["doc_type"] == "meeting_notes"
    assert settings.authority_boost == pytest.approx(0.1)


def test_authority_boost_cannot_lift_policies_when_reranker_is_unsure(large_store, monkeypatch):
    """Regression test for the additive version: all scores near zero must stay in reranker order."""
    _capture_rerank(monkeypatch, {"guide": 0.0003, "*": 0.0001})  # every other doc_type, policies included
    hits = retrieve("الغدا ببلاش أنهي أيام؟", 5, large_store, CONFIGS["F"], access=UNRESTRICTED).hits
    assert hits[0].payload["doc_type"] == "guide"


def test_authority_config_drops_draft_documents(large_store, monkeypatch):
    """Regression (q41, F on the large corpus): the answer quoted the not-approved 2027 travel draft's
    4,500 EGP hotel limit. F must keep drafts out of the pool, like superseded documents."""
    seen = _capture_rerank(monkeypatch)
    for question in ("How many remote days per week can I work, and what is the hotel limit for domestic travel?",
                     "2027 travel policy draft hotel limit per night domestic"):
        seen.clear()
        retrieve(question, 5, large_store, CONFIGS["F"], access=UNRESTRICTED)
        assert seen and not any(h.payload.get("status") in ("draft", "superseded") for h in seen), question
    seen.clear()
    retrieve("2027 travel policy draft hotel limit per night domestic", 5, large_store, CONFIGS["E"], access=UNRESTRICTED)
    assert any(h.payload.get("status") == "draft" for h in seen)  # the draft is retrievable without F's filter
