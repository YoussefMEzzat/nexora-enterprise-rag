"""Retrieval configurations A-D, measured against each other in evals/.

  A  dense          multilingual-e5 cosine top-k (the Week 1 baseline)
  B  hybrid         BM25 + dense, fused with Reciprocal Rank Fusion
  C  hybrid+rerank  B, 20 candidates re-scored by a cross-encoder -> top 5
  D  C+rewrite      C, run for several LLM-written query variants (same-language
                    rewrite + English translation of Arabic questions)
  E  lang-balanced  first stage per language: top 10 Arabic + top 10 English chunks
                    (hybrid, filtered on the language payload), then rerank
  F  E+authority    E without superseded or draft documents (AUTHORITY_EXCLUDED_STATUSES), plus a
                    small relative post-rerank boost (x1.1) for active official policies

Everything that turns text into BM25 tokens goes through the same Arabic
normalization as the embedder, so "إجازة" / "اجازه" / "الإجازة" match.

Every config is permission-aware (Week 3): retrieve() takes a required AccessScope, applied as a
Qdrant filter in dense search and as the same predicate in BM25, before any top-k cut.
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

from qdrant_client import models

from app import tracing
from app.access import AccessScope
from app.arabic import normalize_for_embedding
from app.config import settings
from app.embeddings import get_embedder
from app.vectorstore import SearchHit, VectorStore

# ------------------------------------------------------------------------- tokenizer

_WORD = re.compile(r"\w+")
_ARABIC = re.compile(r"[؀-ۿ]")
# Clitic prefixes, longest first: "و" and, "ب" with, "ك" like, "ف" so, "ل" for + "ال" the.
# Stripped only if a 2+ letter stem remains. A light stemmer, not a morphological analyser.
_AR_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
_STOPWORDS = {
    # English
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "at", "by", "with", "is", "are",
    "be", "do", "does", "can", "i", "my", "me", "we", "our", "you", "your", "what", "how", "when",
    "who", "which", "much", "many", "it", "this", "that", "if", "per",
    # Arabic (already normalized: ة -> ه, ى -> ي, أ/إ/آ -> ا), MSA + Egyptian
    "في", "من", "علي", "الي", "عن", "ما", "ماذا", "هل", "كم", "كام", "متي", "امتي", "اين", "فين",
    "هو", "هي", "انا", "لو", "او", "و", "ده", "دي", "ايه", "اللي", "التي", "الذي", "مع", "بعد",
    "قبل", "كل", "ان", "يا", "بس", "عايز", "ينفع", "لازم",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, normalize Arabic exactly like the embedder, strip clitics, drop stopwords."""
    tokens = []
    for token in _WORD.findall(normalize_for_embedding(text).lower()):
        if _ARABIC.search(token):
            for prefix in _AR_PREFIXES:
                if token.startswith(prefix) and len(token) - len(prefix) >= 2:
                    token = token[len(prefix):]
                    break
        if token not in _STOPWORDS:
            tokens.append(token)
    return tokens


# ------------------------------------------------------------------------------ BM25

class BM25:
    """Okapi BM25 (Robertson / Lucene idf). Small, dependency-free and easy to unit-test."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_freqs = [Counter(doc) for doc in corpus]
        self.doc_lens = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_lens) / len(corpus)) if corpus else 0.0
        df = Counter(term for doc in corpus for term in set(doc))
        n = len(corpus)
        # Lucene's variant of idf is never negative, so very common terms cannot push a score down
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for freqs, dl in zip(self.doc_freqs, self.doc_lens):
            score = 0.0
            for term in query:
                tf = freqs.get(term, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            out.append(score)
        return out

    def top_k(self, query: list[str], k: int) -> list[tuple[int, float]]:
        """(doc index, score) for the k best documents with a non-zero score."""
        ranked = sorted(enumerate(self.scores(query)), key=lambda x: x[1], reverse=True)
        return [(i, s) for i, s in ranked[:k] if s > 0]


class BM25Index:
    """BM25 over every chunk in a collection, rebuilt when the chunk count changes."""

    def __init__(self, chunks: list[SearchHit]):
        self.chunks = chunks
        self.bm25 = BM25([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int, where: Callable[[dict], bool] | None = None) -> list[SearchHit]:
        """Top k by BM25; `where` filters on the payload (same filter as the dense search),
        applied before the cut so a filtered search still returns k hits when it can."""
        scores = self.bm25.scores(tokenize(query))
        ranked = sorted((i for i, s in enumerate(scores) if s > 0 and (where is None or where(self.chunks[i].payload))),
                        key=lambda i: scores[i], reverse=True)[:k]
        return [SearchHit(score=scores[i], text=self.chunks[i].text, payload=self.chunks[i].payload, id=self.chunks[i].id)
                for i in ranked]


_bm25_cache: dict[tuple, BM25Index] = {}


def get_bm25_index(store: VectorStore) -> BM25Index:
    key = (id(store.client), store.collection, store.count())
    if key not in _bm25_cache:
        _bm25_cache.clear()
        _bm25_cache[key] = BM25Index(store.all_chunks())
    return _bm25_cache[key]


# ------------------------------------------------------------------------------- RRF

def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """score(d) = sum over rankings of 1 / (k + rank(d)), rank starting at 1.

    Uses ranks only, so BM25 scores (unbounded) and cosine similarities (0..1) never need
    to be put on one scale. k=60 is the constant from the original RRF paper.
    Ties are broken by first appearance, which keeps the result deterministic.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    order: dict[str, int] = {}
    for doc_id in (d for r in rankings for d in r):
        order.setdefault(doc_id, len(order))
    return sorted(scores.items(), key=lambda x: (-x[1], order[x[0]]))


# --------------------------------------------------------------------------- reranker

@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder  # heavy import, load lazily

    return CrossEncoder(settings.reranker_model, max_length=512)


def rerank(queries: list[str], hits: list[SearchHit], top_k: int | None = None) -> list[SearchHit]:
    """Score every (query, chunk) pair with the cross-encoder; a chunk keeps its best score
    over all query variants. The cross-encoder reads the original (un-normalized) text.
    top_k=None returns every hit, re-ordered."""
    if not hits:
        return []
    pairs = [(q, h.text) for q in queries for h in hits]
    raw = get_reranker().predict(pairs, batch_size=16, show_progress_bar=False)
    best = [max(float(raw[qi * len(hits) + hi]) for qi in range(len(queries))) for hi in range(len(hits))]
    order = sorted(range(len(hits)), key=lambda i: best[i], reverse=True)[:top_k or len(hits)]
    return [SearchHit(score=round(best[i], 4), text=hits[i].text, payload=hits[i].payload, id=hits[i].id)
            for i in order]


# -------------------------------------------------------------------- query rewriting

REWRITE_PROMPT = """You turn employee questions into search queries for a bilingual (Arabic / English) company-policy search engine.
Return ONLY a JSON object: {"rewrite": "...", "english": "..."}
- "rewrite": the question as a clear, standalone search query IN THE SAME LANGUAGE as the question. For Arabic, turn Egyptian dialect into Modern Standard Arabic. Keep every number, name and term; add the policy term a handbook would use (e.g. annual leave, daily allowance, notice period).
- "english": if the question is in Arabic, the same search query in English; if it is already in English, null.
Never answer the question."""


def _parse_json_object(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0)) if match else {}


def rewrite_query(question: str) -> tuple[list[str], dict]:
    """Returns (query variants without the original, usage). Falls back to no variants on any
    parse problem: a failed rewrite must never make retrieval worse than config C."""
    from app.llm import chat  # local import: configs A-C never need an LLM client

    text, usage = chat(
        [{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": question}],
        temperature=0.0, reasoning_effort=settings.llm_reasoning_effort, trace_name="rewrite",
    )
    try:
        data = _parse_json_object(text)
    except json.JSONDecodeError:
        data = {}
    variants = []
    for key in ("rewrite", "english"):
        value = data.get(key)
        if isinstance(value, str) and value.strip() and value.strip() != question.strip():
            variants.append(value.strip())
    return variants, usage


# ---------------------------------------------------------------------------- configs

@dataclass(frozen=True)
class RetrievalConfig:
    name: str
    hybrid: bool = False
    rerank: bool = False
    rewrite: bool = False
    lang_balanced: bool = False  # E: separate top-k per language before reranking
    authority: bool = False      # F: drop superseded/draft docs, boost active policies after reranking


CONFIGS = {
    "A": RetrievalConfig("A"),
    "B": RetrievalConfig("B", hybrid=True),
    "C": RetrievalConfig("C", hybrid=True, rerank=True),
    "D": RetrievalConfig("D", hybrid=True, rerank=True, rewrite=True),
    "E": RetrievalConfig("E", hybrid=True, rerank=True, lang_balanced=True),
    "F": RetrievalConfig("F", hybrid=True, rerank=True, lang_balanced=True, authority=True),
}

LANGUAGES = ("ar", "en")


def _is_excluded_status(payload: dict) -> bool:
    """Superseded and draft documents are not current rules (F). Week 2's F dropped only superseded
    ones, and q41 then quoted the not-approved 2027 travel draft as the hotel limit."""
    return payload.get("status") in settings.authority_excluded_statuses


def _qdrant_filter(language: str | None, exclude_statuses: bool, access: AccessScope) -> models.Filter | None:
    must = [models.FieldCondition(key="language", match=models.MatchValue(value=language))] if language else []
    if (role_condition := access.condition()) is not None:
        must.append(role_condition)
    must_not = ([models.FieldCondition(key="status", match=models.MatchAny(any=list(settings.authority_excluded_statuses)))]
                if exclude_statuses and settings.authority_excluded_statuses else [])
    return models.Filter(must=must, must_not=must_not) if (must or must_not) else None


def _payload_filter(language: str | None, exclude_statuses: bool, access: AccessScope) -> Callable[[dict], bool]:
    """The same rules as _qdrant_filter, for BM25. Built side by side so the two can't drift."""
    def where(p: dict) -> bool:
        return ((language is None or p.get("language") == language)
                and not (exclude_statuses and _is_excluded_status(p))
                and access.allows(p))
    return where


def authority_multiplier(hit: SearchHit) -> float:
    """Relative boost for an active official policy, applied *after* reranking: score x 1.1.

    Relative, not additive: a first version added +0.1, and on questions where the reranker is
    unsure about every chunk (all scores near 0, e.g. q38) that lifted every policy above the
    right answer. Multiplying keeps the boost a tie-breaker between close scores (0.75 x 1.1
    beats 0.80) and leaves both clear wins and near-zero scores in their order."""
    p = hit.payload
    active_policy = p.get("doc_type") == "policy" and p.get("status", "active") == "active"
    return 1.0 + settings.authority_boost if active_policy else 1.0


def get_config(name: str | None = None) -> RetrievalConfig:
    name = (name or settings.retrieval_config).upper()
    if name not in CONFIGS:
        raise ValueError(f"Unknown retrieval config {name!r}; choose one of {sorted(CONFIGS)}")
    return CONFIGS[name]


@dataclass
class RetrievalResult:
    hits: list[SearchHit]
    queries: list[str]                           # original first, then rewrites
    timings: dict = field(default_factory=dict)  # rewrite_ms, search_ms, rerank_ms
    rewrite_usage: dict = field(default_factory=dict)


def warm_up(config: RetrievalConfig, store: VectorStore | None = None) -> None:
    """Load models and build indexes up front: one-time startup cost, not query latency."""
    get_embedder()
    if config.hybrid:
        get_bm25_index(store or VectorStore())
    if config.rerank:
        get_reranker()


def retrieve(question: str, top_k: int | None = None, store: VectorStore | None = None,
             config: RetrievalConfig | str | None = None, *, access: AccessScope,
             extra_queries: list[str] | tuple[str, ...] = ()) -> RetrievalResult:
    """`access` has no default on purpose: every caller states whose permissions apply.
    extra_queries: variants written by the caller (the agent's rewrite node), searched next to
    the question exactly like config D's rewrites; the reranker keeps each chunk's best score."""
    store = store or VectorStore()
    config = config if isinstance(config, RetrievalConfig) else get_config(config)
    top_k = top_k or settings.top_k
    timings: dict = {}

    queries, rewrite_usage = [question], {}
    queries += [q for q in dict.fromkeys(extra_queries) if q and q != question]
    if config.rewrite:
        variants, rewrite_usage = rewrite_query(question)
        queries += variants
        timings["rewrite_ms"] = rewrite_usage.get("latency_ms", 0)

    # Roles go in the metadata (so a trace shows whose filter applied), never chunk text
    scope = "unrestricted" if access.unrestricted else ",".join(sorted(access.roles))
    with tracing.span("retrieve", as_type="retriever", input={"queries": queries},
                      metadata={"config": config.name, "top_k": top_k, "access": scope}) as obs:
        result = _retrieve(queries, top_k, store, config, access, timings)
        obs.update(output=tracing.hits_summary(result), metadata={"timings_ms": dict(timings)})
    return RetrievalResult(hits=result, queries=queries, timings=timings, rewrite_usage=rewrite_usage)


def _retrieve(queries: list[str], top_k: int, store: VectorStore, config: RetrievalConfig,
              access: AccessScope, timings: dict) -> list[SearchHit]:
    started = time.perf_counter()
    # Without fusion or reranking there is nothing to re-order, so A fetches exactly top_k
    depth = settings.candidate_k if (config.hybrid or config.rerank or len(queries) > 1) else top_k
    embedder = get_embedder()
    rankings: list[list[str]] = []
    pool: dict[str, SearchHit] = {}
    exclude = config.authority
    for query in queries:
        vector = embedder.embed_query(query)
        if config.lang_balanced:
            # One fused (dense + BM25) list per language, each cut to per_lang_k. The pool is then
            # their union: a guaranteed share of English chunks for an Arabic question and vice
            # versa, instead of letting the embedder's same-language bias fill every slot.
            for lang in LANGUAGES:
                lists = [store.search(vector, settings.per_lang_k, _qdrant_filter(lang, exclude, access)),
                         get_bm25_index(store).search(query, settings.per_lang_k, _payload_filter(lang, exclude, access))]
                for h in (h for hits in lists for h in hits):
                    pool.setdefault(h.id, h)
                fused = reciprocal_rank_fusion([[h.id for h in hits] for hits in lists], k=settings.rrf_k)
                rankings.append([i for i, _ in fused[:settings.per_lang_k]])
            continue
        lists = [store.search(vector, depth, _qdrant_filter(None, exclude, access))]
        if config.hybrid:
            lists.append(get_bm25_index(store).search(query, depth, _payload_filter(None, exclude, access)))
        for hits in lists:
            rankings.append([h.id for h in hits])
            for h in hits:
                pool.setdefault(h.id, h)

    if config.lang_balanced:  # union of the per-language lists: every one of them reaches the reranker
        seen = dict.fromkeys(i for r in rankings for i in r)
        candidates = [pool[i] for i in seen]
    elif len(rankings) == 1:  # dense only, one query: keep cosine order and scores
        candidates = [pool[i] for i in rankings[0]]
    else:
        fused = reciprocal_rank_fusion(rankings, k=settings.rrf_k)[:depth]
        candidates = [SearchHit(score=round(s, 5), text=pool[i].text, payload=pool[i].payload, id=i) for i, s in fused]
    timings["search_ms"] = int((time.perf_counter() - started) * 1000)
    access.check(candidates, "candidates")  # before the reranker reads a single chunk

    if config.rerank:
        started = time.perf_counter()
        with tracing.span("rerank", metadata={"model": settings.reranker_model, "candidates": len(candidates),
                                              "authority_boost": config.authority}) as obs:
            hits = rerank(queries, candidates, None if config.authority else top_k)
            if config.authority:
                hits = sorted((SearchHit(score=round(h.score * authority_multiplier(h), 4), text=h.text,
                                         payload=h.payload, id=h.id) for h in hits),
                              key=lambda h: h.score, reverse=True)[:top_k]
            obs.update(output=tracing.hits_summary(hits))
        timings["rerank_ms"] = int((time.perf_counter() - started) * 1000)
    else:
        hits = candidates[:top_k]
    access.check(hits, "final hits")
    return hits
