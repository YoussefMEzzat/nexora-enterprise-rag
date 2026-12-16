"""Question answering with citations.

Retrieve top-k chunks, number them [1]..[k], ask the LLM to answer only from
them and to cite the numbers, then map the cited numbers back to file / page
/ section. If nothing relevant is found, say so instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from app.arabic import detect_language
from app.config import settings
from app.llm import chat
from app.retrieval import RetrievalConfig, get_config, warm_up
from app.retrieval import retrieve as retrieve_detailed
from app.vectorstore import SearchHit, VectorStore

NOT_FOUND = {
    "ar": "مش لاقي إجابة للسؤال ده في مستندات الشركة المتاحة.",
    "en": "I couldn't find an answer to this in the available company documents.",
}

SYSTEM_PROMPT = """You are Nexora Tech's internal knowledge assistant.
Answer ONLY from the numbered context passages. Rules:
1. Every factual sentence must end with its source number(s), like [1] or [2][3].
2. If the passages do not contain the answer, reply exactly: NOT_FOUND
3. Never use outside knowledge and never guess numbers, dates or names.
4. Answer in the same language as the question ({language}). Keep it short and direct.
5. Passages may be in Arabic or English; translate facts as needed, keep numbers exact."""


@dataclass
class Citation:
    number: int
    source: str
    title: str | None
    page: int | None
    section: str | None
    score: float
    snippet: str


@dataclass
class Answer:
    question: str
    answer: str
    found: bool
    citations: list[Citation]
    retrieved: list[Citation]
    latency_ms: int
    usage: dict
    # per stage: rewrite_ms, retrieval_ms (search + rerank), llm_ms; latency_ms is their sum
    timings: dict = field(default_factory=dict)
    config: str = "A"
    queries: list[str] = field(default_factory=list)  # original + rewrites (config D)
    rewrite_usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _citation(number: int, hit: SearchHit) -> Citation:
    p = hit.payload
    return Citation(number=number, source=p.get("source"), title=p.get("title"), page=p.get("page"),
                    section=p.get("section"), score=round(hit.score, 4), snippet=hit.text[:300])


def build_context(hits: list[SearchHit]) -> str:
    blocks = []
    for i, hit in enumerate(hits, start=1):
        p = hit.payload
        where = f"page {p['page']}" if p.get("page") else (p.get("section") or "")
        blocks.append(f"[{i}] (source: {p.get('title') or p.get('source')}, {where})\n{hit.text}")
    return "\n\n".join(blocks)


def cited_numbers(answer: str, max_number: int) -> list[int]:
    nums = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return sorted(n for n in nums if 1 <= n <= max_number)


def retrieve(question: str, top_k: int | None = None, store: VectorStore | None = None,
             config: RetrievalConfig | str | None = None) -> list[SearchHit]:
    return retrieve_detailed(question, top_k, store, config).hits


def answer_question(question: str, top_k: int | None = None, store: VectorStore | None = None,
                    config: RetrievalConfig | str | None = None,
                    reasoning_effort: str | None = None) -> Answer:
    """reasoning_effort overrides LLM_REASONING_EFFORT for this call (used by the eval)."""
    config = config if isinstance(config, RetrievalConfig) else get_config(config)
    store = store or VectorStore()
    # Load models and indexes before timing: the one-time load (~9 s embedder, more for
    # the reranker) is a startup cost, not per-question latency, and would distort p50/p95.
    warm_up(config, store)
    language = detect_language(question)
    result = retrieve_detailed(question, top_k, store, config)
    hits = result.hits
    retrieved = [_citation(i, h) for i, h in enumerate(hits, start=1)]
    timings = {
        "rewrite_ms": result.timings.get("rewrite_ms", 0),
        "retrieval_ms": result.timings.get("search_ms", 0) + result.timings.get("rerank_ms", 0),
        "rerank_ms": result.timings.get("rerank_ms", 0),
        "llm_ms": 0,
    }
    common = {"config": config.name, "queries": result.queries, "rewrite_usage": result.rewrite_usage}

    if not hits:
        return Answer(question, NOT_FOUND[language], False, [], [], timings["rewrite_ms"] + timings["retrieval_ms"],
                      {}, timings, **common)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(language="Arabic" if language == "ar" else "English")},
        {"role": "user", "content": f"Context:\n{build_context(hits)}\n\nQuestion: {question}"},
    ]
    effort = reasoning_effort or settings.llm_reasoning_effort
    text, usage = chat(messages, reasoning_effort=effort)
    # LLM time comes from the call itself, so cached replays and request pacing (an eval
    # artefact) do not distort latency; latency is the sum of the stages a user waits for.
    timings["llm_ms"] = usage.get("latency_ms", 0)
    text = text.strip()

    found = "NOT_FOUND" not in text
    if not found:
        text = NOT_FOUND[language]
    numbers = cited_numbers(text, len(hits)) if found else []
    citations = [retrieved[n - 1] for n in numbers]

    return Answer(
        question=question, answer=text, found=found, citations=citations, retrieved=retrieved,
        latency_ms=timings["rewrite_ms"] + timings["retrieval_ms"] + timings["llm_ms"], usage=usage,
        timings=timings, **common,
    )
