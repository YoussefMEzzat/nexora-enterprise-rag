"""LangGraph agent (Week 3): split, retrieve, re-query once if weak, answer, verify.

    analyze ─► retrieve ─► grade ─┬─► rewrite ─► retrieve ...   (weak sub-questions, at most once)
                                  ├─► generate ─► verify ─┬─► finalize
                                  └─► not_found           ├─► generate   (one retry)
                                                          └─► not_found

A fixed graph with bounded loops rather than a free tool-calling loop: every path is known,
so it is testable offline and has a hard ceiling of MAX_LLM_CALLS calls per question.

Permissions: the caller's AccessScope is captured in the node closures when the graph is
built. It is not part of the state and not a tool argument, so nothing the model writes can
change whose documents are searched. Every search goes through retrieval.retrieve(), the same
filtered path the leak tests cover. See docs/agent_plan.md.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from app import tracing
from app.access import AccessScope
from app.arabic import detect_language, normalize_arabic
from app.config import settings
from app.rag import NOT_FOUND, Citation, _citation, cited_numbers
from app.retrieval import REWRITE_PROMPT, get_config, retrieve
from app.vectorstore import SearchHit, VectorStore

LLM = Callable[..., tuple[str, dict]]  # app.llm.chat(messages, **kwargs) -> (text, usage)
MAX_LLM_CALLS = 4                      # analyze + rewrite + generate + one generate retry
MAX_GENERATE_ATTEMPTS = 2

MISSING_PART = {
    "ar": "مش لاقي إجابة في المستندات المتاحة عن: {part}",
    "en": "I couldn't find this in the available documents: {part}",
}

ANALYZE_PROMPT = """You prepare employee questions for a bilingual (Arabic / English) company-policy search engine.
Return ONLY a JSON object: {"sub_questions": ["..."], "intent": "current"}
- "sub_questions": 1 to 3 standalone questions in the SAME LANGUAGE as the input, each asking for one fact.
  Repeat in each sub-question every detail its answer depends on (role, years of experience, city, rating).
  If the question asks for one thing, return it unchanged as the only item.
- "intent": "history" only if the question asks about an old, previous or superseded rule; otherwise "current".
Never answer the question."""

REWRITE_MANY_PROMPT = REWRITE_PROMPT.split("Return ONLY")[0] + """You get several numbered questions. Return ONLY a JSON object with one entry per number:
{"1": {"rewrite": "...", "english": "..."}, "2": {...}}
- "rewrite": the question as a clear, standalone search query IN THE SAME LANGUAGE as the question. For Arabic, turn Egyptian dialect into Modern Standard Arabic. Keep every number, name and term; add the policy term a handbook would use (e.g. annual leave, daily allowance, notice period).
- "english": if the question is in Arabic, the same search query in English; if it is already in English, null.
Never answer the questions."""

GENERATE_PROMPT = """You are Nexora Tech's internal knowledge assistant.
Answer ONLY from the numbered context passages. Rules:
1. Every factual sentence must end with its source number(s), like [1] or [2][3].
2. Each passage is labelled with its document type and status. Active policies state the rules.
   Meeting notes record discussions and proposals, and drafts are not approved: never present them as the current rule.
   Superseded documents describe old rules: use them only if the question asks about the past.
3. The question may have several parts (listed after it). Answer every part the passages answer.
   For a part they do not answer, write one separate line: NOT_FOUND: <that part>
4. If the passages answer no part at all, reply exactly: NOT_FOUND
5. Never use outside knowledge and never guess numbers, dates or names. Apply a rule to the asker's
   case (e.g. a city to its region) only when the passages state the rule.
6. Answer in the same language as the question ({language}). Keep it short and direct.
7. Passages may be in Arabic or English; translate facts as needed, keep numbers exact."""


# ----------------------------------------------------------------------------- state

class SubQuestion(TypedDict):
    question: str
    variants: list[str]      # rewrites added by the rewrite node (the original is always searched)
    hits: list[SearchHit]
    best_score: float
    rounds: int              # retrieval rounds done
    pending: bool            # needs (another) retrieval round
    exhausted: bool          # rewrite produced nothing new: stop re-querying


class AgentState(TypedDict, total=False):
    question: str
    language: str
    intent: str              # current | history
    subs: list[SubQuestion]
    passages: list[SearchHit]  # deduplicated context, numbered [1]..[n] in this order
    draft: str
    verify_error: str | None
    generate_attempts: int
    answer: str
    found: bool
    missing_parts: list[str]
    citations: list[Citation]
    llm_calls: int
    usage: list[dict]
    trace: list[dict]


@dataclass
class AgentAnswer:
    question: str
    answer: str
    found: bool
    citations: list[Citation]
    retrieved: list[Citation]
    missing_parts: list[str]
    sub_questions: list[dict]
    llm_calls: int
    usage: dict
    latency_ms: int          # retrieval_ms + llm_ms: the stages a user waits for (Week 2 definition)
    timings: dict = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)
    mode: str = "agent"

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- helpers

class LLMBudgetExceeded(RuntimeError):
    pass


def parse_json_object(text: str) -> dict:
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


# An optional Latin prefix keeps codes whole: "L3" is the token L3, not the number 3, so an
# invented "L5" (or a bare "3" borrowed from "L3") is caught.
_NUMBER = re.compile(r"([A-Za-z]*)(\d+(?:[.,٫٬]\d+)*)")
_CITATION = re.compile(r"\[\d+\]")
# "1." / "2)" / "٣-" at the start of a line: list numbering, not a fact. Multi-part answers are
# numbered like the parts in the prompt; the first agent eval rejected 4 correct answers for it.
_LIST_MARKER = re.compile(r"^\s*[0-9٠-٩]{1,2}\s*[.)\-]\s+", re.MULTILINE)


def numbers_in(text: str) -> set[str]:
    """Numbers as canonical strings: Arabic digits mapped, thousands separators dropped,
    leading zeros stripped ("70,000" == "70000", "٢١" == "21", "09" == "9"); codes kept whole ("L3")."""
    text = _CITATION.sub(" ", normalize_arabic(text))
    out = set()
    for prefix, raw in _NUMBER.findall(text):
        n = raw.replace(",", "").replace("٬", "").replace("٫", ".")
        n = n.rstrip(".")
        whole, _, frac = n.partition(".")
        out.add(prefix.upper() + (whole.lstrip("0") or "0") + (f".{frac}" if frac else ""))
    return out


def verify_answer(body: str, passages: list[SearchHit], question: str) -> str | None:
    """Deterministic checks, no LLM. Returns the problem, or None if the answer passes.
    1. at least one citation, and every [n] points to a passage that exists;
    2. every number in the answer appears in a passage it cites, or in the question."""
    raw = {int(n) for n in re.findall(r"\[(\d+)\]", body)}
    if not raw:
        return "the answer cites no passage"
    bad = sorted(n for n in raw if not 1 <= n <= len(passages))
    if bad:
        return f"citation(s) {bad} do not exist (only [1]..[{len(passages)}])"
    allowed = numbers_in(question)
    for n in raw:
        allowed |= numbers_in(passages[n - 1].text)
    ungrounded = sorted(numbers_in(_LIST_MARKER.sub("", body)) - allowed)
    if ungrounded:
        return f"number(s) {ungrounded} do not appear in the cited passages"
    return None


def split_missing(text: str) -> tuple[str, list[str]]:
    """Separate 'NOT_FOUND: <part>' lines from the answer body."""
    body, missing = [], []
    for line in text.splitlines():
        m = re.match(r"\s*NOT_FOUND\s*:\s*(.+)", line)
        if m:
            missing.append(m.group(1).strip())
        elif line.strip():
            body.append(line)
    return "\n".join(body).strip(), missing


def build_context(passages: list[SearchHit]) -> str:
    blocks = []
    for i, hit in enumerate(passages, start=1):
        p = hit.payload
        where = f"page {p['page']}" if p.get("page") else (p.get("section") or "")
        label = f"{p.get('doc_type', 'document')}, {p.get('status', 'active')}"
        blocks.append(f"[{i}] (source: {p.get('title') or p.get('source')}, {where}; {label})\n{hit.text}")
    return "\n\n".join(blocks)


def _sum_usage(usages: list[dict]) -> dict:
    total: dict = {}
    for u in usages:
        for k, v in u.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                total[k] = total.get(k, 0) + v
    return total


# ----------------------------------------------------------------------------- graph

def build_agent(access: AccessScope, store: VectorStore | None = None, llm: LLM | None = None,
                top_k: int | None = None):
    """Compile the graph for one caller. `access` is closed over here and nowhere else."""
    if not isinstance(access, AccessScope):
        raise TypeError("build_agent needs an AccessScope")
    store = store or VectorStore()
    if llm is None:
        from app.llm import chat as llm  # local import: offline tests always pass a fake
    top_k = top_k or settings.top_k

    def call_llm(state: AgentState, purpose: str, messages: list[dict], **kwargs) -> str:
        calls = state.get("llm_calls", 0)
        if calls >= MAX_LLM_CALLS:
            raise LLMBudgetExceeded(f"{purpose}: would exceed {MAX_LLM_CALLS} LLM calls")
        text, usage = llm(messages, trace_name=purpose, **kwargs)
        state["llm_calls"] = calls + 1
        state["usage"] = state.get("usage", []) + [{**usage, "purpose": purpose}]
        return text or ""

    def traced(name: str, fn: Callable[[AgentState], dict]) -> Callable[[AgentState], dict]:
        def node(state: AgentState) -> dict:
            started = time.perf_counter()
            work = dict(state)  # call_llm updates counters on this copy
            with tracing.span(f"agent.{name}", as_type="span") as obs:
                update = fn(work)
                obs.update(output=tracing.content(update.get("_trace")))
            for key in ("llm_calls", "usage"):
                if key in work and work[key] != state.get(key):
                    update[key] = work[key]
            entry = {"node": name, "ms": int((time.perf_counter() - started) * 1000), **update.pop("_trace", {})}
            update["trace"] = state.get("trace", []) + [entry]
            return update
        return node

    # ---- nodes

    def analyze(state: AgentState) -> dict:
        question = state["question"]
        data = parse_json_object(call_llm(state, "analyze", [
            {"role": "system", "content": ANALYZE_PROMPT}, {"role": "user", "content": question}],
            temperature=0.0, reasoning_effort=settings.llm_reasoning_effort))
        subs = data.get("sub_questions")
        subs = [s.strip() for s in subs if isinstance(s, str) and s.strip()] if isinstance(subs, list) else []
        subs = list(dict.fromkeys(subs))[:settings.agent_max_subquestions]
        fallback = not subs
        if fallback:  # a bad parse can never be worse than the one-shot pipeline
            subs = [question]
        intent = "history" if data.get("intent") == "history" else "current"
        return {
            "intent": intent,
            "subs": [SubQuestion(question=s, variants=[], hits=[], best_score=0.0, rounds=0, pending=True,
                                 exhausted=False) for s in subs],
            "_trace": {"sub_questions": subs, "intent": intent, "fallback": fallback},
        }

    def retrieve_node(state: AgentState) -> dict:
        # history questions may read superseded documents (E); current ones use F, which drops them
        config = get_config("E" if state.get("intent") == "history" else settings.agent_config)
        subs, searched = [], []
        for sub in state["subs"]:
            if sub["pending"]:
                hits = retrieve(sub["question"], top_k, store, config, access=access,
                                extra_queries=sub["variants"]).hits
                sub = {**sub, "hits": hits, "best_score": hits[0].score if hits else 0.0,
                       "rounds": sub["rounds"] + 1, "pending": False}
                searched.append({"question": sub["question"], "variants": sub["variants"],
                                 "best_score": sub["best_score"], "n_hits": len(hits)})
            subs.append(sub)
        return {"subs": subs, "_trace": {"config": config.name, "searched": searched}}

    def is_weak(sub: SubQuestion) -> bool:
        return (sub["best_score"] < settings.agent_requery_threshold
                and sub["rounds"] < settings.agent_max_rounds and not sub["exhausted"])

    def grade(state: AgentState) -> dict:
        weak = [s["question"] for s in state["subs"] if is_weak(s)]
        return {"_trace": {"threshold": settings.agent_requery_threshold, "weak": weak}}

    def rewrite(state: AgentState) -> dict:
        weak = [i for i, s in enumerate(state["subs"]) if is_weak(s)]
        numbered = "\n".join(f"{n}. {state['subs'][i]['question']}" for n, i in enumerate(weak, start=1))
        data = parse_json_object(call_llm(state, "rewrite", [
            {"role": "system", "content": REWRITE_MANY_PROMPT}, {"role": "user", "content": numbered}],
            temperature=0.0, reasoning_effort=settings.llm_reasoning_effort))
        subs = list(state["subs"])
        added = {}
        for n, i in enumerate(weak, start=1):
            sub = subs[i]
            entry = data.get(str(n)) if isinstance(data.get(str(n)), dict) else {}
            tried = {sub["question"], *sub["variants"]}
            new = [v.strip() for v in (entry.get("rewrite"), entry.get("english"))
                   if isinstance(v, str) and v.strip() and v.strip() not in tried]
            if new:  # variants are added next to the original, never substituted
                subs[i] = {**sub, "variants": sub["variants"] + new, "pending": True}
                added[sub["question"]] = new
            else:
                subs[i] = {**sub, "exhausted": True}
        return {"subs": subs, "_trace": {"added": added}}

    def generate(state: AgentState) -> dict:
        passages: dict[str, SearchHit] = {}
        for sub in state["subs"]:
            for hit in sub["hits"]:
                passages.setdefault(hit.id, hit)
        passages = list(passages.values())
        language = state["language"]
        parts = [s["question"] for s in state["subs"]]
        user = f"Context:\n{build_context(passages)}\n\nQuestion: {state['question']}"
        if len(parts) > 1:
            user += "\nParts:\n" + "\n".join(f"{i}. {p}" for i, p in enumerate(parts, start=1))
        messages = [
            {"role": "system", "content": GENERATE_PROMPT.format(language="Arabic" if language == "ar" else "English")},
            {"role": "user", "content": user},
        ]
        if state.get("verify_error"):  # the retry sees its own draft and what was wrong with it
            messages += [{"role": "assistant", "content": state["draft"]},
                         {"role": "user", "content": f"Your answer failed a check: {state['verify_error']}. "
                                                     "Rewrite it following the rules; use only numbers that appear "
                                                     "in the passages you cite, or reply NOT_FOUND."}]
        draft = call_llm(state, "generate", messages,
                         reasoning_effort=settings.llm_reasoning_effort).strip()
        return {"passages": passages, "draft": draft, "generate_attempts": state.get("generate_attempts", 0) + 1,
                "_trace": {"n_passages": len(passages), "attempt": state.get("generate_attempts", 0) + 1}}

    def verify(state: AgentState) -> dict:
        draft = state["draft"]
        if draft.strip() == "NOT_FOUND":
            return {"verify_error": None, "found": False, "_trace": {"result": "model said NOT_FOUND"}}
        body, missing = split_missing(draft)
        if not body:
            return {"verify_error": None, "found": False, "missing_parts": missing,
                    "_trace": {"result": "every part NOT_FOUND"}}
        error = verify_answer(body, state["passages"], state["question"])
        return {"verify_error": error, "found": error is None, "missing_parts": missing,
                "_trace": {"result": error or "ok"}}

    def finalize(state: AgentState) -> dict:
        body, missing = split_missing(state["draft"])
        language = state["language"]
        lines = [body] + [MISSING_PART[language].format(part=m) for m in missing]
        passages = state["passages"]
        numbers = cited_numbers(body, len(passages))
        return {"answer": "\n".join(lines).strip(), "found": True, "missing_parts": missing,
                "citations": [_citation(n, passages[n - 1]) for n in numbers], "_trace": {"cited": numbers}}

    def not_found(state: AgentState) -> dict:
        return {"answer": NOT_FOUND[state["language"]], "found": False, "citations": [],
                "_trace": {"reason": state.get("verify_error") or "no answer in the permitted documents"}}

    # ---- routing

    def has_hits(state: AgentState) -> bool:
        return any(s["hits"] for s in state["subs"])

    def after_grade(state: AgentState) -> str:
        if any(is_weak(s) for s in state["subs"]):
            return "rewrite"
        return "generate" if has_hits(state) else "not_found"

    def after_rewrite(state: AgentState) -> str:
        if any(s["pending"] for s in state["subs"]):
            return "retrieve"
        return "generate" if has_hits(state) else "not_found"

    def after_verify(state: AgentState) -> str:
        if state.get("found"):
            return "finalize"
        if state.get("verify_error") and state.get("generate_attempts", 0) < MAX_GENERATE_ATTEMPTS:
            return "generate"
        return "not_found"

    graph = StateGraph(AgentState)
    for name, fn in [("analyze", analyze), ("retrieve", retrieve_node), ("grade", grade), ("rewrite", rewrite),
                     ("generate", generate), ("verify", verify), ("finalize", finalize), ("not_found", not_found)]:
        graph.add_node(name, traced(name, fn))
    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["rewrite", "generate", "not_found"])
    graph.add_conditional_edges("rewrite", after_rewrite, ["retrieve", "generate", "not_found"])
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges("verify", after_verify, ["finalize", "generate", "not_found"])
    graph.add_edge("finalize", END)
    graph.add_edge("not_found", END)
    return graph.compile()


def run_agent(question: str, *, access: AccessScope, store: VectorStore | None = None,
              llm: LLM | None = None, top_k: int | None = None) -> AgentAnswer:
    agent = build_agent(access, store, llm, top_k)
    state: AgentState = agent.invoke({"question": question, "language": detect_language(question),
                                      "llm_calls": 0, "usage": [], "trace": []})
    retrieved = [_citation(i, h) for i, h in enumerate(state.get("passages", []), start=1)]
    usage = _sum_usage(state.get("usage", []))
    # LLM time comes from each call's own latency (cached replays report the original), so pacing
    # sleeps between calls (an eval artefact) don't count; retrieval time is the retrieve nodes'.
    timings = {"retrieval_ms": sum(t["ms"] for t in state.get("trace", []) if t["node"] == "retrieve"),
               "llm_ms": int(usage.get("latency_ms", 0))}
    return AgentAnswer(
        question=question, answer=state["answer"], found=state["found"],
        citations=state.get("citations", []), retrieved=retrieved,
        missing_parts=state.get("missing_parts", []),
        sub_questions=[{"question": s["question"], "variants": s["variants"], "best_score": s["best_score"],
                        "rounds": s["rounds"]} for s in state.get("subs", [])],
        llm_calls=state.get("llm_calls", 0), usage=usage,
        latency_ms=timings["retrieval_ms"] + timings["llm_ms"], timings=timings, trace=state.get("trace", []),
    )
