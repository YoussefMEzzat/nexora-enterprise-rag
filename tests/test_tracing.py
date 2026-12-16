"""Week 4 tracing. The real Langfuse client runs with an in-memory OpenTelemetry exporter, so the
spans it would send are checked offline: nothing leaves the machine and no LLM is called."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["EMBEDDING_PROVIDER"] = "hash"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import agent, api, llm as llm_mod, rag, retrieval, tracing  # noqa: E402
from app.access import UNRESTRICTED  # noqa: E402
from app.auth import UserStore, get_user_store  # noqa: E402
from app.ingest import ingest_directory  # noqa: E402
from app.retrieval import CONFIGS  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402

USAGE = {"model": "fake", "prompt_tokens": 900, "completion_tokens": 20, "reasoning_tokens": 0,
         "total_tokens": 920, "latency_ms": 7}


def fake_chat(messages, **kwargs):
    system = messages[0]["content"]
    if "Return ONLY a JSON object: {\"sub_questions\"" in system:  # agent analyze
        return '{"sub_questions": ["How many annual leave days?"], "intent": "current"}', USAGE
    return "You get 21 working days [1].", USAGE


@pytest.fixture(scope="module")
def store():
    s = VectorStore(client=QdrantClient(":memory:"), collection="test_tracing")
    ingest_directory(ROOT / "data" / "raw", s)
    return s


@pytest.fixture(scope="module")
def langfuse_client():
    # Langfuse keeps one tracer provider per public key, so the client (and its exporter) is
    # created once per module and the exporter is cleared between tests.
    from langfuse import Langfuse
    exp = InMemorySpanExporter()
    return Langfuse(public_key="pk-lf-test", secret_key="sk-lf-test", base_url="http://127.0.0.1:9",
                    span_exporter=exp, flush_at=1), exp


@pytest.fixture
def exporter(langfuse_client):
    client, exp = langfuse_client
    exp.clear()
    tracing.configure(client)
    yield exp
    tracing.configure(None)


@pytest.fixture
def http(store, tmp_path, monkeypatch):
    users = UserStore(tmp_path / "users.json")
    key = users.add("sara", ["hr"])
    # The real chat() runs (so its generation span is exercised); only the network client is fake
    monkeypatch.setattr(llm_mod, "_chat", lambda request, messages, *a: fake_chat(messages))
    monkeypatch.setattr(llm_mod, "get_llm_client", lambda: pytest.fail("real LLM called"))
    monkeypatch.setattr(retrieval, "rerank", lambda queries, hits, top_k=None: hits[:top_k or len(hits)])
    monkeypatch.setattr(rag, "get_config", lambda name=None: CONFIGS["F"])
    monkeypatch.setattr(rag, "chat", llm_mod.chat)
    api.app.dependency_overrides[get_user_store] = lambda: users
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield TestClient(api.app), key
    api.app.dependency_overrides.clear()


def spans(exporter):
    tracing.flush()
    return {s.name: s for s in exporter.get_finished_spans()}


def attrs(span) -> dict:
    return dict(span.attributes or {})


def test_off_without_keys(monkeypatch, store):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    tracing.configure(None)
    assert not tracing.enabled()
    with tracing.question_trace("q", user="u", roles=["hr"], mode="rag") as t:
        assert t is tracing.NOOP
        with tracing.span("retrieve") as s:
            assert s is tracing.NOOP
    assert "langfuse" not in sys.modules or tracing._client is None


def test_rag_question_is_one_trace_with_retrieve_rerank_and_generation(exporter, http):
    client, key = http
    resp = client.post("/ask", json={"question": "How many annual leave days?"}, headers={"X-API-Key": key}).json()
    assert resp["found"] and resp["trace_id"]
    s = spans(exporter)
    assert {"ask.rag", "retrieve", "rerank", "answer"} <= set(s)
    assert len({sp.context.trace_id for sp in s.values()}) == 1           # one trace per question
    root = s["ask.rag"]
    for name in ("retrieve", "answer"):
        assert s[name].parent.span_id == root.context.span_id
    assert s["rerank"].parent.span_id == s["retrieve"].context.span_id
    gen = attrs(s["answer"])
    flat = " ".join(f"{k}={v}" for k, v in gen.items())
    assert "generation" in flat and "900" in flat      # type and input tokens
    root_attrs = " ".join(f"{k}={v}" for k, v in attrs(root).items())
    assert "sara" in root_attrs and "role:hr" in root_attrs and "latency_ms" in root_attrs


def test_agent_trace_has_each_node_each_llm_call_and_verify(exporter, http):
    client, key = http
    resp = client.post("/ask", json={"question": "How many annual leave days?", "mode": "agent"},
                       headers={"X-API-Key": key}).json()
    assert resp["found"], resp
    tracing.flush()
    names = [sp.name for sp in exporter.get_finished_spans()]
    for expected in ("ask.agent", "agent.analyze", "analyze", "agent.retrieve", "retrieve", "rerank",
                     "agent.generate", "generate", "agent.verify"):
        assert expected in names, (expected, names)
    assert len({sp.context.trace_id for sp in exporter.get_finished_spans()}) == 1


def test_content_capture_can_be_turned_off(exporter, http, monkeypatch):
    monkeypatch.setenv("LANGFUSE_CAPTURE_CONTENT", "0")
    client, key = http
    client.post("/ask", json={"question": "How many annual leave days?"}, headers={"X-API-Key": key})
    dump = " ".join(str(v) for sp in exporter.get_finished_spans() for v in attrs(sp).values())
    assert "annual leave" not in dump.lower() and "21 working days" not in dump
    assert "hr_policy_en.pdf" in dump  # sources and scores are still traced


def test_no_spans_outside_a_question_trace(exporter, store, monkeypatch):
    """The eval runner calls retrieve() directly: it must not create stray traces."""
    monkeypatch.setattr(retrieval, "rerank", lambda queries, hits, top_k=None: hits[:top_k or len(hits)])
    retrieval.retrieve("annual leave", 5, store, CONFIGS["F"], access=UNRESTRICTED)
    assert spans(exporter) == {}


def test_agent_passes_the_purpose_as_trace_name(store, monkeypatch):
    monkeypatch.setattr(retrieval, "rerank", lambda queries, hits, top_k=None: hits[:top_k or len(hits)])
    seen = []

    def llm(messages, **kwargs):
        seen.append(kwargs.get("trace_name"))
        return fake_chat(messages)
    agent.run_agent("How many annual leave days?", access=UNRESTRICTED, store=store, llm=llm)
    assert seen[0] == "analyze" and "generate" in seen
