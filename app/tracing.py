"""Optional Langfuse tracing: one trace per question, with spans for retrieve, rerank, each LLM
call (as a generation, with tokens) and the agent's nodes, including verify.

Off unless LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set: then every function here is a
no-op, and the `langfuse` package isn't even imported.

Spans are only recorded *inside* a question trace (opened by the API's /ask). Offline tools that
call retrieve() or chat() directly, such as the eval runner, never create stray traces.

LANGFUSE_CAPTURE_CONTENT=0 keeps prompts, passages and answers out of Langfuse (only names,
scores, sources, tokens and timings are sent). Prompts contain document text the user was allowed
to read, so turn it off if your Langfuse project shouldn't hold company documents.
"""
from __future__ import annotations

import contextvars
import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator

log = logging.getLogger(__name__)

_client: Any = None          # a langfuse.Langfuse, created lazily (or injected by tests)
_configured = False
_active: contextvars.ContextVar[bool] = contextvars.ContextVar("nexora_trace_active", default=False)


def enabled() -> bool:
    if _client is not None:
        return True
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def capture_content() -> bool:
    return os.getenv("LANGFUSE_CAPTURE_CONTENT", "1") != "0"


def configure(client: Any = None) -> None:
    """Use this Langfuse client (tests pass one with an in-memory exporter); None resets."""
    global _client, _configured
    _client, _configured = client, client is not None


def get_client():
    global _client, _configured
    if not _configured:
        _configured = True
        if enabled():
            from langfuse import Langfuse  # reads LANGFUSE_* from the environment
            _client = Langfuse()
    return _client


def flush() -> None:
    if _client is not None:
        _client.flush()


class _Noop:
    id = None
    trace_id = None

    def update(self, **_: Any) -> "_Noop":
        return self


NOOP = _Noop()


def content(value: Any) -> Any:
    return value if capture_content() else None


@contextmanager
def question_trace(question: str, *, user: str, roles: tuple[str, ...] | list[str], mode: str) -> Iterator[Any]:
    """Root span of one question. user_id = username; roles and mode become tags and metadata,
    so Langfuse can filter and aggregate cost or latency by role."""
    client = get_client()
    if client is None:
        yield NOOP
        return
    from langfuse import propagate_attributes

    roles = list(roles)
    token = _active.set(True)
    try:
        with client.start_as_current_observation(name=f"ask.{mode}", as_type="chain",
                                                 input=content({"question": question})) as root:
            with propagate_attributes(user_id=user, trace_name=f"ask.{mode}",
                                      tags=[f"role:{r}" for r in roles] + [f"mode:{mode}"],
                                      metadata={"roles": ",".join(roles), "mode": mode}):
                yield root
    finally:
        _active.reset(token)


@contextmanager
def span(name: str, *, as_type: str = "span", input: Any = None, metadata: dict | None = None) -> Iterator[Any]:
    """A child span; a no-op outside a question trace. Exceptions are recorded, then re-raised."""
    client = get_client() if _active.get() else None
    if client is None:
        yield NOOP
        return
    with client.start_as_current_observation(name=name, as_type=as_type, input=content(input),
                                             metadata=metadata) as obs:
        try:
            yield obs
        except Exception as e:
            obs.update(level="ERROR", status_message=f"{type(e).__name__}: {e}"[:500])
            raise


@contextmanager
def generation(name: str, *, model: str, messages: list[dict], parameters: dict | None = None) -> Iterator[Any]:
    """One LLM call. Update it with record_generation() once the response is back."""
    client = get_client() if _active.get() else None
    if client is None:
        yield NOOP
        return
    params = {k: v for k, v in (parameters or {}).items() if v is not None}
    with client.start_as_current_observation(name=name, as_type="generation", model=model,
                                             input=content(messages), model_parameters=params) as gen:
        try:
            yield gen
        except Exception as e:
            gen.update(level="ERROR", status_message=f"{type(e).__name__}: {e}"[:500])
            raise


def record_generation(gen: Any, text: str, usage: dict) -> None:
    """Tokens in Langfuse's usage_details keys: input / output, plus hidden reasoning tokens."""
    details = {"input": usage.get("prompt_tokens"), "output": usage.get("completion_tokens"),
               "reasoning": usage.get("reasoning_tokens")}
    gen.update(output=content(text), usage_details={k: int(v) for k, v in details.items() if v},
               metadata={"cached": bool(usage.get("cached")), "provider_latency_ms": usage.get("latency_ms")})


def hits_summary(hits) -> list[dict]:
    """What a retrieval span reports: where each hit came from and its score, never its text.
    DOCX section headings are document text too, so they're only sent with content capture on."""
    out = []
    for h in hits:
        row = {"source": h.payload.get("source"), "page": h.payload.get("page"), "score": round(float(h.score), 4)}
        if capture_content() and h.payload.get("section"):
            row["section"] = h.payload["section"]
        out.append(row)
    return out


def current_trace_id() -> str | None:
    client = get_client() if _active.get() else None
    return client.get_current_trace_id() if client is not None else None
