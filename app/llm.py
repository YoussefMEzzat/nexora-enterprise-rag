"""One client for any OpenAI-compatible chat API.

Examples (.env):
  OpenAI : LLM_MODEL=gpt-4o-mini            (no base URL)
  Groq   : LLM_BASE_URL=https://api.groq.com/openai/v1
  Gemini : LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
  Ollama : LLM_BASE_URL=http://localhost:11434/v1   LLM_API_KEY=ollama
"""
from __future__ import annotations

from functools import lru_cache

from openai import OpenAI

from app.config import settings


@lru_cache(maxsize=1)
def get_llm_client() -> OpenAI:
    if not settings.llm_api_key:
        raise RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    # Free tiers (Gemini, Groq) return 429 under bursts; the SDK retries with exponential
    # backoff and honours Retry-After, but its default of 2 retries is too few for eval runs.
    return OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url,
                  max_retries=settings.llm_max_retries)


def chat(messages: list[dict], temperature: float | None = None,
         reasoning_effort: str | None = None) -> tuple[str, dict]:
    """Send one chat request.

    reasoning_effort is only sent when given: non-reasoning models (e.g. Llama on Groq)
    reject the parameter, so leaving it out keeps every provider working.
    """
    extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    response = get_llm_client().chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=settings.llm_temperature if temperature is None else temperature,
        **extra,
    )
    usage = response.usage
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    total = getattr(usage, "total_tokens", None)
    # "Thinking" models (e.g. Gemini) bill hidden reasoning tokens that appear only in
    # total_tokens; record them, or cost and latency per answer look impossibly low.
    reasoning = total - prompt - completion if None not in (prompt, completion, total) else None
    return response.choices[0].message.content or "", {
        "model": settings.llm_model,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "total_tokens": total,
    }
