"""One client for any OpenAI-compatible chat API.

Examples (.env):
  OpenAI : LLM_MODEL=gpt-4o-mini            (no base URL)
  Groq   : LLM_BASE_URL=https://api.groq.com/openai/v1
  Gemini : LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
  Ollama : LLM_BASE_URL=http://localhost:11434/v1   LLM_API_KEY=ollama

Three things make free tiers usable for evaluation, all in this one module so every
call (answering, query rewriting, judging) gets them:
  * pacing      - at most one request every LLM_MIN_INTERVAL_S seconds
  * backoff     - exponential backoff with jitter on 429 / 5xx, honouring Retry-After;
                  a *daily* quota error stops at once instead of retrying for hours
  * cache       - optional on-disk cache keyed by the exact request, so re-running an
                  eval re-spends no quota (the original latency and tokens are replayed)
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from functools import lru_cache
from pathlib import Path

import openai
from openai import OpenAI

from app.config import settings


class DailyQuotaExceeded(RuntimeError):
    """The provider's per-day quota is used up: retrying today will not help."""


@lru_cache(maxsize=1)
def get_llm_client() -> OpenAI:
    if not settings.llm_api_key:
        raise RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    # Retries are handled in chat() below (longer waits than the SDK's ~8 s cap, which is
    # too short for per-minute quotas), so the SDK's own retry loop is switched off.
    return OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url, max_retries=0,
                  timeout=settings.llm_timeout_s)


# ---------------------------------------------------------------------------- cache

class LLMCache:
    """Append-only JSON-lines file: one line per distinct request."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._data: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._data[row["key"]] = row["value"]

    @staticmethod
    def key(**request) -> str:
        blob = json.dumps(request, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    def put(self, key: str, value: dict) -> None:
        self._data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        return len(self._data)


_cache: LLMCache | None = None
_min_interval_s: float = settings.llm_min_interval_s
_last_call = 0.0
_lock = threading.Lock()


def configure(cache_path: Path | None = None, min_interval_s: float | None = None) -> None:
    """Turn on the response cache and / or request pacing (used by scripts/evaluate.py)."""
    global _cache, _min_interval_s
    if cache_path is not None:
        _cache = LLMCache(cache_path)
    if min_interval_s is not None:
        _min_interval_s = min_interval_s


# -------------------------------------------------------------------------- retries

_DAILY_QUOTA = re.compile(r"per.?day|PerDay|daily", re.IGNORECASE)


def _error_text(error: Exception) -> str:
    """The SDK message plus the raw body. Gemini's OpenAI-compatible endpoint wraps its error in
    a JSON list, which the SDK cannot parse, so str(error) is only "Error code: 429" and the
    "requests per day" detail is only in the body."""
    response = getattr(error, "response", None)
    try:
        body = response.text if response is not None else ""
    except Exception:  # noqa: BLE001 - a streamed or closed body
        body = ""
    return f"{error} {body}"


def _retry_delay(attempt: int, error: Exception) -> float:
    """Retry-After if the server sent one, else 2, 4, 8 ... s (cap 60) plus jitter."""
    response = getattr(error, "response", None)
    retry_after = response.headers.get("retry-after") if response is not None else None
    if retry_after:
        try:
            return min(float(retry_after), 120.0)
        except ValueError:
            pass
    return min(2.0 * 2 ** attempt, 60.0) + random.uniform(0, 1)


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError)):
        return True
    return isinstance(error, openai.APIStatusError) and error.status_code >= 500


def _pace() -> None:
    global _last_call
    with _lock:
        wait = _min_interval_s - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()


def _create(**kwargs):
    """Returns (response, elapsed_ms). elapsed counts request time and backoff waits (a real
    user would feel those) but not our own pacing sleep (an artefact of the eval)."""
    elapsed = 0.0
    for attempt in range(settings.llm_max_retries + 1):
        _pace()
        started = time.perf_counter()
        try:
            response = get_llm_client().chat.completions.create(**kwargs)
            return response, int((elapsed + time.perf_counter() - started) * 1000)
        except Exception as error:  # noqa: BLE001 - classified below
            elapsed += time.perf_counter() - started
            if isinstance(error, openai.RateLimitError) and _DAILY_QUOTA.search(_error_text(error)):
                raise DailyQuotaExceeded(_error_text(error)[:500]) from error
            if not _is_retryable(error) or attempt == settings.llm_max_retries:
                raise
            delay = _retry_delay(attempt, error)
            time.sleep(delay)
            elapsed += delay
    raise AssertionError("unreachable")


# ----------------------------------------------------------------------------- chat

def chat(messages: list[dict], temperature: float | None = None,
         reasoning_effort: str | None = None, model: str | None = None) -> tuple[str, dict]:
    """Send one chat request; returns (text, usage).

    reasoning_effort is only sent when given: non-reasoning models (e.g. Llama on Groq)
    reject the parameter, so leaving it out keeps every provider working.
    usage carries tokens (incl. hidden reasoning tokens), latency_ms and cached.
    """
    model = model or settings.llm_model
    temperature = settings.llm_temperature if temperature is None else temperature
    request = {"model": model, "base_url": settings.llm_base_url, "messages": messages,
               "temperature": temperature, "reasoning_effort": reasoning_effort}

    key = LLMCache.key(**request) if _cache is not None else None
    if key and (hit := _cache.get(key)):
        return hit["text"], {**hit["usage"], "cached": True}

    extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    response, latency_ms = _create(model=model, messages=messages, temperature=temperature, **extra)

    usage = response.usage
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    total = getattr(usage, "total_tokens", None)
    # "Thinking" models (e.g. Gemini) bill hidden reasoning tokens that appear only in
    # total_tokens; record them, or cost and latency per answer look impossibly low.
    reasoning = total - prompt - completion if None not in (prompt, completion, total) else None
    text = response.choices[0].message.content or ""
    info = {
        "model": model,
        "reasoning_effort": reasoning_effort,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "total_tokens": total,
        "latency_ms": latency_ms,
    }
    if key:
        _cache.put(key, {"text": text, "usage": info})
    return text, {**info, "cached": False}
