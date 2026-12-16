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
from collections import deque
from functools import lru_cache
from pathlib import Path

import openai
from openai import OpenAI

from app import tracing
from app.config import settings


class DailyQuotaExceeded(RuntimeError):
    """The provider's per-day quota is used up: retrying today will not help."""


class DailyCallCapReached(RuntimeError):
    """Our own LLM_DAILY_CALL_CAP is reached (public demo protection)."""


class DailyCallCap:
    """Hard cap on real LLM requests per UTC day, across every caller and code path.

    Counted before each request attempt (retries included: the provider counts them too).
    With a `path`, the count survives restarts, so redeploying a demo doesn't reset it.
    Cached replays don't count: they never reach the provider."""

    def __init__(self, cap: int, path: Path | None = None, clock=time.time):
        self.cap, self.path, self.clock = cap, Path(path) if path else None, clock
        self.day, self.calls = "", 0
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.day, self.calls = data["day"], int(data["calls"])
            except (ValueError, KeyError, OSError):
                pass

    def take(self) -> None:
        with self._lock:
            day = time.strftime("%Y-%m-%d", time.gmtime(self.clock()))
            if day != self.day:
                self.day, self.calls = day, 0
            if self.calls >= self.cap:
                raise DailyCallCapReached(f"Daily LLM call cap ({self.cap}) reached; it resets at 00:00 UTC.")
            self.calls += 1
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps({"day": self.day, "calls": self.calls}), encoding="utf-8")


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


class RateBudget:
    """Client-side requests-per-minute and tokens-per-minute limiter (sliding 60 s window).

    Free tiers limit tokens per minute as well as requests (Gemma 4 31B: 30 RPM but only 16K
    TPM), and a ~1.2K-token RAG prompt hits the token limit long before the request limit.
    Before each call we *estimate* its tokens and wait until the window has room; after the
    call the estimate is replaced by the real usage. Limits are scaled by `headroom` because
    our token estimate and the provider's window are both approximate.
    """

    def __init__(self, rpm: int | None = None, tpm: int | None = None, headroom: float = 0.9,
                 window_s: float = 60.0, clock=time.monotonic, sleep=time.sleep):
        self.rpm = int(rpm * headroom) if rpm else None
        self.tpm = int(tpm * headroom) if tpm else None
        self.window_s, self.clock, self.sleep = window_s, clock, sleep
        self.events: deque[list[float]] = deque()  # [timestamp, tokens], oldest first
        self.waited_s = 0.0

    def _trim(self, now: float) -> None:
        while self.events and now - self.events[0][0] >= self.window_s:
            self.events.popleft()

    def acquire(self, estimate: int) -> list[float]:
        """Block until a request of ~estimate tokens fits; returns its window entry."""
        while True:
            now = self.clock()
            self._trim(now)
            used = sum(tokens for _, tokens in self.events)
            rpm_ok = self.rpm is None or len(self.events) < self.rpm
            # an empty window always admits one request, even one larger than the limit
            tpm_ok = self.tpm is None or not self.events or used + estimate <= self.tpm
            if rpm_ok and tpm_ok:
                entry = [now, float(estimate)]
                self.events.append(entry)
                return entry
            wait = max(self.events[0][0] + self.window_s - now, 0.05)
            self.sleep(wait)
            self.waited_s += wait

    @staticmethod
    def settle(entry: list[float], actual_tokens: int | None) -> None:
        if actual_tokens is not None:
            entry[1] = float(actual_tokens)


def estimate_tokens(messages: list[dict]) -> int:
    """Rough prompt size from characters, calibrated by the real prompt_tokens of earlier calls
    (Arabic tokenizes much denser than English, so a fixed ratio would be wrong for one of them)."""
    chars = sum(len(m.get("content") or "") for m in messages)
    return int(chars / _chars_per_token * 1.1) + 8 * len(messages)


_cache: LLMCache | None = None
_min_interval_s: float = settings.llm_min_interval_s
_last_call = 0.0
_lock = threading.Lock()
_budget: RateBudget | None = (RateBudget(settings.llm_rpm_limit, settings.llm_tpm_limit)
                              if settings.llm_rpm_limit or settings.llm_tpm_limit else None)
_chars_per_token = 3.0  # starting guess; learned from usage (exponential moving average)
_daily_cap: DailyCallCap | None = (DailyCallCap(settings.llm_daily_call_cap, settings.llm_usage_file)
                                   if settings.llm_daily_call_cap > 0 else None)


def configure(cache_path: Path | None = None, min_interval_s: float | None = None,
              rpm_limit: int | None = None, tpm_limit: int | None = None) -> None:
    """Turn on the response cache and / or request pacing (used by scripts/evaluate.py).
    rpm_limit / tpm_limit: the provider's per-minute limits; 0 turns that limiter off."""
    global _cache, _min_interval_s, _budget
    if cache_path is not None:
        _cache = LLMCache(cache_path)
    if min_interval_s is not None:
        _min_interval_s = min_interval_s
    if rpm_limit is not None or tpm_limit is not None:
        rpm = settings.llm_rpm_limit if rpm_limit is None else rpm_limit
        tpm = settings.llm_tpm_limit if tpm_limit is None else tpm_limit
        _budget = RateBudget(rpm or None, tpm or None) if (rpm or tpm) else None


def _learn_ratio(messages: list[dict], prompt_tokens: int | None) -> None:
    global _chars_per_token
    chars = sum(len(m.get("content") or "") for m in messages)
    if prompt_tokens and chars:
        _chars_per_token = 0.7 * _chars_per_token + 0.3 * (chars / prompt_tokens)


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
    estimate = estimate_tokens(kwargs["messages"]) + settings.llm_completion_reserve
    for attempt in range(settings.llm_max_retries + 1):
        if _daily_cap is not None:
            _daily_cap.take()
        _pace()
        entry = _budget.acquire(estimate) if _budget is not None else None
        started = time.perf_counter()
        try:
            response = get_llm_client().chat.completions.create(**kwargs)
            usage = getattr(response, "usage", None)
            if entry is not None:
                _budget.settle(entry, getattr(usage, "total_tokens", None))
            _learn_ratio(kwargs["messages"], getattr(usage, "prompt_tokens", None))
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

_THOUGHT = re.compile(r"<thought>.*?(?:</thought>|$)", re.DOTALL | re.IGNORECASE)


def strip_thoughts(text: str) -> str:
    """Remove inline reasoning. Gemma on Google's OpenAI-compatible endpoint always thinks (it
    rejects reasoning_effort) and puts the thoughts in the message text as <thought>...</thought>.
    Left in, they would leak "NOT_FOUND", stray [n] citations and verdict words into the answer
    and the judge. An unclosed <thought> (a truncated response) drops everything after it."""
    return _THOUGHT.sub("", text).strip()


def chat(messages: list[dict], temperature: float | None = None,
         reasoning_effort: str | None = None, model: str | None = None,
         trace_name: str = "llm") -> tuple[str, dict]:
    """Send one chat request; returns (text, usage).

    trace_name names the Langfuse generation (answer, rewrite, analyze ...) when tracing is on.

    reasoning_effort is only sent when given: non-reasoning models (e.g. Llama on Groq)
    reject the parameter, so leaving it out keeps every provider working.
    usage carries tokens (incl. hidden reasoning tokens), latency_ms and cached.
    """
    model = model or settings.llm_model
    temperature = settings.llm_temperature if temperature is None else temperature
    request = {"model": model, "base_url": settings.llm_base_url, "messages": messages,
               "temperature": temperature, "reasoning_effort": reasoning_effort}

    with tracing.generation(trace_name, model=model, messages=messages,
                            parameters={"temperature": temperature, "reasoning_effort": reasoning_effort}) as gen:
        text, info = _chat(request, messages, temperature, reasoning_effort, model)
        tracing.record_generation(gen, text, info)
    return text, info


def _chat(request: dict, messages: list[dict], temperature: float, reasoning_effort: str | None,
          model: str) -> tuple[str, dict]:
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
    text = strip_thoughts(response.choices[0].message.content or "")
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
