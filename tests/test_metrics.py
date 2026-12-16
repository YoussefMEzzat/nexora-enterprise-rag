"""Eval metrics, judge parsing, and the LLM cache / backoff (fake client, no key needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import llm  # noqa: E402
from app.evaluation import (  # noqa: E402
    all_targets_at_k, hit_at_k, not_found_scores, parse_verdict, percentile, reciprocal_rank, relevant_flags,
)


# ------------------------------------------------------------------------- metrics

def test_hit_and_mrr():
    flags = [False, False, True, False, True]
    assert hit_at_k(flags, 1) == 0.0 and hit_at_k(flags, 3) == 1.0 and hit_at_k(flags, 5) == 1.0
    assert reciprocal_rank(flags) == pytest.approx(1 / 3)
    assert reciprocal_rank([False] * 5) == 0.0


def test_relevance_matches_page_for_pdf_and_section_for_docx():
    retrieved = [
        {"source": "hr_policy_en.pdf", "page": 1, "section": None},
        {"source": "hr_policy_en.pdf", "page": 2, "section": None},
        {"source": "incentives_policy_ar.docx", "page": None, "section": "ثانياً: حافز ترشيح الموظفين"},
    ]
    assert relevant_flags(retrieved, [("hr_policy_en.pdf", 2)]) == [False, True, False]
    assert relevant_flags(retrieved, [("incentives_policy_ar.docx", "ثانياً: حافز ترشيح الموظفين")]) == [False, False, True]
    targets = [("hr_policy_en.pdf", 1), ("incentives_policy_ar.docx", "ثانياً: حافز ترشيح الموظفين")]
    assert all_targets_at_k(retrieved, targets, 3) == 1.0
    assert all_targets_at_k(retrieved, targets, 2) == 0.0


def test_percentile_matches_numpy_linear():
    values = [100, 200, 300, 400, 1000]
    assert percentile(values, 50) == 300
    assert percentile(values, 95) == pytest.approx(880)  # numpy.percentile(values, 95)
    assert percentile([], 50) is None


def test_not_found_precision_recall():
    #            q1     q2     q3     q4
    predicted = [True, True, False, False]   # system said NOT_FOUND
    truth = [True, False, True, False]       # question is unanswerable
    s = not_found_scores(predicted, truth)
    assert s["precision"] == 0.5 and s["recall"] == 0.5
    assert not_found_scores([False, False], [True, False])["precision"] is None


def test_parse_verdict_is_strict():
    assert parse_verdict('```json\n{"verdict": "Correct", "reason": "ok"}\n```')["verdict"] == "correct"
    assert parse_verdict('{"verdict": "partial", "reason": "missing part"}')["verdict"] == "partial"
    assert parse_verdict("I think it is right")["verdict"] == "incorrect"
    assert parse_verdict('{"verdict": "mostly correct"}')["verdict"] == "incorrect"


# --------------------------------------------------------------- LLM cache / backoff

class _FakeCompletions:
    def __init__(self, failures: list[Exception]):
        self.calls, self.failures = 0, failures

    def create(self, **kwargs):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        from types import SimpleNamespace as NS
        return NS(choices=[NS(message=NS(content=f"echo {kwargs['messages'][-1]['content']}"))],
                  usage=NS(prompt_tokens=10, completion_tokens=5, total_tokens=40))


def _fake_client(monkeypatch, failures=()):
    from types import SimpleNamespace as NS
    completions = _FakeCompletions(list(failures))
    monkeypatch.setattr(llm, "get_llm_client", lambda: NS(chat=NS(completions=completions)))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    return completions


def _rate_limit(message: str):
    import httpx
    import openai
    response = httpx.Response(429, request=httpx.Request("POST", "http://x"))
    return openai.RateLimitError(message, response=response, body=None)


def test_cache_replays_without_calling_the_api(monkeypatch, tmp_path):
    completions = _fake_client(monkeypatch)
    monkeypatch.setattr(llm, "_cache", llm.LLMCache(tmp_path / "c.jsonl"))
    msgs = [{"role": "user", "content": "hi"}]
    text1, usage1 = llm.chat(msgs, model="m")
    text2, usage2 = llm.chat(msgs, model="m")
    assert completions.calls == 1 and text1 == text2 and usage2["cached"] and not usage1["cached"]
    assert usage1["reasoning_tokens"] == 25  # hidden thinking tokens = total - prompt - completion
    llm.chat(msgs, model="m", reasoning_effort="medium")  # different request -> new call
    assert completions.calls == 2
    assert len(llm.LLMCache(tmp_path / "c.jsonl")) == 2  # persisted across instances
    monkeypatch.setattr(llm, "_cache", None)


def test_backoff_retries_rate_limits_then_succeeds(monkeypatch):
    completions = _fake_client(monkeypatch, [_rate_limit("Resource exhausted (per minute)")] * 2)
    text, _ = llm.chat([{"role": "user", "content": "x"}], model="m")
    assert text == "echo x" and completions.calls == 3


def test_daily_quota_stops_immediately(monkeypatch):
    completions = _fake_client(monkeypatch, [_rate_limit("Quota exceeded: GenerateRequestsPerDayPerProjectPerModel")])
    with pytest.raises(llm.DailyQuotaExceeded):
        llm.chat([{"role": "user", "content": "x"}], model="m")
    assert completions.calls == 1


def test_daily_quota_detected_from_gemini_list_body(monkeypatch):
    """Gemini wraps the error in a JSON list, so the SDK message is only "Error code: 429";
    the per-day quota must still be read from the raw body (it cost retries on 2026-12-16)."""
    import httpx
    import openai
    body = ('[{"error": {"code": 429, "message": "Quota exceeded for metric: generate_content_free_tier_requests, '
            'limit: 20", "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}]')
    response = httpx.Response(429, request=httpx.Request("POST", "http://x"), text=body)
    completions = _fake_client(monkeypatch, [openai.RateLimitError("Error code: 429", response=response, body=None)])
    with pytest.raises(llm.DailyQuotaExceeded):
        llm.chat([{"role": "user", "content": "x"}], model="m")
    assert completions.calls == 1


# ------------------------------------------------------------- per-minute pacing

class _FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.now += s


def test_rate_budget_waits_for_tokens_not_only_requests():
    clock = _FakeClock()
    b = llm.RateBudget(rpm=30, tpm=10_000, headroom=1.0, clock=clock, sleep=clock.sleep)
    for _ in range(4):  # 4 x 2,500 tokens fill the minute; the request limit (30) is far away
        b.acquire(2_500)
    assert clock.now == 0
    b.acquire(2_500)  # the 5th must wait until the first leaves the 60 s window
    assert clock.now == pytest.approx(60)


def test_rate_budget_settles_on_real_usage():
    clock = _FakeClock()
    b = llm.RateBudget(tpm=10_000, headroom=1.0, clock=clock, sleep=clock.sleep)
    entry = b.acquire(9_000)  # over-estimated ...
    b.settle(entry, 1_000)    # ... the real call used 1,000 tokens
    b.acquire(8_000)
    assert clock.now == 0     # so the next one fits at once


def test_rate_budget_requests_per_minute_and_headroom():
    clock = _FakeClock()
    b = llm.RateBudget(rpm=10, headroom=0.9, clock=clock, sleep=clock.sleep)  # 9 effective
    for _ in range(9):
        b.acquire(1)
    assert clock.now == 0
    b.acquire(1)
    assert clock.now == pytest.approx(60)


def test_rate_budget_admits_oversized_request_into_empty_window():
    clock = _FakeClock()
    b = llm.RateBudget(tpm=1_000, headroom=1.0, clock=clock, sleep=clock.sleep)
    b.acquire(5_000)  # bigger than the limit: must not block forever
    assert clock.now == 0


def test_estimate_tokens_is_calibrated_by_usage(monkeypatch):
    monkeypatch.setattr(llm, "_chars_per_token", 3.0)
    msgs = [{"role": "user", "content": "x" * 3000}]
    first = llm.estimate_tokens(msgs)
    llm._learn_ratio(msgs, prompt_tokens=1500)  # this text is denser than assumed (2 chars/token)
    assert llm.estimate_tokens(msgs) > first


def test_strip_thoughts():
    raw = "<thought>* Maybe NOT_FOUND? check [3]\n* 9:40 + 2:35</thought>12:15 [1]"
    assert llm.strip_thoughts(raw) == "12:15 [1]"
    assert llm.strip_thoughts("<thought>cut off mid-thought") == ""
    assert llm.strip_thoughts("plain answer [2]") == "plain answer [2]"


def test_chat_returns_answer_without_thoughts(monkeypatch):
    class Msg:
        content = "<thought>verdict: incorrect?</thought>VERDICT: correct"

    class Resp:
        choices = [type("C", (), {"message": Msg()})()]
        usage = type("U", (), {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 40})()

    monkeypatch.setattr(llm, "_create", lambda **kw: (Resp(), 5))
    text, usage = llm.chat([{"role": "user", "content": "x"}], model="m")
    assert text == "VERDICT: correct" and usage["reasoning_tokens"] == 27
