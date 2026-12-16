"""Week 4 public-demo protections: per-IP limits, daily caps, client IP behind a proxy, and a demo
index without restricted documents. Offline: fake clock, fake LLM client, in-memory Qdrant."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

os.environ["EMBEDDING_PROVIDER"] = "hash"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import api, demo, llm as llm_mod, rag  # noqa: E402
from app.access import AccessScope  # noqa: E402
from app.auth import UserStore, get_user_store  # noqa: E402
from app.ingest import ingest_directory  # noqa: E402
from app.limits import DemoLimiter, LimitExceeded, client_ip  # noqa: E402
from app.retrieval import CONFIGS, retrieve  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402

DIRS = [ROOT / "data" / "raw", ROOT / "data" / "raw_extended"]


class Clock:
    def __init__(self, t: float = 1_800_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


# --------------------------------------------------------------------------- limiter

def test_off_by_default():
    limiter = DemoLimiter()
    for _ in range(1000):
        limiter.check("1.2.3.4")


def test_per_ip_hourly_limit_is_per_ip_and_rolls_over():
    clock = Clock()
    limiter = DemoLimiter(per_hour=3, clock=clock)
    for _ in range(3):
        limiter.check("a")
    with pytest.raises(LimitExceeded) as e:
        limiter.check("a")
    assert 3500 < e.value.retry_after_s <= 3600
    limiter.check("b")                      # another IP is unaffected
    clock.t += 3601
    limiter.check("a")                      # the window rolled over


def test_burst_limit_per_minute():
    clock = Clock()
    limiter = DemoLimiter(per_minute=2, clock=clock)
    limiter.check("a"), limiter.check("a")
    with pytest.raises(LimitExceeded):
        limiter.check("a")
    clock.t += 61
    limiter.check("a")


def test_daily_cap_is_global_and_resets_at_utc_midnight():
    clock = Clock(1_800_000_000.0 - 1_800_000_000.0 % 86400 + 3600)  # 01:00 UTC
    limiter = DemoLimiter(daily_cap=2, clock=clock)
    limiter.check("a"), limiter.check("b")
    with pytest.raises(LimitExceeded) as e:
        limiter.check("c")
    assert e.value.retry_after_s == 23 * 3600
    clock.t += 23 * 3600
    limiter.check("c")


def test_rejected_questions_are_not_counted():
    clock = Clock()
    limiter = DemoLimiter(per_hour=1, daily_cap=5, clock=clock)
    limiter.check("a")
    for _ in range(10):
        with pytest.raises(LimitExceeded):
            limiter.check("a")
    for ip in "bcde":                        # the daily cap still has 4 left
        limiter.check(ip)


# ------------------------------------------------------------------------- client IP

def test_forwarded_for_is_trusted_only_from_a_trusted_proxy(monkeypatch):
    monkeypatch.delenv("TRUSTED_PROXIES", raising=False)
    assert client_ip("127.0.0.1", "203.0.113.7") == "203.0.113.7"
    assert client_ip("198.51.100.9", "203.0.113.7") == "198.51.100.9"  # a direct caller can't pick an IP
    assert client_ip("127.0.0.1", "6.6.6.6, 203.0.113.7") == "203.0.113.7"  # forged left entries ignored
    assert client_ip("127.0.0.1", None) == "127.0.0.1"


# ------------------------------------------------------------------ LLM daily call cap

def fake_client(calls: list):
    def create(**kwargs):
        calls.append(kwargs)
        return NS(choices=[NS(message=NS(content="ok"))],
                  usage=NS(prompt_tokens=5, completion_tokens=1, total_tokens=6))
    return NS(chat=NS(completions=NS(create=create)))


def test_llm_daily_call_cap_blocks_every_path_and_survives_restarts(monkeypatch, tmp_path):
    calls: list = []
    monkeypatch.setattr(llm_mod, "get_llm_client", lambda: fake_client(calls))
    usage_file = tmp_path / "llm_usage.json"
    clock = Clock()
    monkeypatch.setattr(llm_mod, "_daily_cap", llm_mod.DailyCallCap(2, usage_file, clock=clock))
    llm_mod.chat([{"role": "user", "content": "a"}], model="m")
    llm_mod.chat([{"role": "user", "content": "b"}], model="m")
    with pytest.raises(llm_mod.DailyCallCapReached):
        llm_mod.chat([{"role": "user", "content": "c"}], model="m")
    assert len(calls) == 2
    # a restart reads the same count back
    restarted = llm_mod.DailyCallCap(2, usage_file, clock=clock)
    with pytest.raises(llm_mod.DailyCallCapReached):
        restarted.take()
    clock.t += 86400
    restarted.take()
    assert json.loads(usage_file.read_text())["calls"] == 1


# ------------------------------------------------------------------------- the API

@pytest.fixture(scope="module")
def demo_store():
    """The public demo's index: every document except the restricted ones."""
    s = VectorStore(client=QdrantClient(":memory:"), collection="test_demo")
    for d in DIRS:
        ingest_directory(d, s, exclude_confidentiality={"restricted"})
    return s


@pytest.fixture
def demo_api(demo_store, tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_UPLOADS", "0")
    monkeypatch.setenv("TRUSTED_PROXIES", "testclient")  # TestClient's peer stands in for the UI
    users = UserStore(tmp_path / "users.json")
    demo.seed_demo_users(users, ("employee", "manager"), "s3cret")
    clock = Clock()
    limiter = DemoLimiter(per_hour=2, daily_cap=3, clock=clock)
    monkeypatch.setattr(rag, "chat", lambda messages, **kw: ("NOT_FOUND", {"model": "fake"}))
    monkeypatch.setattr(rag, "get_config", lambda name=None: CONFIGS["B"])
    api.app.dependency_overrides[get_user_store] = lambda: users
    api.app.dependency_overrides[api.get_store] = lambda: demo_store
    api.app.dependency_overrides[api.get_limiter] = lambda: limiter
    yield TestClient(api.app), {r: demo.demo_key(r, "s3cret") for r in ("employee", "manager", "hr", "admin")}
    api.app.dependency_overrides.clear()


def ask(http, key, ip, question="How many annual leave days?"):
    return http.post("/ask", json={"question": question}, headers={"X-API-Key": key, "X-Forwarded-For": ip})


def test_api_returns_429_with_retry_after_per_ip_then_daily(demo_api):
    http, keys = demo_api
    assert ask(http, keys["employee"], "203.0.113.1").status_code == 200
    assert ask(http, keys["employee"], "203.0.113.1").status_code == 200
    r = ask(http, keys["employee"], "203.0.113.1")
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0
    assert ask(http, keys["employee"], "203.0.113.2").status_code == 200   # 3rd question today
    r = ask(http, keys["employee"], "203.0.113.3")
    assert r.status_code == 429 and "daily" in r.json()["detail"]


def test_unauthenticated_requests_do_not_spend_the_budget(demo_api):
    http, keys = demo_api
    for _ in range(10):
        assert ask(http, "nx_wrong", "203.0.113.9").status_code == 401
    assert ask(http, keys["employee"], "203.0.113.9").status_code == 200


def test_long_questions_are_rejected(demo_api):
    http, keys = demo_api
    assert ask(http, keys["employee"], "203.0.113.4", "x" * 1001).status_code == 422


def test_demo_offers_no_hr_or_admin_user_and_no_uploads(demo_api):
    http, keys = demo_api
    assert http.get("/me", headers={"X-API-Key": keys["hr"]}).status_code == 401
    assert http.get("/me", headers={"X-API-Key": keys["admin"]}).status_code == 401
    r = http.post("/documents", headers={"X-API-Key": keys["manager"]},
                  files={"file": ("x.txt", b"hello")})
    assert r.status_code == 403


def test_restricted_documents_are_not_in_the_demo_index(demo_store):
    restricted = {src for d in DIRS for src, meta in json.loads((d / "manifest.json").read_text(encoding="utf-8")).items()
                  if meta["confidentiality"] == "restricted"}
    assert restricted, "the corpus should have restricted documents to exclude"
    indexed = {d["source"] for d in demo_store.list_documents()}
    assert not restricted & indexed
    # and no role, not even admin, can retrieve them
    for question in ("Senior AI Engineer (L3) salary band in EGP", "salary bands 2025 L2"):
        hits = retrieve(question, 20, demo_store, CONFIGS["B"], access=AccessScope.for_roles(["admin"])).hits
        assert not {h.payload["source"] for h in hits} & restricted


def test_employee_document_list_has_nothing_restricted_or_hr_only(demo_api):
    http, keys = demo_api
    docs = http.get("/documents", headers={"X-API-Key": keys["employee"]}).json()
    sources = {d["source"] for d in docs}
    assert "salary_bands_2026_en.pdf" not in sources and "travel_expense_policy_en.pdf" not in sources
    assert "hr_policy_en.pdf" in sources
