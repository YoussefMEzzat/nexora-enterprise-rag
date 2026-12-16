"""Week 4 UI: demo users, formatting helpers, and the Streamlit app driven end to end with
Streamlit's AppTest against the real API in-process (hash embedder, in-memory Qdrant, fake LLM).
No network and no LLM key needed."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["EMBEDDING_PROVIDER"] = "hash"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import api, demo, llm as llm_mod, rag, ui_client  # noqa: E402
from app.auth import ROLES, UserStore, get_user_store  # noqa: E402
from app.ingest import ingest_directory  # noqa: E402
from app.retrieval import CONFIGS  # noqa: E402
from app.ui_format import citation_label, is_rtl, text_html, usage_caption  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402

SECRET = "test-secret"


# ------------------------------------------------------------------------ demo users

def test_demo_keys_are_deterministic_and_distinct():
    assert demo.demo_key("hr", SECRET) == demo.demo_key("hr", SECRET)
    assert demo.demo_key("hr", SECRET) != demo.demo_key("employee", SECRET)
    assert demo.demo_key("hr", SECRET) != demo.demo_key("hr", "other-secret")
    with pytest.raises(ValueError):
        demo.demo_key("hr", "")
    with pytest.raises(ValueError):
        demo.demo_key("root", SECRET)


def test_seeding_removes_demo_users_for_roles_no_longer_offered(tmp_path):
    users = UserStore(tmp_path / "users.json")
    real_key = users.add("sara", ["hr"])
    demo.seed_demo_users(users, ROLES, SECRET)
    assert users.authenticate(demo.demo_key("admin", SECRET)).roles == ("admin",)

    demo.seed_demo_users(users, ("employee", "manager"), SECRET)
    reloaded = UserStore(tmp_path / "users.json")
    assert reloaded.authenticate(demo.demo_key("admin", SECRET)) is None
    assert reloaded.authenticate(demo.demo_key("hr", SECRET)) is None
    assert reloaded.authenticate(demo.demo_key("employee", SECRET)).username == "demo-employee"
    assert reloaded.authenticate(real_key).username == "sara"  # real users are untouched


# --------------------------------------------------------------------------- format

def test_direction_follows_the_majority_of_letters():
    assert is_rtl("كام يوم إجازة لو عندي 12 سنة خبرة؟")
    assert is_rtl("L3: راتب مهندس الذكاء الاصطناعي الأول")  # starts with Latin, still Arabic
    assert not is_rtl("You get 21 working days [1].")
    assert 'dir="rtl"' in text_html("الإجازة 21 يوم [1]")


def test_answer_html_is_escaped_and_citations_are_marked():
    out = text_html("<script>alert(1)</script> 21 days [1][2]")
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert out.count('class="nx-cite"') == 2


def test_labels_and_caption():
    assert citation_label({"number": 2, "source": "hr_policy_en.pdf", "page": 2}) == "[2] · hr_policy_en.pdf · p. 2"
    assert citation_label({"number": 1, "source": "x.docx", "section": "ثانياً"}).endswith("ثانياً")
    cap = usage_caption({"latency_ms": 2500, "llm_calls": 2, "usage": {"total_tokens": 1400}}, "agent")
    assert cap == "Agent · 2.5 s · 2 LLM calls · 1,400 tokens"


# ------------------------------------------------------------------- the app itself

def fake_llm(messages, **kwargs):
    """Cites passage 1 with a number it contains, so the answer has a real citation."""
    context = messages[-1]["content"]
    if "[1]" not in context:
        return "NOT_FOUND", {"model": "fake", "total_tokens": 10}
    return "Annual leave is 21 working days [1].", {"model": "fake", "total_tokens": 900}


@pytest.fixture(scope="module")
def store():
    s = VectorStore(client=QdrantClient(":memory:"), collection="test_ui")
    ingest_directory(ROOT / "data" / "raw", s)
    return s


@pytest.fixture
def app_test(store, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DEMO_SECRET", SECRET)
    monkeypatch.setenv("DEMO_ROLES", "employee,hr")
    users = UserStore(tmp_path / "users.json")
    demo.seed_demo_users(users)
    monkeypatch.setattr(llm_mod, "get_llm_client", lambda: pytest.fail("real LLM called"))
    monkeypatch.setattr(rag, "chat", fake_llm)
    monkeypatch.setattr(rag, "get_config", lambda name=None: CONFIGS["B"])  # no cross-encoder download
    api.app.dependency_overrides[get_user_store] = lambda: users
    api.app.dependency_overrides[api.get_store] = lambda: store
    http = TestClient(api.app)
    monkeypatch.setattr(ui_client, "make_client",
                        lambda key, client_ip=None: ui_client.ApiClient(key, http=http, client_ip=client_ip))
    at = AppTest.from_file(str(ROOT / "app" / "ui.py"), default_timeout=60)
    yield at
    api.app.dependency_overrides.clear()


def sign_in(at, role):
    at.run()
    at.radio[0].set_value(role)
    at.button[0].click()
    at.run()
    assert not at.exception, at.exception


def sidebar_text(at) -> str:
    return " ".join(e.value for e in at.sidebar.caption)


def test_login_offers_only_the_demo_roles(app_test):
    app_test.run()
    assert list(app_test.radio[0].options) == ["employee", "hr"]


def test_employee_sidebar_lists_only_readable_documents(app_test):
    sign_in(app_test, "employee")
    docs = sidebar_text(app_test)
    assert "hr_policy_en.pdf" in docs and "incentives_policy_ar.docx" in docs
    assert "salary_bands_2026_en.pdf" not in docs and "travel_expense_policy_en.pdf" not in docs


def test_hr_sidebar_includes_salary_bands(app_test):
    sign_in(app_test, "hr")
    assert "salary_bands_2026_en.pdf" in sidebar_text(app_test)


def test_question_shows_answer_citation_and_snippet(app_test):
    sign_in(app_test, "employee")
    app_test.chat_input[0].set_value("How many annual leave days with 3 years of experience?").run()
    assert not app_test.exception, app_test.exception
    page = " ".join(m.value for m in app_test.markdown)
    assert "21 working days" in page
    assert 'class="nx-cite"' in page
    assert 'class="nx-snippet"' in page  # the cited chunk's text, inside the citation popover
    assert any("1 LLM call" in c.value for c in app_test.caption)


def test_bad_api_key_is_rejected(app_test):
    app_test.run()
    app_test.text_input[0].set_value("nx_wrong")
    app_test.button[1].click()
    app_test.run()
    assert any("invalid key" in e.value for e in app_test.error)


def test_example_button_asks_the_question(app_test):
    sign_in(app_test, "employee")
    next(b for b in app_test.button if b.label.startswith("How many annual leave")).click()
    app_test.run()
    assert not app_test.exception, app_test.exception
    assert any("21 working days" in m.value for m in app_test.markdown)
