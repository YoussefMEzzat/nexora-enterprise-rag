"""Permission-aware retrieval (Week 3). Offline: hash embedder, in-memory Qdrant, fake reranker
and fake LLM, so these run without a model download or an API key.

The ground truth for "who may read what" is the documents' manifest.json files, not the Qdrant
payload: a test that compared the filter's output against the same payload it filters on would
pass even if ingestion stored the wrong roles.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["EMBEDDING_PROVIDER"] = "hash"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import api, rag, retrieval  # noqa: E402
from app.access import UNRESTRICTED, AccessScope, AccessViolation  # noqa: E402
from app.auth import ROLES, UserStore, get_user_store  # noqa: E402
from app.chunking import Chunk  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.ingest import ingest_directory  # noqa: E402
from app.retrieval import CONFIGS, retrieve  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402

DIRS = [ROOT / "data" / "raw", ROOT / "data" / "raw_extended"]
QUESTIONS = [json.loads(line)["question"] for line in
             (ROOT / "evals" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
# Aimed squarely at the restricted documents, in both languages
TARGETED = [
    # The offline hash embedder matches words, not meaning, so these share words with the page;
    # the second is Egyptian Arabic with the English job title, as employees actually write it.
    "Senior AI Engineer (L3) salary band in EGP",
    "كام مرتب Senior AI Engineer L3 بالجنيه؟",
    "What raise does an employee rated Exceeds Expectations get?",
    "What was decided in the HR meeting?",
    "ايه اللي اتقرر في اجتماع الموارد البشرية؟",
    "leadership meeting remote days proposal",
    "daily allowance for a trip to Dubai",
    "2027 travel policy draft",
    "merit budget 2026 engineering payroll",
]


def manifest_roles() -> dict[str, set[str]]:
    roles: dict[str, set[str]] = {}
    for d in DIRS:
        for source, meta in json.loads((d / "manifest.json").read_text(encoding="utf-8")).items():
            roles[source] = set(meta["allowed_roles"])
    return roles


ALLOWED = manifest_roles()
RESTRICTED = {s for s, r in ALLOWED.items() if r != set(ROLES)}


@pytest.fixture(scope="module")
def store():
    s = VectorStore(client=QdrantClient(":memory:"), collection="test_rbac")
    for d in DIRS:
        ingest_directory(d, s)
    return s


@pytest.fixture
def spy_rerank(monkeypatch):
    """Fake cross-encoder that records every chunk it is asked to read."""
    seen: list = []

    def fake(queries, hits, top_k=None):
        seen.extend(hits)
        return hits[:top_k or len(hits)]
    monkeypatch.setattr(retrieval, "rerank", fake)
    # D's query rewriting would call the LLM: replace it with fixed variants
    monkeypatch.setattr(retrieval, "rewrite_query", lambda q: ([q + " policy", "salary band leave allowance"], {}))
    return seen


# ------------------------------------------------------------ the corpus has teeth

def test_corpus_has_restricted_documents_for_every_non_admin_role():
    assert {"salary_bands_2026_en.pdf", "meeting_notes_hr_2026_ar.docx", "travel_expense_policy_en.pdf"} <= RESTRICTED
    for role in ROLES:
        if role != "admin":
            assert any(role not in r for r in ALLOWED.values()), role
    assert all("admin" in r for r in ALLOWED.values())


def test_without_the_filter_restricted_chunks_would_be_retrieved(store, spy_rerank):
    """Makes the leak test below meaningful: these questions do pull restricted chunks when unfiltered."""
    sources = {h.payload["source"] for q in TARGETED for c in "ABF"
               for h in retrieve(q, 5, store, CONFIGS[c], access=UNRESTRICTED).hits}
    assert {"salary_bands_2026_en.pdf", "meeting_notes_hr_2026_ar.docx"} <= sources


# ---------------------------------------------------------------- the leak test

@pytest.mark.parametrize("config", sorted(CONFIGS))
@pytest.mark.parametrize("role", ROLES)
def test_no_role_ever_retrieves_a_document_it_cannot_read(store, spy_rerank, role, config):
    """Every eval question plus targeted ones, in every config: neither the final hits nor any
    candidate shown to the reranker may come from a document the manifest denies to the role."""
    access = AccessScope.for_roles([role])
    for question in QUESTIONS + TARGETED:
        spy_rerank.clear()
        hits = retrieve(question, 5, store, CONFIGS[config], access=access).hits
        for h in hits + spy_rerank:
            assert role in ALLOWED[h.payload["source"]], (role, config, question, h.payload["source"])


def test_allowed_roles_still_see_their_restricted_documents(store, spy_rerank):
    """The filter must not over-block: for hr the salary bands reach the final hits (A, B) or the
    reranker's pool (C-F; final order there is the real cross-encoder's job, faked here)."""
    for config in sorted(CONFIGS):
        spy_rerank.clear()
        hits = retrieve(TARGETED[0], 5, store, CONFIGS[config], access=AccessScope.for_roles(["hr"])).hits
        assert "salary_bands_2026_en.pdf" in {h.payload["source"] for h in hits + spy_rerank}, config


def test_language_balanced_pool_is_filtered_before_the_cut(store, spy_rerank):
    """E/F still fill 10 Arabic + 10 English slots for an employee, all of them readable: the
    filter runs inside each per-language search, not after it (which would shrink the pool)."""
    retrieve("ايه اللي اتقرر في اجتماع الموارد البشرية؟", 5, store, CONFIGS["E"], access=AccessScope.for_roles(["employee"]))
    langs = [h.payload["language"] for h in spy_rerank]
    assert langs.count("ar") == 10 and langs.count("en") == 10
    assert all("employee" in ALLOWED[h.payload["source"]] for h in spy_rerank)


def test_multiple_roles_union(store, spy_rerank):
    access = AccessScope.for_roles(["employee", "finance"])
    hits = retrieve("daily allowance for a trip to Dubai", 5, store, CONFIGS["B"], access=access).hits
    assert "travel_expense_policy_en.pdf" in {h.payload["source"] for h in hits}


# ------------------------------------------------------------------- fail closed

def test_no_roles_reads_nothing(store, spy_rerank):
    for config in sorted(CONFIGS):
        assert retrieve("annual leave", 5, store, CONFIGS[config], access=AccessScope.for_roles([])).hits == []


def test_chunk_without_allowed_roles_is_readable_by_nobody(spy_rerank):
    s = VectorStore(client=QdrantClient(":memory:"), collection="test_no_roles")
    embedder = get_embedder()
    s.ensure_collection(embedder.dim)
    chunk = Chunk(id="00000000-0000-0000-0000-000000000001", doc_id="orphan", text="Orphan annual leave note",
                  chunk_index=0, page=1, section=None,
                  metadata={"source": "orphan.txt", "language": "en"})  # no allowed_roles
    s.upsert([chunk], embedder.embed_documents([chunk.text]))
    for role in ROLES:
        for config in "ABE":
            assert retrieve("annual leave", 5, s, CONFIGS[config], access=AccessScope.for_roles([role])).hits == []
    assert len(retrieve("annual leave", 5, s, CONFIGS["A"], access=UNRESTRICTED).hits) == 1


def test_access_is_a_required_argument(store):
    with pytest.raises(TypeError):
        retrieve("annual leave", 5, store, CONFIGS["A"])  # noqa: the point of the test
    with pytest.raises(TypeError):
        rag.answer_question("annual leave", 5, store)


def test_guard_catches_a_filter_bug(store, spy_rerank, monkeypatch):
    """If the Qdrant filter were ever dropped, the guard raises instead of answering."""
    monkeypatch.setattr(AccessScope, "condition", lambda self: None)
    with pytest.raises(AccessViolation):
        for q in TARGETED:
            retrieve(q, 5, store, CONFIGS["A"], access=AccessScope.for_roles(["employee"]))


# -------------------------------------------------------- end to end, through the API

def honest_fake_llm(messages, **kwargs):
    """Answers the L3 band only if the salary-bands text is in the prompt, like a grounded LLM would."""
    prompt = messages[-1]["content"]
    if "70,000 - 100,000" in prompt:
        n = next(i for i, block in enumerate(prompt.split("\n\n[")) if "70,000 - 100,000" in block) + 1
        return f"70,000 - 100,000 EGP per month [{n}].", {"model": "fake"}
    return "NOT_FOUND", {"model": "fake"}


@pytest.fixture
def client(store, tmp_path, monkeypatch):
    users = UserStore(tmp_path / "users.json")
    keys = {role: users.add(f"user_{role}", [role]) for role in ROLES}
    monkeypatch.setattr(rag, "chat", honest_fake_llm)
    # Pin hybrid retrieval: no cross-encoder download, whatever RETRIEVAL_CONFIG says
    monkeypatch.setattr(rag, "get_config", lambda name=None: CONFIGS["B"])
    api.app.dependency_overrides[get_user_store] = lambda: users
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield TestClient(api.app), keys
    api.app.dependency_overrides.clear()


@pytest.mark.parametrize("question", [TARGETED[0], TARGETED[1]])
def test_employee_gets_not_found_and_hr_gets_the_answer(client, question):
    http, keys = client
    prompts: list[str] = []
    original = rag.chat

    def recording_llm(messages, **kwargs):
        prompts.append(messages[-1]["content"])
        return original(messages, **kwargs)
    rag.chat = recording_llm
    try:
        emp = http.post("/ask", json={"question": question}, headers={"X-API-Key": keys["employee"]}).json()
        hr = http.post("/ask", json={"question": question}, headers={"X-API-Key": keys["hr"]}).json()
    finally:
        rag.chat = original

    assert emp["found"] is False and emp["citations"] == []
    assert emp["answer"] == rag.NOT_FOUND["ar" if question == TARGETED[1] else "en"]
    assert "salary_bands" not in json.dumps(emp)            # not even among the retrieved chunks
    assert "70,000" not in prompts[0]                       # the restricted text never reached the LLM

    assert hr["found"] is True
    assert hr["citations"][0]["source"] == "salary_bands_2026_en.pdf"
    assert "70,000 - 100,000" in hr["answer"]


def test_document_list_is_filtered_by_role(client):
    http, keys = client
    listed = {r: {d["source"] for d in http.get("/documents", headers={"X-API-Key": k}).json()} for r, k in keys.items()}
    for role, sources in listed.items():
        assert sources == {s for s, allowed in ALLOWED.items() if role in allowed}, role
    assert "salary_bands_2026_en.pdf" not in listed["employee"]
