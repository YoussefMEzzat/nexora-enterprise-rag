"""Offline tests: no model download and no LLM key needed.

The hash embedder stands in for the real model, and the LLM call is faked,
so these check the plumbing (loading, chunking, storage, citations), not
answer quality. Answer quality gets measured with evals in Week 2.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["EMBEDDING_PROVIDER"] = "hash"

import pytest  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.access import UNRESTRICTED  # noqa: E402
from app import rag  # noqa: E402
from app.arabic import detect_language, normalize_arabic  # noqa: E402
from app.chunking import chunk_document, split_text  # noqa: E402
from app.ingest import ingest_directory  # noqa: E402
from app.loaders import load_directory  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402

RAW = ROOT / "data" / "raw"


@pytest.fixture(scope="module")
def store():
    if not (RAW / "manifest.json").exists():
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_company_docs.py")], check=True)
    s = VectorStore(client=QdrantClient(":memory:"), collection="test")
    ingest_directory(RAW, s)
    return s


def test_arabic_normalization():
    assert normalize_arabic("إجازةٌ") == "اجازه"
    assert normalize_arabic("٢١ يوماً") == "21 يوما"


def test_language_detection():
    assert detect_language("كام يوم إجازة؟") == "ar"
    assert detect_language("How many leave days?") == "en"


def test_split_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = split_text(text, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    assert chunks[0][-20:].split()[-1] in chunks[1]  # overlap carried over


def test_all_documents_load_with_metadata():
    docs = {d.source: d for d in load_directory(RAW)}
    assert len(docs) == 6
    assert docs["salary_bands_2026_en.pdf"].metadata["allowed_roles"] == ["hr", "admin"]
    assert docs["incentives_policy_ar.docx"].metadata["language"] == "ar"
    assert "بدل التعلم" in " ".join(p.text for p in docs["incentives_policy_ar.docx"].pages)


def test_pdf_chunks_have_pages_and_docx_chunks_have_sections():
    docs = {d.source: d for d in load_directory(RAW)}
    pdf_chunks = chunk_document(docs["hr_policy_en.pdf"])
    assert {c.page for c in pdf_chunks} == {1, 2, 3}
    docx_chunks = chunk_document(docs["onboarding_guide_ar.docx"])
    assert all(c.page is None and c.section for c in docx_chunks)


def test_reingest_does_not_duplicate(store):
    before = sum(d["chunks"] for d in store.list_documents())
    ingest_directory(RAW, store)
    after = sum(d["chunks"] for d in store.list_documents())
    assert before == after


def test_retrieval_finds_the_right_document(store):
    hits = rag.retrieve("annual leave working days experience", top_k=3, store=store, access=UNRESTRICTED)
    assert hits[0].payload["source"] == "hr_policy_en.pdf"
    hits = rag.retrieve("بدل التعلم السنوي للدورات", top_k=3, store=store, access=UNRESTRICTED)
    assert hits[0].payload["source"] == "incentives_policy_ar.docx"


def test_answer_maps_citations(store, monkeypatch):
    monkeypatch.setattr(rag, "chat", lambda messages, **kwargs: ("You get 21 working days [1].", {"model": "fake"}))
    ans = rag.answer_question("How many annual leave days?", top_k=3, store=store, access=UNRESTRICTED)
    assert ans.found and ans.citations[0].number == 1
    assert ans.citations[0].source == ans.retrieved[0].source


def test_not_found_is_handled(store, monkeypatch):
    monkeypatch.setattr(rag, "chat", lambda messages, **kwargs: ("NOT_FOUND", {"model": "fake"}))
    ans = rag.answer_question("ما هي عاصمة فرنسا؟", top_k=3, store=store, access=UNRESTRICTED)
    assert not ans.found and ans.citations == [] and ans.answer == rag.NOT_FOUND["ar"]


def test_context_shows_document_type_and_status():
    """The LLM must see that meeting notes are not policy (q03) and which documents are superseded."""
    from app.rag import SYSTEM_PROMPT, build_context
    from app.vectorstore import SearchHit
    hits = [SearchHit(score=0.9, text="Proposal: 3 remote days per week. Decision: rejected.",
                      payload={"title": "Leadership meeting notes", "page": 19, "doc_type": "meeting_notes", "status": "active"}),
            SearchHit(score=0.3, text="Employees may work remotely up to 2 days per week.",
                      payload={"title": "HR Policy", "page": 1, "doc_type": "policy", "status": "active"}),
            SearchHit(score=0.2, text="Old rule.", payload={"title": "HR Policy 2024", "page": 1, "doc_type": "policy",
                                                           "status": "superseded"}),
            SearchHit(score=0.1, text="No metadata.", payload={"title": "Legacy", "section": "Intro"})]
    ctx = build_context(hits)
    assert "[1] (source: Leadership meeting notes, page 19; meeting notes (not policy), status: active)" in ctx
    assert "[2] (source: HR Policy, page 1; official policy, status: active)" in ctx
    assert "status: superseded" in ctx
    assert "[4] (source: Legacy, Intro)\n" in ctx  # chunks ingested before the metadata existed still work
    assert "NOT a rule" in SYSTEM_PROMPT
