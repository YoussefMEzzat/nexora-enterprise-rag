"""The extended benchmark corpus must make retrieval harder without changing the right answers.

  * size: 200+ chunks, so "retrieve 20" no longer means "rerank everything"
  * the 8 unanswerable questions stay unanswerable: no new document mentions their subject
  * no new document repeats an original question's evidence verbatim (that would add a
    second correct source the eval does not know about)
  * every superseded / draft document says so in its own text, not only in metadata
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

os.environ["EMBEDDING_PROVIDER"] = "hash"

import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.chunking import chunk_document  # noqa: E402
from app.evaluation import load_eval_set  # noqa: E402
from app.loaders import load_directory  # noqa: E402

RAW, EXTENDED = ROOT / "data" / "raw", ROOT / "data" / "raw_extended"

# Subjects of the unanswerable questions (u01-u08), in both languages
FORBIDDEN = [
    r"\bCEO\b", r"chief executive", r"bereavement", r"marriage", r"company car", r"car allowance",
    r"transport allowance", r"\bL5\b", r"principal engineer", r"headcount", r"number of employees",
    r"personal devices", "زواج", "جواز", "وفاة", "سيارة", "بدل مواصلات", "عدد الموظفين", "الرئيس التنفيذي",
]


@pytest.fixture(scope="module")
def extended():
    if not (EXTENDED / "manifest.json").exists():
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_extended_docs.py")], check=True)
    return load_directory(EXTENDED)


def _text(doc) -> str:
    return re.sub(r"\s+", " ", " ".join(p.text for p in doc.pages))


def test_corpus_size(extended):
    originals = load_directory(RAW)
    assert 15 <= len(extended) <= 20
    chunks = sum(len(chunk_document(d)) for d in originals + extended)
    assert chunks >= 200, chunks
    langs = {d.metadata["language"] for d in extended}
    assert langs == {"ar", "en"}


def test_unanswerable_questions_stay_unanswerable(extended):
    for doc in extended:
        for pattern in FORBIDDEN:
            assert not re.search(pattern, _text(doc), re.IGNORECASE), f"{doc.source} mentions {pattern!r}"


def test_no_second_source_for_original_evidence(extended):
    items = [i for i in load_eval_set(ROOT / "evals" / "questions.jsonl") if i.id[0] in "qu"]
    corpus = " ".join(_text(d) for d in extended)
    for item in items:
        for quote in item.evidence:
            assert re.sub(r"\s+", " ", quote) not in corpus, f"{item.id}: evidence repeated in extended corpus"


def test_distractors_are_marked_in_their_own_text(extended):
    manifest = json.loads((EXTENDED / "manifest.json").read_text(encoding="utf-8"))
    markers = {"superseded": ("SUPERSEDED", "ملغاة"), "draft": ("DRAFT", "NOT APPROVED")}
    flagged = 0
    for doc in extended:
        status = manifest[doc.source].get("status", "current")
        if status in markers:
            flagged += 1
            assert any(m in doc.pages[0].text for m in markers[status]), doc.source
    assert flagged >= 5
