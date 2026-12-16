"""The eval set is ground truth, so it is tested too: shape, coverage, and that every
expected answer is backed by a verbatim quote from the cited page / section."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

os.environ["EMBEDDING_PROVIDER"] = "hash"

import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw"

from app.evaluation import load_eval_set  # noqa: E402
from app.loaders import load_directory  # noqa: E402

QUESTIONS = ROOT / "evals" / "questions.jsonl"


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# ------------------------------------------------------------------------ eval set

@pytest.fixture(scope="module")
def items():
    return load_eval_set(QUESTIONS)


@pytest.fixture(scope="module")
def units():
    """(source, page or section) -> text of that citable unit."""
    out = {}
    for doc in load_directory(RAW) + load_directory(RAW.parent / "raw_extended"):
        for page in doc.pages:
            out[(doc.source, page.page if page.page is not None else page.section)] = _squash(page.text)
    return out


def test_hard_questions_target_the_extended_corpus(items):
    hard = [i for i in items if i.corpus == "large"]
    assert 15 <= len(hard) <= 20
    assert all(i.id.startswith("h") and i.answerable for i in hard)
    assert sum(i.language.startswith("ar") for i in hard) >= 5
    assert sum("distractor" in i.tags for i in hard) >= 10


def test_original_questions_only_need_the_original_corpus(items):
    originals = {d.source for d in load_directory(RAW)}
    for item in items:
        if item.corpus == "small":
            assert {s for s, _ in item.targets} <= originals, item.id


def test_eval_set_shape(items):
    items = [i for i in items if i.corpus == "small"]
    assert len(items) == 50
    assert len({i.id for i in items}) == 50
    assert sum(not i.answerable for i in items) == 8
    arabic = sum(i.language.startswith("ar") for i in items)
    assert 22 <= arabic <= 28, arabic  # about half
    assert {i.language for i in items} == {"en", "ar-msa", "ar-eg"}
    assert sum("cross-lingual" in i.tags for i in items) >= 15
    assert sum("multi-part" in i.tags for i in items) >= 5
    assert {s for i in items for s, _ in i.targets} == {d.source for d in load_directory(RAW)}  # all 6 docs


def test_every_expected_answer_is_backed_by_the_document(items, units):
    """Each evidence quote must appear verbatim in one of the question's expected pages/sections,
    and every expected page/section must exist. This is what 'verified against the text' means."""
    for item in items:
        if not item.answerable:
            assert not item.targets and item.expected_answer == "NOT_FOUND", item.id
            continue
        assert item.evidence, item.id
        texts = []
        for target in item.targets:
            assert target in units, f"{item.id}: no such page/section {target}"
            texts.append(units[target])
        for quote in item.evidence:
            assert any(_squash(quote) in t for t in texts), f"{item.id}: evidence not found: {quote}"
