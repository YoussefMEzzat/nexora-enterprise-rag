"""Eval set loading, metrics and the LLM-as-judge.

Pure functions (no model, no network) except judge_answer(), so the metrics are unit-tested.

A retrieved chunk is "relevant" if it comes from an expected file AND the expected page
(PDF) or Heading-1 section (DOCX). That is the same unit a citation points to, so
retrieval and citation metrics measure the same thing.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class EvalItem:
    id: str
    question: str
    language: str                 # en | ar-msa | ar-eg
    expected_answer: str
    targets: list[tuple[str, int | str]]  # (source file, page number or section heading)
    answerable: bool
    tags: list[str]
    evidence: list[str]
    # "small": answerable from data/raw alone (valid on both corpora);
    # "large": targets documents that exist only in the extended corpus (data/raw_extended)
    corpus: str = "small"

    @property
    def all_targets_required(self) -> bool:
        """Multi-part questions need every target; otherwise any target is a correct source."""
        return "multi-part" in self.tags and len({t[0] for t in self.targets}) > 1


def load_eval_set(path: Path) -> list[EvalItem]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sources, places = row["expected_source"], row["expected_page_or_section"]
        if len(sources) != len(places):
            raise ValueError(f"{row['id']}: expected_source and expected_page_or_section differ in length")
        items.append(EvalItem(
            id=row["id"], question=row["question"], language=row["language"],
            expected_answer=row["expected_answer"], targets=list(zip(sources, places)),
            answerable=row["answerable"], tags=row.get("tags", []), evidence=row.get("evidence", []),
            corpus=row.get("corpus", "small"),
        ))
    return items


# --------------------------------------------------------------------------- matching

def matches_target(source: str | None, page: int | None, section: str | None,
                   target: tuple[str, int | str]) -> bool:
    t_source, t_place = target
    if source != t_source:
        return False
    return page == t_place if isinstance(t_place, int) else section == t_place


def relevant_flags(retrieved: list[dict], targets: list[tuple[str, int | str]]) -> list[bool]:
    """One flag per retrieved chunk (dicts with source / page / section)."""
    return [any(matches_target(r.get("source"), r.get("page"), r.get("section"), t) for t in targets)
            for r in retrieved]


# ---------------------------------------------------------------------------- metrics

def hit_at_k(flags: list[bool], k: int) -> float:
    return 1.0 if any(flags[:k]) else 0.0


def reciprocal_rank(flags: list[bool]) -> float:
    for rank, relevant in enumerate(flags, start=1):
        if relevant:
            return 1.0 / rank
    return 0.0


def all_targets_at_k(retrieved: list[dict], targets: list[tuple[str, int | str]], k: int) -> float:
    """1 if every target appears in the top k (multi-part questions), else 0."""
    top = retrieved[:k]
    return 1.0 if all(any(matches_target(r.get("source"), r.get("page"), r.get("section"), t) for r in top)
                      for t in targets) else 0.0


def percentile(values: list[float], p: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default), p in [0, 100]."""
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * p / 100
    lo, hi = int(pos), min(int(pos) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def not_found_scores(predicted_not_found: list[bool], unanswerable: list[bool]) -> dict:
    """NOT_FOUND treated as the positive class.

    precision: when the system says NOT_FOUND, how often is that right?  (low = it gives up
               on questions it could answer)
    recall:    of the truly unanswerable questions, how many did it refuse? (low = it
               hallucinates answers)
    """
    tp = sum(p and u for p, u in zip(predicted_not_found, unanswerable))
    predicted = sum(predicted_not_found)
    actual = sum(unanswerable)
    precision = tp / predicted if predicted else None
    recall = tp / actual if actual else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else None)
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp,
            "predicted_not_found": predicted, "unanswerable": actual}


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


# ------------------------------------------------------------------------------ judge

JUDGE_PROMPT = """You are a strict grader for a company-policy question-answering system.
Compare the SYSTEM ANSWER with the REFERENCE ANSWER for the QUESTION. They may be in different
languages (Arabic / English): judge the facts, not the wording. Ignore citation markers like [1].

Verdicts:
- "correct": every fact the question asks for is present and matches the reference exactly:
  numbers, currencies, units, durations, dates, conditions and yes/no. If the question needs
  a rule applied to the asker's case (e.g. a city -> its region, an age -> its tier), the
  answer must state the applied result, not only quote the rule.
- "partial": nothing stated is wrong, but a required fact or condition is missing: one part of
  a multi-part question, or the rule is quoted without applying it to the asker's case.
- "incorrect": any stated fact contradicts the reference, a number is wrong, the answer adds a
  claim that changes the meaning, or it says the information is not available.

Return ONLY a JSON object: {"verdict": "correct" | "partial" | "incorrect", "reason": "<one sentence>"}"""

VERDICT_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def parse_verdict(text: str) -> dict:
    """Read the judge's JSON; anything unreadable counts as incorrect, with the raw text kept."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            verdict = str(data.get("verdict", "")).lower().strip()
            if verdict in VERDICT_SCORE:
                return {"verdict": verdict, "reason": str(data.get("reason", ""))}
        except json.JSONDecodeError:
            pass
    return {"verdict": "incorrect", "reason": f"unparseable judge output: {text[:200]!r}"}


def judge_answer(question: str, reference: str, answer: str, model: str) -> tuple[dict, dict]:
    from app.llm import chat

    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": f"QUESTION: {question}\n\nREFERENCE ANSWER: {reference}\n\nSYSTEM ANSWER: {answer}"},
    ]
    # temperature 0 and the provider-default reasoning effort: the grader should be
    # deterministic and careful, whatever effort the system under test uses
    text, usage = chat(messages, temperature=0.0, reasoning_effort=None, model=model)
    return parse_verdict(text), usage
