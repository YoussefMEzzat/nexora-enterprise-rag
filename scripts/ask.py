"""Ask a question from the terminal.

    python scripts/ask.py "How many remote days per week are allowed?"
    python scripts/ask.py "كام بدل التعلم السنوي؟" --retrieve-only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# Windows consoles default to cp1252 when output is redirected; Arabic would crash print()
sys.stdout.reconfigure(encoding="utf-8")

from app.rag import answer_question, retrieve  # noqa: E402


def where(page, section) -> str:
    return f"p.{page}" if page else (section or "-")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--retrieve-only", action="store_true", help="show retrieved chunks, no LLM call")
    args = parser.parse_args()

    if args.retrieve_only:
        for i, hit in enumerate(retrieve(args.question, args.top_k), start=1):
            p = hit.payload
            print(f"[{i}] {hit.score:.3f}  {p['source']}  {where(p.get('page'), p.get('section'))}")
            print("    " + hit.text[:200].replace("\n", " ") + "\n")
        return

    ans = answer_question(args.question, args.top_k)
    print(f"\n{ans.answer}\n")
    if ans.citations:
        print("Sources:")
        for c in ans.citations:
            print(f"  [{c.number}] {c.source}  {where(c.page, c.section)}  (score {c.score})")
    t = ans.timings
    print(f"\n{ans.latency_ms} ms (retrieval {t.get('retrieval_ms')} ms, LLM {t.get('llm_ms')} ms) | {ans.usage}")


if __name__ == "__main__":
    main()
