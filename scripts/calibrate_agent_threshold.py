"""Choose the agent's re-query threshold from saved Week 2 retrieval results (no model, no LLM).

    python scripts/calibrate_agent_threshold.py               # config F, small + large corpus

The agent's `grade` node re-queries a sub-question when its best reranker score is below tau.
For each candidate tau this prints, per result file:
  misses caught   first-stage misses (answerable, no relevant chunk in the top 5) below tau:
                  the re-query is their only chance, so all of them should be caught
  hits re-queried answerable questions that were already fine but fall below tau: each costs
                  one extra rewrite call and nothing else (variants are added, never substituted)
  unanswerable    unanswerable questions below tau: harmless, they go on to the LLM either way

What this data also shows: the score must NOT decide NOT_FOUND. Correct top-1 chunks score as
low as 0.000 (dialect questions), while unanswerable near-misses score up to 0.13.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRID = (0.01, 0.02, 0.05, 0.1, 0.2)


def load(path: Path) -> dict[str, list[tuple[str, float]]]:
    groups: dict[str, list[tuple[str, float]]] = {"hit": [], "miss": [], "unanswerable": []}
    for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
        best = row["retrieved"][0]["score"] if row["retrieved"] else 0.0
        if not row.get("answerable", True):
            groups["unanswerable"].append((row["id"], best))
        else:
            groups["hit" if row["retrieval"].get("hit@5") else "miss"].append((row["id"], best))
    return groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="F")
    args = parser.parse_args()
    for name in (f"{args.config}_retrieval", f"{args.config}_large_retrieval"):
        path = ROOT / "evals" / "results" / f"{name}.json"
        if not path.exists():
            print(f"{name}: missing, run scripts/evaluate.py --retrieval-only first")
            continue
        g = load(path)
        print(f"\n{name}: {len(g['hit'])} hits, {len(g['miss'])} misses "
              f"(scores {sorted(round(s, 4) for _, s in g['miss'])}), {len(g['unanswerable'])} unanswerable")
        print("  tau    misses caught   hits re-queried   unanswerable below")
        for tau in GRID:
            below = {k: sum(1 for _, s in v if s < tau) for k, v in g.items()}
            print(f"  {tau:<5}  {below['miss']:>3} / {len(g['miss']):<9} {below['hit']:>3} / {len(g['hit']):<11}"
                  f" {below['unanswerable']:>3} / {len(g['unanswerable'])}")


if __name__ == "__main__":
    main()
