"""Print a markdown comparison table of every run in evals/results/.

    python scripts/results_table.py                 # end-to-end runs
    python scripts/results_table.py --retrieval     # retrieval-only runs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def num(x, digits=2) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def secs(ms) -> str:
    return "–" if ms is None else f"{ms / 1000:.1f} s"


def g(d: dict, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d["value"] if isinstance(d, dict) and "value" in d else d


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval", action="store_true", help="table of *_retrieval.json runs")
    parser.add_argument("--dir", type=Path, default=ROOT / "evals" / "results")
    args = parser.parse_args()

    runs = []
    for path in sorted(args.dir.glob("*.json")):
        s = json.loads(path.read_text(encoding="utf-8"))["summary"]
        if s.get("retrieval_only") == args.retrieval:
            # label by file name: kept earlier versions (F-additive, AGENT-v1) share a run_name
            runs.append({**s, "run_name": path.stem})

    if args.retrieval:
        print("| Config | hit@1 | hit@5 | MRR | cross-lingual hit@5 | Arabic hit@5 | English hit@5 | all parts@5 (multi-doc) | retrieval p50 / p95 |")
        print("|---|---|---|---|---|---|---|---|---|")
        for s in runs:
            r = s["retrieval"]
            flag = "" if s.get("complete", True) else f" (incomplete: {len(json.loads((args.dir / (s['run_name'] + '.json')).read_text(encoding='utf-8'))['rows'])}/50)"
            print(f"| {s['run_name']}{flag} | {pct(r['hit@1'])} | {pct(r['hit@5'])} | {num(r['mrr'])} "
                  f"| {pct(g(r, 'by_group', 'cross-lingual', 'hit@5'))} | {pct(g(r, 'by_group', 'arabic questions', 'hit@5'))} "
                  f"| {pct(g(r, 'by_group', 'english questions', 'hit@5'))} | {pct(g(r, 'all_targets@5 (multi-doc questions)'))} "
                  f"| {r['retrieval_ms_p50']:.0f} / {r['retrieval_ms_p95']:.0f} ms |")
        return

    print("| Config | Effort | hit@1 | hit@5 | MRR | Answer correct (strict) | Correct + ½ partial | Citation hit | NOT_FOUND P / R | Latency p50 / p95 | Tokens / q (reasoning) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in runs:
        r, a, c, nf, lat, tok = (s["retrieval"], s["answer"], s["citation"], s["not_found"], s["latency_ms"],
                                 s["tokens"]["mean_per_question"])
        flag = "" if s.get("complete", True) else " (incomplete)"
        print(f"| {s['run_name']}{flag} | {s['reasoning_effort']} | {pct(r['hit@1'])} | {pct(r['hit@5'])} | {num(r['mrr'])} "
              f"| {pct(a['accuracy_answerable (strict)'])} | {pct(a['score_answerable (correct=1, partial=0.5)'])} "
              f"| {pct(c['hit (answered questions citing >=1 correct page/section)'])} "
              f"| {pct(nf['precision'])} / {pct(nf['recall'])} | {secs(lat['p50'])} / {secs(lat['p95'])} "
              f"| {tok.get('total_tokens', 0):.0f} ({tok.get('reasoning_tokens', 0):.0f}) |")


if __name__ == "__main__":
    main()
