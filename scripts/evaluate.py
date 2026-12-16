"""Run the eval set against one or more retrieval configs.

    python scripts/evaluate.py --config A B C D --retrieval-only   # hit@k / MRR, almost no LLM calls
    python scripts/evaluate.py --config A                          # full: answers + judge
    python scripts/evaluate.py --config C --effort medium          # reasoning-effort comparison
    python scripts/evaluate.py --config A B C --retrieval-only --corpus large   # 204-chunk benchmark
    python scripts/evaluate.py --config AGENT --corpus large       # Week 3 LangGraph agent, same judge
    python scripts/results_table.py                                # markdown table of all results

Results: evals/results/<config>[_effort-<e>][_retrieval].json (summary + one row per question).
LLM responses are cached in evals/cache/llm_cache.jsonl: a re-run spends no quota, and an
interrupted run (e.g. daily quota hit) resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# Windows consoles default to cp1252 when output is redirected; Arabic would crash print()
sys.stdout.reconfigure(encoding="utf-8")

import openai  # noqa: E402

from app import llm  # noqa: E402
from app.config import settings  # noqa: E402
from app.evaluation import (  # noqa: E402
    VERDICT_SCORE, EvalItem, all_targets_at_k, hit_at_k, judge_answer, load_eval_set, mean,
    not_found_scores, percentile, reciprocal_rank, relevant_flags,
)
from app.access import UNRESTRICTED  # noqa: E402
from app.rag import answer_question  # noqa: E402
from app.retrieval import get_config, retrieve, warm_up  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402

TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens")


def add_usage(total: dict, usage: dict) -> dict:
    for f in TOKEN_FIELDS:
        if usage.get(f) is not None:
            total[f] = total.get(f, 0) + usage[f]
    return total


def where(r: dict) -> str:
    return f"p.{r['page']}" if r.get("page") else (r.get("section") or "-")


def evaluate_item(item: EvalItem, config, effort: str | None, retrieval_only: bool,
                  store: VectorStore, top_k: int, agent: bool = False) -> dict:
    row: dict = {"id": item.id, "question": item.question, "language": item.language, "tags": item.tags,
                 "answerable": item.answerable, "expected_answer": item.expected_answer,
                 "expected": [{"source": s, "page_or_section": p} for s, p in item.targets]}

    if retrieval_only:
        # The eval set covers every document (incl. salary bands), so it runs without role limits
        result = retrieve(item.question, top_k, store, config, access=UNRESTRICTED)
        retrieved = [{"source": h.payload.get("source"), "page": h.payload.get("page"),
                      "section": h.payload.get("section"), "score": round(h.score, 4)} for h in result.hits]
        row.update(queries=result.queries, timings={**result.timings,
                   "retrieval_ms": result.timings.get("search_ms", 0) + result.timings.get("rerank_ms", 0)},
                   tokens=add_usage({}, result.rewrite_usage))
    elif agent:
        from app.agent import run_agent  # langgraph is only needed for the agent
        ans = run_agent(item.question, access=UNRESTRICTED, store=store, top_k=top_k)
        # "retrieved" is the agent's context: the union over its sub-questions (up to 3 x top_k)
        retrieved = [{"source": c.source, "page": c.page, "section": c.section, "score": c.score}
                     for c in ans.retrieved]
        row.update(queries=[q for s in ans.sub_questions for q in [s["question"], *s["variants"]]],
                   timings=ans.timings, latency_ms=ans.latency_ms, answer=ans.answer, found=ans.found,
                   citations=[{"number": c.number, "source": c.source, "page": c.page, "section": c.section}
                              for c in ans.citations],
                   tokens=add_usage({}, ans.usage), llm_cached=False,
                   agent={"llm_calls": ans.llm_calls, "path": [t["node"] for t in ans.trace],
                          "sub_questions": ans.sub_questions, "missing_parts": ans.missing_parts,
                          "verify": [t["result"] for t in ans.trace if t["node"] == "verify"]})
    else:
        ans = answer_question(item.question, top_k, store, config, reasoning_effort=effort, access=UNRESTRICTED)
        retrieved = [{"source": c.source, "page": c.page, "section": c.section, "score": c.score}
                     for c in ans.retrieved]
        row.update(queries=ans.queries, timings=ans.timings, latency_ms=ans.latency_ms,
                   answer=ans.answer, found=ans.found,
                   citations=[{"number": c.number, "source": c.source, "page": c.page, "section": c.section}
                              for c in ans.citations],
                   tokens=add_usage(add_usage({}, ans.usage), ans.rewrite_usage),
                   llm_cached=bool(ans.usage.get("cached")))

    row["retrieved"] = retrieved
    if item.answerable:
        flags = relevant_flags(retrieved, item.targets)
        row["retrieval"] = {"hit@1": hit_at_k(flags, 1), "hit@5": hit_at_k(flags, 5),
                            "rr": reciprocal_rank(flags), "first_relevant_rank": next(
                                (i for i, f in enumerate(flags, start=1) if f), None)}
        if item.all_targets_required:
            row["retrieval"]["all_targets@5"] = all_targets_at_k(retrieved, item.targets, 5)

    if retrieval_only:
        return row

    # ---- answer correctness: only "answered an answerable question" needs the judge
    if item.answerable and row["found"]:
        verdict, judge_usage = judge_answer(item.question, item.expected_answer, row["answer"], settings.judge_model)
        row["judge"] = {**verdict, "tokens": add_usage({}, judge_usage)}
    elif item.answerable:
        row["judge"] = {"verdict": "incorrect", "reason": "system said NOT_FOUND for an answerable question"}
    elif row["found"]:
        row["judge"] = {"verdict": "incorrect", "reason": "system answered an unanswerable question"}
    else:
        row["judge"] = {"verdict": "correct", "reason": "correctly said NOT_FOUND"}

    if item.answerable and row["found"]:
        cflags = relevant_flags(row["citations"], item.targets)
        row["citation"] = {"hit": 1.0 if any(cflags) else 0.0,
                           "precision": (sum(cflags) / len(cflags)) if cflags else 0.0,
                           "n": len(cflags)}
    return row


def summarize(rows: list[dict], meta: dict, retrieval_only: bool) -> dict:
    answerable = [r for r in rows if r["answerable"]]

    def ret_metric(subset: list[dict], key: str):
        vals = [r["retrieval"][key] for r in subset if key in r.get("retrieval", {})]
        return {"value": mean(vals), "n": len(vals)} if vals else None

    def group(pred):
        sub = [r for r in answerable if pred(r)]
        return {"hit@1": ret_metric(sub, "hit@1"), "hit@5": ret_metric(sub, "hit@5"), "mrr": ret_metric(sub, "rr")}

    summary: dict = {**meta, "n_questions": len(rows), "n_answerable": len(answerable)}
    summary["retrieval"] = {
        "hit@1": mean([r["retrieval"]["hit@1"] for r in answerable]),
        "hit@5": mean([r["retrieval"]["hit@5"] for r in answerable]),
        "mrr": mean([r["retrieval"]["rr"] for r in answerable]),
        "all_targets@5 (multi-doc questions)": ret_metric(answerable, "all_targets@5"),
        "by_group": {
            "cross-lingual": group(lambda r: "cross-lingual" in r["tags"]),
            "arabic questions": group(lambda r: r["language"].startswith("ar")),
            "english questions": group(lambda r: r["language"] == "en"),
            "inference": group(lambda r: "inference" in r["tags"]),
            "original 50 questions": group(lambda r: r["id"][0] in "qu"),
            "hard questions (extended corpus)": group(lambda r: r["id"][0] == "h"),
        },
        "retrieval_ms_p50": percentile([r["timings"].get("retrieval_ms", 0) for r in rows], 50),
        "retrieval_ms_p95": percentile([r["timings"].get("retrieval_ms", 0) for r in rows], 95),
    }
    pipeline_tokens: dict = {}
    for r in rows:
        add_usage(pipeline_tokens, r.get("tokens", {}))
    summary["tokens"] = {"total": pipeline_tokens,
                         "mean_per_question": {k: v / len(rows) for k, v in pipeline_tokens.items()}}
    if retrieval_only:
        return summary

    verdicts = [r["judge"]["verdict"] for r in rows]
    ans_verdicts = [r["judge"]["verdict"] for r in answerable]
    cited = [r for r in answerable if "citation" in r]
    judge_tokens: dict = {}
    for r in rows:
        add_usage(judge_tokens, r["judge"].get("tokens", {}))
    summary["answer"] = {
        "accuracy_all (strict: correct only)": verdicts.count("correct") / len(rows),
        "accuracy_answerable (strict)": ans_verdicts.count("correct") / len(answerable),
        "score_answerable (correct=1, partial=0.5)": mean([VERDICT_SCORE[v] for v in ans_verdicts]),
        "verdicts_answerable": {v: ans_verdicts.count(v) for v in VERDICT_SCORE},
        "by_group (strict accuracy)": {
            name: mean([1.0 if r["judge"]["verdict"] == "correct" else 0.0 for r in answerable if pred(r)])
            for name, pred in {
                "cross-lingual": lambda r: "cross-lingual" in r["tags"],
                "inference": lambda r: "inference" in r["tags"],
                "multi-part": lambda r: "multi-part" in r["tags"],
                "arabic questions": lambda r: r["language"].startswith("ar"),
                "english questions": lambda r: r["language"] == "en",
            }.items()
        },
    }
    summary["citation"] = {
        "hit (answered questions citing >=1 correct page/section)": mean([r["citation"]["hit"] for r in cited]),
        "precision (share of citations that point to a correct page/section)":
            mean([r["citation"]["precision"] for r in cited]),
        "n_answered": len(cited),
    }
    summary["not_found"] = not_found_scores([not r["found"] for r in rows], [not r["answerable"] for r in rows])
    latencies = [r["latency_ms"] for r in rows]
    summary["latency_ms"] = {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95),
                             "llm_p50": percentile([r["timings"]["llm_ms"] for r in rows], 50),
                             "llm_p95": percentile([r["timings"]["llm_ms"] for r in rows], 95)}
    summary["judge_tokens_total"] = judge_tokens
    agent_rows = [r["agent"] for r in rows if "agent" in r]
    if agent_rows:
        calls = [a["llm_calls"] for a in agent_rows]
        summary["agent"] = {
            "llm_calls_mean": mean(calls), "llm_calls_max": max(calls),
            "llm_calls_total (excl. judge)": sum(calls),
            "requeried_questions": sum(1 for a in agent_rows if "rewrite" in a["path"]),
            "verify_retries": sum(1 for a in agent_rows if a["path"].count("generate") > 1),
            "split_questions": sum(1 for a in agent_rows if len(a["sub_questions"]) > 1),
            "partial_answers": sum(1 for a in agent_rows if a["missing_parts"]),
        }
    return summary


def dump_results(summary: dict, rows: list[dict]) -> str:
    """Readable summary, one line per question: diffs stay small and per-question changes
    between runs show up as single-line changes in git."""
    body = ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    return (f'{{"summary": {json.dumps(summary, ensure_ascii=False, indent=1)},\n'
            f'"rows": [\n{body}\n]}}\n')


CORPORA = {
    # name -> (collection, which questions are valid on it)
    "small": (settings.collection, {"small"}),
    "large": (f"{settings.collection}_large", {"small", "large"}),
}


def run(config_name: str, effort: str | None, retrieval_only: bool, items: list[EvalItem],
        out_dir: Path, top_k: int, corpus: str = "small") -> Path:
    agent = config_name.upper() == "AGENT"
    config = get_config(settings.agent_config if agent else config_name)
    collection, valid = CORPORA[corpus]
    items = [i for i in items if i.corpus in valid]
    store = VectorStore(collection=collection)
    if store.count() == 0:
        sys.exit(f"collection '{collection}' is empty; see scripts/ingest.py for how to build the {corpus} corpus")
    warm_up(config, store)
    effort_used = effort or settings.llm_reasoning_effort
    if agent and retrieval_only:
        sys.exit("AGENT has no retrieval-only mode: it decides what to retrieve with the LLM")
    if agent and effort:
        sys.exit("--effort is not supported for AGENT (it uses LLM_REASONING_EFFORT)")
    name = ("AGENT" if agent else config.name) + ((f"_effort-{effort}" if effort else "")
            + (f"_cand-{settings.candidate_k}" if settings.candidate_k != 20 and (config.hybrid or config.rerank) else "")
            + ("_large" if corpus == "large" else "")
            + ("_retrieval" if retrieval_only else ""))
    print(f"\n=== config {name}  ({len(items)} questions, effort={effort_used}, "
          f"{'retrieval only' if retrieval_only else 'end to end'})")

    rows, started, stopped = [], time.perf_counter(), None
    for i, item in enumerate(items, start=1):
        try:
            row = evaluate_item(item, config, effort, retrieval_only, store, top_k, agent)
        except (llm.DailyQuotaExceeded, openai.APIError) as e:
            # quota gone, or the provider still failing (e.g. 503 overloaded) after all retries:
            # keep what we have; the cache makes the re-run resume instead of starting over
            stopped = f"LLM unavailable at {item.id}: {type(e).__name__}: {str(e)[:300]}"
            print(f"\n!! {stopped}\n   Re-run the same command later: cached calls are not repeated.")
            break
        rows.append(row)
        rank = row.get("retrieval", {}).get("first_relevant_rank")
        verdict = row.get("judge", {}).get("verdict", "")
        print(f"[{i:2}/{len(items)}] {item.id} rank={rank or '-':<2} {verdict:<9} "
              f"{row.get('latency_ms', row['timings'].get('retrieval_ms', 0)):>6} ms  {item.question[:60]}")

    meta = {
        "config": "AGENT" if agent else config.name, "agent_retrieval_config": config.name if agent else None,
        "agent_requery_threshold": settings.agent_requery_threshold if agent else None, "run_name": name, "retrieval_only": retrieval_only,
        "corpus": corpus, "collection": collection, "n_chunks": store.count(),
        "complete": stopped is None, "stopped_reason": stopped,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "llm_model": settings.llm_model, "reasoning_effort": effort_used, "judge_model": settings.judge_model,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model if config.rerank else None,
        "top_k": top_k, "candidate_k": settings.candidate_k, "rrf_k": settings.rrf_k,
        "per_lang_k": settings.per_lang_k if config.lang_balanced else None,
        "authority_boost": settings.authority_boost if config.authority else None,
        "wall_clock_s": round(time.perf_counter() - started, 1),
    }
    out = out_dir / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, meta, retrieval_only) if rows else meta
    out.write_text(dump_results(summary, rows), encoding="utf-8")
    print(json.dumps({k: summary.get(k) for k in ("retrieval", "answer", "citation", "not_found", "latency_ms")
                      if k in summary}, ensure_ascii=False, indent=1, default=str)[:3000])
    print(f"-> {out.relative_to(ROOT) if out.resolve().is_relative_to(ROOT) else out}")
    if stopped:
        sys.exit(2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", nargs="+", default=["A"], help="one or more of A B C D E F AGENT")
    parser.add_argument("--effort", default=None, help="override LLM_REASONING_EFFORT for answering")
    parser.add_argument("--retrieval-only", action="store_true", help="retrieval metrics only (no answers/judge)")
    parser.add_argument("--corpus", choices=sorted(CORPORA), default="small",
                        help="small = data/raw (17 chunks); large = + data/raw_extended (204 chunks)")
    parser.add_argument("--questions", type=Path, default=ROOT / "evals" / "questions.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "evals" / "results")
    parser.add_argument("--limit", type=int, default=None, help="first N questions (smoke test)")
    parser.add_argument("--top-k", type=int, default=settings.top_k)
    parser.add_argument("--min-interval", type=float, default=4.0,
                        help="seconds between LLM requests (free-tier RPM); 0 = no pacing")
    parser.add_argument("--no-cache", action="store_true", help="always call the LLM")
    parser.add_argument("--rpm", type=int, default=None, help="provider requests/min limit (default LLM_RPM_LIMIT)")
    parser.add_argument("--tpm", type=int, default=None, help="provider tokens/min limit (default LLM_TPM_LIMIT)")
    args = parser.parse_args()

    llm.configure(cache_path=None if args.no_cache else ROOT / "evals" / "cache" / "llm_cache.jsonl",
                  min_interval_s=args.min_interval, rpm_limit=args.rpm, tpm_limit=args.tpm)
    items = load_eval_set(args.questions)[: args.limit]
    for name in args.config:
        run(name, args.effort, args.retrieval_only, items, args.out, args.top_k, args.corpus)


if __name__ == "__main__":
    main()
