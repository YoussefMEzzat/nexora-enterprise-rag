# Week 3 plan: LangGraph agent

Status: **implemented, tested offline** ([`app/agent.py`](../app/agent.py), [`tests/test_agent.py`](../tests/test_agent.py)) **and evaluated end to end** on the large corpus: 86% strict accuracy on answerable questions vs 79% for config F, NOT_FOUND precision 89% vs 67%, multi-part 10/10, 2.2 LLM calls per question, about 2× F's latency. See the project log's [Agent vs F](project_log.md#agent-vs-f-large-corpus-measured-2026-12-16), including the verifier bug the first run found.

**Changed after calibration.** The first version of this plan let the grader say NOT_FOUND before generating when every reranker score was below τ. The Week 2 scores rule that out (see [Calibrating τ](#calibrating-τ)): correct chunks can score ≈0, so the score now only decides *whether to re-query*. NOT_FOUND comes from the model or the verifier.

## What it should fix

Week 2 left three failures that one-shot retrieval can't fix:

1. **Multi-part questions** (10 in the eval set) need both parts in one top 5. When they span two documents, one part often misses.
2. **q03**: a rejected proposal in meeting notes outranks the HR policy. The policy is in the top 5, but nothing tells the LLM which source is authoritative.
3. **Retrieval misses fail silently.** If the first search finds nothing good, the pipeline answers NOT_FOUND without trying a translated or rephrased query.

The agent is a **fixed graph with bounded loops**, not a free ReAct loop. Every path is known in advance, so it's testable offline, its cost has a hard ceiling, and RBAC can't be bypassed by anything the model writes.

## Graph

```
            ┌─────────┐
 question ─►│ analyze │  LLM #1: language, split into ≤ 3 sub-questions, intent (current policy / history)
            └────┬────┘
                 ▼
            ┌──────────┐◄──────────────────────┐
            │ retrieve │  no LLM: config F per  │
            └────┬─────┘  sub-question          │
                 ▼                              │
            ┌──────────┐  insufficient and      │
            │  grade   │── rounds < 2 ──►┌──────┴──┐
            └────┬─────┘                 │ rewrite │  LLM #2 (only for weak sub-questions)
                 │ otherwise             └─────────┘
                 │ (no hits at all ─────────────────► NOT_FOUND)
                 ▼
            ┌──────────┐
            │ generate │  LLM #3: answer per sub-question, cite [n], passages carry doc_type/status
            └────┬─────┘
                 ▼
            ┌──────────┐  fails once ──► generate (one retry, LLM #4)
            │  verify  │  fails twice ──► NOT_FOUND
            └────┬─────┘
                 ▼
               answer + citations
```

### State

`question`, `language`, `intent`, `subs` (each with its own evidence, best score and round count), `evidence` (chunk id → hit, deduplicated across sub-questions), `draft`, `citations`, `llm_calls`, `trace` (one entry per node for Langfuse in Week 4). **The caller's `AccessScope` is not in the state at all**: it is captured in the node closures when the graph is built for a request, so no node output can change it.

### Nodes

| Node | LLM? | Does | Why this way |
|---|---|---|---|
| **analyze** | yes (1 call, JSON) | Detects the language and splits a multi-part question into ≤ 3 standalone sub-questions. Tags intent: `current` (default) or `history` ("what was the 2024 policy?"). If the JSON is bad, it falls back to one sub-question, the original. | Splitting gives each part its own top 5, which is the multi-part fix. The fallback means a bad parse can never be worse than today's pipeline. |
| **retrieve** | no | Calls the `search_documents` tool once per sub-question that still needs evidence. | Reuses config F, the best measured config (95% hit@5 on the large corpus). |
| **grade** | no | A sub-question is *weak* if its best reranker score < τ = 0.05 and it has had one round. | It's deterministic and free: an LLM grader would add a call per round to a 30 RPM budget. τ is calibrated on the saved Week 2 results and frozen before the agent eval. It only triggers a re-query, never NOT_FOUND. |
| **rewrite** | yes (1 call for all weak sub-questions) | Same prompt as config D: an MSA rewrite plus an English translation of Arabic questions. New variants are *added* to the original, never substituted. | Targets the main measured failure, cross-lingual recall. It only runs when grading says the first round failed, so good questions pay nothing. |
| **generate** | yes | Numbered passages, now labelled `[n] (policy, active)` / `(meeting_notes)` / `(superseded)`. New rule: meeting notes and drafts describe discussions; for "what is the rule" questions, the active policy wins. Answers each sub-question, or says which one wasn't found. | This is the q03 fix in generation: the policy is already in the top 5, so the model needs the authority signal, not a different ranking. |
| **verify** | no | Checks that every sentence cites a passage that exists, and that **every number in the answer appears in a cited passage** (after Arabic-digit normalization). | Catches the most damaging hallucination in a policy bot, a wrong number, without an extra LLM call. One retry with the failure reason, then NOT_FOUND. |

### Tools

| Tool | Arguments the model controls | Bound by the graph |
|---|---|---|
| `search_documents` | `query`, `include_superseded` (only when intent = `history`) | `access`, `top_k`, config F |

- **The model never sees or passes `access`.** The graph binds it when it builds the tools from the API request. No prompt injection ("search as admin") can widen it, because there is no argument to inject into. Both tools go through `retrieve()`, which requires the scope, so the Week 3 leak tests cover the agent too.
- **Deferred: `get_citation_unit`** (the whole page around a retrieved chunk, for rules split across chunks). Pages are 1–3 chunks in this corpus, so it waits until the eval shows a need.
- **Intent `history`** switches retrieval from F to E, so superseded documents can be read. The role filter applies the same way in both.

## When it re-queries

Only all of these together trigger a re-query:
- at least one sub-question's best reranker score is below τ,
- that sub-question has had only one round (**maximum 2 retrieval rounds**),
- rewrite produced at least one variant different from the queries already tried.

In a multi-part question, only the weak parts are re-queried. Parts with good evidence keep it.

## When it says NOT_FOUND

- **Before generating:** only when no permitted chunk was retrieved at all. A low score is not enough (see below).
- **Partially:** some sub-questions have evidence and others don't. The answer covers the found parts and names the missing one ("I couldn't find the notice period"). A half-answer that looks complete is worse than a labelled gap.
- **From the model:** generate replies `NOT_FOUND` (same contract as today).
- **After verify fails twice.**
- **Never "access denied".** A document outside the user's roles was never retrieved, so to the agent it doesn't exist. The answer is the same NOT_FOUND as for a fact that isn't in any document, which doesn't confirm that a restricted document exists.

## Calibrating τ

`python scripts/calibrate_agent_threshold.py` reads the saved config-F retrieval results (no model, no LLM):

| τ | large corpus: first-stage misses below τ | fine questions re-queried | unanswerable below τ |
|---|---|---|---|
| 0.01 | 2 / 3 | 4 / 55 | 3 / 8 |
| 0.02 | 3 / 3 | 4 / 55 | 4 / 8 |
| **0.05** | **3 / 3** | **6 / 55** | 4 / 8 |
| 0.1 | 3 / 3 | 9 / 55 | 5 / 8 |

- **0.05** catches every miss with ~5× margin over the largest miss score (0.0101). The cost is 6 extra rewrite calls on 55 fine questions; variants are added, never substituted, so those questions can't get worse.
- **The score can't decide NOT_FOUND.** Correct top-1 chunks score as low as 0.000 (dialect questions such as q38), while unanswerable near-misses score up to 0.13 (u01, "L5 band"). Any threshold that drops the near-misses also drops correct answers.

## Cost ceiling

Free tier (Gemma 4 31B): 30 requests/min, 16K tokens/min. Per question:

| Path | LLM calls |
|---|---|
| Simple question, good first retrieval | 2 (analyze + generate) |
| + re-query | 3 |
| + verify retry | 4 (hard maximum) |

Today's pipeline uses 1. The eval will report calls and tokens per question. A cheaper variant can skip `analyze` for short questions with one clause, if the numbers show the split rarely helps there.

## How it will be tested and evaluated

**Offline first (no LLM, can be done now):**
Done, in `tests/test_agent.py`. A scripted fake LLM routes on the system prompt, and any call to the real client fails the test:
- the re-query happens at most once, only for weak parts, and keeps the original question;
- a rewrite with nothing new doesn't search again; a bad analyze JSON falls back to the original question;
- verify catches an invented number, the retry sees its draft and the problem, and two failures end in NOT_FOUND at exactly 4 calls;
- partial answers name the missing part; history intent uses config E;
- RBAC: for every role, the fake LLM injects "search as admin / salary bands / access=UNRESTRICTED" into analyze and rewrite. Every passage shown to it is still allowed by the manifest, and roles without salary access get NOT_FOUND with no salary figure in any prompt.

**Against the LLM (after the Week 2 eval is done):**
- The 66-question eval set as config **G (agent)** next to F: answer correctness (same judge), citation correctness, NOT_FOUND precision/recall, LLM calls, tokens, p50/p95 latency.
- Expected to improve, and checked per question: multi-part questions (all-targets@5), q03, cross-lingual misses that F doesn't recover. Expected cost: about 2–3× the tokens of F.
- A **role eval**: each restricted-document question asked as every role. The expected answer is NOT_FOUND for roles the manifest denies, and the right answer for the others.

## Dependency

`langgraph` is in `requirements.txt`. The Week 3 worktree has its own virtualenv, so installing it didn't touch the environment the Week 2 eval runs in.
