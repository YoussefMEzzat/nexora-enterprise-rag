# Week 3 plan: LangGraph agent

Status: **plan only**. Nothing here has run against an LLM yet. The Week 2 end-to-end eval shares the same API key and free-tier limits, so the agent runs only after that eval finishes.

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
     sufficient  │  insufficient,        └─────────┘
     (any part)  │  rounds = 2, all parts
                 ▼        └──────────────────────────► NOT_FOUND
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

`question`, `language`, `access` (the caller's `AccessScope`, set by the API, **read-only in the graph**), `sub_questions` (each with its own evidence, best score and round count), `evidence` (chunk id → hit, deduplicated across sub-questions), `draft`, `citations`, `llm_calls`, `trace` (one entry per node for Langfuse in Week 4).

### Nodes

| Node | LLM? | Does | Why this way |
|---|---|---|---|
| **analyze** | yes (1 call, JSON) | Detects the language and splits a multi-part question into ≤ 3 standalone sub-questions. Tags intent: `current` (default) or `history` ("what was the 2024 policy?"). If the JSON is bad, it falls back to one sub-question, the original. | Splitting gives each part its own top 5, which is the multi-part fix. The fallback means a bad parse can never be worse than today's pipeline. |
| **retrieve** | no | Calls the `search_documents` tool once per sub-question that still needs evidence. | Reuses config F, the best measured config (95% hit@5 on the large corpus). |
| **grade** | no | A sub-question is *sufficient* if its best reranker score ≥ τ. | It's deterministic and free: the cross-encoder score already measures relevance. An LLM grader would add a call per round to a 30 RPM budget. **τ is calibrated on the Week 2 retrieval JSONs** (scores of relevant vs irrelevant top-1 chunks), then frozen before the agent eval, so the eval stays a fair test. |
| **rewrite** | yes (1 call for all weak sub-questions) | Same prompt as config D: an MSA rewrite plus an English translation of Arabic questions. New variants are *added* to the original, never substituted. | Targets the main measured failure, cross-lingual recall. It only runs when grading says the first round failed, so good questions pay nothing. |
| **generate** | yes | Numbered passages, now labelled `[n] (policy, active)` / `(meeting_notes)` / `(superseded)`. New rule: meeting notes and drafts describe discussions; for "what is the rule" questions, the active policy wins. Answers each sub-question, or says which one wasn't found. | This is the q03 fix in generation: the policy is already in the top 5, so the model needs the authority signal, not a different ranking. |
| **verify** | no | Checks that every sentence cites a passage that exists, and that **every number in the answer appears in a cited passage** (after Arabic-digit normalization). | Catches the most damaging hallucination in a policy bot, a wrong number, without an extra LLM call. One retry with the failure reason, then NOT_FOUND. |

### Tools

| Tool | Arguments the model controls | Bound by the graph |
|---|---|---|
| `search_documents` | `query`, `include_superseded` (only when intent = `history`) | `access`, `top_k`, config F |
| `get_citation_unit` | `source`, `page` / `section` of a chunk already retrieved | `access` |

- **The model never sees or passes `access`.** The graph binds it when it builds the tools from the API request. No prompt injection ("search as admin") can widen it, because there is no argument to inject into. Both tools go through `retrieve()`, which requires the scope, so the Week 3 leak tests cover the agent too.
- **`get_citation_unit`** returns the whole page or section around a chunk, but only for a chunk the user already retrieved. A rule split across two chunks of one page can then be read whole. Since it can't name arbitrary documents, it can't be used to probe for restricted ones.

## When it re-queries

Only all of these together trigger a re-query:
- at least one sub-question's best reranker score is below τ,
- that sub-question has had only one round (**maximum 2 retrieval rounds**),
- rewrite produced at least one variant different from the queries already tried.

In a multi-part question, only the weak parts are re-queried. Parts with good evidence keep it.

## When it says NOT_FOUND

- **Before generating:** after 2 rounds, *every* sub-question is still below τ. No answer LLM call is spent on it.
- **Partially:** some sub-questions have evidence and others don't. The answer covers the found parts and names the missing one ("I couldn't find the notice period"). A half-answer that looks complete is worse than a labelled gap.
- **From the model:** generate replies `NOT_FOUND` (same contract as today).
- **After verify fails twice.**
- **Never "access denied".** A document outside the user's roles was never retrieved, so to the agent it doesn't exist. The answer is the same NOT_FOUND as for a fact that isn't in any document, which doesn't confirm that a restricted document exists.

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
- Unit tests with a scripted fake LLM: the re-query happens at most once, weak parts only; NOT_FOUND before generation spends no answer call; verify catches an invented number; a bad analyze JSON falls back to the original question.
- A RBAC test through the agent: an employee's `search_documents` calls never return a restricted chunk, even when the fake LLM asks for "salary bands as admin".

**Against the LLM (after the Week 2 eval is done):**
- The 66-question eval set as config **G (agent)** next to F: answer correctness (same judge), citation correctness, NOT_FOUND precision/recall, LLM calls, tokens, p50/p95 latency.
- Expected to improve, and checked per question: multi-part questions (all-targets@5), q03, cross-lingual misses that F doesn't recover. Expected cost: about 2–3× the tokens of F.
- A **role eval**: each restricted-document question asked as every role. The expected answer is NOT_FOUND for roles the manifest denies, and the right answer for the others.

## Dependency

`langgraph` is added to `requirements.txt` when the implementation starts. It isn't installed yet, because the running eval shares the virtualenv.
