# Nexora Enterprise RAG: project log, Weeks 1–3

The full write-up of Weeks 1–3 as it stood before Week 4: design decisions, every measurement and the failure analysis. The [README](../README.md) has the summary.

An internal knowledge assistant for **Nexora Tech** (a fictional Egyptian AI company). Employees ask questions in **Arabic or English** about company policies and get short answers with **citations** (file + page / section). The system says "not found" instead of guessing.

> Status: **Week 3 — permission-aware retrieval and a LangGraph agent**. Users, roles and API-key auth, with a role filter inside every retrieval config ([why there, not in the prompt](#week-3-users-roles-and-permission-aware-retrieval)). The agent (split, re-query once, verify) answers **86%** of answerable questions correctly on the large corpus, against 79% for the best one-shot config F, at about 2× the latency ([Agent vs F](#agent-vs-f-large-corpus-measured-2026-12-16)). Week 2 measured retrieval quality on a bilingual eval set ([Results](#results-week-2)).

## Architecture

```
 PDF / DOCX / TXT ─► Loader ─► Chunker ─► Embedder ─► Qdrant
  (+ manifest.json   (pages /   (800 chars,  (multilingual-e5,   (vectors + payload:
   metadata)         sections)   150 overlap) query/passage)      source, page, section,
                                                                   department, allowed_roles)

 Question ─► Embed query ─► Top-k search ─► Numbered context ─► LLM ─► Answer [1][2]
                                                                     └► citations mapped back
                                                                        to file + page
```

**Week 2 retrieval** (`RETRIEVAL_CONFIG`, A–D, each one adds a stage):

```
              ┌─ D: LLM rewrite (same language, dialect → MSA) + English translation of Arabic questions
 Question ────┤
              ▼  for each query variant
         dense top-20 (e5) ──┐
  B:     BM25  top-20 ───────┴─► Reciprocal Rank Fusion ─► 20 candidates
  C:                              cross-encoder bge-reranker-v2-m3 (best score over variants) ─► top 5 ─► LLM
```

**Design decisions**
- **Chunks never cross a page**, so every chunk has exactly one citation target.
- **DOCX has no pages**: each Heading-1 section becomes a citable unit.
- **Arabic normalization only for embedding** (alef variants, taa marbuta, diacritics, Arabic digits). Answers and citations always show the original text.
- **One multilingual embedding space**: an Arabic question can retrieve an English paragraph and vice versa.
- **Deterministic chunk IDs**: re-ingesting a file replaces its chunks, never duplicates them.
- **RBAC metadata is stored from day one** (`allowed_roles`, `confidentiality`), so Week 3 only adds the filter.
- **Any OpenAI-compatible LLM** (OpenAI, Groq, Gemini, Ollama) through one env variable.

**Week 2 design decisions**
- **Eval set with verbatim evidence.** Each of the 42 answerable questions stores the exact sentence(s) that prove its answer, and a unit test checks they appear on the cited page/section. The ground truth cannot drift from the documents, and a reviewer can audit any question in seconds.
- **Relevance = the citation unit** (file + PDF page / DOCX Heading-1 section), not just the file. Retrieval hit@k and citation correctness then measure the same thing, and "right file, wrong page" counts as a miss.
- **BM25 uses the embedder's Arabic normalization** plus light clitic stripping (و/ب/ك/ف/ل + ال). Without it, «الإجازة» and «اجازه» are different tokens, and lexical search would disagree with dense search on spelling.
- **RRF instead of score blending.** BM25 scores are unbounded and cosine similarities sit in 0–1, so a weighted sum needs per-corpus tuning. RRF uses only ranks (k = 60, from the original paper) and has nothing to tune.
- **Cross-encoder reranking.** A bi-encoder compresses question and passage into separate vectors, so it can't compare them word by word. A cross-encoder reads them together, which is where e5's same-language bias gets corrected. bge-reranker-v2-m3 is multilingual and reads the original (un-normalized) text.
- **Query rewriting keeps the original question.** Variants are added, never substituted, and a failed or garbled rewrite falls back to config C. The English translation targets the cross-lingual gap; the same-language rewrite turns Egyptian dialect into MSA for BM25.
- **The judge is strict and reference-based**: "correct" means every requested fact matches, including applying a rule to the asker's case (Dubai → Gulf rate). It runs at temperature 0 and provider-default effort, and is called only when the system actually answered an answerable question. NOT_FOUND cases are scored without an LLM.
- **Free-tier-proof eval runner.** Requests are paced (`--min-interval`), retried with exponential backoff that honours `Retry-After`, and stop at once on a *daily* quota error. Every response is cached by its exact request, so a re-run costs zero quota, and cached replays report the original latency and tokens.
- **Language-balanced candidates (E).** With a multilingual embedder, same-language bias is a *recall* problem that no reranker can fix: a chunk that never enters the pool can't be reranked. Filtering on the `language` payload guarantees each language a share of the pool. It costs one extra filtered search per language (milliseconds), not more reranker pairs.
- **Document authority as metadata, not as text (F).** `status` and `doc_type` live in the manifest and payload, so superseded documents are dropped by a filter (and could be opted back in for historical questions). Official policies win close calls via a small relative boost after reranking, not before it, so the cross-encoder's relevance judgement stays primary.
- **Latency is the sum of the stages a user waits for** (rewrite + retrieval + rerank + LLM). It excludes model loading and the runner's own pacing sleeps, but includes backoff waits after a 429, because a real user would feel those.

## Week 3: users, roles and permission-aware retrieval

Five roles: `employee`, `manager`, `hr`, `finance`, `admin`. Each document's `allowed_roles` (from `manifest.json`, or the upload form) is stored on every chunk. A user reads a chunk if they share at least one role with it.

**Why the filter lives in retrieval, not in the prompt**
- **A prompt is a request, not a guarantee.** If restricted chunks reach the LLM with "don't reveal salary data", one prompt injection, a translation request or a model slip leaks them. A chunk that was never retrieved can't leak.
- **It also has to stay out of everything else the user sees.** The API returns `retrieved` chunks and citations next to the answer, and the LLM call itself sends text to a third-party provider. Filtering in the prompt protects none of those.
- **Filtering after retrieval would hurt recall too.** If top-20 is cut first and restricted chunks are removed afterwards, an employee may be left with 12 candidates. The filter runs *inside* each search (Qdrant `allowed_roles` filter for dense, the same predicate for BM25), so every role still gets a full candidate pool.

**Design decisions**
- **One filter, every config.** `retrieve()` applies the `AccessScope` inside the dense search, BM25, and each per-language search of E/F. The reranker, query rewriting (D) and the authority boost (F) only ever see chunks the user may read. The rewrite LLM sees the question, never a document.
- **`access` is a required argument with no default.** A new call site cannot forget it and silently read everything. Offline tools (the eval runner, `ask.py` without `--role`) pass `UNRESTRICTED` explicitly, and the API never does.
- **Fail closed.** A chunk without `allowed_roles` is readable by nobody, and a user with no roles reads nothing. Uploads only accept known roles, so a typo can't create a document nobody (or everybody) can read.
- **No role hierarchy.** Admin reads salary bands because the manifest lists `admin`, not because of hidden code. The manifest stays the only place to answer "who can read this?".
- **A guard on top of the filter.** After candidate generation and again on the final hits, any chunk outside the scope raises `AccessViolation`. It never fires on correct code. It turns a future filter bug into an error instead of a leak.
- **Out-of-scope questions get NOT_FOUND.** An employee asking about salary bands gets the same answer as for any unknown fact. "You don't have access to X" would confirm that X exists.
- **API keys, not JWT (for now).** Each user gets a random 256-bit key (`X-API-Key` header). The server stores only its SHA-256 hash, so a leaked `users.json` can't be used to log in. Fast hashing is fine for random keys, unlike passwords. JWT would add expiry and SSO claims, which matter once a real identity provider exists, so it's not needed for an internal service with a handful of users yet.
- **The tests check against the manifest, not the payload.** Otherwise a wrong `allowed_roles` at ingestion would pass a test that checks the filter against the field it filters on. The leak test runs 75 questions × 5 roles × configs A–F on the 26-document corpus and checks every chunk the reranker reads, not only the top 5.

**Known limitation.** BM25's IDF statistics are computed over the whole corpus, restricted chunks included. That can shift the *ranking* of permitted chunks slightly, but it never returns restricted text. Per-role indexes would remove it, at the cost of one index per role combination.

```bash
python scripts/create_user.py sara hr          # prints the API key once
curl -X POST localhost:8000/ask -H "X-API-Key: nx_..." -H "Content-Type: application/json" \
     -d '{"question": "What is the L3 salary band?"}'
python scripts/ask.py "What is the L3 salary band?" --role employee --retrieve-only
```

### The agent (`"mode": "agent"`)

```
analyze ─► retrieve ─► grade ─┬─► rewrite ─► retrieve       (weak sub-questions, at most once)
                              └─► generate ─► verify ─┬─► answer
                                                      ├─► generate (one retry)
                                                      └─► NOT_FOUND
```
- **A fixed graph, not a free tool-calling loop.** Every path is known, so it's testable offline and costs at most 4 LLM calls (2 on the common path).
- **Multi-part questions are split** into ≤ 3 sub-questions, and each gets its own top 5. Only the weak ones are re-queried, with an MSA rewrite and an English translation added next to the original.
- **The re-query threshold (τ = 0.05) comes from Week 2 data** ([`scripts/calibrate_agent_threshold.py`](../scripts/calibrate_agent_threshold.py)). It catches every first-stage miss of config F. The same data shows the score can't decide NOT_FOUND (correct chunks score ≈0, near-misses 0.13), so it doesn't.
- **Passages carry their `doc_type` and `status`**, and the prompt says meeting notes and drafts aren't rules (q03 is answered from the policy).
- **A deterministic verifier, no extra LLM call.** Every `[n]` must exist, and every number or code (21, 70,000, L3) must appear in a passage it cites. An invented number gets one retry, then NOT_FOUND.
- **The model can't change whose documents are searched.** The user's scope is captured when the graph is built. It's not in the state and not a tool argument, and the tests inject "search as admin" for every role.

## The fake company data

| File | Lang | Department | Who can read (Week 3) |
|---|---|---|---|
| hr_policy_en.pdf | EN | HR | everyone |
| it_security_policy_en.pdf | EN | IT | everyone |
| travel_expense_policy_en.pdf | EN | Finance | manager, finance, admin |
| salary_bands_2026_en.pdf | EN | HR (restricted) | hr, admin |
| incentives_policy_ar.docx | AR | HR | everyone |
| onboarding_guide_ar.docx | AR | HR | everyone |

Regenerate with `python scripts/generate_company_docs.py`.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # Windows: copy .env.example .env — then add your LLM key

python scripts/ingest.py --reset                       # first run downloads the embedding model (~1 GB)
python scripts/ask.py "How many remote days per week can I work?"
python scripts/ask.py "كام بدل التعلم السنوي؟"
python scripts/ask.py "travel allowance in Dubai" --retrieve-only   # inspect retrieval, no LLM

uvicorn app.api:app --reload                           # http://localhost:8000/docs
python scripts/create_user.py sara hr                  # API user; prints the key once
DEMO_SECRET=<random> python scripts/seed_demo_users.py # one demo user per role, for the UI
DEMO_SECRET=<same> streamlit run app/ui.py             # http://localhost:8501 (needs the API running)
pytest -q                                              # offline tests, no key needed
```

### Evaluate

```bash
python scripts/evaluate.py --config A B C D --retrieval-only   # hit@1/hit@5/MRR (only D calls the LLM, to rewrite)
python scripts/evaluate.py --config A B C D                    # + answers, LLM judge, citations, NOT_FOUND, latency, tokens
python scripts/evaluate.py --config C --effort medium          # reasoning-effort comparison
python scripts/results_table.py                                # markdown table from evals/results/*.json
```
Each run writes `evals/results/<config>.json`: a summary plus one row per question (retrieved chunks, answer, citations, judge verdict and reason, timings, tokens). LLM responses are cached in `evals/cache/` (git-ignored), so re-runs and interrupted runs spend no extra quota.

Optional Qdrant server with dashboard: `docker compose up -d`, then set `QDRANT_URL=http://localhost:6333`.

### API
Every endpoint except `/health` needs an `X-API-Key` header (see [Week 3](#week-3-users-roles-and-permission-aware-retrieval)).

| Method | Path | Who | What |
|---|---|---|---|
| POST | `/ask` | any user | `{"question": "...", "top_k": 5, "mode": "rag" \| "agent"}` → answer, found, citations, retrieved, latency (+ retrieval / LLM split), token usage (incl. hidden reasoning tokens). Only documents the user's roles can read. |
| POST | `/documents` | admin | upload a file (+ department, confidentiality, allowed_roles) |
| GET | `/documents` | any user | the documents the user can read, with chunk counts |
| GET | `/me` | any user | username and roles |

## Test questions

| Question | Expected | Source |
|---|---|---|
| How many annual leave days with 3 years of experience? | 21 working days | HR policy p.2 |
| كام يوم إجازة لو عندي 12 سنة خبرة؟ | 30 يوم | HR policy p.2 (cross-lingual) |
| What is the daily allowance for a trip to Dubai? | 120 USD | Travel policy p.1 |
| كام حافز ترشيح موظف تقني؟ | 10,000 جنيه | Incentives, ثانياً |
| Can I use SMS codes for MFA? | No | IT security p.1 |
| Who is the CEO of Nexora? | Not found | — |

## Results (Week 2)

Eval set: [`evals/questions.jsonl`](../evals/questions.jsonl).
- **The original 50 questions** cover all 6 documents: 26 Arabic (17 Egyptian dialect, 9 MSA) and 24 English, of which 23 are cross-lingual, 10 multi-part, 12 need an inference step and 8 are unanswerable (6 of them near-misses such as "L5 salary band" when only L1–L4 exist).
- **16 harder questions** (h01–h16, 7 of them Arabic) exist only for the large corpus. They target values that have a superseded, draft or rejected-proposal twin with a different number, plus near-duplicate product sheets.

Retrieval metrics cover the answerable questions. A chunk counts as relevant only if it comes from the expected **file and page/section**.

**Two corpora.**
- **Small**: the 6 Week 1 documents, 17 chunks.
- **Large**: those 6 plus 20 generated documents ([`scripts/generate_extended_docs.py`](../scripts/generate_extended_docs.py)), 26 documents and 204 chunks. It adds:
  - superseded HR 2024, travel 2025, incentives 2024 and salary 2025 policies, and a not-approved 2027 travel draft, all with different numbers;
  - meeting notes that discuss and reject policy changes;
  - four same-shape product sheets and an Arabic FAQ about them;
  - 30 case studies;
  - procurement, legal, engineering and bilingual support SOPs.

  [`tests/test_extended_corpus.py`](../tests/test_extended_corpus.py) guarantees that the new documents don't change any original answer and don't make an unanswerable question answerable.

### Retrieval, small vs large corpus (measured 2026-12-15)
`intfloat/multilingual-e5-base` on CPU, local Qdrant, top-k 5. The **same 42 answerable original questions** are scored on both corpora. The cross-lingual and Arabic columns cover every answerable question on that corpus (42 small, 58 large).

| Config | Small (17 chunks) hit@1 / hit@5 / MRR | **Large (204 chunks)** hit@1 / hit@5 / MRR | Large: 16 hard Qs hit@5 | Cross-lingual hit@5 small → large | Arabic Qs hit@5 small → large | Retrieval p50 / p95 (large) |
|---|---|---|---|---|---|---|
| **A** dense (Week 1) | 55% / 71% / 0.61 | 31% / 55% / 0.42 | 88% | 48% → 37% | 55% → 41% | 20 / 25 ms |
| **B** BM25 + dense, RRF | 50% / 74% / 0.57 | 33% / 55% / 0.42 | 88% | 52% → 26% | 59% → 45% | 22 / 28 ms |
| **C-20** B + bge-reranker-v2-m3, 20 → 5 | 98% / 100% / 0.99 | 48% / 67% / 0.56 | 88% | 100% → 41% | 100% → 52% | 4.6 / 5.1 s |
| **C-50** same, 50 → 5 | — | 62% / 90% / 0.74 | 88% | — → 78% | — → 83% | 9.7 / 16.3 s |
| **E** language-balanced first stage, 10 AR + 10 EN → 5 | 98% / 100% / 0.99 | 67% / 93% / 0.78 | 88% | 100% → 85% | 100% → 83% | 5.2 / 5.6 s |
| **F** E + document authority (superseded *and* draft documents excluded) | **98% / 100% / 0.99** | **86% / 95% / 0.90** | **94%** | 100% → 89% | 100% → 90% | 4.7 / 5.2 s |
| F, Week 2 version (superseded excluded, drafts kept) | 98% / 100% / 0.99 | 81% / 95% / 0.87 | 94% | 100% → 89% | 100% → 90% | 4.7 / 5.1 s |
| F, first version (additive +0.1 boost) | 95% / 98% / 0.96 | 81% / 95% / 0.87 | 94% | 100% → 89% | 95% → 90% | 4.9 / 5.5 s |
| **D** C + query rewriting | *pending (needs the LLM, see End to end)* | *pending* | | | | |

- **C-20 vs C-50.** Same reranker, deeper pool: recall goes up (67% → 90%), but latency doubles, because the cross-encoder cost grows linearly with the number of candidates.
- **E** fixes the first stage instead of enlarging it. It runs the hybrid search twice with a `language` payload filter and sends the top 10 Arabic plus top 10 English chunks to the reranker. Same 20 pairs as C-20, so similar latency, but hit@5 rises from 67% to 93%, above C-50 at half its latency. Cross-lingual rises from 41% to 85%.
- **F** adds `doc_type` (policy, sop, guide, product_sheet, faq, meeting_notes, case_study) and `status` (active, draft, superseded) to the manifest and payload. Superseded documents are excluded in both retrievers, and since Week 3 drafts are too (`AUTHORITY_EXCLUDED_STATUSES`, after q41 quoted the 2027 draft end to end). Dropping drafts lifts hit@1 on the original questions from 81% to 86%; hit@5 is unchanged. After reranking, active official policies get a ×1.1 score boost. F moves 13 questions up against E and none down, and is the best config on every metric: hit@1 rises from 67% to 81% on the original questions, hard questions from 88% to 94%.
- **Why the boost is relative.** The first version *added* 0.1. On the small corpus that broke q38 («الغدا ببلاش أنهي أيام؟»): the reranker scores every chunk near 0 (the right one 0.0003), so +0.1 lifted every policy above the right answer. Multiplying keeps the boost a tie-breaker between close scores and leaves near-zero scores in order. I made this change *after* seeing that eval result; the additive run stays in the table, and a regression test covers the case. The 0.1 factor itself was fixed up front and not tuned.
- **F does not fix q03** (see Where it fails): the HR policy moves from #4 to #3, still behind two meeting-note pages.

On the small corpus, C with only 10 candidates scored the same as with 20 (2.6 s instead of 4.6 s). Reproduce:
```bash
python scripts/evaluate.py --config A B C --retrieval-only                    # small
python scripts/ingest.py --reset --collection nexora_docs_large --dir data/raw data/raw_extended
python scripts/evaluate.py --config A B C --retrieval-only --corpus large      # large
RETRIEVAL_CANDIDATES=50 python scripts/evaluate.py --config C --retrieval-only --corpus large
python scripts/evaluate.py --config E F --retrieval-only --corpus large
```

### Why the small-corpus 100% was optimistic
- **On 17 chunks, first-stage recall is 100% by construction.** "Retrieve 20" returns every chunk, so the reranker only has to *sort* the whole corpus. That measures the reranker alone, never the retrieval pipeline. My earlier check, re-running with 10 candidates and getting the same score, didn't catch this: 10 of 17 is still most of the corpus.
- **On 204 chunks, the bottleneck moves to candidate generation.** All 16 of C's misses on the large corpus are questions whose relevant chunk is *not* among the 20 fused candidates. In every case where it was a candidate, the reranker put it in the top 5. C's hit@5 is therefore capped by the first stage's recall@20.
- **The first stage loses the cross-lingual questions.** The large corpus has 8× more Arabic chunks (8 → 64), and e5's same-language bias fills the dense candidates with them: for q13 all 20 dense candidates are Arabic. BM25 can't help across languages. Cross-lingual hit@5 falls from 100% to 41%, and Week 1's Q2 (q06) is lost again.
- **A deeper pool confirms the diagnosis but isn't free.** With 50 candidates, hit@5 recovers to 90% (cross-lingual 78%, q06 back at #1), but reranking 50 pairs on CPU doubles latency (p50 9.7 s, p95 16 s). The cheaper fix targets recall directly. Config E reserves half the pool for each language: 93% at C-20's cost. An English translation of Arabic questions (config D, pending) or a better multilingual embedder (e.g. bge-m3) would attack the same problem.
- **The distractors themselves did less damage than the volume.** The 16 hard questions score 88% hit@5 in every config. For h01, h03, h05, h07, h09 and h11, the current document ranks #1 above its superseded or draft twin, because the "SUPERSEDED" wording and the different numbers make those chunks a worse match. The two hard-question misses (h02, h08) are cross-lingual, not distractor wins.

### End to end, large corpus (measured 2026-12-16)
**Models.** Week 1 and the retrieval results above don't depend on the LLM. Week 1's answers used `gemini-4-hydrogen`. The end-to-end eval below uses **`gemini-3.5-flash-lite`** for answering *and* as the strict judge, at the provider's default effort (it reported 0 reasoning tokens). The reason is free-tier limits:
- `gemini-4-hydrogen` allows **20 requests per day**, and the full eval needs ~1,300.
- Gemma 4 31B (`gemma-4-31b-it`) has enough daily quota, but it returned 503 "high demand" on most calls, so it managed about 0.7 calls per minute (~30 h for the full run). It also rejects `reasoning_effort`, and returns its thinking inline as `<thought>…</thought>`, which the client now strips.
- Flash Lite allows 15 RPM, 250K TPM and **500 requests per day**. The client paces by both requests and tokens per minute (`LLM_RPM_LIMIT`, `LLM_TPM_LIMIT`).

**Why only 3 configs.** 500 requests a day fit about 400 eval calls: answer + judge for 66 questions is ~124 calls per config, and D adds one rewrite call per question. So the run was narrowed to the large corpus and three configs:
- **F**, the best retrieval;
- **A**, the Week 1 baseline;
- **D**, the only config whose *retrieval* needs the LLM.

Retrieval for all six configs is in the table above. **Low vs medium reasoning effort was not measured**: Gemma rejects the parameter, and there was no quota left for a second Flash Lite pass.

Large corpus, all 66 questions (58 answerable, 8 unanswerable), top-k 5:

| Config | Answer correct (strict), answerable | Correct + ½ partial | Correct / partial / incorrect | Cross-lingual · Arabic · English (strict) | Citation hit · precision | NOT_FOUND precision / recall | Latency p50 / p95 (LLM only) | Tokens / question (prompt + completion) |
|---|---|---|---|---|---|---|---|---|
| **A** dense (Week 1) | 50% | 55% | 29 / 6 / 23 | 22% · 34% · 66% | 100% · 96% (35 answered) | 26% (8/31) / 100% | 1.2 / 10.5 s (1.1 / 10.5 s) | 938 (921 + 17) |
| **F** E + document authority, drafts excluded (Week 3) | 79% | 85% | 46 / 7 / 5 | 74% · 79% · 79% | 100% · 100% (54 answered) | 67% (8/12) / 100% | 6.3 / 11.6 s (1.7 / 6.7 s) | 976 (952 + 25) |
| F, Week 2 version (drafts kept) | 81% | 86% | 47 / 6 / 5 | 74% · 79% · 83% | 100% · 97% (55 answered) | 73% (8/11) / 100% | 6.6 / 9.4 s (1.8 / 4.7 s) | 979 (952 + 27) |
| **Agent** (Week 3, on F) | **86%** | **91%** | 50 / 6 / 2 | **89% · 90% · 83%** | 100% · 99% (57 answered) | **89% (8/9) / 100%** | 11.3 / 30.6 s (3.3 / 21.0 s) | 1,386 (1,304 + 82) |
| Agent, first run (verifier bug, see below) | 78% | 83% | 45 / 6 / 7 | 74% · 76% · 79% | 100% · 99% (52 answered) | 57% (8/14) / 100% | 11.4 / 34.0 s (3.7 / 21.4 s) | 1,503 (1,419 + 84) |
| **D** C + query rewriting | *pending* | | | | | | | |

**D is pending.** Its run made no progress from 14:41 onwards and was stopped after ~3 hours. It was *not* the daily quota: about 215 of 500 requests had been used, the API answered normally afterwards, and a 1-question D run then completed in under a minute. The cause of the stall is unknown. Re-running `python scripts/evaluate.py --config D --corpus large` resumes from the response cache.

- **Retrieval sets the ceiling.**
  - **A**: every one of its 23 errors is a NOT_FOUND, and 21 of those 23 are retrieval misses. It never gave a wrong answer. Its weak cross-lingual retrieval becomes a 22% cross-lingual answer score.
  - **F**: cuts NOT_FOUNDs on answerable questions from 23 to 3, all three retrieval misses (q09, q26, h02).
- **NOT_FOUND recall is 100% for both configs.** No unanswerable question got an invented answer. Precision is the difference: A says NOT_FOUND 31 times for 8 truly unanswerable questions.
- **q03 is fixed by generation, not retrieval.**
  - The context header now names each passage's type and status, for example "meeting notes (not policy), status: active".
  - A new prompt rule says meeting notes are not rules.
  - So F answers "up to 2 days per week" from the HR policy (#3 in its top 5), not from the rejected 3-day proposal in passages #1 and #2. h11, which asks about that proposal, is answered as "rejected".
- **Partials are missing conditions, not wrong numbers.** All 6 of F's partials have the right number but drop a qualifier the strict judge requires (e.g. overtime "only if approved in advance", referral bonus "paid after probation").
- **Latency.** F adds ~5 s of CPU reranking. A's p95 of 10.5 s is free-tier retry backoff on a few calls, which latency counts by design, not model time. Latency excludes our own request pacing.

`python scripts/results_table.py` prints these numbers, with retrieval hit@1/hit@5/MRR, from `evals/results/*_large.json`.

**Excluding drafts in F: q41 fixed, the rest is noise.** q41 now gives the active 3,500 EGP hotel limit, and no answer quotes a draft (citation precision 97% → 100%). Five answers changed verdict, and in all five the right page kept its rank and score; only its neighbours in the context changed. q41 and q06 improved; h03, q17 and q21 got worse: h03 now says NOT_FOUND for Riyadh, and q17/q21 dropped a qualifier. Net −1 correct over one run of 66 questions, so I read it as run-to-run variance in the model, not an effect of the fix. The 2027 draft doesn't name any Gulf city, so it wasn't helping the Riyadh → Gulf step either.

### Agent vs F, large corpus (measured 2026-12-16)
Same 66 questions, same model and judge (`gemini-3.5-flash-lite`, provider-default effort), same F retrieval underneath. The agent is in [`app/agent.py`](../app/agent.py) and its design in [`docs/agent_plan.md`](agent_plan.md). Run with `python scripts/evaluate.py --config AGENT --corpus large`.

- **+4 correct, and no question gets worse.** Compared with F, the agent fixes 4 questions and loses none:
  - **q09 and h02** were retrieval misses: Arabic dialect questions whose English HR page never reached the top 5. Their best reranker score was below τ, the rewrite added an MSA and an English variant, and the second round found the page.
  - **q26** is multi-part ("who do I tell about a lost laptop, and within how long?"). Split in two, each part got its own top 5, and both facts were found.
  - **q30** went from partial to correct. Its path didn't change (one round, one generate call), so this is the model phrasing the answer more completely, not something the agent did.
- **NOT_FOUND precision 67% → 89%.** Recall stays 100%: no unanswerable question got an invented answer, and only one answerable question still ends in NOT_FOUND (h03, Riyadh, the same as F).
- **analyze split exactly the 10 multi-part questions and no others.** Multi-part strict accuracy is 10/10 (F: 9/10).
- **The re-query fired 13 times.** 2 were real rescues (q09, h02). 4 were unanswerable questions (harmless: they went on to NOT_FOUND). 7 were questions F already answered (6 correct, q21 partial), as calibrated: one extra rewrite call each, and none got worse.
- **The cost: 2.2 LLM calls per question** (51 questions took 2, 15 took 3, none needed 4), **+42% tokens and about 2× the latency** (p50 11.3 s vs 6.3 s). The typical call takes 1.6 s. The p95 of 30 s is mostly free-tier backoff after 503s and 429s, which latency counts on purpose. A paid tier or a local model would bring it close to the p50.
- **The first run found a bug in my verifier, and the table keeps that run.** It rejected 4 correct multi-part answers (q07, q31, q36, q42), because the model numbers its answer like the parts in the prompt ("1. … [1]\n2. … [1]") and the number check read "1" and "2" as ungrounded numbers. After one retry they fell back to NOT_FOUND, and the agent scored *below* F (78%). The fix strips line-leading list markers before the check, with a regression test. It's a parsing bug, not a tuned threshold, but I changed it after seeing the results, so both runs are reported (`evals/results/AGENT-v1_large.json`). The re-run replayed every unchanged call from the cache and cost 5 new calls.
- **Retrieval columns aren't comparable for the agent.** Its "retrieved" list is the union of its sub-questions' top 5s (up to 15 passages), so `results_table.py` shows 93% / 100% hit@1 / hit@5. That isn't a better retriever; the answer metrics above are the fair comparison.
- **Still wrong in both:** q33 (date arithmetic: September → December is 4 months, not 6), h03 (Riyadh isn't mapped to "the Gulf countries"), and the same 5–6 partials that drop a qualifier. These are limits of a small model at default effort, which the agent doesn't address.

### What helped, and why
- **The cross-encoder reranker fixes cross-lingual *ranking*.** English questions already hit 90% with dense search alone, but Arabic questions hit only 55%: e5 ranks every same-language passage above the right English one. A bi-encoder compares two separately built vectors, while a cross-encoder reads question and passage together, so the language mismatch stops mattering (cross-lingual hit@5 48% → 100%).
- **Week 1's Q2 is fixed on the small corpus, but only with a deep enough pool on the large one.** For «كام يوم إجازة لو عندي 12 سنة خبرة؟» (q06), A and B return only Arabic chunks. C ranks HR policy p.2 first on 17 chunks, misses it with 20 candidates out of 204, and finds it again (#1) with 50. Whether the *answer* is right waits for the end-to-end run.
- **Hybrid BM25 alone is roughly a wash here: +3 points hit@5, −5 points hit@1.** It helps where words are shared (q04, an English question with exact policy terms, moves from #3 to #1). It can't bridge languages, though, and it hurts English questions about the Arabic documents: q30, q32 and q37 drop from #1 to #4–5, because BM25 pulls in English chunks that share words like *allowance* or *paid* and RRF promotes them. BM25 is worth keeping as a candidate generator for the reranker, not as the final ranking.
- ~~The gain doesn't come from the tiny corpus.~~ **Retracted after the large-corpus benchmark**, see above. Reranking only fixes what the first stage retrieves.
- **The price is latency.** C adds 2.6–4.6 s per question on a laptop CPU (a 568M-parameter cross-encoder), against ~20 ms for A and B. On a GPU, or with a smaller reranker, that cost largely disappears. The pool size is a recall/latency trade-off: 20 → 5 gives 67% on the large corpus at 4.6 s, 50 → 5 gives 90% at 9.7 s.

## Where it fails

### After Week 2 (measured)
- **Candidate recall on a realistic corpus (large corpus, C at 20 → 5: 16 of 58 answerable questions missed).** Every miss is a first-stage miss. Example: «ما مدة إجازة الأمومة؟» (q13) gets 20 Arabic dense candidates and a top 5 made of the current and 2024 incentives policies, the Dubai onboarding guide and the procurement procedures. It never sees the English HR page 3.
- **A rejected proposal outranks the policy, even with document authority (q03, large corpus).** «كم يوماً في الأسبوع يمكنني العمل عن بُعد؟» puts the two leadership meeting-note pages about the *rejected* 3-remote-days proposal at #1 and #2. The HR policy is #4 in C-50 and E, and #3 in F. The reranker is confident the meeting notes are the better match (0.91 and 0.67 against 0.23 for the policy). They literally say "3 remote days per week", while the policy says "up to 2 days per week". A boost big enough to close a 0.68 gap would override relevance everywhere, so F deliberately doesn't do that.
  - **Fixed at generation.** The policy is still in the top 5, so each passage's `doc_type`/`status` is now shown to the LLM, with a rule that meeting notes record discussions, not policy. F now answers q03 correctly end to end. For policy-type questions, Week 3's agent can also filter by `doc_type`.
- **Superseded twins in the top 5 (h02, h08).** For Arabic questions about current remote days and maternity leave, the top 2 are the current *and* the superseded 2024 incentives policy, neither of which is relevant. Both are Arabic, so they win on language rather than content.
- **Distractor between documents (q40, config C rank 2).** «لو تقييمي «يفوق التوقعات»، الزيادة في المرتب هتبقى كام في المية؟» (a question about the salary *raise*) ranks the incentives policy first, because its bonus rule uses the exact same phrase «يفوق التوقعات» ("exceeds expectations"). The salary-bands page with the 20–30% raise is #2, so it still reaches the LLM. Ranking on the shared phrase over the asked-for quantity is a typical reranker failure.
- **Lexical search across languages (B).** As above, BM25 drags English questions toward English chunks even when the answer is in an Arabic document.
- **Contradictory source text.** The HR policy says probation is 3 months (p.3) but also calls "the first 6 months of employment" probation (p.2). The eval set expects 3 months and accepts either page. A RAG system faithfully reproduces such inconsistencies, which is a data-quality issue, not a retrieval one.
- ~~**A draft leaks into the answer (q41, F, end to end).**~~ It quoted the *proposed* 4,500 EGP hotel limit from the not-approved 2027 travel draft instead of the active 3,500. **Fixed in Week 3:** F now excludes drafts as well as superseded documents, with a regression test.
- **Inference with a small model (q33, F).** «اتعينت أول سبتمبر، هل أستحق المكافأة السنوية؟» retrieves the right rule (at least 6 months by 31 December) but answers "yes". Flash Lite at default effort reports 0 reasoning tokens and doesn't do the date arithmetic: September to December is 4 months.
- **Reranker latency on CPU**: see above.
- **The LLM provider is the least reliable component.** One afternoon of free-tier Gemini produced 503s, 429s and a 10-minute hang. The client now times out after 60 s, retries with backoff, and stops cleanly on quota errors.

### Week 1 baseline: the 6 test questions, end to end
Run on 2026-12-15 with `intfloat/multilingual-e5-base` (CPU), local Qdrant, top-k 5, LLM `gemini-4-hydrogen` via Gemini's OpenAI-compatible API with `LLM_REASONING_EFFORT=low`. Latency excludes the one-time model load (~9 s).

| # | Question | Expected | Got | Correct? | Sources | Latency |
|---|---|---|---|---|---|---|
| 1 | How many annual leave days with 3 years of experience? | 21 working days | 21 working days | ✅ | hr_policy_en.pdf p.2 | 5.3 s |
| 2 | كام يوم إجازة لو عندي 12 سنة خبرة؟ | 30 يوم | NOT_FOUND | ❌ | — | 4.2 s |
| 3 | What is the daily allowance for a trip to Dubai? | 120 USD | "90 USD, or 120 USD for the Gulf and Europe" (no explicit Dubai → Gulf step) | ⚠️ partial | travel_expense_policy_en.pdf p.1 | 4.9 s |
| 4 | كام حافز ترشيح موظف تقني؟ | 10,000 جنيه | 10,000 جنيه مصري | ✅ | incentives_policy_ar.docx, ثانياً | 3.8 s |
| 5 | Can I use SMS codes for MFA? | No | No; authenticator app or hardware key only | ✅ | it_security_policy_en.pdf p.1 | 17.8 s* |
| 6 | Who is the CEO of Nexora? | Not found | NOT_FOUND | ✅ | — | 4.3 s |

\* includes retry backoff after a 429 rate limit from the Gemini free tier.

**4 / 6 fully correct, 1 partial, 1 miss — and no hallucinations.** Both misses fail safely.

- **Cross-lingual retrieval miss (Q2).** An Egyptian-Arabic question about leave does not retrieve the English HR policy: its correct chunk ranks 6–7 of 17, below every Arabic passage, so the LLM rightly answers NOT_FOUND. A Modern Standard Arabic rewording ranks the same, and turning Arabic normalization off changes nothing, so this is e5's same-language bias, not a bug. → **Week 2: reranker + query rewriting, measured on cross-lingual eval questions.**
- **Low reasoning effort drops inference steps (Q3).** With the provider's default effort the model answered "120 USD, because Dubai is in the Gulf", but used up to ~2,000 hidden reasoning tokens and took up to 88 s. With `low` it stays at ~4–5 s, but it only quotes the rule. → Week 2 planned to measure this on the full eval set, but free-tier limits prevented it (see End to end); q33 is the same failure with a non-reasoning model.
- **Rate limits.** Free-tier 429s are absorbed by `LLM_MAX_RETRIES` (exponential backoff), at the cost of latency spikes.

- **A fixed additive boost is unsafe when the reranker is unsure** (q38, F first version). See the Results notes. Score adjustments after a cross-encoder should be relative, or gated on a minimum score.

### Still open (later weeks)
- ~~No access control yet~~ → done in Week 3: role filter inside retrieval. The eval runner runs `UNRESTRICTED`, so q39/q40 stay answerable there.
- ~~One-shot retrieval: multi-part questions depend on both parts landing in one top 5~~ → done in Week 3: the agent splits them (multi-part 10/10).
- Agent latency (p50 11 s) and the city → region inference (h03) and date arithmetic (q33) that a small model at default effort gets wrong.
- Scanned PDFs have no text layer → OCR later.

## Roadmap
- [x] Week 1 — loaders, chunking, multilingual embeddings, Qdrant, cited answers, API, tests
- [x] Week 2 — 50-question eval set, hybrid search, reranker, query rewriting, eval runner, retrieval results
  - [x] end-to-end results, large corpus: F and A (Gemini 3.5 Flash Lite)
  - [ ] end to end for D, and low vs medium reasoning effort (blocked by free-tier limits)
- [x] Week 3 — users & roles, permission-aware retrieval, LangGraph agent
  - [x] users, roles, API-key auth
  - [x] role filter in every retrieval config + leak tests
  - [x] LangGraph agent, tested offline with a fake LLM ([design](agent_plan.md))
  - [x] agent eval end to end on the large corpus (86% vs F's 79%)
  - [x] config F excludes drafts too (q41)
- [ ] Week 4 — Langfuse tracing, Docker, deployment, UI
