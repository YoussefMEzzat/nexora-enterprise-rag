# Nexora Enterprise RAG

An internal knowledge assistant for **Nexora Tech** (a fictional Egyptian AI company). Employees ask questions in **Arabic or English** about company policies and get short answers with **citations** (file + page / section). The system says "not found" instead of guessing.

> Status: **Week 2 — measured retrieval quality**. A 50-question bilingual eval set, hybrid BM25 + dense search, a cross-encoder reranker and query rewriting, each measured against the Week 1 baseline (see [Results](#results-week-2)). RBAC and the agent loop come in Weeks 3–4.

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
- **Latency is the sum of the stages a user waits for** (rewrite + retrieval + rerank + LLM). It excludes model loading and the runner's own pacing sleeps, but includes backoff waits after a 429, because a real user would feel those.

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
| Method | Path | What |
|---|---|---|
| POST | `/ask` | `{"question": "...", "top_k": 5}` → answer, found, citations, retrieved, latency (+ retrieval / LLM split), token usage (incl. hidden reasoning tokens) |
| POST | `/documents` | upload a file (+ department, confidentiality, allowed_roles) |
| GET | `/documents` | list ingested documents and chunk counts |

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

Eval set: [`evals/questions.jsonl`](evals/questions.jsonl).
- **The original 50 questions** cover all 6 documents: 26 Arabic (17 Egyptian dialect, 9 MSA) and 24 English, of which 23 are cross-lingual, 10 multi-part, 12 need an inference step and 8 are unanswerable (6 of them near-misses such as "L5 salary band" when only L1–L4 exist).
- **16 harder questions** (h01–h16, 7 of them Arabic) exist only for the large corpus. They target values that have a superseded, draft or rejected-proposal twin with a different number, plus near-duplicate product sheets.

Retrieval metrics cover the answerable questions. A chunk counts as relevant only if it comes from the expected **file and page/section**.

**Two corpora.**
- **Small**: the 6 Week 1 documents, 17 chunks.
- **Large**: those 6 plus 20 generated documents ([`scripts/generate_extended_docs.py`](scripts/generate_extended_docs.py)), 26 documents and 204 chunks. It adds:
  - superseded HR 2024, travel 2025, incentives 2024 and salary 2025 policies, and a not-approved 2027 travel draft, all with different numbers;
  - meeting notes that discuss and reject policy changes;
  - four same-shape product sheets and an Arabic FAQ about them;
  - 30 case studies;
  - procurement, legal, engineering and bilingual support SOPs.

  [`tests/test_extended_corpus.py`](tests/test_extended_corpus.py) guarantees that the new documents don't change any original answer and don't make an unanswerable question answerable.

### Retrieval, small vs large corpus (measured 2026-12-15)
`intfloat/multilingual-e5-base` on CPU, local Qdrant, top-k 5, candidates per retriever 20. The **same 42 answerable original questions** are scored on both corpora.

| Config | Small (17 chunks) hit@1 / hit@5 / MRR | **Large (204 chunks)** hit@1 / hit@5 / MRR | Large: 16 hard Qs hit@5 | Cross-lingual hit@5 small → large | Arabic Qs hit@5 small → large | Retrieval p50 (large) |
|---|---|---|---|---|---|---|
| **A** dense (Week 1) | 55% / 71% / 0.61 | 31% / 55% / 0.42 | 88% | 48% → 37% | 55% → 41% | 20 ms |
| **B** BM25 + dense, RRF | 50% / 74% / 0.57 | 33% / 55% / 0.42 | 88% | 52% → 26% | 59% → 45% | 22 ms |
| **C** B + bge-reranker-v2-m3, 20 → 5 | **98% / 100% / 0.99** | 48% / 67% / 0.56 | 88% | 100% → 41% | 100% → 52% | 4.6 s |
| C with a deeper pool, 50 → 5 | — | **62% / 90% / 0.74** | 88% | — → 78% | — → 83% | 9.7 s (p95 16 s) |
| **D** C + query rewriting | *pending (LLM outage)* | *pending* | | | | |

On the small corpus, C with only 10 candidates scored the same as with 20 (2.6 s instead of 4.6 s). Reproduce:
```bash
python scripts/evaluate.py --config A B C --retrieval-only                    # small
python scripts/ingest.py --reset --collection nexora_docs_large --dir data/raw data/raw_extended
python scripts/evaluate.py --config A B C --retrieval-only --corpus large      # large
RETRIEVAL_CANDIDATES=50 python scripts/evaluate.py --config C --retrieval-only --corpus large
```

### Why the small-corpus 100% was optimistic
- **On 17 chunks, first-stage recall is 100% by construction.** "Retrieve 20" returns every chunk, so the reranker only has to *sort* the whole corpus. That measures the reranker alone, never the retrieval pipeline. My earlier check, re-running with 10 candidates and getting the same score, didn't catch this: 10 of 17 is still most of the corpus.
- **On 204 chunks, the bottleneck moves to candidate generation.** All 16 of C's misses on the large corpus are questions whose relevant chunk is *not* among the 20 fused candidates. In every case where it was a candidate, the reranker put it in the top 5. C's hit@5 is therefore capped by the first stage's recall@20.
- **The first stage loses the cross-lingual questions.** The large corpus has 8× more Arabic chunks (8 → 64), and e5's same-language bias fills the dense candidates with them: for q13 all 20 dense candidates are Arabic. BM25 can't help across languages. Cross-lingual hit@5 falls from 100% to 41%, and Week 1's Q2 (q06) is lost again.
- **A deeper pool confirms the diagnosis but isn't free.** With 50 candidates, hit@5 recovers to 90% (cross-lingual 78%, q06 back at #1), but reranking 50 pairs on CPU doubles latency (p50 9.7 s, p95 16 s). The cheaper fix targets recall directly: an English translation of Arabic questions puts English chunks into the pool (config D, pending), or a better multilingual embedder (e.g. bge-m3).
- **The distractors themselves did less damage than the volume.** The 16 hard questions score 88% hit@5 in every config. For h01, h03, h05, h07, h09 and h11, the current document ranks #1 above its superseded or draft twin, because the "SUPERSEDED" wording and the different numbers make those chunks a worse match. The two hard-question misses (h02, h08) are cross-lingual, not distractor wins.

### End to end (pending)
Answer correctness (LLM judge), citation correctness, NOT_FOUND precision/recall, latency p50/p95 and tokens for A–D, plus reasoning effort `low` vs `medium` on the best config, are **pending**. On 2026-12-15 the Gemini endpoint (`gemini-4-hydrogen`) returned 503 *"model is currently experiencing high demand"*, then 429, even after backoff. One request hung for 10 minutes, which is why the client now has a 60 s timeout. Re-running `python scripts/evaluate.py --config A B C D` resumes from the response cache; `python scripts/results_table.py` then prints the table that goes here.

### What helped, and why
- **The cross-encoder reranker fixes cross-lingual *ranking*.** English questions already hit 90% with dense search alone, but Arabic questions hit only 55%: e5 ranks every same-language passage above the right English one. A bi-encoder compares two separately built vectors, while a cross-encoder reads question and passage together, so the language mismatch stops mattering (cross-lingual hit@5 48% → 100%).
- **Week 1's Q2 is fixed on the small corpus, but only with a deep enough pool on the large one.** For «كام يوم إجازة لو عندي 12 سنة خبرة؟» (q06), A and B return only Arabic chunks. C ranks HR policy p.2 first on 17 chunks, misses it with 20 candidates out of 204, and finds it again (#1) with 50. Whether the *answer* is right waits for the end-to-end run.
- **Hybrid BM25 alone is roughly a wash here: +3 points hit@5, −5 points hit@1.** It helps where words are shared (q04, an English question with exact policy terms, moves from #3 to #1). It can't bridge languages, though, and it hurts English questions about the Arabic documents: q30, q32 and q37 drop from #1 to #4–5, because BM25 pulls in English chunks that share words like *allowance* or *paid* and RRF promotes them. BM25 is worth keeping as a candidate generator for the reranker, not as the final ranking.
- ~~The gain doesn't come from the tiny corpus.~~ **Retracted after the large-corpus benchmark**, see above. Reranking only fixes what the first stage retrieves.
- **The price is latency.** C adds 2.6–4.6 s per question on a laptop CPU (a 568M-parameter cross-encoder), against ~20 ms for A and B. On a GPU, or with a smaller reranker, that cost largely disappears. The pool size is a recall/latency trade-off: 20 → 5 gives 67% on the large corpus at 4.6 s, 50 → 5 gives 90% at 9.7 s.

## Where it fails

### After Week 2 (measured)
- **Candidate recall on a realistic corpus (large corpus, C at 20 → 5: 16 of 58 answerable questions missed).** Every miss is a first-stage miss. Example: «ما مدة إجازة الأمومة؟» (q13) gets 20 Arabic dense candidates and a top 5 made of the current and 2024 incentives policies, the Dubai onboarding guide and the procurement procedures. It never sees the English HR page 3.
- **A rejected proposal outranks the policy (q03, large corpus, 50 → 5).** «كم يوماً في الأسبوع يمكنني العمل عن بُعد؟» puts the two leadership meeting-note pages about the *rejected* 3-remote-days proposal at #1 and #2, and the HR policy at #4. They match "remote days per week" better than the policy text does. Metadata such as `status` and `department` should reach the ranker (Week 3), and the LLM has to be told that meeting notes are not policy.
- **Superseded twins in the top 5 (h02, h08).** For Arabic questions about current remote days and maternity leave, the top 2 are the current *and* the superseded 2024 incentives policy, neither of which is relevant. Both are Arabic, so they win on language rather than content.
- **Distractor between documents (q40, config C rank 2).** «لو تقييمي «يفوق التوقعات»، الزيادة في المرتب هتبقى كام في المية؟» (a question about the salary *raise*) ranks the incentives policy first, because its bonus rule uses the exact same phrase «يفوق التوقعات» ("exceeds expectations"). The salary-bands page with the 20–30% raise is #2, so it still reaches the LLM. Ranking on the shared phrase over the asked-for quantity is a typical reranker failure.
- **Lexical search across languages (B).** As above, BM25 drags English questions toward English chunks even when the answer is in an Arabic document.
- **Contradictory source text.** The HR policy says probation is 3 months (p.3) but also calls "the first 6 months of employment" probation (p.2). The eval set expects 3 months and accepts either page. A RAG system faithfully reproduces such inconsistencies, which is a data-quality issue, not a retrieval one.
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
- **Low reasoning effort drops inference steps (Q3).** With the provider's default effort the model answered "120 USD, because Dubai is in the Gulf", but used up to ~2,000 hidden reasoning tokens and took up to 88 s. With `low` it stays at ~4–5 s, but it only quotes the rule. → Week 2 measures this trade-off on the full eval set instead of one question.
- **Rate limits.** Free-tier 429s are absorbed by `LLM_MAX_RETRIES` (exponential backoff), at the cost of latency spikes.

### Still open (later weeks)
- No access control yet: anyone can retrieve salary bands (q39, q40 are answerable today) → **Week 3: RBAC filter in retrieval**.
- One-shot retrieval: multi-part questions spanning two documents depend on both parts landing in one top-5 → **Week 3: agent loop**.
- Scanned PDFs have no text layer → OCR later.

## Roadmap
- [x] Week 1 — loaders, chunking, multilingual embeddings, Qdrant, cited answers, API, tests
- [x] Week 2 — 50-question eval set, hybrid search, reranker, query rewriting, eval runner, retrieval results
  - [ ] end-to-end results table (pending: LLM provider outage)
- [ ] Week 3 — users & roles, permission-aware retrieval, LangGraph agent
- [ ] Week 4 — Langfuse tracing, Docker, deployment, UI
