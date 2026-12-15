# Nexora Enterprise RAG

An internal knowledge assistant for **Nexora Tech** (a fictional Egyptian AI company). Employees ask questions in **Arabic or English** about company policies and get short answers with **citations** (file + page / section). The system says "not found" instead of guessing.

> Status: **Week 1 — baseline RAG**. Hybrid search, reranking, evals, RBAC and the agent loop come in Weeks 2–4.

## Architecture (Week 1)

```
 PDF / DOCX / TXT ─► Loader ─► Chunker ─► Embedder ─► Qdrant
  (+ manifest.json   (pages /   (800 chars,  (multilingual-e5,   (vectors + payload:
   metadata)         sections)   150 overlap) query/passage)      source, page, section,
                                                                   department, allowed_roles)

 Question ─► Embed query ─► Top-k search ─► Numbered context ─► LLM ─► Answer [1][2]
                                                                     └► citations mapped back
                                                                        to file + page
```

**Design decisions**
- **Chunks never cross a page**, so every chunk has exactly one citation target.
- **DOCX has no pages**: each Heading-1 section becomes a citable unit.
- **Arabic normalization only for embedding** (alef variants, taa marbuta, diacritics, Arabic digits). Answers and citations always show the original text.
- **One multilingual embedding space**: an Arabic question can retrieve an English paragraph and vice versa.
- **Deterministic chunk IDs**: re-ingesting a file replaces its chunks, never duplicates them.
- **RBAC metadata is stored from day one** (`allowed_roles`, `confidentiality`), so Week 3 only adds the filter.
- **Any OpenAI-compatible LLM** (OpenAI, Groq, Gemini, Ollama) through one env variable.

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

## Where it fails (Week 1 baseline)

### Measured: the 6 test questions, end to end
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

### Expected, to be measured in Week 2
- Pure vector search can miss exact terms (policy numbers, "L3") → **Week 2: hybrid BM25 + dense**.
- Top-k sometimes contains near-duplicates and weak matches → **Week 2: reranker**.
- No access control yet: anyone can retrieve salary bands → **Week 3: RBAC filter in retrieval**.
- One-shot retrieval: multi-part questions ("leave AND travel allowance") get half an answer → **Week 3: agent loop**.
- Scanned PDFs have no text layer → OCR later.

## Roadmap
- [x] Week 1 — loaders, chunking, multilingual embeddings, Qdrant, cited answers, API, tests
- [ ] Week 2 — hybrid search, reranker, 50-question eval set, metrics table
- [ ] Week 3 — users & roles, permission-aware retrieval, LangGraph agent
- [ ] Week 4 — Langfuse tracing, Docker, deployment, UI
