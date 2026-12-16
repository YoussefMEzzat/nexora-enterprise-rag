# Nexora Enterprise RAG

**An internal knowledge assistant that answers company-policy questions in Arabic or English, cites the exact page, only reads the documents your role may see, and says "not found" instead of guessing.**

Built for **Nexora Tech**, a fictional Egyptian AI company, over 26 bilingual documents with realistic traps: superseded policies, a draft with different numbers, meeting notes that discuss rejected proposals, and restricted salary data. Every claim below is measured on a 66-question eval set ([how](docs/project_log.md#results-week-2)).

- **Bilingual, cross-lingual retrieval**: an Egyptian-dialect question finds the answer in an English PDF.
- **Permission-aware**: the role filter runs *inside* retrieval, so restricted text never reaches the prompt, the citations or the LLM provider.
- **Two modes**: one-shot RAG (1 LLM call) or a LangGraph agent that splits multi-part questions, re-queries weak ones once, and verifies every number it cites.
- **A product, not a notebook**: Streamlit UI, FastAPI, optional Langfuse tracing, one Docker image, and a rate-limited public-demo setup.

## Architecture

```mermaid
flowchart TB
    subgraph ingest["Ingestion (at container start)"]
        direction LR
        D["PDF / DOCX<br/>+ manifest.json<br/>(roles, status, doc type)"] --> CH["Chunker<br/>800 chars, never<br/>crosses a page"]
        CH --> EM["multilingual-e5<br/>embeddings"]
        EM --> Q[("Qdrant<br/>vectors + payload")]
    end

    UI["Streamlit UI<br/>demo user per role"] -- "X-API-Key" --> API["FastAPI /ask<br/>auth · rate limits · trace"]
    API -- "mode=rag" --> R
    API -- "mode=agent" --> AG["LangGraph agent<br/>analyze → retrieve → grade<br/>→ rewrite → generate → verify"]
    AG --> R["Retrieval (config F)<br/>BM25 + dense, 10 AR + 10 EN<br/>no superseded / draft docs"]
    R -- "role filter inside<br/>every search" --> Q
    R --> RR["bge-reranker-v2-m3<br/>× 1.1 for active policies"]
    RR --> LLM["LLM<br/>(any OpenAI-compatible API)"]
    LLM --> ANS["Answer [1][2]<br/>+ file · page / section"]
    API -.-> LF["Langfuse<br/>(optional)"]
```

## Key results

Large corpus (26 documents, 204 chunks), 66 questions (58 answerable, 8 unanswerable), answers and strict LLM judge by `gemini-3.5-flash-lite`, measured 2026-12-16.

| | **A** dense baseline (Week 1) | **F** hybrid + reranker + document authority | **Agent** on F (Week 3) |
|---|---|---|---|
| Retrieval hit@5 (right file *and* page) | 55% | 95% | — ¹ |
| **Answer correct (strict)**, answerable | 50% | 79% | **86%** |
| Correct + ½ partial | 55% | 85% | **91%** |
| Cross-lingual questions correct | 22% | 74% | **89%** |
| NOT_FOUND precision / recall | 26% / 100% | 67% / 100% | **89% / 100%** |
| Citation precision | 96% | 100% | 99% |
| LLM calls per question | 1 | 1 | 2.2 |
| Latency p50 / p95 | 1.2 / 10.5 s | 6.3 / 11.6 s | 11.3 / 30.6 s |
| Tokens per question | 938 | 976 | 1,386 |

- **NOT_FOUND recall is 100% in every config**: no unanswerable question got an invented answer.
- **Retrieval set the ceiling**: A never gave a wrong answer, but 21 of its 23 errors were NOT_FOUNDs caused by retrieval misses; F's language-balanced candidates and reranker fixed most of them.
- **The agent fixed 4 questions and broke none** (two cross-lingual retrieval misses rescued by the re-query, one multi-part question split in two, one rephrasing), at ~2× F's latency.

¹ The agent's "retrieved" list is the union of its sub-questions' top 5s, so hit@5 isn't comparable. Full tables, configs B–E, the small corpus and per-question analysis: [docs/project_log.md](docs/project_log.md).

## How to run

```bash
git clone https://github.com/YoussefMEzzat/nexora-enterprise-rag && cd nexora-enterprise-rag
cp .env.example .env          # then set LLM_API_KEY (and LLM_BASE_URL / LLM_MODEL for your provider)
docker compose up --build     # UI: http://localhost:8501   API docs: http://localhost:8000/docs
```

The first start downloads the embedder and reranker (~3 GB, kept in a volume) and builds the index (~30 s); later starts take seconds. Sign in as any demo role and ask the same question as `employee` and `hr`.

<details>
<summary>Without Docker, evals and tests</summary>

```bash
python -m venv .venv && .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/ingest.py --reset --dir data/raw data/raw_extended
uvicorn app.api:app                                     # API on :8000
DEMO_SECRET=<random> python scripts/seed_demo_users.py  # one demo user per role
DEMO_SECRET=<same> streamlit run app/ui.py              # UI on :8501
python scripts/ask.py "كام يوم إجازة لو عندي 12 سنة خبرة؟" --role employee
python scripts/evaluate.py --config F --corpus large    # eval (cached; re-runs cost no quota)
pytest -q                                               # 145 offline tests: no LLM key, no model download
```
</details>

## Design decisions

**Retrieval (Week 2)**
- **Language-balanced candidates.** e5 ranks same-language chunks first, so an Arabic question's top 20 was all Arabic. Reserving 10 slots per language before reranking lifted hit@5 on the large corpus from 67% to 93% at the same cost.
- **Document authority as metadata.** Superseded and draft documents are filtered out, and active policies get a ×1.1 score after reranking. Relative, not additive: +0.1 broke a question whose right chunk scored 0.0003.
- **Strict, verbatim eval set.** Each answerable question stores the exact sentence that proves it, and a test checks it's on the cited page, so the ground truth can't drift from the documents.

**Permissions (Week 3)**
- **The role filter lives in retrieval, not the prompt.** A prompt is a request; a chunk that was never retrieved can't leak through an injection, a citation or the LLM provider. `access` is a required argument with no default.
- **Fail closed, and NOT_FOUND for out-of-scope questions.** A chunk without roles is readable by nobody, and "you don't have access to X" would confirm that X exists.

**Agent (Week 3)**
- **A fixed graph, not a free tool loop.** Every path is known, it's testable offline with a fake LLM, and it costs at most 4 LLM calls. The user's scope is captured when the graph is built, so the model can't widen it.
- **A deterministic verifier.** Every number in the answer must appear in a passage it cites; no extra LLM call. One retry, then NOT_FOUND.

**Product (Week 4)**
- **The UI is a thin API client.** It authenticates with an API key like any caller, so roles, limits and tracing are enforced once, in the API. Answers and snippets are HTML-escaped (LLM output can't inject markup), and text direction is chosen by the majority of letters, so an Arabic answer that starts with "L3" still renders right to left.
- **Demo keys derived from a secret (HMAC).** API and UI agree on the demo users without sharing a key file, and the browser never sees a key. Seeding removes demo users for roles a deployment doesn't offer.
- **Tracing is optional and scoped to questions.** Without Langfuse keys nothing is imported. Spans exist only inside an `/ask` trace, so eval runs don't flood Langfuse; retrieval spans carry sources and scores, never chunk text, and `LANGFUSE_CAPTURE_CONTENT=0` keeps prompts out entirely.
- **One CPU image, three modes.** CPU torch from PyTorch's index avoids ~2.5 GB of CUDA. `api` + `ui` for compose; `all` for a single-container host, where the API listens on localhost only and the UI is the only way in. The index is built only if empty, models live in a volume.
- **Defence in depth for the public demo.** Restricted documents aren't indexed at all, only employee and manager demo users exist, and the role filter still applies. The LLM key is protected by per-IP limits, a daily question cap, and a hard daily LLM-call cap counted before every real request. See [docs/deployment.md](docs/deployment.md).

## Tracing (optional)

Create a Langfuse project, then in `.env`:

```
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com     # US region: https://us.cloud.langfuse.com
```

Each question becomes one trace (`ask.rag` or `ask.agent`) with the username as user id, the role as a tag, and spans for `retrieve`, `rerank`, each LLM call (`answer`, or `analyze` / `rewrite` / `generate` with tokens) and the agent's nodes including `agent.verify`; latency, tokens and LLM calls are on the root.

## Where it fails

- **Small-model reasoning.** q33 ("hired 1 September, do I get the annual bonus?") retrieves the right rule (6 months by 31 December) and answers "yes": Flash Lite at default effort doesn't do the date arithmetic. h03 doesn't map Riyadh to "the Gulf countries". The agent doesn't fix either.
- **Dropped qualifiers.** 5–6 answers per config have the right number but omit a condition the strict judge requires ("only if approved in advance", "paid after probation").
- **The reranker trusts wording over authority.** For "how many remote days?" it scores the meeting notes about the *rejected* 3-day proposal at 0.91 and the policy at 0.23. It's fixed at generation (passages are labelled with type and status), not in ranking; a boost large enough to close that gap would override relevance everywhere.
- **Recall still limits one-shot retrieval.** F's remaining retrieval misses are Arabic dialect questions whose answer is on an English HR page, and a multi-part question; the agent recovers them (re-query, split), one-shot RAG can't.
- **Latency.** The reranker adds ~5 s on CPU and the agent doubles it. Free-tier 429/503 backoff pushes the agent's p95 to 30 s; a GPU, a smaller reranker or a paid tier would bring it near the p50.
- **Not measured**: config D (query rewriting) end to end, and low vs medium reasoning effort; both were blocked by free-tier quotas.
- **Known limits**: BM25's IDF is computed over the whole corpus, restricted chunks included (it shifts ranking slightly, never returns restricted text). Demo rate-limit counters reset when a free Space restarts (the provider's daily quota still applies). Scanned PDFs have no text layer (no OCR yet).

Full failure analysis with examples: [docs/project_log.md](docs/project_log.md#where-it-fails).

## Repository

| Path | What |
|---|---|
| `app/` | ingestion, retrieval configs A–F, RAG, agent, auth and roles, API, UI, tracing, limits |
| `scripts/` | ingest, ask, evaluate, results table, users, demo users, Space folder |
| `evals/` | 66 questions with verbatim evidence, results per config |
| `tests/` | 145 offline tests (hash embedder, in-memory Qdrant, fake LLM and reranker) |
| `docs/` | [project log, Weeks 1–3](docs/project_log.md) · [agent design](docs/agent_plan.md) · [deployment plan](docs/deployment.md) |

## Roadmap
- [x] Week 1: loaders, chunking, multilingual embeddings, Qdrant, cited answers, API
- [x] Week 2: eval set, hybrid search, reranker, query rewriting, language-balanced and authority-aware retrieval
- [x] Week 3: users and roles, permission-aware retrieval, LangGraph agent (86% vs 79%)
- [x] Week 4: Streamlit UI, Langfuse tracing, Docker, public-demo protections and deployment plan
- [ ] Deploy the public demo; end-to-end eval of config D and of reasoning effort; OCR for scanned PDFs

MIT License.
