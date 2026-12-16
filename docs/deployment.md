# Deployment plan: free public demo on Hugging Face Spaces

Status: **prepared, not deployed.** Nothing has been pushed to Hugging Face and no account was
created. `scripts/prepare_space.py` builds the folder to push; the steps below are for you to run.

## Why Hugging Face Spaces (Docker SDK)

- **Free CPU tier fits the stack**: 2 vCPU and 16 GB RAM hold the e5 embedder and the 568M-parameter
  reranker in memory, and the Docker SDK runs our existing image unchanged.
- **The alternatives cost memory or money.** Render's and Fly's free tiers have 256–512 MB RAM (the
  reranker alone needs ~2.5 GB); Streamlit Community Cloud can't run the FastAPI service next to the UI.
- **Trade-offs**: a free Space sleeps after 48 h without visitors (the first visit then waits ~1–2 min),
  answers take ~5 s of CPU reranking, and the disk is not persistent (see below).

## What the Space runs

One container in `all` mode ([docker/entrypoint.sh](../docker/entrypoint.sh)):

```
visitor ─► HF proxy ─► Streamlit UI :7860 ─► API 127.0.0.1:8000 ─► Qdrant (embedded) + LLM provider
                       (demo sign-in,        (auth, role filter, limits, LLM call cap)
                        forwards client IP)
```

- **The API listens on localhost only.** The UI is the only way in, so nobody can call `/ask`
  directly with a demo key and skip the UI.
- **Models are baked into the image** (`PRELOAD_MODELS=1`), because free Spaces lose their disk on
  restart: otherwise each restart downloads ~3 GB. The index (204 chunks) is rebuilt at start-up in ~1–2 min.

## Protecting the LLM key

| Layer | Setting (Space default) | What it stops |
|---|---|---|
| Per-IP burst | `RATE_LIMIT_PER_IP_MINUTE=4` | a script hammering the demo |
| Per-IP hourly | `RATE_LIMIT_PER_IP_HOUR=20` | one visitor using up the day's budget |
| Global daily questions | `DAILY_QUESTION_CAP=150` | many visitors together |
| **Global daily LLM calls** | `LLM_DAILY_CALL_CAP=300` | everything: counted in `app/llm.py` before *every* real request (answers, agent steps, rewrites, retries), so no code path can exceed it |
| Question length | 1,000 characters | huge prompts |
| Provider | Gemini free tier, 500 requests/day | the last backstop, outside our code |

- **Why both a question cap and a call cap.** The question cap gives visitors a clear message early.
  The call cap is the hard guarantee: an agent question costs 2–4 calls, and retries count too.
- **300 calls fit inside the 500/day free quota** with room left for your own development use. Better
  still, create a **separate Google AI Studio project and key for the demo**, so the demo can never
  spend the quota you use for evals.
- **Client IP behind the proxy.** Hugging Face's proxy appends the visitor's address to
  `X-Forwarded-For`. The UI (`UI_BEHIND_PROXY=1`) uses the *last* entry, the one the proxy wrote; entries
  to its left come from the client and can be forged. The API trusts `X-Forwarded-For` only from
  `TRUSTED_PROXIES` (the loopback, i.e. the UI in the same container).
- **Known limit: counters live in memory** (and `LLM_USAGE_FILE` on an ephemeral disk), so a Space
  restart resets them. A restart takes minutes and isn't something visitors can trigger; the provider's
  own daily quota still applies. A paid persistent disk (`/data`) would make the call cap survive restarts.
- **Limits are checked after authentication** and rejected questions aren't counted, so invalid
  requests can't spend the budget.

## Never exposing restricted documents

Three independent layers, each enough on its own for the demo employee:

1. **Restricted documents are not in the demo index at all**: `INGEST_ARGS="--exclude-confidentiality restricted"`
   skips both salary-band documents at ingestion. No role and no bug in the filter can retrieve text that
   was never indexed.
2. **Only `employee` and `manager` demo users exist** (`DEMO_ROLES`). Seeding removes demo users of other
   roles, so an `hr` or `admin` demo key doesn't authenticate even if someone derives one.
3. **The Week 3 role filter** still runs inside every retrieval: the employee can't read the travel policy
   or the HR meeting notes, which *are* in the index for the manager role.

Plus: uploads are disabled (`ALLOW_UPLOADS=0`), and `DEMO_SECRET` stays server-side (the UI uses demo
keys on the server and never sends them to the browser). Tests: [tests/test_limits.py](../tests/test_limits.py).

## Steps (yours to run)

1. **Create the Space** (needs a Hugging Face account): New Space → SDK **Docker** → template *Blank* →
   hardware *CPU basic (free)* → visibility *Public*.
2. **Settings → Variables and secrets → New secret**:
   - `LLM_API_KEY`: a key for the demo (ideally its own project, see above)
   - `LLM_BASE_URL`: `https://generativelanguage.googleapis.com/v1beta/openai/`
   - `LLM_MODEL`: `gemini-3.5-flash-lite`
   - `LLM_RPM_LIMIT` = `15`, `LLM_TPM_LIMIT` = `250000` (client-side pacing for the free tier)
   - optional `DEMO_SECRET` (long random string; without it a new one is generated at each start, which is fine)
   - optional `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`, and consider
     `LANGFUSE_CAPTURE_CONTENT=0` for public traffic
3. **Build the folder and push it**:
   ```bash
   python scripts/prepare_space.py build/space
   cd build/space
   git init -b main && git lfs install && git add . && git commit -m "Nexora demo"
   git remote add space https://huggingface.co/spaces/<you>/nexora-rag
   git push space main        # asks for a Hugging Face access token with write scope
   ```
4. The first build takes ~10–15 min (torch, models). Then open the Space, sign in as the demo employee
   and check the sidebar: no salary bands, no travel policy.
5. To redeploy: re-run step 3 into a fresh folder, or copy the changed files and push.

The defaults above are baked into the Space's Dockerfile, so a Space with only the LLM secrets set
is already protected; Space variables override them (e.g. `DAILY_QUESTION_CAP=50`).
