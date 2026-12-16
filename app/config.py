"""All settings come from environment variables (or a .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # Data
    raw_data_dir: Path = field(default_factory=lambda: ROOT_DIR / os.getenv("RAW_DATA_DIR", "data/raw"))

    # Chunking (characters, not tokens: simple and language-agnostic)
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))

    # Embeddings: "sentence-transformers" (real) or "hash" (offline tests only)
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "sentence-transformers")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")

    # Vector store: QDRANT_URL for a server (Docker), otherwise a local folder
    qdrant_url: str | None = os.getenv("QDRANT_URL") or None
    qdrant_path: Path = field(default_factory=lambda: ROOT_DIR / os.getenv("QDRANT_PATH", "qdrant_data"))
    collection: str = os.getenv("QDRANT_COLLECTION", "nexora_docs")

    # Retrieval
    top_k: int = int(os.getenv("TOP_K", "5"))
    # A = dense, B = hybrid BM25 + dense (RRF), C = B + reranker, D = C + query rewriting,
    # E = C with a language-balanced first stage, F = E + document authority (status / doc_type)
    retrieval_config: str = os.getenv("RETRIEVAL_CONFIG", "A").upper()
    # Candidates per retriever before fusion / reranking ("retrieve 20 -> top 5")
    candidate_k: int = int(os.getenv("RETRIEVAL_CANDIDATES", "20"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    # E / F: candidates per language (Arabic + English) in the language-balanced first stage
    per_lang_k: int = int(os.getenv("RETRIEVAL_PER_LANGUAGE", "10"))
    # F: an active official policy's reranker score is multiplied by (1 + this). 0.1 was fixed
    # up front, not tuned on the eval set, so the eval stays a fair test of it.
    authority_boost: float = float(os.getenv("AUTHORITY_BOOST", "0.1"))
    # F: document statuses left out of retrieval entirely (drafts are not approved rules either)
    authority_excluded_statuses: tuple[str, ...] = tuple(
        s.strip() for s in os.getenv("AUTHORITY_EXCLUDED_STATUSES", "superseded,draft").split(",") if s.strip())
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

    # Agent (Week 3). tau: re-query a sub-question whose best reranker score is below it. 0.05 catches
    # every first-stage miss of config F in Week 2 (max miss score 0.0101) and re-queries 6/55 fine
    # questions; see scripts/calibrate_agent_threshold.py. The score never decides NOT_FOUND.
    agent_config: str = os.getenv("AGENT_RETRIEVAL_CONFIG", "F").upper()
    agent_requery_threshold: float = float(os.getenv("AGENT_REQUERY_THRESHOLD", "0.05"))
    agent_max_rounds: int = int(os.getenv("AGENT_MAX_ROUNDS", "2"))
    agent_max_subquestions: int = int(os.getenv("AGENT_MAX_SUBQUESTIONS", "3"))

    # LLM: any OpenAI-compatible endpoint (OpenAI, Groq, Gemini, Ollama, ...)
    llm_base_url: str | None = os.getenv("LLM_BASE_URL") or None
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    # Hidden "thinking" budget for answering (none/low/medium/high). Empty = provider default.
    # Answers are short lookups over 5 passages, so low effort keeps latency down; the
    # Week 2 judge deliberately does not use this setting and keeps the default.
    llm_reasoning_effort: str | None = os.getenv("LLM_REASONING_EFFORT") or None
    llm_max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "6"))
    # Per-request timeout: an overloaded provider can hang for minutes; better to retry
    llm_timeout_s: float = float(os.getenv("LLM_TIMEOUT_S", "60"))
    # Minimum seconds between two real LLM requests (0 = no pacing). Evals set this so a
    # 50-question run does not burst past free-tier requests-per-minute limits.
    llm_min_interval_s: float = float(os.getenv("LLM_MIN_INTERVAL_S", "0"))
    # Provider per-minute limits (0 = off). Pacing by tokens matters on free tiers: Gemma 4 31B
    # allows 30 requests but only 16K tokens per minute, about 13 RAG calls.
    llm_rpm_limit: int = int(os.getenv("LLM_RPM_LIMIT", "0"))
    llm_tpm_limit: int = int(os.getenv("LLM_TPM_LIMIT", "0"))
    # tokens reserved for the answer when estimating a request's size before sending it
    llm_completion_reserve: int = int(os.getenv("LLM_COMPLETION_RESERVE", "300"))

    # Public-demo backstop: at most this many real LLM requests per UTC day (0 = no cap). Persisted
    # in LLM_USAGE_FILE when set, so a restart doesn't reset it. See app/limits.py for per-IP limits.
    llm_daily_call_cap: int = int(os.getenv("LLM_DAILY_CALL_CAP", "0") or 0)
    llm_usage_file: Path | None = field(default_factory=lambda: Path(os.environ["LLM_USAGE_FILE"])
                                        if os.getenv("LLM_USAGE_FILE") else None)

    # LLM-as-judge for evals. Defaults to the answering model, at temperature 0 and the
    # provider-default reasoning effort (a grader should think, not be fast).
    judge_model: str = os.getenv("JUDGE_MODEL") or os.getenv("LLM_MODEL", "gpt-4o-mini")


settings = Settings()
