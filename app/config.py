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


settings = Settings()
