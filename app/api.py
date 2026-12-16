"""FastAPI service.

    uvicorn app.api:app --reload
    open http://localhost:8000/docs
"""
from __future__ import annotations

import json
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import tracing
from app.access import AccessScope
from app.auth import ROLES, User, current_user, require_admin, validate_roles
from app.ingest import ingest_file
from app.loaders import SUPPORTED_EXTENSIONS
from app.rag import answer_question
from app.vectorstore import VectorStore



@asynccontextmanager
async def lifespan(_: FastAPI):
    # WARMUP=1 loads the embedder, BM25 index and reranker at startup (~30-60 s on CPU), so the
    # first user doesn't wait for them. Off by default: tests and `--reload` start instantly.
    if os.getenv("WARMUP", "0") == "1":
        from app.retrieval import get_config, warm_up
        warm_up(get_config(), VectorStore())
    yield
    tracing.flush()  # Langfuse sends in the background; don't drop the last traces on shutdown


app = FastAPI(title="Nexora Enterprise RAG", version="0.4.0 (week 4)", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, examples=["كام يوم إجازة سنوية ليا لو عندي 3 سنين خبرة؟"])
    top_k: int | None = Field(None, ge=1, le=20)
    # rag: one retrieval + one LLM call. agent: LangGraph agent (split, re-query, verify), 2-4 LLM calls
    mode: Literal["rag", "agent"] = "rag"


def get_store() -> VectorStore:
    """FastAPI dependency; tests override it with an in-memory store."""
    return VectorStore()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/me")
def me(user: User = Depends(current_user)) -> dict:
    return {"username": user.username, "roles": list(user.roles)}


@app.get("/documents")
def documents(user: User = Depends(current_user), store: VectorStore = Depends(get_store)) -> list[dict]:
    return store.list_documents(AccessScope.for_user(user).allows)


@app.post("/documents")
async def upload_document(
    file: UploadFile = File(...),
    department: str = Form("General"),
    confidentiality: str = Form("internal"),
    allowed_roles: str = Form(json.dumps(list(ROLES))),
    user: User = Depends(require_admin),
    store: VectorStore = Depends(get_store),
) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type {suffix}. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")
    try:
        roles = list(validate_roles(json.loads(allowed_roles)))
    except (json.JSONDecodeError, TypeError, ValueError):
        raise HTTPException(400, f"allowed_roles must be a non-empty JSON list of {list(ROLES)}, e.g. [\"hr\",\"admin\"]")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(file.filename).name
        path.write_bytes(await file.read())
        try:
            report = ingest_file(path, {
                "title": path.stem, "department": department,
                "confidentiality": confidentiality, "allowed_roles": roles,
            }, store)
        except ValueError as e:
            raise HTTPException(422, str(e))
    return report.__dict__


@app.post("/ask")
def ask(req: AskRequest, user: User = Depends(current_user), store: VectorStore = Depends(get_store)) -> dict:
    access = AccessScope.for_user(user)
    with tracing.question_trace(req.question, user=user.username, roles=user.roles, mode=req.mode) as trace:
        try:
            if req.mode == "agent":
                from app.agent import run_agent  # langgraph is only imported when the agent is used
                result = run_agent(req.question, access=access, store=store, top_k=req.top_k).to_dict()
            else:
                result = answer_question(req.question, req.top_k, store, access=access).to_dict()
        except RuntimeError as e:  # e.g. missing LLM key
            raise HTTPException(500, str(e))
        usage = result.get("usage") or {}
        trace.update(output=tracing.content({"answer": result["answer"]}), metadata={
            "found": result["found"], "latency_ms": result["latency_ms"], "timings_ms": result.get("timings"),
            "llm_calls": result.get("llm_calls", 1 if usage.get("total_tokens") else 0),
            "total_tokens": usage.get("total_tokens"), "cited": [c["source"] for c in result["citations"]],
        })
        result["trace_id"] = tracing.current_trace_id()
    return result
