"""FastAPI service.

    uvicorn app.api:app --reload
    open http://localhost:8000/docs
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.ingest import ingest_file
from app.loaders import SUPPORTED_EXTENSIONS
from app.rag import answer_question
from app.vectorstore import VectorStore

app = FastAPI(title="Nexora Enterprise RAG", version="0.1.0 (week 1)")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, examples=["كام يوم إجازة سنوية ليا لو عندي 3 سنين خبرة؟"])
    top_k: int | None = Field(None, ge=1, le=20)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/documents")
def documents() -> list[dict]:
    return VectorStore().list_documents()


@app.post("/documents")
async def upload_document(
    file: UploadFile = File(...),
    department: str = Form("General"),
    confidentiality: str = Form("internal"),
    allowed_roles: str = Form('["employee","manager","hr","finance","admin"]'),
) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type {suffix}. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")
    try:
        roles = json.loads(allowed_roles)
    except json.JSONDecodeError:
        raise HTTPException(400, "allowed_roles must be a JSON list, e.g. [\"hr\",\"admin\"]")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(file.filename).name
        path.write_bytes(await file.read())
        try:
            report = ingest_file(path, {
                "title": path.stem, "department": department,
                "confidentiality": confidentiality, "allowed_roles": roles,
            })
        except ValueError as e:
            raise HTTPException(422, str(e))
    return report.__dict__


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    try:
        return answer_question(req.question, req.top_k).to_dict()
    except RuntimeError as e:  # e.g. missing LLM key
        raise HTTPException(500, str(e))
