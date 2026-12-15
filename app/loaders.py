"""Turn files into pages of text plus metadata.

A "page" is the unit we can cite. PDFs have real pages; DOCX files have no
pages, so each top-level section (Heading 1) becomes one page-like unit and
the citation points to the section instead.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from docx import Document

from app.arabic import clean_text, detect_language

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


@dataclass
class Page:
    text: str
    page: int | None  # 1-based page number (PDF) or None
    section: str | None  # heading the text sits under, when known


@dataclass
class LoadedDocument:
    doc_id: str
    source: str  # file name
    pages: list[Page]
    metadata: dict = field(default_factory=dict)


def file_doc_id(path: Path) -> str:
    """Stable id from the file name, so re-ingesting a file replaces its old chunks."""
    return hashlib.sha1(path.name.encode("utf-8")).hexdigest()[:16]


def _load_pdf(path: Path) -> list[Page]:
    pages: list[Page] = []
    with pymupdf.open(path) as pdf:
        for i, page in enumerate(pdf, start=1):
            text = clean_text(page.get_text("text"))
            if text:
                pages.append(Page(text=text, page=i, section=None))
    return pages


def _load_docx(path: Path) -> list[Page]:
    doc = Document(str(path))
    pages: list[Page] = []
    section, buffer = None, []

    def flush():
        text = clean_text("\n".join(buffer))
        if text:
            pages.append(Page(text=text, page=None, section=section))

    for para in doc.paragraphs:
        style = (para.style.name or "").lower()
        text = para.text.strip()
        if not text:
            continue
        if style.startswith("heading 1"):
            flush()
            section, buffer = text, [text]
        elif style == "title":
            continue  # the title lives in metadata
        else:
            buffer.append(text)
    flush()
    return pages


def _load_text(path: Path) -> list[Page]:
    text = clean_text(path.read_text(encoding="utf-8"))
    return [Page(text=text, page=None, section=None)] if text else []


def load_manifest(directory: Path) -> dict:
    manifest = directory / "manifest.json"
    if manifest.exists():
        return json.loads(manifest.read_text(encoding="utf-8"))
    return {}


def load_document(path: Path, extra_metadata: dict | None = None) -> LoadedDocument:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix} (supported: {sorted(SUPPORTED_EXTENSIONS)})")

    if suffix == ".pdf":
        pages = _load_pdf(path)
    elif suffix == ".docx":
        pages = _load_docx(path)
    else:
        pages = _load_text(path)

    if not pages:
        raise ValueError(f"No text could be extracted from {path.name} (scanned PDF? OCR comes later).")

    metadata = {
        "title": path.stem,
        "language": detect_language(" ".join(p.text for p in pages[:3])),
        "department": "General",
        "confidentiality": "internal",
        "allowed_roles": ["employee", "manager", "hr", "finance", "admin"],
    }
    metadata.update(extra_metadata or {})
    return LoadedDocument(doc_id=file_doc_id(path), source=path.name, pages=pages, metadata=metadata)


def load_directory(directory: Path) -> list[LoadedDocument]:
    manifest = load_manifest(directory)
    docs = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.append(load_document(path, manifest.get(path.name)))
    return docs
