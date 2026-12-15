"""Split pages into overlapping chunks.

Strategy: recursive splitting on natural boundaries (paragraph -> line ->
sentence -> word), then greedy packing up to `chunk_size` characters with
`chunk_overlap` characters carried into the next chunk. Chunks never cross a
page, so every chunk has exactly one citation target.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from app.loaders import LoadedDocument

# Sentence ends for English and Arabic (؟ Arabic question mark, ۔ Urdu/Arabic full stop)
_SENTENCE_END = re.compile(r"(?<=[.!?؟۔])\s+")
_SEPARATORS = ["\n\n", "\n", "SENTENCE", " "]

# Section headings in the generated PDFs look like "3. Annual Leave"
_NUMBERED_HEADING = re.compile(r"^\s*\d+\.\s+\S.{0,60}$")


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    chunk_index: int
    page: int | None
    section: str | None
    metadata: dict


def _split(text: str, separators: list[str], chunk_size: int) -> list[str]:
    if len(text) <= chunk_size or not separators:
        return [text] if len(text) <= chunk_size else [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    sep, rest = separators[0], separators[1:]
    parts = _SENTENCE_END.split(text) if sep == "SENTENCE" else text.split(sep)
    pieces: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        pieces.extend([part] if len(part) <= chunk_size else _split(part, rest, chunk_size))
    return pieces


def split_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> list[str]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    pieces = _split(text, _SEPARATORS, chunk_size)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n{piece}".strip() if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        chunks.append(current)
        # carry the tail of the previous chunk, cut at a word boundary
        tail = current[-chunk_overlap:] if chunk_overlap else ""
        if " " in tail:
            tail = tail[tail.index(" ") + 1:]
        current = f"{tail}\n{piece}".strip() if tail else piece
        if len(current) > chunk_size:  # overlap + piece too long: drop the overlap
            current = piece
    if current:
        chunks.append(current)
    return chunks


def _guess_section(text: str) -> str | None:
    for line in text.splitlines():
        if _NUMBERED_HEADING.match(line):
            return line.strip()
    return None


def chunk_document(doc: LoadedDocument, chunk_size: int = 800, chunk_overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0
    for page in doc.pages:
        last_section = page.section
        for piece in split_text(page.text, chunk_size, chunk_overlap):
            last_section = _guess_section(piece) or last_section
            chunks.append(Chunk(
                # deterministic id: re-ingesting the same file overwrites the same points
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc.doc_id}:{index}")),
                doc_id=doc.doc_id,
                text=piece,
                chunk_index=index,
                page=page.page,
                section=last_section,
                metadata={**doc.metadata, "source": doc.source},
            ))
            index += 1
    return chunks
