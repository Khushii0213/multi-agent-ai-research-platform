"""Text chunking with overlap, aware of paragraph boundaries where possible."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from config import settings
from src.ingestion.loaders import RawDocument
from src.utils.helpers import new_id


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source_path: str
    doc_type: str
    chunk_index: int
    metadata: Dict[str, Any] = field(default_factory=dict)


def _split_into_units(text: str) -> List[str]:
    """Split into paragraph-like units, falling back to raw text."""
    units = [u.strip() for u in text.split("\n\n") if u.strip()]
    if not units:
        units = [text.strip()] if text.strip() else []
    return units


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    units = _split_into_units(text)
    if not units:
        return []

    chunks: List[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
        if len(unit) <= chunk_size:
            current = unit
        else:
            # Hard-split very long paragraphs (e.g. big CSV/PDF blocks)
            for i in range(0, len(unit), chunk_size - overlap):
                piece = unit[i : i + chunk_size]
                if piece.strip():
                    chunks.append(piece.strip())
            current = ""
    if current:
        chunks.append(current)

    # Add overlap between consecutive chunks for retrieval continuity. The
    # tail is trimmed to whole-word boundaries so continuation chunks never
    # start mid-word / mid-sentence.
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            raw_tail = chunks[i - 1][-overlap:]
            words = raw_tail.split(" ")
            tail = " ".join(words[1:]) if len(words) > 1 else ""
            overlapped.append((tail + " " + chunks[i]).strip())
        chunks = overlapped
    return chunks


def chunk_document(doc: RawDocument, chunk_size: int | None = None,
                    overlap: int | None = None) -> List[Chunk]:
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap
    pieces = chunk_text(doc.text, chunk_size, overlap)
    chunks = []
    for idx, piece in enumerate(pieces):
        chunks.append(
            Chunk(
                chunk_id=new_id("chk"),
                doc_id=doc.doc_id,
                title=doc.title,
                text=piece,
                source_path=doc.source_path,
                doc_type=doc.doc_type,
                chunk_index=idx,
                metadata=dict(doc.metadata),
            )
        )
    return chunks


def chunk_documents(docs: List[RawDocument], chunk_size: int | None = None,
                     overlap: int | None = None) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size, overlap))
    return all_chunks
