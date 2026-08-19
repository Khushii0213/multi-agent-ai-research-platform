"""
Citation generation and formatting.

Maps retrieved chunks to numbered, de-duplicated citation entries and can
annotate synthesized text with citation markers, plus render a reference
list (source, document type, and location/snippet) for the UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from src.retrieval.bm25_retriever import RetrievedChunk
from src.utils.helpers import truncate


@dataclass
class Citation:
    marker: str  # e.g. "[1]"
    doc_id: str
    title: str
    source_path: str
    doc_type: str
    snippet: str
    score: float


class CitationManager:
    def __init__(self):
        self._by_chunk_id: Dict[str, Citation] = {}
        self._order: List[str] = []

    def register(self, hits: List[RetrievedChunk]) -> List[Citation]:
        for hit in hits:
            cid = hit.chunk.chunk_id
            if cid in self._by_chunk_id:
                continue
            marker = f"[{len(self._order) + 1}]"
            self._by_chunk_id[cid] = Citation(
                marker=marker,
                doc_id=hit.chunk.doc_id,
                title=hit.chunk.title,
                source_path=hit.chunk.source_path,
                doc_type=hit.chunk.doc_type,
                snippet=truncate(hit.chunk.text, 220),
                score=round(hit.rerank_score or hit.score, 4),
            )
            self._order.append(cid)
        return self.citations

    def marker_for(self, chunk_id: str) -> str:
        cite = self._by_chunk_id.get(chunk_id)
        return cite.marker if cite else ""

    @property
    def citations(self) -> List[Citation]:
        return [self._by_chunk_id[cid] for cid in self._order]

    def reference_list_markdown(self) -> str:
        if not self._order:
            return "_No sources were cited._"
        lines = []
        for cid in self._order:
            c = self._by_chunk_id[cid]
            lines.append(f"{c.marker} **{c.title}** ({c.doc_type}) — {c.snippet}")
        return "\n\n".join(lines)

    def reset(self) -> None:
        self._by_chunk_id.clear()
        self._order.clear()
