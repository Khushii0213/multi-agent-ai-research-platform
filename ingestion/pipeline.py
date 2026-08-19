"""
End-to-end ingestion pipeline: load documents (PDF/DOCX/TXT/MD/CSV) -> chunk
-> build the hybrid retrieval index.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from src.ingestion.chunker import Chunk, chunk_documents
from src.ingestion.loaders import RawDocument, load_directory, load_document
from src.observability.logger import get_logger
from src.retrieval.vector_store import VectorStore

logger = get_logger(__name__)


class IngestionPipeline:
    def __init__(self, store: VectorStore):
        self.store = store
        self.raw_documents: List[RawDocument] = []

    def ingest_paths(self, paths: List[Path]) -> List[Chunk]:
        docs: List[RawDocument] = []
        for p in paths:
            p = Path(p)
            try:
                docs.extend(load_document(p))
            except Exception as exc:
                logger.warning("Failed to ingest %s: %s", p, exc)
        return self._finalize(docs)

    def ingest_directory(self, directory: Path) -> List[Chunk]:
        docs = load_directory(Path(directory))
        return self._finalize(docs)

    def _finalize(self, docs: List[RawDocument]) -> List[Chunk]:
        self.raw_documents.extend(docs)
        chunks = chunk_documents(docs)
        if self.store.chunks:
            self.store.add(chunks)
        else:
            self.store.build(chunks)
        logger.info("Ingested %d document(s) -> %d chunk(s). Index size: %d",
                    len(docs), len(chunks), len(self.store.chunks))
        return chunks

    def csv_source_paths(self) -> List[str]:
        return sorted({d.source_path for d in self.raw_documents if d.doc_type == "csv"})
