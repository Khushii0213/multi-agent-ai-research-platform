"""Sparse lexical retrieval using Okapi BM25."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from src.retrieval.vector_store import VectorStore


@dataclass
class RetrievedChunk:
    chunk: "object"
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rerank_score: float = 0.0


class BM25Retriever:
    def __init__(self, store: VectorStore):
        self.store = store

    def search(self, query: str, top_k: int = 8) -> List[RetrievedChunk]:
        if self.store.is_empty:
            return []
        scores = np.asarray(self.store.bm25_scores(query), dtype=float)
        if scores.size == 0:
            return []
        max_score = scores.max() or 1.0
        norm = scores / max_score if max_score > 0 else scores
        top_idx = np.argsort(-scores)[:top_k]
        return [
            RetrievedChunk(chunk=self.store.chunks[i], score=float(norm[i]), bm25_score=float(scores[i]))
            for i in top_idx
            if scores[i] > 0
        ]
