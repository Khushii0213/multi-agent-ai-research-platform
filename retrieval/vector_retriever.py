"""
Dense-style semantic retrieval using TF-IDF (bag-of-n-grams) cosine
similarity as a fully offline, dependency-light stand-in for neural sentence
embeddings. The interface mirrors what a real embedding-based retriever would
expose so it can be swapped for e.g. sentence-transformers without touching
the rest of the pipeline.
"""
from __future__ import annotations

from typing import List

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.retrieval.bm25_retriever import RetrievedChunk
from src.retrieval.vector_store import VectorStore


class VectorRetriever:
    def __init__(self, store: VectorStore):
        self.store = store

    def search(self, query: str, top_k: int = 8) -> List[RetrievedChunk]:
        if self.store.is_empty or self.store.tfidf_matrix is None:
            return []
        q_vec = self.store.tfidf_query_vector(query)
        if q_vec is None:
            return []
        sims = cosine_similarity(q_vec, self.store.tfidf_matrix).flatten()
        if sims.size == 0:
            return []
        top_idx = np.argsort(-sims)[:top_k]
        return [
            RetrievedChunk(chunk=self.store.chunks[i], score=float(sims[i]), vector_score=float(sims[i]))
            for i in top_idx
            if sims[i] > 0
        ]
