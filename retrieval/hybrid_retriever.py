"""
Hybrid BM25 + TF-IDF vector retrieval with score fusion, followed by a
reranking stage. This is the main entry point used by the ResearchAgent.
"""
from __future__ import annotations

from typing import Dict, List

from config import settings
from src.retrieval.bm25_retriever import BM25Retriever, RetrievedChunk
from src.retrieval.reranker import Reranker
from src.retrieval.vector_retriever import VectorRetriever
from src.retrieval.vector_store import VectorStore


class HybridRetriever:
    """
    Fuses BM25 (sparse/lexical) and TF-IDF cosine (dense-style/semantic)
    retrieval using a configurable alpha weight, then reranks the fused
    candidate pool down to `top_k_rerank` final passages.

    Both retrievers already return min-max-normalised scores in [0, 1]
    (see BM25Retriever / VectorRetriever), so fusion is a simple weighted
    sum: score = alpha * bm25_norm + (1 - alpha) * vector_norm.
    """

    def __init__(self, store: VectorStore, alpha: float | None = None):
        self.store = store
        self.alpha = settings.hybrid_alpha if alpha is None else alpha
        self.bm25 = BM25Retriever(store)
        self.vector = VectorRetriever(store)
        self.reranker = Reranker()

    def retrieve(self, query: str, top_k_candidates: int | None = None,
                 top_k_final: int | None = None) -> List[RetrievedChunk]:
        top_k_candidates = top_k_candidates or settings.top_k_retrieval
        top_k_final = top_k_final or settings.top_k_rerank

        bm25_hits = self.bm25.search(query, top_k=top_k_candidates)
        vector_hits = self.vector.search(query, top_k=top_k_candidates)

        merged: Dict[str, RetrievedChunk] = {}
        for hit in bm25_hits:
            merged[hit.chunk.chunk_id] = hit
        for hit in vector_hits:
            existing = merged.get(hit.chunk.chunk_id)
            if existing:
                existing.vector_score = hit.vector_score
            else:
                merged[hit.chunk.chunk_id] = hit

        fused: List[RetrievedChunk] = []
        for hit in merged.values():
            bm25_norm = hit.score if hit.bm25_score else 0.0
            vector_norm = hit.vector_score
            hit.score = self.alpha * bm25_norm + (1 - self.alpha) * vector_norm
            fused.append(hit)
        fused.sort(key=lambda h: h.score, reverse=True)
        candidates = fused[: max(top_k_candidates, top_k_final)]

        return self.reranker.rerank(query, candidates, top_k=top_k_final)
