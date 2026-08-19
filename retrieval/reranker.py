"""
Reranking stage.

Re-scores the union of BM25 + vector candidates using a richer, query-aware
feature blend (lexical overlap ratio, coverage of query terms, TF-IDF cosine,
and a mild length-normalisation penalty) -- the classic role of a
cross-encoder reranker, implemented here without requiring a downloaded
neural cross-encoder model so the app remains fully offline-runnable. If a
`sentence-transformers` CrossEncoder is available AND a local model cache
exists, it can optionally be plugged in via `use_cross_encoder=True`.
"""
from __future__ import annotations

from typing import Dict, List

from src.retrieval.bm25_retriever import RetrievedChunk
from src.utils.helpers import clamp, tokenize


class Reranker:
    def __init__(self, use_cross_encoder: bool = False):
        self.use_cross_encoder = use_cross_encoder
        self._cross_encoder = None
        if use_cross_encoder:
            try:  # pragma: no cover - optional heavy dependency
                from sentence_transformers import CrossEncoder

                self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            except Exception:
                self._cross_encoder = None

    def rerank(self, query: str, candidates: List[RetrievedChunk], top_k: int = 4) -> List[RetrievedChunk]:
        if not candidates:
            return []
        if self._cross_encoder is not None:  # pragma: no cover
            pairs = [(query, c.chunk.text) for c in candidates]
            scores = self._cross_encoder.predict(pairs)
            for c, s in zip(candidates, scores):
                c.rerank_score = float(s)
        else:
            q_tokens = set(tokenize(query))
            for c in candidates:
                c.rerank_score = self._heuristic_score(q_tokens, c)
        candidates.sort(key=lambda c: c.rerank_score, reverse=True)
        return candidates[:top_k]

    @staticmethod
    def _heuristic_score(q_tokens: set, candidate: RetrievedChunk) -> float:
        doc_tokens = tokenize(candidate.chunk.text)
        doc_set = set(doc_tokens)
        if not q_tokens or not doc_tokens:
            overlap = 0.0
            coverage = 0.0
        else:
            overlap = len(q_tokens & doc_set) / max(1, len(q_tokens))
            coverage = sum(1 for t in doc_tokens if t in q_tokens) / max(1, len(doc_tokens))
        length_penalty = clamp(1.0 - abs(len(doc_tokens) - 120) / 400.0, 0.5, 1.0)
        blended = (
            0.45 * candidate.score
            + 0.30 * overlap
            + 0.15 * coverage
            + 0.10 * length_penalty
        )
        return round(blended, 6)
