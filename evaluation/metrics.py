"""Retrieval and answer-quality metrics used by the evaluation dashboard."""
from __future__ import annotations

from typing import Dict, List, Sequence

from src.retrieval.bm25_retriever import RetrievedChunk
from src.verification.claim_verifier import ClaimVerdict


def precision_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int) -> float:
    top_k = retrieved_doc_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for d in top_k if d in relevant_doc_ids)
    return hits / len(top_k)


def recall_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int) -> float:
    if not relevant_doc_ids:
        return 0.0
    top_k = set(retrieved_doc_ids[:k])
    hits = sum(1 for d in relevant_doc_ids if d in top_k)
    return hits / len(relevant_doc_ids)


def mean_reciprocal_rank(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str]) -> float:
    for i, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / i
    return 0.0


def citation_coverage(answer_text: str, num_citations: int) -> float:
    """Fraction of substantive sentences that contain at least one citation marker."""
    from src.utils.helpers import split_sentences
    import re

    sentences = [s for s in split_sentences(answer_text) if len(s.split()) > 5]
    if not sentences:
        return 0.0
    cited = sum(1 for s in sentences if re.search(r"\[\d+\]", s))
    return cited / len(sentences)


def claim_support_rate(verdicts: List[ClaimVerdict]) -> float:
    if not verdicts:
        return 0.0
    return sum(1 for v in verdicts if v.verdict == "SUPPORTED") / len(verdicts)


def average_retrieval_score(evidence: List[RetrievedChunk]) -> float:
    if not evidence:
        return 0.0
    return sum((e.rerank_score or e.score) for e in evidence) / len(evidence)
