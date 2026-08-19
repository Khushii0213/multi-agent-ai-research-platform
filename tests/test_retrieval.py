"""Tests for BM25, TF-IDF vector retrieval, hybrid fusion, and reranking."""
from __future__ import annotations

from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.reranker import Reranker
from src.retrieval.vector_retriever import VectorRetriever


def test_bm25_retrieves_relevant_chunks(sample_store):
    retriever = BM25Retriever(sample_store)
    hits = retriever.search("renewable energy storage battery", top_k=5)
    assert len(hits) > 0
    assert all(h.score >= 0 for h in hits)


def test_vector_retriever_retrieves_relevant_chunks(sample_store):
    retriever = VectorRetriever(sample_store)
    hits = retriever.search("multi-agent systems and research agents", top_k=5)
    assert len(hits) > 0
    assert hits[0].vector_score > 0


def test_hybrid_retriever_fuses_and_reranks(sample_retriever):
    hits = sample_retriever.retrieve("What is hybrid retrieval and reranking?", top_k_final=4)
    assert 1 <= len(hits) <= 4
    for h in hits:
        assert h.rerank_score >= 0


def test_hybrid_retriever_returns_relevant_doc_for_climate_query(sample_retriever):
    hits = sample_retriever.retrieve("climate change renewable energy recommendations", top_k_final=4)
    doc_ids = {h.chunk.doc_id for h in hits}
    assert "climate_change_report" in doc_ids


def test_reranker_orders_by_rerank_score(sample_retriever):
    hits = sample_retriever.retrieve("financial performance revenue by region", top_k_final=4)
    scores = [h.rerank_score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_empty_store_returns_no_results():
    from src.retrieval.vector_store import VectorStore

    empty_store = VectorStore()
    empty_store.build([])
    retriever = BM25Retriever(empty_store)
    assert retriever.search("anything", top_k=5) == []
