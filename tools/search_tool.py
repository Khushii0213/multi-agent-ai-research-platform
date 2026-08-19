"""
Local corpus search tool wrapping the hybrid retriever so agents/orchestrator
can invoke retrieval as an explicit "tool call" (in addition to the
ResearchAgent using it directly) -- this satisfies generic tool-calling
patterns like "search the knowledge base for X".
"""
from __future__ import annotations

from typing import Any, Dict, List

from src.retrieval.hybrid_retriever import HybridRetriever


def local_corpus_search(retriever: HybridRetriever, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
    hits = retriever.retrieve(query, top_k_final=top_k)
    return [
        {
            "chunk_id": h.chunk.chunk_id,
            "doc_id": h.chunk.doc_id,
            "title": h.chunk.title,
            "text": h.chunk.text,
            "score": round(h.score, 4),
            "rerank_score": round(h.rerank_score, 4),
        }
        for h in hits
    ]


def external_web_search_stub(query: str) -> Dict[str, Any]:
    """
    Placeholder external web-search tool. Disabled by default because this
    platform intentionally ships without any third-party API keys. Wire in a
    real web search API here if/when credentials are configured.
    """
    return {
        "ok": False,
        "query": query,
        "message": "External web search is disabled in this environment "
                    "(no search API key configured). Using local corpus search only.",
    }
