"""Research agent: retrieves grounding evidence via hybrid BM25+vector search."""
from __future__ import annotations

from typing import List, Optional

from src.agents.base import BaseAgent
from src.citations.citation_manager import Citation, CitationManager
from src.observability.tracer import Tracer
from src.retrieval.bm25_retriever import RetrievedChunk
from src.retrieval.hybrid_retriever import HybridRetriever


class ResearchAgent(BaseAgent):
    name = "ResearchAgent"

    def __init__(self, retriever: HybridRetriever):
        super().__init__()
        self.retriever = retriever

    def run(self, query: str, citation_manager: CitationManager,
             tracer: Optional[Tracer] = None, parent_id: Optional[str] = None,
             top_k_final: Optional[int] = None) -> List[RetrievedChunk]:
        with self._span(tracer, input_summary=query, parent_id=parent_id) as ev:
            evidence = self.retriever.retrieve(query, top_k_final=top_k_final)
            citation_manager.register(evidence)
            self.logger.info("Retrieved %d evidence chunk(s) for query.", len(evidence))
            ev.finish(output_summary=f"{len(evidence)} chunks retrieved")
        return evidence
