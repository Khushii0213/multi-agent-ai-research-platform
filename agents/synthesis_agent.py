"""
Synthesis agent: combines retrieved evidence, data analysis, and calculation
results into a single, coherent, citation-marked answer using the LLM
abstraction (real provider if configured, local extractive engine otherwise).
"""
from __future__ import annotations

from typing import List, Optional

from src.agents.base import BaseAgent
from src.citations.citation_manager import CitationManager
from src.llm.client import BaseLLM
from src.observability.tracer import Tracer
from src.retrieval.bm25_retriever import RetrievedChunk

SYSTEM_PROMPT = (
    "SYNTHESIS AGENT\n"
    "You are the synthesis agent of a multi-agent research platform. Combine the "
    "provided evidence, data analysis, and calculations into a single, concise, "
    "well-organized answer to the user's query. Every factual claim MUST be "
    "followed by the bracket citation marker(s) (e.g. [1], [2]) of the evidence "
    "it came from. Do not invent facts that are not present in the evidence. If "
    "the evidence is insufficient, say so explicitly."
)


class SynthesisAgent(BaseAgent):
    name = "SynthesisAgent"

    def __init__(self, llm: BaseLLM):
        super().__init__()
        self.llm = llm

    def _build_prompt(self, query: str, evidence: List[RetrievedChunk],
                       citation_manager: CitationManager, data_analysis: Optional[str],
                       calculation: Optional[str], memory_context: Optional[str]) -> str:
        lines = [f"Query: {query}", "", "Evidence:"]
        for hit in evidence:
            marker = citation_manager.marker_for(hit.chunk.chunk_id)
            flat_text = " ".join(hit.chunk.text.split())
            lines.append(f"{marker} SOURCE: {hit.chunk.title}")
            lines.append(f"{marker} TEXT: {flat_text}")
        if data_analysis:
            lines += ["", "Data analysis findings:", data_analysis]
        if calculation:
            lines += ["", "Calculation results:", calculation]
        if memory_context:
            lines += ["", "Relevant prior conversation:", memory_context]
        lines += [
            "",
            "Write the final answer now. Use only bracket markers already shown above "
            "for citations. Keep it factual and concise.",
        ]
        return "\n".join(lines)

    def run(self, query: str, evidence: List[RetrievedChunk], citation_manager: CitationManager,
             data_analysis: Optional[str] = None, calculation: Optional[str] = None,
             memory_context: Optional[str] = None, tracer: Optional[Tracer] = None,
             parent_id: Optional[str] = None) -> str:
        with self._span(tracer, input_summary=query, parent_id=parent_id) as ev:
            if not evidence:
                answer = (
                    "I could not find supporting evidence in the ingested knowledge base for "
                    "this query. Please ingest relevant documents or rephrase the question."
                )
                ev.finish(output_summary=answer[:200])
                return answer
            prompt = self._build_prompt(query, evidence, citation_manager, data_analysis,
                                         calculation, memory_context)
            llm_span = tracer.span("llm_call", "SynthesisAgent.llm", input_summary=query,
                                    parent_id=ev.id) if tracer else _NoopSpan()
            with llm_span:
                response = self.llm.generate(prompt, system=SYSTEM_PROMPT, max_tokens=700)
            answer = response.text.strip()
            ev.finish(output_summary=answer[:200], metadata={"llm_provider": response.provider})
            return answer


class _NoopSpan:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False
