"""
Multi-agent orchestrator.

Coordinates ResearchAgent -> DataAnalysisAgent -> CalculationAgent ->
SynthesisAgent -> CriticAgent -> VerificationAgent into a single pipeline run,
recording a full observability trace and updating conversational memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.agents.calculation_agent import CalculationAgent
from src.agents.critic_agent import CritiqueReport
from src.agents.critic_agent import CriticAgent
from src.agents.data_analysis_agent import DataAnalysisAgent
from src.agents.research_agent import ResearchAgent
from src.agents.synthesis_agent import SynthesisAgent
from src.agents.verification_agent import VerificationAgent
from src.citations.citation_manager import Citation, CitationManager
from src.llm.client import get_llm
from src.memory.conversation_memory import ConversationMemory
from src.observability.tracer import Tracer
from src.retrieval.bm25_retriever import RetrievedChunk
from src.retrieval.hybrid_retriever import HybridRetriever
from src.tools.tool_registry import ToolRegistry
from src.verification.claim_verifier import ClaimVerdict
from src.verification.confidence_estimator import ConfidenceReport


@dataclass
class AgentPipelineResult:
    query: str
    answer: str
    citations: List[Citation] = field(default_factory=list)
    claim_verdicts: List[ClaimVerdict] = field(default_factory=list)
    confidence: Optional[ConfidenceReport] = None
    critique: Optional[CritiqueReport] = None
    data_analysis: Optional[str] = None
    calculation: Optional[str] = None
    evidence: List[RetrievedChunk] = field(default_factory=list)
    trace: List[Dict[str, Any]] = field(default_factory=list)
    run_id: str = ""


class Orchestrator:
    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever
        self.tool_registry = ToolRegistry(retriever=retriever)
        llm = get_llm()

        self.research_agent = ResearchAgent(retriever)
        self.data_analysis_agent = DataAnalysisAgent(self.tool_registry)
        self.calculation_agent = CalculationAgent(self.tool_registry)
        self.synthesis_agent = SynthesisAgent(llm)
        self.critic_agent = CriticAgent(llm)
        self.verification_agent = VerificationAgent()

    def run(self, query: str, memory: Optional[ConversationMemory] = None) -> AgentPipelineResult:
        tracer = Tracer()
        citation_manager = CitationManager()

        with tracer.span("pipeline", "Orchestrator", input_summary=query) as root:
            memory_context = memory.recent_context() if memory else None

            evidence = self.research_agent.run(query, citation_manager, tracer=tracer, parent_id=root.id)

            data_analysis = self.data_analysis_agent.run(
                query, evidence, tracer=tracer, parent_id=root.id
            )
            calculation = self.calculation_agent.run(query, tracer=tracer, parent_id=root.id)

            answer = self.synthesis_agent.run(
                query, evidence, citation_manager,
                data_analysis=data_analysis, calculation=calculation,
                memory_context=memory_context, tracer=tracer, parent_id=root.id,
            )

            critique = self.critic_agent.run(
                answer, has_evidence=bool(evidence), tracer=tracer, parent_id=root.id
            )

            claim_verdicts, confidence = self.verification_agent.run(
                answer, evidence, citation_manager, critique.issue_count,
                tracer=tracer, parent_id=root.id,
            )

            if memory is not None:
                memory.add_turn(
                    query, answer,
                    citations=[c.marker for c in citation_manager.citations],
                    confidence=confidence.score,
                )

            root.finish(output_summary=f"confidence={confidence.score}")

        return AgentPipelineResult(
            query=query,
            answer=answer,
            citations=citation_manager.citations,
            claim_verdicts=claim_verdicts,
            confidence=confidence,
            critique=critique,
            data_analysis=data_analysis,
            calculation=calculation,
            evidence=evidence,
            trace=tracer.as_records(),
            run_id=tracer.run_id,
        )
