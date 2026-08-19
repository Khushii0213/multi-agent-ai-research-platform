"""
Verification agent: runs claim verification against retrieved evidence and
produces the final confidence report for the answer.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from src.agents.base import BaseAgent
from src.citations.citation_manager import CitationManager
from src.observability.tracer import Tracer
from src.retrieval.bm25_retriever import RetrievedChunk
from src.verification.claim_verifier import ClaimVerdict, ClaimVerifier
from src.verification.confidence_estimator import ConfidenceEstimator, ConfidenceReport


class VerificationAgent(BaseAgent):
    name = "VerificationAgent"

    def __init__(self):
        super().__init__()
        self.claim_verifier = ClaimVerifier()
        self.confidence_estimator = ConfidenceEstimator()

    def run(self, answer_text: str, evidence: List[RetrievedChunk], citation_manager: CitationManager,
             critic_issue_count: int, tracer: Optional[Tracer] = None,
             parent_id: Optional[str] = None) -> Tuple[List[ClaimVerdict], ConfidenceReport]:
        with self._span(tracer, input_summary=answer_text[:120], parent_id=parent_id) as ev:
            verdicts = self.claim_verifier.verify(answer_text, evidence, citation_manager.marker_for)
            confidence = self.confidence_estimator.estimate(evidence, verdicts, critic_issue_count)
            ev.finish(
                output_summary=f"confidence={confidence.score} ({confidence.category})",
                metadata={"num_claims": len(verdicts)},
            )
            return verdicts, confidence
