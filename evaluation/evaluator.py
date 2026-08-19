"""
Evaluation harness.

Runs the full agent pipeline over a small labelled QA evaluation set
(data/eval/qa_eval.json) and produces per-query and aggregate metrics for the
Streamlit dashboard: retrieval precision/recall/MRR, citation coverage,
claim-support rate, confidence, and latency.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from config import EVAL_DIR
from src.agents.orchestrator import Orchestrator
from src.evaluation.metrics import (
    average_retrieval_score,
    citation_coverage,
    claim_support_rate,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
)


@dataclass
class EvalCaseResult:
    query: str
    expected_doc_ids: List[str]
    retrieved_doc_ids: List[str]
    precision_at_k: float
    recall_at_k: float
    mrr: float
    citation_coverage: float
    claim_support_rate: float
    confidence: float
    latency_ms: float
    answer: str


@dataclass
class EvalReport:
    cases: List[EvalCaseResult] = field(default_factory=list)

    def aggregate(self) -> Dict[str, float]:
        if not self.cases:
            return {}
        n = len(self.cases)
        return {
            "avg_precision_at_k": round(sum(c.precision_at_k for c in self.cases) / n, 4),
            "avg_recall_at_k": round(sum(c.recall_at_k for c in self.cases) / n, 4),
            "avg_mrr": round(sum(c.mrr for c in self.cases) / n, 4),
            "avg_citation_coverage": round(sum(c.citation_coverage for c in self.cases) / n, 4),
            "avg_claim_support_rate": round(sum(c.claim_support_rate for c in self.cases) / n, 4),
            "avg_confidence": round(sum(c.confidence for c in self.cases) / n, 2),
            "avg_latency_ms": round(sum(c.latency_ms for c in self.cases) / n, 1),
            "n_cases": n,
        }


def load_eval_set(path: Path = None) -> List[Dict[str, Any]]:
    path = path or (EVAL_DIR / "qa_eval.json")
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def run_evaluation(orchestrator: Orchestrator, k: int = 4,
                    eval_set: List[Dict[str, Any]] = None) -> EvalReport:
    eval_set = eval_set if eval_set is not None else load_eval_set()
    report = EvalReport()
    for case in eval_set:
        query = case["query"]
        expected = case.get("relevant_doc_ids", [])
        t0 = time.time()
        result = orchestrator.run(query, memory=None)
        latency_ms = round((time.time() - t0) * 1000, 1)

        retrieved_doc_ids = [e.chunk.doc_id for e in result.evidence]
        report.cases.append(
            EvalCaseResult(
                query=query,
                expected_doc_ids=expected,
                retrieved_doc_ids=retrieved_doc_ids,
                precision_at_k=precision_at_k(retrieved_doc_ids, expected, k),
                recall_at_k=recall_at_k(retrieved_doc_ids, expected, k),
                mrr=mean_reciprocal_rank(retrieved_doc_ids, expected),
                citation_coverage=citation_coverage(result.answer, len(result.citations)),
                claim_support_rate=claim_support_rate(result.claim_verdicts),
                confidence=result.confidence.score if result.confidence else 0.0,
                latency_ms=latency_ms,
                answer=result.answer,
            )
        )
    return report


def report_to_dict(report: EvalReport) -> Dict[str, Any]:
    return {
        "aggregate": report.aggregate(),
        "cases": [asdict(c) for c in report.cases],
    }
