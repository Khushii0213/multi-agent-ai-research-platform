"""End-to-end orchestrator pipeline tests and evaluation harness tests."""
from __future__ import annotations

from src.agents.orchestrator import Orchestrator
from src.evaluation.evaluator import load_eval_set, run_evaluation
from src.memory.conversation_memory import ConversationMemory


def test_orchestrator_end_to_end_pipeline(sample_retriever):
    orchestrator = Orchestrator(sample_retriever)
    memory = ConversationMemory()
    result = orchestrator.run("What is retrieval-augmented generation and why is hybrid retrieval used?", memory=memory)

    assert result.answer
    assert result.confidence is not None
    assert 0 <= result.confidence.score <= 100
    assert len(result.trace) > 0
    assert len(memory.turns) == 1
    assert memory.turns[0].query.startswith("What is retrieval")


def test_orchestrator_triggers_calculation_agent(sample_retriever):
    orchestrator = Orchestrator(sample_retriever)
    result = orchestrator.run("Please calculate 100 + 250 for our budget planning", memory=None)
    assert result.calculation is not None
    assert "350" in result.calculation


def test_orchestrator_handles_query_with_no_relevant_evidence(sample_retriever):
    orchestrator = Orchestrator(sample_retriever)
    result = orchestrator.run("xyzzy plugh unrelated nonsense query about quantum toaster ovens", memory=None)
    assert isinstance(result.answer, str)
    assert result.confidence is not None


def test_eval_set_loads_and_has_expected_shape():
    eval_set = load_eval_set()
    assert len(eval_set) > 0
    for case in eval_set:
        assert "query" in case
        assert "relevant_doc_ids" in case


def test_run_evaluation_produces_aggregate_metrics(sample_retriever):
    orchestrator = Orchestrator(sample_retriever)
    eval_set = load_eval_set()[:2]  # keep test fast
    report = run_evaluation(orchestrator, k=4, eval_set=eval_set)
    agg = report.aggregate()
    assert agg["n_cases"] == 2
    assert "avg_precision_at_k" in agg
    assert "avg_confidence" in agg
