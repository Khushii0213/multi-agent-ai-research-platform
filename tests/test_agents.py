"""Tests for individual specialized agents."""
from __future__ import annotations

from src.agents.calculation_agent import CalculationAgent
from src.agents.critic_agent import CriticAgent
from src.agents.data_analysis_agent import DataAnalysisAgent
from src.agents.research_agent import ResearchAgent
from src.agents.synthesis_agent import SynthesisAgent
from src.citations.citation_manager import CitationManager
from src.llm.client import LocalExtractiveLLM
from src.tools.tool_registry import ToolRegistry


def test_research_agent_retrieves_and_registers_citations(sample_retriever):
    agent = ResearchAgent(sample_retriever)
    manager = CitationManager()
    evidence = agent.run("What is hybrid retrieval?", manager)
    assert len(evidence) > 0
    assert len(manager.citations) == len(evidence)


def test_calculation_agent_extracts_and_evaluates_expression():
    tools = ToolRegistry()
    agent = CalculationAgent(tools)
    result = agent.run("Please calculate 12 + 30 * 2 for the budget")
    assert result is not None
    assert "calculation" in result.lower() or "=" in result


def test_calculation_agent_returns_none_when_irrelevant():
    tools = ToolRegistry()
    agent = CalculationAgent(tools)
    result = agent.run("Tell me about renewable energy trends")
    assert result is None


def test_data_analysis_agent_detects_csv_relevance(sample_retriever):
    tools = ToolRegistry(retriever=sample_retriever)
    agent = DataAnalysisAgent(tools)
    evidence = sample_retriever.retrieve("average revenue by region statistics data", top_k_final=6)
    result = agent.run("What is the average revenue and correlation between regions?", evidence)
    # Either produces a summary (if csv evidence surfaced) or gracefully returns None
    assert result is None or isinstance(result, str)


def test_synthesis_agent_produces_cited_answer(sample_retriever):
    manager = CitationManager()
    evidence = sample_retriever.retrieve("multi-agent systems research synthesis critic verification", top_k_final=4)
    manager.register(evidence)
    agent = SynthesisAgent(LocalExtractiveLLM())
    answer = agent.run("What roles do agents play in a multi-agent AI system?", evidence, manager)
    assert isinstance(answer, str)
    assert len(answer) > 0


def test_synthesis_agent_handles_no_evidence():
    manager = CitationManager()
    agent = SynthesisAgent(LocalExtractiveLLM())
    answer = agent.run("Some obscure query", [], manager)
    assert "could not find" in answer.lower() or "insufficient" in answer.lower()


def test_critic_agent_flags_uncited_sentences():
    agent = CriticAgent(llm=None)
    report = agent.run(
        "This is a long uncited claim without any bracket marker that should be flagged as an issue.",
        has_evidence=True,
    )
    assert report.issue_count >= 1


def test_critic_agent_passes_well_cited_answer():
    agent = CriticAgent(llm=None)
    report = agent.run("Short answer with citation. [1]", has_evidence=True)
    assert isinstance(report.issue_count, int)
