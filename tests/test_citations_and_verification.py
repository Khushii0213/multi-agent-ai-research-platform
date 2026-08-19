"""Tests for citation generation, claim verification, and confidence estimation."""
from __future__ import annotations

from src.citations.citation_manager import CitationManager
from src.verification.claim_verifier import ClaimVerifier
from src.verification.confidence_estimator import ConfidenceEstimator


def test_citation_manager_registers_and_dedupes(sample_retriever):
    hits = sample_retriever.retrieve("multi-agent research platform architecture", top_k_final=4)
    manager = CitationManager()
    manager.register(hits)
    manager.register(hits)  # re-register same hits should not duplicate
    assert len(manager.citations) == len(hits)
    markers = [c.marker for c in manager.citations]
    assert markers == [f"[{i+1}]" for i in range(len(hits))]


def test_citation_manager_marker_for_unknown_chunk_returns_empty():
    manager = CitationManager()
    assert manager.marker_for("nonexistent_chunk_id") == ""


def test_claim_verifier_supports_grounded_claim(sample_retriever):
    hits = sample_retriever.retrieve("renewable energy storage lithium-ion battery costs", top_k_final=4)
    manager = CitationManager()
    manager.register(hits)
    verifier = ClaimVerifier()
    grounded_text = hits[0].chunk.text[:200] + "."
    verdicts = verifier.verify(grounded_text, hits, manager.marker_for)
    assert len(verdicts) >= 1
    assert any(v.verdict in {"SUPPORTED", "PARTIALLY_SUPPORTED"} for v in verdicts)


def test_claim_verifier_flags_unsupported_claim(sample_retriever):
    hits = sample_retriever.retrieve("renewable energy storage", top_k_final=4)
    manager = CitationManager()
    manager.register(hits)
    verifier = ClaimVerifier()
    unrelated = "The moon is made of green cheese according to ancient folklore tales."
    verdicts = verifier.verify(unrelated, hits, manager.marker_for)
    assert verdicts[0].verdict == "UNSUPPORTED"


def test_confidence_estimator_high_when_well_supported(sample_retriever):
    from src.verification.claim_verifier import ClaimVerdict

    hits = sample_retriever.retrieve("renewable energy", top_k_final=4)
    verdicts = [ClaimVerdict(claim="c1", verdict="SUPPORTED", support_score=0.9) for _ in range(3)]
    estimator = ConfidenceEstimator()
    report = estimator.estimate(hits, verdicts, critic_issue_count=0)
    assert report.category in {"High", "Medium"}
    assert 0 <= report.score <= 100


def test_confidence_estimator_low_when_unsupported_and_no_evidence():
    from src.verification.claim_verifier import ClaimVerdict

    verdicts = [ClaimVerdict(claim="c1", verdict="UNSUPPORTED", support_score=0.0)]
    estimator = ConfidenceEstimator()
    report = estimator.estimate([], verdicts, critic_issue_count=2)
    assert report.category == "Low"
    assert report.score < 40
