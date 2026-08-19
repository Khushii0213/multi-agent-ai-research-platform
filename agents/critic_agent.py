"""
Critic agent: reviews the synthesized draft answer for unsupported claims,
missing citations, and other quality issues. Uses deterministic rule-based
checks (so scoring is reproducible regardless of LLM provider) plus an
optional LLM-generated qualitative commentary for the UI.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from src.agents.base import BaseAgent
from src.llm.client import BaseLLM
from src.observability.tracer import Tracer
from src.utils.helpers import split_sentences

CITATION_RE = re.compile(r"\[\d+\]")
SYSTEM_PROMPT = "CRITIC AGENT\nYou critique a draft answer for unsupported claims and clarity issues."


@dataclass
class CritiqueReport:
    issues: List[str] = field(default_factory=list)
    issue_count: int = 0
    llm_commentary: str = ""


class CriticAgent(BaseAgent):
    name = "CriticAgent"

    def __init__(self, llm: Optional[BaseLLM] = None):
        super().__init__()
        self.llm = llm

    def run(self, answer_text: str, has_evidence: bool, tracer: Optional[Tracer] = None,
             parent_id: Optional[str] = None) -> CritiqueReport:
        with self._span(tracer, input_summary=answer_text[:120], parent_id=parent_id) as ev:
            issues: List[str] = []
            if not answer_text.strip():
                issues.append("The draft answer is empty.")
            if not has_evidence:
                issues.append("No evidence was retrieved to support this answer.")

            sentences = split_sentences(answer_text)
            uncited = [s for s in sentences if len(s.split()) > 5 and not CITATION_RE.search(s)]
            if uncited:
                issues.append(f"{len(uncited)} substantive sentence(s) lack a citation marker.")

            if len(answer_text.strip()) < 20 and has_evidence:
                issues.append("Answer is unusually short given available evidence.")

            commentary = ""
            if self.llm is not None:
                try:
                    resp = self.llm.generate(answer_text, system=SYSTEM_PROMPT, max_tokens=200)
                    commentary = resp.text.strip()
                except Exception as exc:  # pragma: no cover - defensive
                    self.logger.warning("Critic LLM commentary failed: %s", exc)

            report = CritiqueReport(issues=issues, issue_count=len(issues), llm_commentary=commentary)
            ev.finish(output_summary=f"{report.issue_count} issue(s) found")
            return report
