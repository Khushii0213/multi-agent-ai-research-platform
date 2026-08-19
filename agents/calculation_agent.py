"""
Calculation agent: extracts arithmetic expressions or simple statistical
requests from the query and evaluates them safely via the calculator tool.
"""
from __future__ import annotations

import re
from typing import Optional

from src.agents.base import BaseAgent
from src.observability.tracer import Tracer
from src.tools.tool_registry import ToolRegistry

_EXPR_RE = re.compile(r"[-+]?\d[\d,\.]*\s*(?:[+\-*/^%]\s*[-+]?\d[\d,\.]*\s*)+")
_TRIGGER_RE = re.compile(r"\b(calculate|compute|what is|what's|how much is|sum of|product of)\b", re.IGNORECASE)


class CalculationAgent(BaseAgent):
    name = "CalculationAgent"

    def __init__(self, tools: ToolRegistry):
        super().__init__()
        self.tools = tools

    def extract_expression(self, query: str) -> Optional[str]:
        match = _EXPR_RE.search(query.replace(",", ""))
        if match:
            expr = match.group(0).strip().replace("^", "**")
            return expr
        return None

    def is_relevant(self, query: str) -> bool:
        return bool(_TRIGGER_RE.search(query)) and self.extract_expression(query) is not None

    def run(self, query: str, tracer: Optional[Tracer] = None,
             parent_id: Optional[str] = None) -> Optional[str]:
        if not self.is_relevant(query):
            return None
        expr = self.extract_expression(query)
        with self._span(tracer, input_summary=query, parent_id=parent_id) as ev:
            result = self.tools.call("calculator", tracer=tracer, parent_id=ev.id, expression=expr)
            if result.get("ok"):
                text = f"Calculation: {expr} = {result['result']}"
            else:
                text = f"Calculation attempted on '{expr}' failed: {result.get('error')}"
            ev.finish(output_summary=text[:200])
            return text
