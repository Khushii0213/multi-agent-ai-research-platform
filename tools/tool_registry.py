"""
Central registry of callable "tools" the agents can invoke, with tracing so
every tool call shows up in the observability/system trace view.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from src.observability.tracer import Tracer
from src.tools.calculator_tool import safe_calculate
from src.tools.search_tool import external_web_search_stub, local_corpus_search
from src.tools.stats_tool import load_and_summarize_csv, top_n_by_column


@dataclass
class ToolSpec:
    name: str
    description: str
    fn: Callable[..., Any]


class ToolRegistry:
    def __init__(self, retriever=None):
        self.retriever = retriever
        self._tools: Dict[str, ToolSpec] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register("calculator", "Evaluate a safe arithmetic expression.", safe_calculate)
        self.register("csv_summary", "Summarize a CSV file's numeric columns.", load_and_summarize_csv)
        self.register("csv_top_n", "Get top-N rows of a CSV by a column.", top_n_by_column)
        self.register(
            "corpus_search",
            "Hybrid BM25+vector search over the ingested knowledge base.",
            lambda query, top_k=4: local_corpus_search(self.retriever, query, top_k) if self.retriever else [],
        )
        self.register("web_search", "External web search (disabled, no API key).", external_web_search_stub)

    def register(self, name: str, description: str, fn: Callable[..., Any]) -> None:
        self._tools[name] = ToolSpec(name=name, description=description, fn=fn)

    def list_tools(self) -> List[Dict[str, str]]:
        return [{"name": t.name, "description": t.description} for t in self._tools.values()]

    def call(self, name: str, tracer: Optional[Tracer] = None, parent_id: Optional[str] = None,
              **kwargs) -> Any:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        spec = self._tools[name]
        if tracer is not None:
            with tracer.span("tool_call", name, input_summary=str(kwargs), parent_id=parent_id) as ev:
                result = spec.fn(**kwargs)
                ev.finish(output_summary=str(result)[:300])
                return result
        return spec.fn(**kwargs)
