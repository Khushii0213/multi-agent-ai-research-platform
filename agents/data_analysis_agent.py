"""
Data-analysis agent: detects tabular (CSV) evidence relevant to the query and
produces a numeric summary (descriptive statistics, correlations) via the
stats tool.
"""
from __future__ import annotations

import re
from typing import List, Optional

from src.agents.base import BaseAgent
from src.observability.tracer import Tracer
from src.retrieval.bm25_retriever import RetrievedChunk
from src.tools.tool_registry import ToolRegistry

DATA_KEYWORDS = re.compile(
    r"\b(average|mean|median|correlation|trend|data\s?set|statistics|distribution|"
    r"compare|highest|lowest|total|sum|percentage|growth|revenue|figures?)\b",
    re.IGNORECASE,
)


class DataAnalysisAgent(BaseAgent):
    name = "DataAnalysisAgent"

    def __init__(self, tools: ToolRegistry):
        super().__init__()
        self.tools = tools

    def is_relevant(self, query: str, evidence: List[RetrievedChunk]) -> bool:
        has_csv_evidence = any(e.chunk.doc_type == "csv" for e in evidence)
        mentions_data = bool(DATA_KEYWORDS.search(query))
        return has_csv_evidence and mentions_data

    def run(self, query: str, evidence: List[RetrievedChunk],
             tracer: Optional[Tracer] = None, parent_id: Optional[str] = None) -> Optional[str]:
        if not self.is_relevant(query, evidence):
            return None
        csv_paths = sorted({e.chunk.source_path for e in evidence if e.chunk.doc_type == "csv"})
        with self._span(tracer, input_summary=query, parent_id=parent_id) as ev:
            summaries = []
            for path in csv_paths:
                try:
                    result = self.tools.call("csv_summary", tracer=tracer, parent_id=ev.id, path=path)
                except Exception as exc:  # pragma: no cover - defensive
                    self.logger.warning("csv_summary failed for %s: %s", path, exc)
                    continue
                lines = [f"Dataset `{path.split('/')[-1]}`: {result.get('n_rows')} rows, "
                         f"{result.get('n_cols')} columns."]
                for col, stats in result.get("describe", {}).items():
                    lines.append(
                        f"  - {col}: mean={stats.get('mean')}, min={stats.get('min')}, max={stats.get('max')}"
                    )
                summaries.append("\n".join(lines))
            text = "\n\n".join(summaries) if summaries else None
            ev.finish(output_summary=(text or "no relevant csv data")[:200])
            return text
