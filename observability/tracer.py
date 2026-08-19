"""
Lightweight observability / system-trace module.

Every agent step, tool call, and LLM invocation is recorded as a TraceEvent so
the Streamlit UI can render a full execution trace for a query (the "system
trace" / observability requirement) and so evaluation code can compute
latency and reliability metrics.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import TRACES_DIR
from src.utils.helpers import new_id


@dataclass
class TraceEvent:
    id: str
    span: str  # e.g. "agent", "tool_call", "llm_call", "retrieval", "pipeline"
    name: str  # e.g. "ResearchAgent", "calculator", "hybrid_retrieve"
    status: str = "started"  # started | success | error
    start_ts: float = field(default_factory=time.time)
    end_ts: Optional[float] = None
    duration_ms: Optional[float] = None
    input_summary: Optional[str] = None
    output_summary: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent_id: Optional[str] = None

    def finish(self, status: str = "success", output_summary: Optional[str] = None,
               metadata: Optional[Dict[str, Any]] = None) -> None:
        self.end_ts = time.time()
        self.duration_ms = round((self.end_ts - self.start_ts) * 1000, 2)
        self.status = status
        if output_summary is not None:
            self.output_summary = output_summary
        if metadata:
            self.metadata.update(metadata)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Tracer:
    """Collects trace events for a single run / query and can persist them."""

    def __init__(self, run_id: Optional[str] = None):
        self.run_id = run_id or new_id("run")
        self.events: List[TraceEvent] = []

    def start(self, span: str, name: str, input_summary: str = "",
              parent_id: Optional[str] = None, **metadata) -> TraceEvent:
        event = TraceEvent(
            id=new_id("evt"),
            span=span,
            name=name,
            input_summary=input_summary,
            parent_id=parent_id,
            metadata=metadata,
        )
        self.events.append(event)
        return event

    def as_records(self) -> List[Dict[str, Any]]:
        return [e.to_dict() for e in self.events]

    def total_duration_ms(self) -> float:
        top = [e for e in self.events if e.parent_id is None and e.duration_ms]
        return round(sum(e.duration_ms for e in top), 2)

    def error_count(self) -> int:
        return sum(1 for e in self.events if e.status == "error")

    def save(self) -> Path:
        path = TRACES_DIR / f"{self.run_id}.json"
        path.write_text(json.dumps(self.as_records(), indent=2, default=str), encoding="utf-8")
        return path


class trace_span:
    """Context manager for convenient tracing: `with tracer.span(...) as ev:`"""

    def __init__(self, tracer: Tracer, span: str, name: str, input_summary: str = "",
                 parent_id: Optional[str] = None, **metadata):
        self.tracer = tracer
        self.span = span
        self.name = name
        self.input_summary = input_summary
        self.parent_id = parent_id
        self.metadata = metadata
        self.event: Optional[TraceEvent] = None

    def __enter__(self) -> TraceEvent:
        self.event = self.tracer.start(
            self.span, self.name, self.input_summary, self.parent_id, **self.metadata
        )
        return self.event

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.event is None:
            return False
        if exc_type is not None:
            self.event.finish(status="error", output_summary=str(exc_val))
            return False
        if self.event.status == "started":
            self.event.finish(status="success")
        return False


# Attach convenience method
def _tracer_span(self: Tracer, span: str, name: str, input_summary: str = "",
                  parent_id: Optional[str] = None, **metadata) -> trace_span:
    return trace_span(self, span, name, input_summary, parent_id, **metadata)


Tracer.span = _tracer_span  # type: ignore[attr-defined]
