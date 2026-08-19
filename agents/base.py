"""Shared base class for all specialized agents."""
from __future__ import annotations

from typing import Optional

from src.observability.logger import get_logger
from src.observability.tracer import Tracer


class BaseAgent:
    name: str = "BaseAgent"

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    def _span(self, tracer: Optional[Tracer], input_summary: str = "", parent_id: Optional[str] = None,
               **metadata):
        if tracer is None:
            return _NullSpan()
        return tracer.span("agent", self.name, input_summary=input_summary, parent_id=parent_id, **metadata)


class _NullSpan:
    """No-op context manager used when tracing is disabled."""

    class _Ev:
        id = None

        def finish(self, *a, **k):
            pass

    def __enter__(self):
        return self._Ev()

    def __exit__(self, *a):
        return False
