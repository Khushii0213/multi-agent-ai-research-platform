"""
Conversational memory.

Tracks turn-by-turn history for a session (query, answer, citations,
confidence) so follow-up questions can be contextualised, and exposes a
condensed "memory context" string that agents can prepend to their prompts.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.helpers import new_id, now_ts, truncate


@dataclass
class Turn:
    turn_id: str
    query: str
    answer: str
    citations: List[str] = field(default_factory=list)
    confidence: Optional[float] = None
    timestamp: float = field(default_factory=now_ts)


class ConversationMemory:
    def __init__(self, session_id: Optional[str] = None, max_turns: int = 20):
        self.session_id = session_id or new_id("session")
        self.max_turns = max_turns
        self.turns: List[Turn] = []

    def add_turn(self, query: str, answer: str, citations: Optional[List[str]] = None,
                 confidence: Optional[float] = None) -> Turn:
        turn = Turn(
            turn_id=new_id("turn"),
            query=query,
            answer=answer,
            citations=citations or [],
            confidence=confidence,
        )
        self.turns.append(turn)
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]
        return turn

    def recent_context(self, n: int = 3) -> str:
        if not self.turns:
            return ""
        recent = self.turns[-n:]
        lines = []
        for t in recent:
            lines.append(f"User previously asked: {t.query}")
            lines.append(f"Assistant previously answered: {truncate(t.answer, 300)}")
        return "\n".join(lines)

    def to_records(self) -> List[Dict[str, Any]]:
        return [asdict(t) for t in self.turns]

    def clear(self) -> None:
        self.turns.clear()

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_records(), indent=2, default=str), encoding="utf-8")

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        self.turns = [Turn(**d) for d in data]
