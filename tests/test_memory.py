"""Tests for conversational memory."""
from __future__ import annotations

from pathlib import Path

from src.memory.conversation_memory import ConversationMemory


def test_add_turn_and_recent_context():
    memory = ConversationMemory()
    memory.add_turn("What is RAG?", "RAG combines retrieval with generation. [1]", citations=["[1]"], confidence=80.0)
    memory.add_turn("What is reranking?", "Reranking re-scores candidates. [2]", citations=["[2]"], confidence=75.0)
    ctx = memory.recent_context(n=2)
    assert "What is RAG?" in ctx
    assert "What is reranking?" in ctx


def test_memory_respects_max_turns():
    memory = ConversationMemory(max_turns=3)
    for i in range(10):
        memory.add_turn(f"q{i}", f"a{i}")
    assert len(memory.turns) == 3
    assert memory.turns[-1].query == "q9"


def test_memory_clear():
    memory = ConversationMemory()
    memory.add_turn("q", "a")
    memory.clear()
    assert len(memory.turns) == 0


def test_memory_save_and_load(tmp_path: Path):
    memory = ConversationMemory()
    memory.add_turn("q1", "a1", citations=["[1]"], confidence=60.0)
    path = tmp_path / "mem.json"
    memory.save(path)

    loaded = ConversationMemory()
    loaded.load(path)
    assert len(loaded.turns) == 1
    assert loaded.turns[0].query == "q1"
    assert loaded.turns[0].confidence == 60.0
