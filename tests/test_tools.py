"""Tests for the tool registry and individual tools."""
from __future__ import annotations

import pytest

from config import SAMPLE_DOCS_DIR
from src.tools.calculator_tool import safe_calculate
from src.tools.stats_tool import load_and_summarize_csv
from src.tools.tool_registry import ToolRegistry


def test_safe_calculate_basic_arithmetic():
    result = safe_calculate("2 + 3 * 4")
    assert result["ok"] is True
    assert result["result"] == 14


def test_safe_calculate_rejects_unsafe_input():
    result = safe_calculate("__import__('os').system('echo hi')")
    assert result["ok"] is False


def test_safe_calculate_functions():
    result = safe_calculate("sqrt(16) + abs(-4)")
    assert result["ok"] is True
    assert result["result"] == 8.0


def test_csv_summary_tool():
    summary = load_and_summarize_csv(str(SAMPLE_DOCS_DIR / "company_financials.csv"))
    assert summary["n_rows"] == 25
    assert "revenue_musd" in summary["numeric_columns"]


def test_tool_registry_lists_tools_and_calls_calculator():
    registry = ToolRegistry()
    names = {t["name"] for t in registry.list_tools()}
    assert {"calculator", "csv_summary", "corpus_search", "web_search"}.issubset(names)
    result = registry.call("calculator", expression="10 / 2")
    assert result["result"] == 5.0


def test_tool_registry_unknown_tool_raises():
    registry = ToolRegistry()
    with pytest.raises(KeyError):
        registry.call("does_not_exist")
