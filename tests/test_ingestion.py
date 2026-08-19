"""Tests for document loaders and chunking."""
from __future__ import annotations

from pathlib import Path

from config import SAMPLE_DOCS_DIR
from src.ingestion.chunker import chunk_text, chunk_document
from src.ingestion.loaders import (
    load_csv, load_directory, load_docx, load_markdown, load_pdf, load_txt,
)


def test_load_markdown():
    docs = load_markdown(SAMPLE_DOCS_DIR / "ai_research_overview.md")
    assert len(docs) == 1
    assert "Multi-Agent Systems" in docs[0].text
    assert docs[0].doc_type == "markdown"


def test_load_txt():
    docs = load_txt(SAMPLE_DOCS_DIR / "climate_change_report.txt")
    assert len(docs) == 1
    assert "renewable" in docs[0].text.lower()


def test_load_csv_produces_summary_and_rows():
    docs = load_csv(SAMPLE_DOCS_DIR / "company_financials.csv")
    kinds = {d.metadata.get("kind") for d in docs}
    assert "summary" in kinds
    assert "rows" in kinds
    assert len(docs) > 1


def test_load_docx():
    docs = load_docx(SAMPLE_DOCS_DIR / "quarterly_business_review.docx")
    assert len(docs) == 1
    assert "Quarterly Business Review" in docs[0].text or "North America" in docs[0].text


def test_load_pdf():
    docs = load_pdf(SAMPLE_DOCS_DIR / "renewable_energy_paper.pdf")
    assert len(docs) == 1
    assert "storage" in docs[0].text.lower()


def test_load_directory_covers_all_formats():
    docs = load_directory(SAMPLE_DOCS_DIR)
    doc_types = {d.doc_type for d in docs}
    assert {"markdown", "txt", "csv", "docx", "pdf"}.issubset(doc_types)


def test_chunk_text_respects_size_and_overlap():
    text = "\n\n".join([f"Paragraph number {i} with some filler content to pad length." for i in range(20)])
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= 200 + 40  # allow small overlap slack


def test_chunk_document_produces_chunk_objects():
    docs = load_markdown(SAMPLE_DOCS_DIR / "ai_research_overview.md")
    chunks = chunk_document(docs[0], chunk_size=300, overlap=50)
    assert len(chunks) >= 1
    for c in chunks:
        assert c.doc_id == docs[0].doc_id
        assert c.text.strip() != ""
