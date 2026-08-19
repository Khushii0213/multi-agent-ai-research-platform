"""
Ingest the bundled sample documents (data/sample_docs) and build/persist the
hybrid retrieval index (data/index/default.pkl). Run this once before using
the Streamlit app, or trigger the equivalent action from within the app's
"Document Ingestion" tab.

Usage:
    python scripts/ingest_sample_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import SAMPLE_DOCS_DIR
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.vector_store import VectorStore


def main():
    store = VectorStore()
    pipeline = IngestionPipeline(store)
    chunks = pipeline.ingest_directory(SAMPLE_DOCS_DIR)
    path = store.save("default")
    print(f"Ingested {len(pipeline.raw_documents)} documents -> {len(chunks)} chunks.")
    print(f"Index saved to: {path}")


if __name__ == "__main__":
    main()
