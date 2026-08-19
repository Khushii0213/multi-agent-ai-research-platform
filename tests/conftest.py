"""Shared pytest fixtures."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from config import SAMPLE_DOCS_DIR
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_store import VectorStore


@pytest.fixture(scope="session")
def sample_store() -> VectorStore:
    store = VectorStore()
    pipeline = IngestionPipeline(store)
    pipeline.ingest_directory(SAMPLE_DOCS_DIR)
    return store


@pytest.fixture(scope="session")
def sample_retriever(sample_store) -> HybridRetriever:
    return HybridRetriever(sample_store)
