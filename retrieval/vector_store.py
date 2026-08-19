"""
In-memory (with optional on-disk persistence) index that backs both the BM25
and TF-IDF vector retrievers used by the hybrid retriever. Kept dependency
light (scikit-learn + rank_bm25 only) so the whole platform installs and runs
without downloading any neural embedding models.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Optional

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from config import INDEX_DIR
from src.ingestion.chunker import Chunk
from src.utils.helpers import tokenize


class VectorStore:
    def __init__(self):
        self.chunks: List[Chunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._tokenized_corpus: List[List[str]] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None

    # ------------------------------------------------------------------ build
    def build(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        self._tokenized_corpus = [tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if chunks else None

        texts = [c.text for c in chunks]
        if texts:
            self._vectorizer = TfidfVectorizer(
                stop_words="english", ngram_range=(1, 2), max_features=50_000
            )
            self._tfidf_matrix = self._vectorizer.fit_transform(texts)
        else:
            self._vectorizer = None
            self._tfidf_matrix = None

    def add(self, chunks: List[Chunk]) -> None:
        """Incrementally add chunks by rebuilding the index (simple & robust)."""
        self.build(self.chunks + chunks)

    @property
    def is_empty(self) -> bool:
        return len(self.chunks) == 0

    # --------------------------------------------------------------- queries
    def bm25_scores(self, query: str):
        if self._bm25 is None:
            return []
        return self._bm25.get_scores(tokenize(query))

    def tfidf_query_vector(self, query: str):
        if self._vectorizer is None:
            return None
        return self._vectorizer.transform([query])

    @property
    def tfidf_matrix(self):
        return self._tfidf_matrix

    # ----------------------------------------------------------- persistence
    def save(self, name: str = "default") -> Path:
        path = INDEX_DIR / f"{name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "chunks": self.chunks,
                    "tokenized_corpus": self._tokenized_corpus,
                    "vectorizer": self._vectorizer,
                    "tfidf_matrix": self._tfidf_matrix,
                },
                f,
            )
        return path

    def load(self, name: str = "default") -> bool:
        path = INDEX_DIR / f"{name}.pkl"
        if not path.exists():
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.chunks = data["chunks"]
        self._tokenized_corpus = data["tokenized_corpus"]
        self._vectorizer = data["vectorizer"]
        self._tfidf_matrix = data["tfidf_matrix"]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None
        return True
