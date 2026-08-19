"""
Central configuration for the Multi-Agent AI Research & Decision Intelligence
Platform. All values are loaded from environment variables (via .env) with
sane, fully-offline-capable defaults so the app runs without any API keys.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
SAMPLE_DOCS_DIR = DATA_DIR / "sample_docs"
INDEX_DIR = DATA_DIR / "index"
UPLOADS_DIR = DATA_DIR / "uploads"
EVAL_DIR = DATA_DIR / "eval"
TRACES_DIR = ROOT_DIR / "logs" / "traces"

for _d in (INDEX_DIR, UPLOADS_DIR, TRACES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _get_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    # LLM
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "local").lower())
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    anthropic_model: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
    )

    # Retrieval
    chunk_size: int = field(default_factory=lambda: _get_int("CHUNK_SIZE", 800))
    chunk_overlap: int = field(default_factory=lambda: _get_int("CHUNK_OVERLAP", 120))
    top_k_retrieval: int = field(default_factory=lambda: _get_int("TOP_K_RETRIEVAL", 8))
    top_k_rerank: int = field(default_factory=lambda: _get_int("TOP_K_RERANK", 4))
    hybrid_alpha: float = field(default_factory=lambda: _get_float("HYBRID_ALPHA", 0.5))

    # App
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    @property
    def effective_llm_provider(self) -> str:
        """Fall back to 'local' automatically if no key is configured."""
        if self.llm_provider == "openai" and self.openai_api_key:
            return "openai"
        if self.llm_provider == "anthropic" and self.anthropic_api_key:
            return "anthropic"
        return "local"


settings = Settings()
