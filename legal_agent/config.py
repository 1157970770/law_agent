"""Centralized configuration using pydantic-settings."""

from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application-wide settings loaded from .env file."""

    # ─── LLM ────────────────────────────────────────────
    llm_mode: str = "deepseek"  # "deepseek" | "openai"
    llm_model_name: str = "deepseek-chat"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048

    deepseek_api_key: str = ""
    openai_api_key: str = ""

    # ─── Embeddings ─────────────────────────────────────
    embedding_mode: str = "local"  # "local" | "openai"
    embedding_model_name: str = "shibing624/text2vec-base-chinese"

    # ─── Splitting ──────────────────────────────────────
    chunk_size: int = 2048        # max chars per chunk (articles kept intact)
    chunk_overlap: int = 128       # overlap for long articles that need splitting

    # ─── Retrieval ──────────────────────────────────────
    retrieval_top_k: int = 3        # final documents returned to LLM
    hybrid_top_n: int = 15          # candidates from hybrid retrieval before reranking

    # ─── Re-ranker ──────────────────────────────────────
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_top_k: int = 5         # documents after reranking
    reranker_score_threshold: float = 0.0  # minimum relevance score

    # ─── Paths ──────────────────────────────────────────
    chroma_persist_dir: str = "./data/chroma_db"
    pdf_path: str = "./Chinese-Laws/刑法.pdf"
    law_files_dir: str = "./Chinese-Laws"

    # ─── Agent ──────────────────────────────────────────
    max_retries: int = 3

    # ─── Logging ────────────────────────────────────────
    verbose: bool = False

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


# Resolve relative paths against project root
ROOT_DIR = Path(__file__).resolve().parent.parent
settings = Settings()


def resolve_path(path: str) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(path)
    if p.is_absolute():
        return p
    return ROOT_DIR / p
