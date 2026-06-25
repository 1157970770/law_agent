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
    reranker_score_threshold: float = 0.01  # floor threshold (dynamic median*0.3 also applied)
    reranker_max_length: int = 1024  # model fine-tuning length (not default 512)

    # ─── Paths ──────────────────────────────────────────
    chroma_persist_dir: str = "./data/chroma_db"
    pdf_path: str = "./Chinese-Laws/刑法.pdf"
    law_files_dir: str = "./Chinese-Laws"

    # ─── Pipeline Routing ───────────────────────────────
    router_method: str = "hybrid"       # "keyword" | "llm" | "hybrid"
    max_agent_iterations: int = 3       # max retrieval loops for complex questions
    self_reflect_on_simple: bool = False  # enable self-reflect on simple path

    # ─── Risk Filter ────────────────────────────────────
    risk_filter_enabled: bool = True
    risk_input_guard: bool = True       # block dangerous queries
    risk_output_guard: bool = True      # add disclaimers, check citations

    # ─── Redis Cache ─────────────────────────────────────
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_server_path: str = "C:/Redis/redis-server.exe"  # Windows native Redis
    redis_enabled: bool = True
    cache_l1_ttl: int = 900       # Full query: 15 min
    cache_l2_ttl: int = 1800      # Sub-query: 30 min
    cache_l3_ttl: int = 3600      # Embedding: 60 min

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
