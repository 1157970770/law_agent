"""Embedding model factory for dense vector retrieval.

Supports:
- Local: shibing624/text2vec-base-chinese via sentence-transformers
- OpenAI: text-embedding-3-small via API
"""

from langchain.embeddings.base import Embeddings


class LocalChineseEmbeddings(Embeddings):
    """LangChain-compatible wrapper around sentence-transformers Chinese model.

    Uses shibing624/text2vec-base-chinese (~400MB, no API cost).
    """

    def __init__(self, model_name: str = "shibing624/text2vec-base-chinese"):
        from sentence_transformers import SentenceTransformer
        import os
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        self._model = SentenceTransformer(model_name, local_files_only=True)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self._model.encode(
            texts,
            show_progress_bar=True,
            batch_size=32,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        # L3 cache: check Redis for pre-computed embedding
        try:
            from legal_agent.cache.redis_cache import cache
            cached = cache.get_embedding(text)
            if cached is not None:
                return cached
        except Exception:
            pass

        embedding = self._model.encode(text, show_progress_bar=False)
        result = embedding.tolist()

        # L3 cache: store embedding
        try:
            from legal_agent.cache.redis_cache import cache
            cache.set_embedding(text, result)
        except Exception:
            pass

        return result


def create_embeddings(mode: str = "local", model_name: str = "") -> Embeddings:
    """Factory: create an embedding model instance.

    Args:
        mode: "local" for sentence-transformers, "openai" for OpenAI API.
        model_name: Override the default model name.

    Returns:
        A LangChain Embeddings instance.

    Raises:
        ValueError: If mode is unknown or API key is missing.
    """
    if mode == "local":
        name = model_name or "shibing624/text2vec-base-chinese"
        return LocalChineseEmbeddings(model_name=name)

    elif mode == "openai":
        from langchain_openai import OpenAIEmbeddings
        name = model_name or "text-embedding-3-small"
        return OpenAIEmbeddings(model=name)

    else:
        raise ValueError(f"Unknown embedding mode: {mode}. Use 'local' or 'openai'.")
