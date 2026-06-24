"""BM25 sparse retrieval index for Chinese legal text.

Complements dense (Chroma) retrieval for exact keyword matching:
- Article numbers (e.g. "第264条")
- Crime names (e.g. "盗窃罪", "故意杀人罪")
- Legal terminology
"""

import pickle
import logging
from pathlib import Path
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class BM25Index:
    """BM25 sparse retrieval index with jieba tokenization.

    Builds an in-memory BM25 index from documents and supports
    keyword-based search that complements dense vector retrieval.

    Supports pickle save/load to avoid rebuilding on every startup.
    """

    def __init__(self):
        self._documents: list[Document] = []
        self._bm25 = None
        self._corpus: list[list[str]] = []

    def build(self, documents: list[Document]) -> None:
        """Build the BM25 index from documents."""
        import jieba
        from rank_bm25 import BM25Okapi

        self._documents = documents
        self._corpus = [list(jieba.cut(doc.page_content)) for doc in documents]
        self._bm25 = BM25Okapi(self._corpus)
        logger.info("BM25 index built with %d documents", len(documents))

    def save(self, path: str) -> None:
        """Persist BM25 index to disk via pickle.

        Saves (documents, corpus) — the BM25Okapi object is not pickled,
        but we can rebuild it from corpus."""
        data = {
            "documents": self._documents,
            "corpus": self._corpus,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(data, f)
        logger.info("BM25 index saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        """Load BM25 index from disk and rebuild the searcher."""
        from rank_bm25 import BM25Okapi
        with open(path, "rb") as f:
            data = pickle.load(f)
        idx = cls()
        idx._documents = data["documents"]
        idx._corpus = data["corpus"]
        idx._bm25 = BM25Okapi(idx._corpus)
        logger.info("BM25 index loaded from %s (%d docs)", path, len(idx._documents))
        return idx

    @property
    def is_built(self) -> bool:
        return self._bm25 is not None

    def search(self, query: str, k: int = 10) -> list[tuple[Document, float]]:
        """Search with BM25 ranking."""
        import jieba

        if not self._bm25:
            raise RuntimeError("BM25Index not built. Call build() first.")

        tokenized = list(jieba.cut(query))
        scores = self._bm25.get_scores(tokenized)
        indexed = sorted(
            enumerate(scores),
            key=lambda x: x[1],
            reverse=True,
        )[:k]
        return [(self._documents[idx], score) for idx, score in indexed if score > 0]

    @staticmethod
    def normalize_scores(results: list[tuple[Document, float]]) -> list[tuple[Document, float]]:
        """Min-max normalize BM25 scores to [0, 1] range for fusion."""
        if not results:
            return results
        scores = [s for _, s in results]
        min_s, max_s = min(scores), max(scores)
        if max_s == min_s:
            return [(doc, 1.0) for doc, _ in results]
        return [(doc, (score - min_s) / (max_s - min_s)) for doc, score in results]
    @staticmethod
    def load(file_path):
        with open(file_path, "rb") as f:
            return pickle.load(f)
