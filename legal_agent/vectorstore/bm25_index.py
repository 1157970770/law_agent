"""BM25 sparse retrieval index for Chinese legal text.

Complements dense (Chroma) retrieval for exact keyword matching:
- Article numbers (e.g. "第264条")
- Crime names (e.g. "盗窃罪", "故意杀人罪")
- Legal terminology
"""

import logging
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class BM25Index:
    """BM25 sparse retrieval index with jieba tokenization.

    Builds an in-memory BM25 index from documents and supports
    keyword-based search that complements dense vector retrieval.
    """

    def __init__(self):
        self._documents: list[Document] = []
        self._bm25 = None
        self._corpus: list[list[str]] = []

    def build(self, documents: list[Document]) -> None:
        """Build the BM25 index from documents.

        Args:
            documents: LangChain Document objects.
        """
        import jieba
        from rank_bm25 import BM25Okapi

        self._documents = documents
        self._corpus = [list(jieba.cut(doc.page_content)) for doc in documents]
        self._bm25 = BM25Okapi(self._corpus)
        logger.info("BM25 index built with %d documents", len(documents))

    @property
    def is_built(self) -> bool:
        return self._bm25 is not None

    def search(self, query: str, k: int = 10) -> list[tuple[Document, float]]:
        """Search with BM25 ranking.

        Args:
            query: Chinese query string.
            k: Number of top results to return.

        Returns:
            List of (Document, score) tuples sorted by BM25 score descending.
        """
        import jieba

        if not self._bm25:
            raise RuntimeError("BM25Index not built. Call build() first.")

        tokenized = list(jieba.cut(query))
        scores = self._bm25.get_scores(tokenized)

        # Get top-k indices sorted by score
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

        normalized = []
        for doc, score in results:
            norm_score = (score - min_s) / (max_s - min_s)
            normalized.append((doc, norm_score))
        return normalized
