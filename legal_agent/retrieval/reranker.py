"""Cross-Encoder re-ranking for retrieved documents.

Re-ranks coarse retrieval results (top 20-30) down to a small set
of highly relevant documents (top 5) using a cross-encoder model.

Model: BAAI/bge-reranker-v2-m3 (multilingual, Chinese-optimized)
"""

import logging
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Cross-Encoder re-ranker for Chinese legal text.

    Uses a cross-encoder model to compute fine-grained relevance
    scores between query and each candidate document.
    Significantly outperforms bi-encoder (embedding) similarity.

    Model options:
    - BAAI/bge-reranker-v2-m3 (recommended): multilingual, ~1GB
    - BAAI/bge-reranker-v2-minicpm-layerwise: lighter, ~400MB
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        score_threshold: float = 0.0,
    ):
        self._model_name = model_name
        self._score_threshold = score_threshold
        self._model = None

    @property
    def model(self):
        """Lazy-load the cross-encoder model."""
        if self._model is None:
            from sentence_transformers import CrossEncoder
            logger.info("Loading Cross-Encoder model: %s", self._model_name)
            self._model = CrossEncoder(
                self._model_name,
                max_length=512,
                local_files_only=True,
            )
        return self._model

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int = 5,
    ) -> list[Document]:
        """Re-rank documents using Cross-Encoder scoring.

        Args:
            query: User query string.
            documents: Candidate documents from hybrid retrieval.
            top_k: Number of documents to return after re-ranking.

        Returns:
            Top-k Documents sorted by cross-encoder relevance score.
        """
        if not documents:
            return []

        # ── Build (query, doc_text) pairs ──
        pairs = [(query, doc.page_content) for doc in documents]

        # ── Cross-Encoder scoring ──
        scores = self.model.predict(
            pairs,
            show_progress_bar=False,
            batch_size=16,
        )

        # ── Sort and filter ──
        scored = list(zip(documents, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        reranked = []
        for doc, score in scored:
            if score >= self._score_threshold:
                # Store relevance score in metadata for debugging
                doc.metadata["rerank_score"] = float(score)
                reranked.append(doc)
                if len(reranked) >= top_k:
                    break

        logger.debug(
            "Re-ranked %d → %d documents (threshold=%.2f)",
            len(documents), len(reranked), self._score_threshold,
        )
        return reranked
