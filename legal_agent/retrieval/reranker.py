"""Cross-Encoder re-ranking for retrieved documents.

Re-ranks coarse retrieval results (top 20-30) down to a small set
of highly relevant documents (top 5) using a cross-encoder model.

Model: BAAI/bge-reranker-v2-m3 (multilingual, Chinese-optimized)

Key design decisions:
- Enriched pairing: prepend article_no, crime_name, chapter to passage text
  so the CrossEncoder sees structural signals, not just raw content.
- Article-level diversity: only keep the best chunk per article_no,
  preventing one article's multiple chunks from monopolizing top_k slots.
- Dynamic threshold: use median-based floor to filter out irrelevant docs
  instead of a hardcoded 0.0.
- max_length=1024: matches the model's fine-tuning length (not the default 512).
"""

import logging
import numpy as np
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
        max_length: int = 1024,
    ):
        self._model_name = model_name
        self._score_threshold = score_threshold
        self._max_length = max_length
        self._model = None

    @property
    def model(self):
        """Lazy-load the cross-encoder model."""
        if self._model is None:
            from sentence_transformers import CrossEncoder
            import os
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            logger.info("Loading Cross-Encoder model: %s (max_length=%d)",
                        self._model_name, self._max_length)
            self._model = CrossEncoder(
                self._model_name,
                max_length=self._max_length,
                local_files_only=True,
            )
        return self._model

    # ── Public API ──────────────────────────────────────────

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int = 5,
    ) -> list[Document]:
        """Re-rank documents using Cross-Encoder scoring with diversity.

        Args:
            query: User query string (should be optimized/legal-term version).
            documents: Candidate documents from hybrid retrieval.
            top_k: Number of documents to return after re-ranking.

        Returns:
            Top-k Documents sorted by cross-encoder relevance score,
            with article-level diversity applied.
        """
        if not documents:
            return []

        # ── Build enriched (query, passage) pairs ──
        pairs = [(query, self._build_passage(doc)) for doc in documents]

        # ── Cross-Encoder scoring ──
        raw_scores = self.model.predict(
            pairs,
            show_progress_bar=False,
            batch_size=16,
        )

        # ── Normalize scores to 0~1 via sigmoid ──
        scores = 1.0 / (1.0 + np.exp(-np.array(raw_scores, dtype=float)))

        # ── Dynamic threshold: median * 0.3, floor 0.01 ──
        dynamic_threshold = max(0.01, float(np.median(scores)) * 0.3)
        effective_threshold = max(self._score_threshold, dynamic_threshold)
        logger.debug("Dynamic threshold=%.4f (median=%.4f, config=%.2f)",
                      effective_threshold, float(np.median(scores)), self._score_threshold)

        # ── Article-level diversity selection ──
        reranked = self._select_diverse(documents, scores, top_k, effective_threshold)

        logger.debug(
            "Re-ranked %d → %d documents (threshold=%.4f, top_k=%d)",
            len(documents), len(reranked), effective_threshold, top_k,
        )
        return reranked

    # ── Internal helpers ────────────────────────────────────

    @staticmethod
    def _build_passage(doc: Document) -> str:
        """Build enriched passage text with legal metadata as prefix.

        Prepending article_no, crime_name, and chapter gives the
        CrossEncoder structural signals about which legal provision
        this passage belongs to — critical for distinguishing between
        similar-sounding articles (e.g. 盗窃 art.264 vs 抢劫 art.263).
        """
        article_no = doc.metadata.get("article_no", "")
        crime_name = doc.metadata.get("crime_name", "")
        chapter = doc.metadata.get("chapter", "")

        parts = []
        if article_no:
            law_name = doc.metadata.get("law_name", "法律")
            parts.append(f"《{law_name}》{article_no}")
        if crime_name:
            parts.append(f"【{crime_name}】")
        if chapter:
            parts.append(f"[{chapter}]")
        parts.append(doc.page_content)

        return "\n".join(parts)

    @staticmethod
    def _select_diverse(
        documents: list[Document],
        scores: np.ndarray,
        top_k: int,
        threshold: float,
    ) -> list[Document]:
        """Select top-k documents with article-level diversity.

        Only keeps the highest-scoring chunk per article_no,
        preventing one article's multiple chunks from crowding out
        other relevant articles in the top_k.

        Documents without an article_no are included after
        article-no-bearing documents, sorted by score.
        """
        article_best: dict[str, tuple[Document, float]] = {}
        no_article: list[tuple[Document, float]] = []

        for doc, score in zip(documents, scores):
            score_f = float(score)
            if score_f < threshold:
                continue

            art = doc.metadata.get("article_no")
            if art:
                if art not in article_best or score_f > article_best[art][1]:
                    article_best[art] = (doc, score_f)
            else:
                no_article.append((doc, score_f))

        # Sort article-best by score descending
        merged = sorted(article_best.values(), key=lambda x: x[1], reverse=True)

        # Append no-article docs sorted by score
        no_article.sort(key=lambda x: x[1], reverse=True)
        merged.extend(no_article)

        # Attach rerank_score metadata and return top_k
        result = []
        for doc, score in merged[:top_k]:
            doc.metadata["rerank_score"] = float(round(score, 4))
            result.append(doc)

        return result
