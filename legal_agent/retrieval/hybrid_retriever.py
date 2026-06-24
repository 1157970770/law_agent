"""Hybrid retrieval: dense (Chroma) + sparse (BM25) with RRF fusion.

Combines complementary retrieval signals:
- Dense: semantic similarity for conceptual matching
- Sparse: BM25 keyword matching for article numbers, crime names
"""

import logging
from collections import defaultdict
from langchain_core.documents import Document
from langchain.embeddings.base import Embeddings

logger = logging.getLogger(__name__)


# Reciprocal Rank Fusion constant
RRF_K = 60


class HybridRetriever:
    """Multi-path retriever combining dense and sparse search.

    Fuses results from Chroma (dense) and BM25 (sparse) using
    Reciprocal Rank Fusion, then returns deduplicated top-N.
    """

    def __init__(
        self,
        chroma_store,
        bm25_index,
    ):
        self._chroma = chroma_store
        self._bm25 = bm25_index

    def retrieve(
        self,
        query: str,
        top_n: int = 20,
        dense_k: int | None = None,
        sparse_k: int | None = None,
    ) -> list[Document]:
        """Retrieve documents using both dense and sparse paths.

        Args:
            query: Search query string.
            top_n: Number of documents to return after fusion.
            dense_k: Documents to fetch from Chroma (defaults to top_n).
            sparse_k: Documents to fetch from BM25 (defaults to top_n).

        Returns:
            Deduplicated, RRF-fused list of Documents.
        """
        dk = dense_k or top_n
        sk = sparse_k or top_n

        # ── Dense retrieval (Chroma) ──
        dense_results = self._chroma.similarity_search_with_relevance_scores(
            query, k=dk,
        )
        # dense_results: list[(Document, score)]

        # ── Sparse retrieval (BM25) ──
        sparse_results = self._bm25.search(query, k=sk)
        # sparse_results: list[(Document, score)]

        # ── RRF Fusion ──
        fused = self._rrf_fusion(dense_results, sparse_results)

        # ── Deduplicate and take top-N ──
        docs = self._deduplicate_top_n(fused, top_n)

        logger.debug(
            "Hybrid retrieval: %d dense + %d sparse → %d fused → %d unique",
            len(dense_results), len(sparse_results), len(fused), len(docs),
        )
        return docs

    def retrieve_multi_query(
        self,
        queries: list[str],
        top_n: int = 20,
    ) -> list[Document]:
        """Retrieve for multiple query variants and merge results.

        Each query variant independently triggers hybrid retrieval.
        Results are merged via RRF across all queries.

        Args:
            queries: List of optimized query strings.
            top_n: Final document count after merging.

        Returns:
            Merged, deduplicated list of Documents.
        """
        all_dense = []
        all_sparse = []

        for q in queries:
            dense = self._chroma.similarity_search_with_relevance_scores(q, k=top_n)
            sparse = self._bm25.search(q, k=top_n)
            all_dense.extend(dense)
            all_sparse.extend(sparse)

        fused = self._rrf_fusion(all_dense, all_sparse)
        return self._deduplicate_top_n(fused, top_n)

    # ─── Private ──────────────────────────────────────

    @staticmethod
    def _rrf_fusion(
        dense_results: list[tuple[Document, float]],
        sparse_results: list[tuple[Document, float]],
    ) -> list[tuple[Document, float]]:
        """Fuse two ranked lists using Reciprocal Rank Fusion.

        score(d) = Σ 1 / (k + rank_i(d))  where k=60
        """
        scores: dict[str, float] = defaultdict(float)
        doc_map: dict[str, Document] = {}

        for rank, (doc, _score) in enumerate(dense_results, start=1):
            key = doc.page_content
            doc_map[key] = doc
            scores[key] += 1.0 / (RRF_K + rank)

        for rank, (doc, _score) in enumerate(sparse_results, start=1):
            key = doc.page_content
            doc_map[key] = doc
            scores[key] += 1.0 / (RRF_K + rank)

        # Sort by fused score descending
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [(doc_map[key], score) for key, score in sorted_items]

    @staticmethod
    def _deduplicate_top_n(
        results: list[tuple[Document, float]],
        top_n: int,
    ) -> list[Document]:
        """Deduplicate by page_content and return top-N Documents."""
        seen: set[str] = set()
        deduped: list[Document] = []

        for doc, _score in results:
            key = doc.page_content
            if key not in seen:
                seen.add(key)
                deduped.append(doc)
                if len(deduped) >= top_n:
                    break

        return deduped
