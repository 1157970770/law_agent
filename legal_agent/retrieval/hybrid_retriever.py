"""Hybrid retrieval: dense (Chroma) + sparse (BM25) with RRF fusion.

Combines complementary retrieval signals:
- Dense: semantic similarity for conceptual matching
- Sparse: BM25 keyword matching for article numbers, crime names
"""

import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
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
        categories: list[str] | None = None,
    ) -> list[Document]:
        """Retrieve documents using both dense and sparse paths.

        Args:
            query: Search query string.
            top_n: Number of documents to return after fusion.
            dense_k: Documents to fetch from Chroma (defaults to top_n).
            sparse_k: Documents to fetch from BM25 (defaults to top_n).
            categories: Optional law categories to filter by
                (Chroma metadata filter + BM25 post-filter).
                None = no filter, search all categories.

        Returns:
            Deduplicated, RRF-fused list of Documents.
        """
        dk = dense_k or top_n
        sk = sparse_k or top_n

        # ── Dense retrieval (Chroma) — category-aware ──
        if categories:
            filter_cond = {"law_category": {"$in": categories}}
            dense_docs = self._chroma.similarity_search(
                query, k=dk, filter=filter_cond,
            )
        else:
            dense_docs = self._chroma.similarity_search(query, k=dk)

        # ── Sparse retrieval (BM25) — category post-filter ──
        sparse_raw = self._bm25.search(query, k=sk)
        if categories:
            sparse_docs = [
                (doc, score) for doc, score in sparse_raw
                if doc.metadata.get("law_category") in categories
            ]
        else:
            sparse_docs = [(d, s) for d, s in sparse_raw]

        # ── Wrap as rank lists for RRF (rank determined by order) ──
        dense_ranked = [(d, 0.0) for d in dense_docs]
        sparse_ranked = [(d, 0.0) for d, _ in sparse_docs]

        # ── RRF Fusion ──
        fused = self._rrf_fusion(dense_ranked, sparse_ranked)

        # ── Deduplicate and take top-N ──
        docs = self._deduplicate_top_n(fused, top_n)

        logger.debug(
            "Hybrid retrieval: %d dense + %d sparse → %d fused → %d unique",
            len(dense_docs), len(sparse_docs), len(fused), len(docs),
        )
        return docs

    def retrieve_multi_query(
        self,
        queries: list[str],
        top_n: int = 20,
        categories: list[str] | None = None,
    ) -> list[Document]:
        """Retrieve for multiple query variants and merge results.

        Query variants run in parallel via ThreadPoolExecutor —
        Chroma and BM25 are I/O-bound (embedding encode + index lookup)
        so threading improves throughput significantly over the
        sequential approach when there are 3+ query variants.

        Args:
            queries: List of optimized query strings.
            top_n: Final document count after merging.
            categories: Optional law categories to filter by.

        Returns:
            Merged, deduplicated list of Documents.
        """
        all_dense = []
        all_sparse = []

        def _fetch_one(q: str) -> tuple[list, list]:
            """Fetch dense + sparse results for a single query variant.

            Checks L2 Redis cache first; on hit skips both Chroma and BM25.
            """
            # L2 cache check
            try:
                from legal_agent.cache.redis_cache import cache
                dense_cached = cache.get_subq_dense(q)
                sparse_cached = cache.get_subq_sparse(q)
                if dense_cached is not None and sparse_cached is not None:
                    return dense_cached, sparse_cached
            except Exception:
                pass

            # Cache miss — run actual search with category filter
            if categories:
                filter_cond = {"law_category": {"$in": categories}}
                dense = self._chroma.similarity_search(
                    q, k=top_n, filter=filter_cond,
                )
            else:
                dense = self._chroma.similarity_search(q, k=top_n)
            sparse_raw = self._bm25.search(q, k=top_n)
            if categories:
                sparse = [
                    (doc, score) for doc, score in sparse_raw
                    if doc.metadata.get("law_category") in categories
                ]
            else:
                sparse = [(d, s) for d, s in sparse_raw]

            # L2 cache write
            try:
                from legal_agent.cache.redis_cache import cache
                cache.set_subq_dense(q, dense)
                cache.set_subq_sparse(q, sparse)
            except Exception:
                pass

            return dense, sparse

        with ThreadPoolExecutor(max_workers=min(len(queries), 4)) as pool:
            futures = {pool.submit(_fetch_one, q): q for q in queries}
            for fut in as_completed(futures):
                try:
                    dense_docs, sparse_docs = fut.result()
                except Exception:
                    logger.exception("Hybrid retrieval failed for query variant")
                    continue
                all_dense.extend((d, 0.0) for d in dense_docs)
                all_sparse.extend((d, 0.0) for d, _ in sparse_docs)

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
