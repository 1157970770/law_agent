"""Semantic case matching via Chroma over case fact embeddings.

Creates and queries a 'case_facts' Chroma collection where each document
is a case's fact text (truncated). Searches by embedding similarity to
the user query, then hydrates full case details from SQLite.

This complements the existing article-number-based CaseRetriever —
article matching finds "same law article" cases, semantic matching
finds "similar fact pattern" cases.
"""

import logging
from langchain_core.documents import Document as LCDocument
from langchain.embeddings.base import Embeddings

from legal_agent.config import settings

logger = logging.getLogger(__name__)


class CaseSemanticMatcher:
    """Semantic matcher using Chroma over case fact embeddings.

    Usage::

        matcher = CaseSemanticMatcher(embeddings, "./data/chroma_db")
        if not matcher.index_exists():
            matcher.build_index(all_case_dicts)
        results = matcher.search("酒后持啤酒瓶击打头部致轻伤", top_k=5)
        # results is a list of case dicts from SQLite
    """

    def __init__(self, embeddings: Embeddings, persist_dir: str) -> None:
        self._embeddings = embeddings
        self._persist_dir = persist_dir
        self._collection_name: str = getattr(
            settings, "case_facts_collection", "case_facts"
        )
        self._truncate_chars: int = getattr(
            settings, "case_facts_truncate_chars", 768
        )

    # ─── Public API ──────────────────────────────────────

    def build_index(self, cases: list[dict]) -> int:
        """Build or rebuild the case facts Chroma collection.

        Truncates each fact to ``_truncate_chars`` before embedding.
        Stores case_id and accusation as metadata.

        Args:
            cases: List of raw case dicts from SQLite (must have id, fact,
                   accusation keys).

        Returns:
            Number of documents indexed.
        """
        if not cases:
            logger.warning("No cases provided for index build")
            return 0

        from langchain_community.vectorstores import Chroma

        # Delete existing collection if present
        self._drop_collection()

        documents: list[LCDocument] = []
        skipped: int = 0
        for c in cases:
            fact = (c.get("fact") or "").strip()
            if not fact:
                skipped += 1
                continue
            if len(fact) > self._truncate_chars:
                fact = fact[: self._truncate_chars]

            meta = {
                "case_id": c.get("id", 0),
                "accusation": c.get("accusation", ""),
            }
            documents.append(LCDocument(page_content=fact, metadata=meta))

        if skipped:
            logger.info("Skipped %d cases with empty facts during indexing", skipped)

        Chroma.from_documents(
            documents=documents,
            embedding=self._embeddings,
            persist_directory=self._persist_dir,
            collection_name=self._collection_name,
        )
        logger.info(
            "Case facts index built: %d documents in collection '%s'",
            len(documents), self._collection_name,
        )
        return len(documents)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Search case facts by semantic similarity to query.

        Args:
            query: Search query (usually the original or rewritten user query).
            top_k: Max number of results to return.

        Returns:
            List of case dicts from SQLite, ordered by similarity descending.
            Returns empty list if the index doesn't exist.
        """
        if not self.index_exists():
            logger.debug("Case facts index not built — skipping semantic search")
            return []

        from langchain_community.vectorstores import Chroma

        store = Chroma(
            embedding_function=self._embeddings,
            persist_directory=self._persist_dir,
            collection_name=self._collection_name,
        )

        results = store.similarity_search_with_score(query, k=top_k)
        if not results:
            return []

        # Collect unique case_ids in order (first occurrence = highest score)
        case_ids: list[int] = []
        seen: set[int] = set()
        for doc, _score in results:
            cid = doc.metadata.get("case_id", 0)
            if cid and cid not in seen:
                seen.add(cid)
                case_ids.append(cid)

        # Hydrate from SQLite
        cases = _hydrate_cases(case_ids)
        logger.debug(
            "Semantic search: '%s' → %d Chroma hits → %d unique cases",
            query[:60], len(results), len(cases),
        )
        return cases

    def index_exists(self) -> bool:
        """Check whether the case facts Chroma collection exists."""
        return _collection_exists(self._persist_dir, self._collection_name)

    # ─── Internal ────────────────────────────────────────

    def _drop_collection(self) -> None:
        """Delete the case facts collection if it exists."""
        if not self.index_exists():
            return
        import chromadb
        client = chromadb.PersistentClient(path=self._persist_dir)
        try:
            client.delete_collection(self._collection_name)
            logger.info("Dropped existing collection '%s'", self._collection_name)
        except Exception:
            logger.warning(
                "Failed to drop collection '%s'", self._collection_name, exc_info=True
            )


# ─── Module-private helpers ──────────────────────────────

def _collection_exists(persist_dir: str, collection_name: str) -> bool:
    """Check if a Chroma collection exists."""
    import chromadb
    try:
        client = chromadb.PersistentClient(path=persist_dir)
        names = client.list_collections()
        return any(c.name == collection_name for c in names)
    except Exception:
        logger.warning("Failed to list Chroma collections", exc_info=True)
        return False


def _hydrate_cases(case_ids: list[int]) -> list[dict]:
    """Fetch full case dicts from SQLite by ID list, preserving order."""
    if not case_ids:
        return []
    from legal_agent.case_db.schema import get_case_by_id

    cases: list[dict] = []
    for cid in case_ids:
        row = get_case_by_id(cid)
        if row is not None:
            cases.append(row)
    return cases
