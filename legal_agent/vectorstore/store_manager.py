"""Chroma vector store manager for dense retrieval."""

import logging
from langchain_core.documents import Document
from langchain.embeddings.base import Embeddings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages Chroma vector store lifecycle.

    Supports creating new collections and loading existing ones.
    Each law can use a separate collection for modularity.
    """

    def __init__(self, embeddings: Embeddings, persist_dir: str):
        self._embeddings = embeddings
        self._persist_dir = persist_dir

    def create(
        self,
        documents: list[Document],
        collection_name: str = "criminal_law",
    ):
        """Create a new Chroma collection from documents.

        Args:
            documents: LangChain Document objects to index.
            collection_name: Collection name (used for multi-law isolation).

        Returns:
            Chroma vector store instance.
        """
        from langchain_community.vectorstores import Chroma

        store = Chroma.from_documents(
            documents=documents,
            embedding=self._embeddings,
            persist_directory=self._persist_dir,
            collection_name=collection_name,
        )
        logger.info(
            "Created Chroma collection '%s' with %d documents",
            collection_name,
            len(documents),
        )
        return store

    def load(self, collection_name: str = "criminal_law"):
        """Load an existing Chroma collection.

        Args:
            collection_name: Collection name to load.

        Returns:
            Chroma vector store instance.
        """
        from langchain_community.vectorstores import Chroma

        return Chroma(
            embedding_function=self._embeddings,
            persist_directory=self._persist_dir,
            collection_name=collection_name,
        )

    def exists(self, collection_name: str = "criminal_law") -> bool:
        """Check if a collection exists without loading it fully."""
        import chromadb
        client = chromadb.PersistentClient(path=self._persist_dir)
        names = client.list_collections()
        return any(c.name == collection_name for c in names)
