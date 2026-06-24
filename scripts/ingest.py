"""Data ingestion pipeline: PDF → chunks → embeddings → Chroma + BM25.

Usage:
    python scripts/ingest.py
"""

import sys
import logging
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def ingest(
    pdf_path: str | None = None,
    collection_name: str = "criminal_law",
) -> None:
    """Run the full ingestion pipeline.

    1. Load PDF → page texts
    2. Split into chunks → Document objects
    3. Create embeddings
    4. Store in Chroma (dense) + build BM25 index (sparse)

    Args:
        pdf_path: Path to PDF file. Uses config default if None.
        collection_name: Chroma collection name.
    """
    from legal_agent.config import settings, resolve_path
    from legal_agent.loader.pdf_loader import load_pdf
    from legal_agent.splitter.chinese_splitter import split_documents
    from legal_agent.embeddings.embedding_factory import create_embeddings
    from legal_agent.vectorstore.store_manager import VectorStoreManager
    from legal_agent.vectorstore.bm25_index import BM25Index

    src = pdf_path or str(resolve_path(settings.pdf_path))

    # ── Step 1: Load PDF ─────────────────────────────
    logger.info("[1/5] Loading PDF: %s", src)
    pages = load_pdf(src)
    logger.info("  → %d pages extracted", len(pages))

    # ── Step 2: Split into chunks ────────────────────
    logger.info("[2/5] Splitting into chunks (size=%d, overlap=%d)",
                settings.chunk_size, settings.chunk_overlap)
    documents = split_documents(
        pages,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    logger.info("  → %d chunks created", len(documents))

    # ── Step 3: Create embeddings ────────────────────
    logger.info("[3/5] Loading embedding model: %s", settings.embedding_model_name)
    embeddings = create_embeddings(
        mode=settings.embedding_mode,
        model_name=settings.embedding_model_name,
    )

    # ── Step 4: Store in Chroma (dense) ──────────────
    chroma_dir = str(resolve_path(settings.chroma_persist_dir))
    logger.info("[4/5] Storing in Chroma: %s", chroma_dir)
    manager = VectorStoreManager(embeddings, chroma_dir)
    manager.create(documents, collection_name=collection_name)

    # ── Step 5: Build BM25 index (sparse) ────────────
    logger.info("[5/5] Building BM25 sparse index")
    bm25 = BM25Index()
    bm25.build(documents)
    bm25.save(str(resolve_path("data/bm25_index.pkl")))
    logger.info("  → BM25 index ready with %d documents", len(documents))

    # ── Summary ──────────────────────────────────────
    logger.info("=" * 50)
    logger.info("Ingestion complete!")
    logger.info("  Collection: %s", collection_name)
    logger.info("  Documents:  %d", len(documents))
    logger.info("  Chroma DB:  %s", chroma_dir)
    logger.info("=" * 50)


if __name__ == "__main__":
    ingest()
