"""Data ingestion pipeline: PDF + TXT → chunks → embeddings → Chroma + BM25.

Supports incremental ingestion, full rebuild, and status display.

Usage:
    python scripts/ingest.py                  # incremental (default)
    python scripts/ingest.py --full           # full rebuild
    python scripts/ingest.py --incremental    # incremental only
    python scripts/ingest.py --status         # show KB status
    python scripts/ingest.py --clear          # clear knowledge base
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── Constants ───────────────────────────────────────────────────
_COLLECTION_ALL = "law_all"
_COLLECTION_PREFIX = "law_"


def _collection_name(law_name: str) -> str:
    """Generate a safe per-law collection name (ASCII-only, Chroma-compatible)."""
    import hashlib
    h = hashlib.md5(law_name.encode()).hexdigest()[:8]
    # Only ASCII letters/digits for Chroma compatibility
    safe_chars = []
    for c in law_name:
        if c.isascii() and c.isalnum():
            safe_chars.append(c)
        elif safe_chars and safe_chars[-1] != "_":
            safe_chars.append("_")
    safe = "".join(safe_chars).strip("_")[:20]
    if not safe:
        safe = "law"
    return f"{_COLLECTION_PREFIX}{safe}_{h}"


def _setup_components():
    """Initialize and return shared components (embeddings, manager, etc.)."""
    from legal_agent.config import settings, resolve_path
    from legal_agent.embeddings.embedding_factory import create_embeddings
    from legal_agent.vectorstore.store_manager import VectorStoreManager

    embeddings = create_embeddings(
        mode=settings.embedding_mode,
        model_name=settings.embedding_model_name,
    )
    chroma_dir = str(resolve_path(settings.chroma_persist_dir))
    manager = VectorStoreManager(embeddings, chroma_dir)
    return embeddings, manager, chroma_dir


def _load_pdf(pdf_path: str, law_name: str = "", law_category: str = "刑事") -> list:
    """Load and split a PDF law file into Document objects."""
    from legal_agent.config import settings
    from legal_agent.loader.pdf_loader import load_pdf
    from legal_agent.splitter.chinese_splitter import split_documents_by_article

    logger.info("  Loading PDF: %s", pdf_path)
    pages = load_pdf(pdf_path)
    logger.info("  → %d pages extracted", len(pages))

    documents = split_documents_by_article(
        pages,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        law_name=law_name,
        law_category=law_category,
    )
    return documents


def _load_txt(txt_path: str) -> list:
    """Load a TXT law file into Document objects."""
    from legal_agent.loader.txt_loader import load_txt
    return load_txt(txt_path)


# ═══════════════════════════════════════════════════════════════════
# Full ingestion
# ═══════════════════════════════════════════════════════════════════

def ingest_full(
    source_dir: str | None = None,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """Run a full rebuild of the knowledge base.

    1. Scan all .pdf and .txt files in source_dir
    2. Load, split, embed, and store in Chroma
    3. Build BM25 index
    4. Update manifest

    Args:
        source_dir: Directory containing law files. Uses config default if None.
        categories: If set, only ingest laws of these categories.

    Returns:
        Summary dict with counts and timing.
    """
    from legal_agent.config import settings, resolve_path
    from legal_agent.vectorstore.bm25_index import BM25Index
    from legal_agent.ingestion.manifest import (
        load_manifest, save_manifest, mark_ingested, compute_md5,
    )

    t0 = time.time()
    src_dir = Path(source_dir) if source_dir else resolve_path(settings.law_files_dir)

    logger.info("=" * 55)
    logger.info("FULL INGESTION — %s", src_dir)
    logger.info("=" * 55)

    embeddings, manager, chroma_dir = _setup_components()

    # ── Collect all law files ──────────────────────────
    pdf_files = sorted(src_dir.glob("*.pdf"))
    txt_files = sorted(src_dir.glob("*.txt"))

    # Also scan judicial interpretations directory (P0.2)
    interpretation_dir = src_dir.parent / "Chinese-Judicial-Interpretations"
    if interpretation_dir.exists():
        interpretation_txt = sorted(interpretation_dir.glob("*.txt"))
        txt_files.extend(interpretation_txt)
        logger.info("Found %d PDF + %d TXT + %d interpretation files",
                     len(pdf_files), len(txt_files) - len(interpretation_txt), len(interpretation_txt))
    else:
        logger.info("Found %d PDF + %d TXT files (no interpretations dir)", len(pdf_files), len(txt_files))

    # ── Load and split all documents ────────────────────
    all_docs: list = []
    manifest_files = {}

       # PDF files
    for pdf_path in pdf_files:
        law_name = pdf_path.stem
        # Determine category from filename
        from legal_agent.loader.txt_loader import _classify_law_category
        law_category = _classify_law_category(law_name, pdf_path.name)

        if categories is not None and law_category not in categories:
            logger.info("  Skipping %s (category=%s)", pdf_path.name, law_category)
            continue

        try:
            docs = _load_pdf(str(pdf_path), law_name=law_name, law_category=law_category)
        except Exception:
            logger.exception("  Failed to load PDF: %s", pdf_path.name)
            continue

        if not docs:
            logger.warning("  No articles extracted from %s", pdf_path.name)
            continue

        all_docs.extend(docs)
        rel_path = str(pdf_path.relative_to(src_dir.parent))
        coll_name = _collection_name(law_name)
        manifest_files[rel_path] = {
            "md5": compute_md5(pdf_path),
            "law_name": law_name,
            "law_category": law_category,
            "collection_name": coll_name,
            "article_count": len(docs),
            "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        logger.info("  PDF %s: %d articles → collection '%s'",
                     pdf_path.name, len(docs), coll_name)

    # TXT files
    for txt_path in txt_files:
        if categories is not None:
            from legal_agent.loader.txt_loader import _classify_law_category
            law_category = _classify_law_category("", txt_path.name)
            if law_category not in categories:
                continue

        try:
            docs = _load_txt(str(txt_path))
        except Exception:
            logger.exception("  Failed to load TXT: %s", txt_path.name)
            continue

        if not docs:
            continue

        all_docs.extend(docs)
        law_name = docs[0].metadata.get("law_name", txt_path.stem)
        law_category = docs[0].metadata.get("law_category", "其他")
        law_type_val = docs[0].metadata.get("law_type", "法律")
        rel_path = str(txt_path.relative_to(src_dir.parent))
        coll_name = _collection_name(law_name)
        manifest_files[rel_path] = {
            "md5": compute_md5(txt_path),
            "law_name": law_name,
            "law_category": law_category,
            "collection_name": coll_name,
            "article_count": len(docs),
            "law_type": law_type_val,
            "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        logger.info("  TXT %s: %d articles → collection '%s' (%s)",
                     txt_path.name, len(docs), coll_name, law_type_val)

    if not all_docs:
        logger.error("No documents loaded — check source files and category filter")
        return {"status": "error", "documents": 0}

    logger.info("Total: %d documents from %d files", len(all_docs), len(manifest_files))

    # ── Store in Chroma — unified collection ────────────
    logger.info("[1/3] Creating unified Chroma collection '%s'", _COLLECTION_ALL)
    manager.create(all_docs, collection_name=_COLLECTION_ALL)

    # Per-law collections (optional, for future domain-specific queries)
    logger.info("[2/3] Creating per-law collections")
    by_law: dict[str, list] = {}
    for doc in all_docs:
        ln = doc.metadata.get("law_name", "unknown")
        by_law.setdefault(ln, []).append(doc)
    for law_name, docs in by_law.items():
        coll = _collection_name(law_name)
        try:
            manager.create(docs, collection_name=coll)
        except Exception:
            logger.warning("  Failed to create per-law collection '%s'", coll)

    # ── Build BM25 index ────────────────────────────────
    logger.info("[3/3] Building BM25 sparse index")
    bm25 = BM25Index()
    bm25.build(all_docs)
    bm25_path = str(resolve_path("data/bm25_index.pkl"))
    bm25.save(bm25_path)

    # ── Update manifest ─────────────────────────────────
    manifest_path = str(src_dir.parent / "data" / "kb_manifest.json")
    manifest = load_manifest(manifest_path)
    manifest["last_full_ingest"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest["files"] = manifest_files
    save_manifest(manifest, manifest_path)

    elapsed = time.time() - t0
    logger.info("=" * 55)
    logger.info("Ingestion complete in %.1fs: %d docs, %d collections",
                 elapsed, len(all_docs), len(by_law) + 1)
    logger.info("Chroma: %s", chroma_dir)
    logger.info("BM25:   %s", bm25_path)
    logger.info("Manifest: %s", manifest_path)
    logger.info("=" * 55)

    return {
        "status": "ok",
        "documents": len(all_docs),
        "files": len(manifest_files),
        "collections": len(by_law) + 1,
        "elapsed": elapsed,
    }


# ═══════════════════════════════════════════════════════════════════
# Incremental ingestion
# ═══════════════════════════════════════════════════════════════════

def ingest_incremental(
    source_dir: str | None = None,
    categories: list[str] | None = None,
    incremental: set[str] | None = None,
) -> dict[str, Any]:
    """Run incremental ingestion for new or changed files.

    If no changes are detected (or incremental is an empty set),
    this is essentially a no-op for the KB itself but still
    updates the manifest.

    Args:
        source_dir: Directory containing law files.
        categories: If set, only process laws of these categories.
        incremental: If set, only process these specific file paths.
                     If None, auto-detect changes via manifest.

    Returns:
        Summary dict.
    """
    from legal_agent.config import settings, resolve_path
    from legal_agent.vectorstore.bm25_index import BM25Index
    from legal_agent.ingestion.manifest import (
        load_manifest, save_manifest, detect_changes, compute_md5,
        mark_ingested, remove_from_manifest, get_manifest_summary,
    )

    t0 = time.time()
    src_dir = Path(source_dir) if source_dir else resolve_path(settings.law_files_dir)

    logger.info("=" * 55)
    logger.info("INCREMENTAL INGESTION — %s", src_dir)
    logger.info("=" * 55)

    embeddings, manager, chroma_dir = _setup_components()

    manifest_path = str(src_dir.parent / "data" / "kb_manifest.json")
    manifest = load_manifest(manifest_path)

    # Detect changes
    if incremental is None:
        changes = detect_changes(manifest, src_dir, categories=categories)
        incremental = set(changes["new"] + changes["changed"])
        deleted = set(changes["deleted"])
    else:
        deleted = set()

    if not incremental and not deleted:
        logger.info("No changes detected — KB is up to date")
        return {"status": "ok", "changes": 0, "documents": 0}

    # ── Process deleted files ──────────────────────────
    for rel_path in deleted:
        entry = manifest.get("files", {}).get(rel_path, {})
        remove_from_manifest(manifest, rel_path)
        logger.info("  Removed: %s (was %s)", rel_path, entry.get("law_name", "?"))

    # ── Process new/changed files ──────────────────────
    new_docs: list = []
    processed = 0

    for rel_path in sorted(incremental):
        full_path = src_dir.parent / rel_path
        if not full_path.exists():
            logger.warning("  File not found: %s — skipping", full_path)
            continue

        is_pdf = full_path.suffix.lower() == ".pdf"

        try:
            if is_pdf:
                law_name = full_path.stem
                from legal_agent.loader.txt_loader import _classify_law_category
                law_category = _classify_law_category(law_name, full_path.name)
                docs = _load_pdf(str(full_path), law_name=law_name, law_category=law_category)
            else:
                docs = _load_txt(str(full_path))

            if not docs:
                logger.warning("  No articles from %s", full_path.name)
                continue

            new_docs.extend(docs)

            law_name = docs[0].metadata.get("law_name", full_path.stem)
            law_category = docs[0].metadata.get("law_category", "其他")
            law_type_val = docs[0].metadata.get("law_type", "法律")
            coll_name = _collection_name(law_name)
            md5 = compute_md5(full_path)

            # Create/replace per-law collection
            manager.create(docs, collection_name=coll_name)

            # Update manifest
            mark_ingested(
                manifest, rel_path, md5,
                law_name=law_name,
                law_category=law_category,
                collection_name=coll_name,
                article_count=len(docs),
                law_type=law_type_val,
            )
            processed += 1
            logger.info("  %s: %d articles → '%s' (%s)",
                         full_path.name, len(docs), coll_name, law_type_val)

        except Exception:
            logger.exception("  Failed to process: %s", full_path.name)
            continue

    # ── Rebuild unified collection if docs were added ──
    if new_docs:
        logger.info("Rebuilding unified collection '%s' with %d new documents",
                     _COLLECTION_ALL, len(new_docs))
        try:
            # Load existing docs from Chroma, merge with new, rebuild
            all_docs = _load_all_from_chroma(manager) + new_docs
            # Deduplicate by page_content
            seen = set()
            deduped = []
            for doc in all_docs:
                key = doc.page_content
                if key not in seen:
                    seen.add(key)
                    deduped.append(doc)
            manager.create(deduped, collection_name=_COLLECTION_ALL)
            logger.info("Unified collection: %d docs (%d from existing, %d new)",
                         len(deduped), len(all_docs) - len(new_docs), len(new_docs))
        except Exception:
            logger.warning("Failed to update unified collection — run --full to rebuild")

        # ── Rebuild BM25 ────────────────────────────────
        logger.info("Rebuilding BM25 index")
        try:
            all_docs = _load_all_from_chroma(manager)
            bm25 = BM25Index()
            bm25.build(all_docs)
            bm25_path = str(resolve_path("data/bm25_index.pkl"))
            bm25.save(bm25_path)
        except Exception:
            logger.warning("Failed to rebuild BM25 — run --full to rebuild")

    # ── Save manifest ──────────────────────────────────
    save_manifest(manifest, manifest_path)

    elapsed = time.time() - t0
    summary = get_manifest_summary(manifest)
    logger.info("=" * 55)
    logger.info("Incremental ingestion complete in %.1fs", elapsed)
    logger.info("  Processed: %d files, %d new documents", processed, len(new_docs))
    logger.info("  Total KB: %d laws, %d articles", summary["total_laws"], summary["total_articles"])
    logger.info("=" * 55)

    return {
        "status": "ok",
        "changes": processed + len(deleted),
        "documents": len(new_docs),
        "summary": summary,
        "elapsed": elapsed,
    }


def _load_all_from_chroma(manager) -> list:
    """Load all documents from the unified Chroma collection.

    Returns empty list if collection doesn't exist.
    """
    from langchain_core.documents import Document

    try:
        store = manager.load(collection_name=_COLLECTION_ALL)
        data = store.get(include=["documents", "metadatas"])
        docs = []
        if data and data.get("documents"):
            for i, text in enumerate(data["documents"]):
                meta = data["metadatas"][i] if data.get("metadatas") else {}
                docs.append(Document(page_content=text, metadata=meta or {}))
        return docs
    except Exception:
        logger.debug("Cannot load existing unified collection", exc_info=True)
        return []


# ═══════════════════════════════════════════════════════════════════
# Status & clear
# ═══════════════════════════════════════════════════════════════════

def show_status(source_dir: str | None = None):
    """Display knowledge base status from manifest and storage."""
    from legal_agent.config import settings, resolve_path
    from legal_agent.ingestion.manifest import load_manifest, get_manifest_summary, detect_changes

    src_dir = Path(source_dir) if source_dir else resolve_path(settings.law_files_dir)
    manifest_path = str(src_dir.parent / "data" / "kb_manifest.json")
    manifest = load_manifest(manifest_path)
    summary = get_manifest_summary(manifest)

    print("=" * 55)
    print("  Knowledge Base Status")
    print("=" * 55)
    print(f"  Total laws:     {summary['total_laws']}")
    print(f"  Total articles:  {summary['total_articles']}")
    print(f"  Last full ingest: {summary['last_full_ingest'] or 'never'}")
    print(f"  Last updated:     {summary['updated_at'] or 'never'}")
    print()

    if summary["by_category"]:
        print("  By category:")
        for cat, count in sorted(summary["by_category"].items()):
            print(f"    {cat}: {count} law(s)")
    else:
        print("  No laws ingested yet.")
    print()

    # Check for pending changes
    if manifest.get("files"):
        changes = detect_changes(manifest, src_dir)
        pending = len(changes["new"]) + len(changes["changed"]) + len(changes["deleted"])
        if pending:
            print(f"  [!] {pending} file(s) have pending changes (run ingest to update):")
            for f in changes["new"]:
                print(f"    [NEW]     {f}")
            for f in changes["changed"]:
                print(f"    [CHANGED] {f}")
            for f in changes["deleted"]:
                print(f"    [DELETED] {f}")
        else:
            print("  ✓ All files up to date.")
    else:
        print("  No manifest — run 'python scripts/ingest.py' to build KB.")

    print("=" * 55)


def clear_kb(source_dir: str | None = None):
    """Clear all knowledge base data: Chroma, BM25, and manifest."""
    from legal_agent.config import settings, resolve_path

    src_dir = Path(source_dir) if source_dir else resolve_path(settings.law_files_dir)
    data_dir = src_dir.parent / "data"

    print("This will delete all knowledge base data:")
    print(f"  {data_dir / 'chroma_db'}")
    print(f"  {data_dir / 'bm25_index.pkl'}")
    print(f"  {data_dir / 'kb_manifest.json'}")

    confirm = input("Are you sure? [y/N] ").strip().lower()
    if confirm not in ("y", "yes"):
        print("Cancelled.")
        return

    import shutil

    # Chroma
    chroma_dir = data_dir / "chroma_db"
    if chroma_dir.exists():
        shutil.rmtree(chroma_dir)
        print(f"  Removed: {chroma_dir}")

    # BM25
    bm25_file = data_dir / "bm25_index.pkl"
    if bm25_file.exists():
        bm25_file.unlink()
        print(f"  Removed: {bm25_file}")

    # Manifest
    manifest_file = data_dir / "kb_manifest.json"
    if manifest_file.exists():
        manifest_file.unlink()
        print(f"  Removed: {manifest_file}")

    # Redis cache
    try:
        from legal_agent.cache.redis_cache import cache
        n = cache.clear_all()
        print(f"  Cleared {n} Redis cache keys")
    except Exception:
        pass

    print("\nKnowledge base cleared. Run 'python scripts/ingest.py' to rebuild.")


# ═══════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="法律知识库摄入工具 — 支持增量/全量/状态查看",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--full", action="store_true",
        help="全量重建知识库（清空所有已有数据）",
    )
    group.add_argument(
        "--incremental", action="store_true",
        help="增量摄入（仅处理新/变更文件）",
    )
    group.add_argument(
        "--status", action="store_true",
        help="显示知识库状态",
    )
    group.add_argument(
        "--clear", action="store_true",
        help="清空知识库",
    )
    parser.add_argument(
        "--categories", nargs="*", default=None,
        help="只处理指定法律类别，如: --categories 刑事 民事",
    )
    parser.add_argument(
        "--source-dir", default=None,
        help="法律文件目录（默认: ./Chinese-Laws）",
    )
    parser.add_argument(
        "--files", nargs="*", default=None,
        help="只摄入指定文件（用于增量模式）",
    )

    args = parser.parse_args()

    if args.clear:
        clear_kb(args.source_dir)
    elif args.status:
        show_status(args.source_dir)
    elif args.full:
        result = ingest_full(
            source_dir=args.source_dir,
            categories=args.categories,
        )
        if result["status"] == "error":
            sys.exit(1)
    else:
        # Default: incremental
        incremental = set(args.files) if args.files else None
        result = ingest_incremental(
            source_dir=args.source_dir,
            categories=args.categories,
            incremental=incremental,
        )
        if result["status"] == "error":
            sys.exit(1)


if __name__ == "__main__":
    main()
