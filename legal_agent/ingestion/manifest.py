"""Knowledge base manifest — tracks what has been ingested and its state.

The manifest is a JSON file (data/kb_manifest.json) that records:
  - Each source file's MD5 hash, law name, category, and ingestion timestamp
  - The last full ingest timestamp

This enables:
  - Change detection (compare current file MD5 vs recorded)
  - Incremental ingestion (only process changed/new files)
  - Cache invalidation (know which laws were affected)
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1


def compute_md5(filepath: str | Path) -> str:
    """Compute MD5 hash of a file's contents."""
    return hashlib.md5(Path(filepath).read_bytes()).hexdigest()


def load_manifest(path: str | Path = "data/kb_manifest.json") -> dict[str, Any]:
    """Load the KB manifest from disk.

    Returns an empty manifest dict if the file doesn't exist.
    """
    path = Path(path)
    if not path.exists():
        logger.info("No existing manifest at %s", path)
        return _empty_manifest()

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.debug("Manifest loaded: %d files tracked", len(data.get("files", {})))
        return data
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Failed to read manifest, starting fresh: %s", e)
        return _empty_manifest()


def save_manifest(manifest: dict[str, Any], path: str | Path = "data/kb_manifest.json") -> None:
    """Save the KB manifest to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=str)


def _empty_manifest() -> dict[str, Any]:
    """Return a fresh empty manifest."""
    return {
        "version": MANIFEST_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "last_full_ingest": None,
        "files": {},
    }


def detect_changes(
    manifest: dict[str, Any],
    source_dir: str | Path = "Chinese-Laws",
    categories: list[str] | None = None,
) -> dict[str, list[str]]:
    """Compare source files against manifest, returning what changed.

    Scans the source directory for .pdf and .txt files, computes MD5
    for each, and compares against the manifest.

    Args:
        manifest: The loaded manifest dict.
        source_dir: Directory containing law source files.
        categories: If set, only consider files matching these categories.

    Returns:
        Dict with keys:
          - 'new':       files not in manifest
          - 'changed':   files whose MD5 differs from manifest
          - 'deleted':   files in manifest but not on disk
          - 'unchanged': files that match manifest
    """
    from legal_agent.loader.txt_loader import _classify_law_category as classify

    source_dir = Path(source_dir)
    result: dict[str, list[str]] = {
        "new": [], "changed": [], "deleted": [], "unchanged": [],
    }

    # Scan disk for source files
    disk_files: dict[str, str] = {}  # rel_path → md5
    patterns = ["*.pdf", "*.txt"]
    scan_dirs = [source_dir]

    # Also scan judicial interpretations directory (P0.2)
    interpretation_dir = source_dir.parent / "Chinese-Judicial-Interpretations"
    if interpretation_dir.exists():
        scan_dirs.append(interpretation_dir)

    for scan_dir in scan_dirs:
        for pat in patterns:
            for fp in scan_dir.glob(pat):
                rel = str(fp.relative_to(source_dir.parent))
                try:
                    disk_files[rel] = compute_md5(fp)
                except OSError:
                    logger.warning("Cannot read %s, skipping", rel)

    # Category filter: if specified, only consider matching files
    if categories:
        filtered: dict[str, str] = {}
        for rel, md5 in disk_files.items():
            fname = Path(rel).name
            cat = classify("", fname)
            if cat in categories:
                filtered[rel] = md5
        disk_files = filtered

    manifest_files = manifest.get("files", {})

    # Find new and changed
    for rel, md5 in disk_files.items():
        if rel not in manifest_files:
            result["new"].append(rel)
        elif manifest_files[rel].get("md5") != md5:
            result["changed"].append(rel)
        else:
            result["unchanged"].append(rel)

    # Find deleted (in manifest but not on disk)
    for rel in manifest_files:
        if rel not in disk_files:
            result["deleted"].append(rel)

    logger.info(
        "Change detection: %d new, %d changed, %d deleted, %d unchanged",
        len(result["new"]), len(result["changed"]),
        len(result["deleted"]), len(result["unchanged"]),
    )
    return result


def mark_ingested(
    manifest: dict[str, Any],
    file_rel_path: str,
    md5: str,
    law_name: str,
    law_category: str,
    collection_name: str,
    article_count: int,
    law_type: str = "法律",
) -> None:
    """Record a file as ingested in the manifest."""
    manifest["files"][file_rel_path] = {
        "md5": md5,
        "law_name": law_name,
        "law_category": law_category,
        "collection_name": collection_name,
        "article_count": article_count,
        "law_type": law_type,
        "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def remove_from_manifest(manifest: dict[str, Any], file_rel_path: str) -> None:
    """Remove a file entry from the manifest."""
    manifest["files"].pop(file_rel_path, None)


def get_manifest_summary(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return a human-readable summary of the manifest."""
    files = manifest.get("files", {})
    by_category: dict[str, int] = {}
    total_articles = 0
    for entry in files.values():
        cat = entry.get("law_category", "其他")
        by_category[cat] = by_category.get(cat, 0) + 1
        total_articles += entry.get("article_count", 0)

    return {
        "total_laws": len(files),
        "total_articles": total_articles,
        "by_category": by_category,
        "last_full_ingest": manifest.get("last_full_ingest"),
        "updated_at": manifest.get("updated_at"),
    }
