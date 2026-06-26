"""One-shot script: download CAIL2018 and import into local SQLite.

Usage:
    python scripts/import_cases.py              # default: 30k cases
    python scripts/import_cases.py --size 50000  # custom sample size
    python scripts/import_cases.py --force       # re-import even if data exists
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import criminal case data from CAIL2018")
    parser.add_argument(
        "--size", type=int, default=30_000,
        help="Target number of cases to import (default: 30000)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-import even if cases already exist",
    )
    parser.add_argument(
        "--max-per-charge", type=int, default=200,
        help="Max cases per charge type (default: 200)",
    )
    args = parser.parse_args()

    from legal_agent.case_db.importer import import_from_huggingface

    logger.info("=" * 50)
    logger.info("Case Data Import")
    logger.info("  Target size: %d", args.size)
    logger.info("  Max per charge: %d", args.max_per_charge)
    logger.info("  Force: %s", args.force)
    logger.info("=" * 50)

    if args.force:
        from legal_agent.case_db.schema import clear_cases, get_case_count
        existing = get_case_count()
        if existing > 0:
            logger.info("Clearing %d existing cases...", existing)
            clear_cases()

    count = import_from_huggingface(
        sample_size=args.size,
        max_per_charge=args.max_per_charge,
    )

    if count > 0:
        logger.info("✅ Import successful: %d cases ready", count)

        # ── Build semantic case fact index (P0.1) ──
        try:
            _build_semantic_index()
        except Exception:
            logger.warning("Failed to build semantic case index — check logs", exc_info=True)
    else:
        logger.warning("⚠️ No cases imported. Check network or dataset availability.")


def _build_semantic_index() -> None:
    """Build the Chroma case_facts index for semantic matching."""
    from legal_agent.case_db.semantic_matcher import CaseSemanticMatcher
    from legal_agent.embeddings.embedding_factory import create_embeddings
    from legal_agent.case_db.schema import get_case_count, get_connection, _row_to_dict
    from legal_agent.config import settings, resolve_path

    total = get_case_count()
    if total == 0:
        logger.info("No cases to index — skipping semantic index build")
        return

    logger.info("Building semantic case fact index (%d cases)...", total)

    emb = create_embeddings(mode=settings.embedding_mode)
    chroma_dir = str(resolve_path(settings.chroma_persist_dir))
    matcher = CaseSemanticMatcher(emb, chroma_dir)

    rows = get_connection().execute("SELECT * FROM cases").fetchall()
    all_cases = [_row_to_dict(r) for r in rows]

    n = matcher.build_index(all_cases)
    logger.info("✅ Semantic case fact index built: %d documents", n)


if __name__ == "__main__":
    main()
