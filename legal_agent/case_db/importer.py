"""Import criminal case data from CAIL2018 dataset into local SQLite.

Downloads from HuggingFace Hub, filters, samples, and inserts.
"""

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def import_from_huggingface(
    sample_size: int = 30_000,
    max_per_charge: int = 200,
) -> int:
    """Download CAIL2018 and import a stratified sample into SQLite.

    Args:
        sample_size: Target total number of cases.
        max_per_charge: Max cases per accusation type (for diversity).

    Returns:
        Number of cases imported.
    """
    from legal_agent.case_db.schema import init_db, insert_cases, clear_cases, get_case_count

    init_db()

    existing = get_case_count()
    if existing > 0:
        logger.info("Database already has %d cases — skipping download", existing)
        return existing

    logger.info("Loading CAIL2018 from HuggingFace (this may take a while on first run)...")

    try:
        from datasets import load_dataset
    except ImportError:
        logger.error(
            "datasets library not installed. Run: pip install datasets"
        )
        return 0

    # Load the first-stage training split
    dataset = load_dataset(
        "china-ai-law-challenge/cail2018",
        split="first_stage_train",
        trust_remote_code=True,
    )

    logger.info("Loaded %d cases from CAIL2018", len(dataset))

    # ── Filter: keep only cases with valid articles and accusation ──
    valid: list[dict[str, Any]] = []
    charge_counts: dict[str, int] = {}

    for example in dataset:
        articles = example.get("relevant_articles") or []
        accusation = example.get("accusation") or []
        fact = example.get("fact") or ""

        if not articles or not accusation or not fact:
            continue

        charge_name = accusation[0] if isinstance(accusation, list) else str(accusation)

        # Stratified sampling
        if charge_counts.get(charge_name, 0) >= max_per_charge:
            continue

        imprisonment = example.get("imprisonment") or 0

        valid.append({
            "fact": fact,
            "accusation": charge_name,
            "relevant_articles": json.dumps(
                [int(a) for a in articles], ensure_ascii=False
            ),
            "imprisonment_months": int(imprisonment),
            "death_penalty": 1 if example.get("death_penalty") else 0,
            "life_imprisonment": 1 if example.get("life_imprisonment") else 0,
            "fine_amount": float(example.get("punish_of_money") or 0),
            "criminals": json.dumps(
                example.get("criminals") or [], ensure_ascii=False
            ),
            "court_view": "",
            "source_note": "CAIL2018",
        })

        charge_counts[charge_name] = charge_counts.get(charge_name, 0) + 1

        if len(valid) >= sample_size:
            break

    logger.info(
        "Sampled %d cases across %d charge types",
        len(valid), len(charge_counts),
    )

    if not valid:
        logger.warning("No valid cases found — dataset may have a different schema")
        return 0

    # ── Insert ──
    clear_cases()
    inserted = insert_cases(valid)
    logger.info("Import complete: %d cases in database", inserted)
    return inserted
