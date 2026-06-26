"""Aggregate sentencing statistics from retrieved case lists.

Pure computation module — no database calls, no side effects.
"""

import logging

logger = logging.getLogger(__name__)


def compute_case_stats(cases: list[dict]) -> dict:
    """Compute aggregate sentencing statistics from a list of case dicts.

    Args:
        cases: List of case dicts with keys:
            imprisonment_months, death_penalty, life_imprisonment,
            fine_amount.

    Returns:
        Dict with keys:
            total, mean_years, median_years, min_years, max_years,
            incarceration_rate, median_fine, death_penalty_rate,
            life_imprisonment_rate, distribution_hint.
        All years values are floats. Rates are 0.0–1.0.
        Returns empty dict with zero values when input is empty.
    """
    total: int = len(cases)
    if total == 0:
        return {
            "total": 0,
            "mean_years": 0.0,
            "median_years": 0.0,
            "min_years": 0.0,
            "max_years": 0.0,
            "incarceration_rate": 0.0,
            "median_fine": 0.0,
            "death_penalty_rate": 0.0,
            "life_imprisonment_rate": 0.0,
            "distribution_hint": "",
        }

    # ── Imprisonment (months → years) ──
    imprisonments = [c.get("imprisonment_months", 0) for c in cases]
    imprisonments_years = [m / 12.0 for m in imprisonments if m > 0]
    incarceration_count = len(imprisonments_years)

    if imprisonments_years:
        import numpy as np
        arr = np.array(imprisonments_years, dtype=float)
        mean_years = round(float(np.mean(arr)), 1)
        median_years = round(float(np.median(arr)), 1)
        min_years = round(float(np.min(arr)), 1)
        max_years = round(float(np.max(arr)), 1)
    else:
        mean_years = median_years = min_years = max_years = 0.0

    # ── Fines (only positive values) ──
    fines = [c.get("fine_amount", 0.0) for c in cases if c.get("fine_amount", 0.0) > 0]
    if fines:
        import numpy as np
        median_fine = round(float(np.median(np.array(fines, dtype=float))), 0)
    else:
        median_fine = 0.0

    # ── Rates ──
    incarceration_rate = incarceration_count / total
    death_penalty_rate = sum(1 for c in cases if c.get("death_penalty", 0)) / total
    life_imprisonment_rate = sum(1 for c in cases if c.get("life_imprisonment", 0)) / total

    # ── Distribution hint ──
    distribution_hint = _build_distribution_hint(imprisonments_years)

    return {
        "total": total,
        "mean_years": mean_years,
        "median_years": median_years,
        "min_years": min_years,
        "max_years": max_years,
        "incarceration_rate": round(incarceration_rate, 3),
        "median_fine": median_fine,
        "death_penalty_rate": round(death_penalty_rate, 4),
        "life_imprisonment_rate": round(life_imprisonment_rate, 4),
        "distribution_hint": distribution_hint,
    }


def _build_distribution_hint(imprisonments_years: list[float]) -> str:
    """Build a human-readable distribution hint string.

    Buckets imprisonment values into 1-year bins and finds the densest
    contiguous range covering at least 50% of cases.

    Args:
        imprisonments_years: List of imprisonment durations in years.

    Returns:
        String like "多数集中在1-5年之间" or empty string.
    """
    if len(imprisonments_years) < 3:
        return ""

    import numpy as np
    years = np.array(imprisonments_years, dtype=float)

    if years.max() - years.min() < 0.1:
        return f"刑期高度一致（约{round(float(np.mean(years)), 1)}年）"

    # Bucket into 1-year bins from 0 to max+1
    max_bin = int(np.ceil(years.max())) + 1
    if max_bin <= 1:
        return "多数为短期刑"
    bins = list(range(0, max_bin + 1))
    hist, _ = np.histogram(years, bins=bins)

    # Find the densest contiguous range covering >= 50% of cases
    threshold = len(years) * 0.5
    best_start, best_end = 0, 0
    for start in range(len(hist)):
        running = 0
        for end in range(start, len(hist)):
            running += hist[end]
            if running >= threshold:
                if best_end - best_start == 0 or (end - start) < (best_end - best_start):
                    best_start, best_end = start, end
                break

    if best_end > best_start:
        return f"多数集中在{best_start}-{best_end}年之间"

    return ""
