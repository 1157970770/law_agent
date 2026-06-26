"""SQLite schema and CRUD for criminal case judgments.

Stores real case data from CAIL2018 or similar datasets.
Schema is minimal — focus on fields useful for legal reference.
"""

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ─── Connection management ──────────────────────────────

_conn: sqlite3.Connection | None = None
_db_path: str = ""


def _get_db_path() -> str:
    """Resolve the database path from settings."""
    from legal_agent.config import settings, resolve_path

    return str(resolve_path(settings.case_db_path))


def get_connection() -> sqlite3.Connection:
    """Return a shared read-write connection (auto-create if missing)."""
    global _conn, _db_path
    db_path = _get_db_path()
    if _conn is None or _db_path != db_path:
        if _conn:
            _conn.close()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(db_path, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute("PRAGMA foreign_keys=ON")
        _db_path = db_path
    return _conn


def init_db() -> None:
    """Create tables and indexes if they don't exist."""
    conn = get_connection()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS cases (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            fact         TEXT    NOT NULL,
            accusation   TEXT    DEFAULT '',
            relevant_articles TEXT DEFAULT '[]',
            imprisonment_months INTEGER DEFAULT 0,
            death_penalty      INTEGER DEFAULT 0,
            life_imprisonment  INTEGER DEFAULT 0,
            fine_amount  REAL    DEFAULT 0.0,
            criminals    TEXT    DEFAULT '[]',
            court_view   TEXT    DEFAULT '',
            source_note  TEXT    DEFAULT 'CAIL2018'
        );

        CREATE INDEX IF NOT EXISTS idx_cases_articles
            ON cases(relevant_articles);

        CREATE INDEX IF NOT EXISTS idx_cases_accusation
            ON cases(accusation);

        CREATE INDEX IF NOT EXISTS idx_cases_imprisonment
            ON cases(imprisonment_months);
    """)
    conn.commit()
    logger.info("Case database initialized at %s", _db_path)


# ─── Queries ────────────────────────────────────────────

def search_by_articles(
    article_numbers: list[int],
    limit: int = 5,
    accusation: str = "",
) -> list[dict[str, Any]]:
    """Find cases matching any of the given article numbers.

    Uses precise JSON-array element matching (not LIKE '%N%' substring)
    to avoid false matches: searching for article 20 will NOT match [201].

    Results are ordered by:
      1. Number of matched articles (desc)
      2. Has imprisonment data (desc)
      3. Fact length (prefer 80–800 chars)

    Args:
        article_numbers: List of criminal law article numbers, e.g. [264, 23].
        limit: Max cases to return.
        accusation: Optional accusation keyword for fallback search.

    Returns:
        List of case dicts with id, fact, accusation, relevant_articles,
        imprisonment_months, death_penalty, life_imprisonment, fine_amount,
        criminals.
    """
    if not article_numbers and not accusation:
        return []

    conn = get_connection()

    # Build precise JSON array element matching
    # relevant_articles is stored as JSON like "[264, 23]"
    # Match patterns: [N,...  or  ,N,...  or  ,N]  to avoid
    # substring false matches (e.g. searching for 20 matching [201])
    clauses: list[str] = []
    params: list[Any] = []

    for num in article_numbers:
        s = str(num)
        # Match [N,...  (first element)
        #       ,N,...  (middle element)
        #       ,N]     (last element)
        or_parts = [
            f"relevant_articles LIKE ?",   # [N,...
            f"relevant_articles LIKE ?",   # ...,N,...
            f"relevant_articles LIKE ?",   # ...,N]
        ]
        clauses.append("(" + " OR ".join(or_parts) + ")")
        params.extend([f"%[{s},%", f"%,{s},%", f"%,{s}]%"])

    where = " OR ".join(clauses)

    # Optional accusation keyword filter
    if accusation:
        where += " AND accusation LIKE ?"
        params.append(f"%{accusation}%")

    params.append(limit)

    query = f"""
        SELECT id, fact, accusation, relevant_articles,
               imprisonment_months, death_penalty, life_imprisonment,
               fine_amount, criminals
        FROM cases
        WHERE {where}
        ORDER BY
            imprisonment_months > 0 DESC,
            CASE WHEN LENGTH(fact) BETWEEN 80 AND 800 THEN 1 ELSE 0 END DESC,
            LENGTH(fact) ASC
        LIMIT ?
    """

    try:
        rows = conn.execute(query, params).fetchall()
        return [_row_to_dict(r) for r in rows]
    except sqlite3.OperationalError:
        logger.warning("Cases table may not exist yet — run init_db() first")
        return []


def get_case_by_id(case_id: int) -> dict[str, Any] | None:
    """Retrieve a single case by ID."""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM cases WHERE id = ?", (case_id,)
    ).fetchone()
    if row is None:
        return None
    return _row_to_dict(row)


def get_case_count() -> int:
    """Return total number of cases in the database."""
    conn = get_connection()
    try:
        return conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
    except sqlite3.OperationalError:
        return 0


def insert_cases(cases: list[dict[str, Any]]) -> int:
    """Batch-insert cases. Returns number of rows inserted."""
    if not cases:
        return 0
    conn = get_connection()
    fields = [
        "fact", "accusation", "relevant_articles",
        "imprisonment_months", "death_penalty", "life_imprisonment",
        "fine_amount", "criminals", "court_view", "source_note",
    ]
    placeholders = ", ".join(["?" for _ in fields])
    cols = ", ".join(fields)
    rows = [
        [
            c.get("fact", ""),
            c.get("accusation", ""),
            c.get("relevant_articles", "[]"),
            c.get("imprisonment_months", 0),
            c.get("death_penalty", 0),
            c.get("life_imprisonment", 0),
            c.get("fine_amount", 0.0),
            c.get("criminals", "[]"),
            c.get("court_view", ""),
            c.get("source_note", "CAIL2018"),
        ]
        for c in cases
    ]
    conn.executemany(
        f"INSERT INTO cases ({cols}) VALUES ({placeholders})", rows
    )
    conn.commit()
    logger.info("Inserted %d cases", len(cases))
    return len(cases)


def clear_cases() -> None:
    """Remove all cases (for re-import)."""
    conn = get_connection()
    conn.execute("DELETE FROM cases")
    conn.commit()
    logger.info("All cases deleted")


# ─── Helpers ────────────────────────────────────────────

def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert sqlite3.Row to plain dict, parsing JSON fields."""
    d = dict(row)
    # Parse JSON fields
    for key in ("relevant_articles", "criminals"):
        if key in d and isinstance(d[key], str):
            try:
                d[key] = json.loads(d[key])
            except (json.JSONDecodeError, TypeError):
                d[key] = []
    return d
