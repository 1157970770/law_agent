"""Case database module — SQLite-backed criminal case judgment store."""

from legal_agent.case_db.schema import (
    get_connection,
    search_by_articles,
    get_case_by_id,
    get_case_count,
    init_db,
)
from legal_agent.case_db.retriever import CaseRetriever

__all__ = [
    "get_connection",
    "search_by_articles",
    "get_case_by_id",
    "get_case_count",
    "init_db",
    "CaseRetriever",
]
