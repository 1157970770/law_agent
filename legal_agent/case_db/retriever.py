"""Case retriever: match legal queries to real criminal case judgments."""

import logging
import re
from typing import Any

from langchain_core.documents import Document

from legal_agent.case_db.schema import search_by_articles, get_case_by_id, get_case_count

logger = logging.getLogger(__name__)

# Regex patterns for parsing Chinese article numbers from document metadata
_ARTICLE_RE = re.compile(r"第([一二三四五六七八九十百零\d]+)条")
_CN_NUM_MAP = {
    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
    "百": 100, "零": 0,
}


def _parse_cn_number(s: str) -> int:
    """Convert Chinese numeral to integer. Handles forms like 二百六十四 → 264."""
    s = s.strip()
    # Try direct digit
    if s.isdigit():
        return int(s)
    # Chinese numeral parsing (handles 十, 百)
    result = 0
    section = 0
    for ch in s:
        if ch in _CN_NUM_MAP:
            val = _CN_NUM_MAP[ch]
            if val >= 10:
                section = (section or 1) * val
                result += section
                section = 0
            else:
                section = val
        else:
            section = 0
    result += section
    return result if result > 0 else 0


class CaseRetriever:
    """Retrieve real criminal case judgments by law article reference.

    Queries the local SQLite database for cases matching the article
    numbers extracted from retrieved legal documents.

    Usage::

        retriever = CaseRetriever()
        cases = retriever.retrieve_by_documents(reranked_docs, top_k=3)
        # cases is a list of dicts ready for prompt injection or UI rendering
    """

    def __init__(self) -> None:
        self._ensure_db()

    @staticmethod
    def _ensure_db() -> None:
        """Make sure the database schema exists."""
        from legal_agent.case_db.schema import init_db

        init_db()

    # ── Public API ──────────────────────────────────────

    def retrieve_by_documents(
        self,
        documents: list[Document],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant cases based on document article numbers.

        Args:
            documents: Reranked/retrieved law article Documents.
            top_k: Max number of cases to return.

        Returns:
            List of case dicts (id, fact, accusation, relevant_articles,
            imprisonment_months, etc.)
        """
        article_numbers = self.parse_article_numbers(documents)
        if not article_numbers:
            logger.debug("No article numbers found in documents, skipping case retrieval")
            return []

        cases = search_by_articles(article_numbers, limit=top_k * 2)

        # Deduplicate by fact similarity (simple prefix match)
        cases = self._deduplicate(cases, top_k)

        logger.debug(
            "Case retrieval: %d articles → %d cases → %d unique",
            len(article_numbers), len(cases), min(len(cases), top_k),
        )
        return cases[:top_k]

    def retrieve_by_articles(
        self,
        article_numbers: list[int],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Retrieve cases by explicit article number list."""
        if not article_numbers:
            return []
        cases = search_by_articles(article_numbers, limit=top_k * 2)
        return self._deduplicate(cases, top_k)[:top_k]

    @staticmethod
    def get_detail(case_id: int) -> dict[str, Any] | None:
        """Get full case details by ID."""
        return get_case_by_id(case_id)

    @staticmethod
    def case_count() -> int:
        """Total cases in the database."""
        return get_case_count()

    # ── Article number parsing ──────────────────────────

    @staticmethod
    def parse_article_numbers(documents: list[Document]) -> list[int]:
        """Extract unique article numbers from document metadata.

        Looks for 'article_no' field in doc.metadata containing strings
        like '第二百六十四条'. Parses and deduplicates.
        """
        seen: set[int] = set()
        numbers: list[int] = []

        for doc in documents:
            article_no = doc.metadata.get("article_no", "")
            if not article_no:
                # Try extracting from page_content as fallback
                m = _ARTICLE_RE.search(doc.page_content[:200])
                if m:
                    article_no = m.group(0)

            if article_no:
                num = _parse_cn_number(article_no.replace("第", "").replace("条", ""))
                if num > 0 and num not in seen:
                    seen.add(num)
                    numbers.append(num)

        return numbers

    # ── Formatting for LLM context ──────────────────────

    @staticmethod
    def format_for_context(cases: list[dict[str, Any]]) -> str:
        """Format cases as a compact context block for the LLM prompt.

        Returns an empty string if the list is empty.
        """
        if not cases:
            return ""

        parts = []
        for i, case in enumerate(cases, start=1):
            charge = case.get("accusation", "未知罪名")
            fact = case.get("fact", "")[:200]
            imprisonment = case.get("imprisonment_months", 0)
            death = case.get("death_penalty", 0)
            life = case.get("life_imprisonment", 0)
            fine = case.get("fine_amount", 0)

            # Build sentence summary
            sentence_parts = []
            if death:
                sentence_parts.append("死刑")
            elif life:
                sentence_parts.append("无期徒刑")
            elif imprisonment > 0:
                years = imprisonment // 12
                months = imprisonment % 12
                if years and months:
                    sentence_parts.append(f"有期徒刑{years}年{months}个月")
                elif years:
                    sentence_parts.append(f"有期徒刑{years}年")
                else:
                    sentence_parts.append(f"有期徒刑{months}个月")
            if fine > 0:
                sentence_parts.append(f"罚金{fine:.0f}元")

            sentence = "，".join(sentence_parts) if sentence_parts else "判决结果详见详情"

            parts.append(
                f"[判例{i}] {charge}案：{fact}（判决：{sentence}）"
            )

        return "\n\n".join(parts)

    @staticmethod
    def format_for_ui(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Format cases for Streamlit UI rendering.

        Returns a list of slim dicts with the fields the UI needs.
        """
        result = []
        for case in cases:
            imprisonment = case.get("imprisonment_months", 0)
            years = imprisonment // 12
            months = imprisonment % 12
            if years and months:
                term = f"{years}年{months}个月"
            elif years:
                term = f"{years}年"
            elif months:
                term = f"{months}个月"
            else:
                term = ""

            result.append({
                "id": case["id"],
                "accusation": case.get("accusation", ""),
                "fact_preview": (case.get("fact", "") or "")[:150],
                "term": term,
                "death": bool(case.get("death_penalty", 0)),
                "life": bool(case.get("life_imprisonment", 0)),
                "fine": case.get("fine_amount", 0),
            })
        return result

    # ── Internal ────────────────────────────────────────

    @staticmethod
    def _deduplicate(
        cases: list[dict[str, Any]], top_k: int
    ) -> list[dict[str, Any]]:
        """Remove near-duplicate cases by fact prefix."""
        seen_prefixes: set[str] = set()
        unique: list[dict[str, Any]] = []
        for case in cases:
            prefix = (case.get("fact") or "")[:50]
            if prefix not in seen_prefixes:
                seen_prefixes.add(prefix)
                unique.append(case)
                if len(unique) >= top_k:
                    break
        return unique
