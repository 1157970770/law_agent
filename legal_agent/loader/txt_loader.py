"""TXT-format Chinese law article loader.

Parses .txt files in the format:
    《法律名》第X条规定，内容

Each line is one article. This is the primary format for 178+
Chinese laws in the Chinese-Laws/ directory.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# ── Regex patterns ──────────────────────────────────────────────

# Extract law name from 《...》 at line start
LAW_NAME_PATTERN = re.compile(r"^《(.+?)》")

# Extract article number: 第X条 or 第X条之Y
# 第四十二条, 第一百二十三条, 第一百二十三之四条
ARTICLE_PATTERN = re.compile(r"第([一二三四五六七八九十百零\d]+条(?:之[一二三四五六七八九十\d]+)?)")

# Detect if content starts with "规定" or "，" after article head
CONTENT_PATTERN = re.compile(r"^《.+?》第.+?条(?:规定|，)(.+)$")

# Chinese numeral → integer mapping
_CN_NUMERAL_MAP = {
    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
    "百": 100, "零": 0,
}

# Number characters that may appear in article numbers
_CN_DIGITS = set("一二三四五六七八九十百零")


def _parse_article_no(raw: str) -> str:
    """Normalize article number string.

    Accepts both Arabic and Chinese numerals; returns the
    original form as stored in the text (for display purposes).
    """
    return raw.strip()


def _detect_law_type(filename: str, law_name: str = "") -> str:
    """Detect whether a document is a law (法律) or judicial interpretation (司法解释).

    Heuristics based on filename and law name keywords:
    - Judicial interpretation authorities: 最高人民法院, 最高人民检察院
    - Interpretation markers: 解释, 关于办理...适用法律, 若干问题的规定
    - Otherwise defaults to "法律"

    Args:
        filename: The source filename (e.g. "关于办理盗窃刑事案件...的解释.txt").
        law_name: The parsed law name from the document header.

    Returns:
        "法律" or "司法解释".
    """
    search_text = f"{filename} {law_name}"
    interpretation_keywords = [
        "最高人民法院", "最高人民检察院", "司法解释",
        "关于办理", "若干问题的解释", "适用法律若干问题的",
        "若干问题的规定", "适用法律若干问题",
    ]
    for kw in interpretation_keywords:
        if kw in search_text:
            return "司法解释"
    return "法律"


# Priority overrides for laws that match multiple categories.
# When a law name contains one of these keys, the override takes
# precedence over the cumulative keyword-length scoring.
_PRIORITY_OVERRIDES: dict[str, str] = {
    "行政诉讼法": "诉讼与非诉讼程序法",
    "刑事诉讼法": "诉讼与非诉讼程序法",
    "民事诉讼法": "诉讼与非诉讼程序法",
    "仲裁法": "诉讼与非诉讼程序法",
    "劳动争议调解仲裁法": "诉讼与非诉讼程序法",
    "农村土地承包经营纠纷调解仲裁法": "诉讼与非诉讼程序法",
    "海事诉讼特别程序法": "诉讼与非诉讼程序法",
    "律师法": "诉讼与非诉讼程序法",
    "公证法": "诉讼与非诉讼程序法",
    "人民调解法": "诉讼与非诉讼程序法",
    "司法鉴定": "诉讼与非诉讼程序法",
}


def _classify_law_category(law_name: str, filename: str = "") -> str:
    """Classify a law into a category based on name and filename keywords.

    Returns one of 11 categories: 刑事, 民事, 行政, 经济, 商法, 宪法,
    社会法, 诉讼与非诉讼程序法, 环境资源法, 军事法, 其他
    """
    from legal_agent.config import settings

    # ── Priority overrides: resolve known ambiguities ──
    for key, cat in _PRIORITY_OVERRIDES.items():
        if key in law_name or key in filename:
            return cat

    keywords = getattr(settings, "law_category_keywords", {})

    # Search in both law name and filename
    search_text = f"{law_name} {Path(filename).stem}"

    # Cumulative keyword-length scoring (longest matches win)
    scored: dict[str, int] = {}
    for kw, cat in keywords.items():
        if kw in search_text:
            scored[cat] = scored.get(cat, 0) + len(kw)

    if scored:
        # Return category with highest cumulative keyword length
        return max(scored, key=lambda k: scored[k])

    # Heuristic fallbacks
    if any(w in search_text for w in ["法", "条例", "规定", "办法"]):
        return "其他"

    return "其他"


def load_txt(path: str | Path) -> list[Document]:
    """Load a single .txt law file and return Document objects.

    Each line is parsed as:
        《中华人民共和国刑法》第二百六十四条规定，盗窃公私财物...

    Metadata assigned:
        law_name, law_category, article_no, source

    Args:
        path: Path to the .txt file.

    Returns:
        List of Document objects, one per article line.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Law file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    lines = raw_text.strip().splitlines()

    # Extract law name from first line
    law_name = ""
    first_m = LAW_NAME_PATTERN.search(lines[0]) if lines else None
    if first_m:
        law_name = first_m.group(1)
    else:
        # Fallback: use filename without extension
        law_name = path.stem

    law_category = _classify_law_category(law_name, path.name)
    law_type = _detect_law_type(path.name, law_name)

    documents: list[Document] = []
    skipped = 0

    for line_num, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue

        # Parse law name and article number
        law_m = LAW_NAME_PATTERN.search(line)
        art_m = ARTICLE_PATTERN.search(line)

        if not art_m:
            # Line without recognizable article marker — skip
            skipped += 1
            logger.debug("Line %d: no article marker found", line_num)
            continue

        article_no = _parse_article_no(art_m.group(1))
        line_law_name = law_m.group(1) if law_m else law_name

        # Extract content: everything after "规定" or "规定，" or "条，"
        content = line
        # Try to find the actual provision text
        content_m = CONTENT_PATTERN.match(line)
        if content_m:
            content = content_m.group(1).strip()
        else:
            # Fallback: remove law name + article header prefix
            prefix_end = art_m.end()
            after_article = line[prefix_end:]
            # Strip leading "规定" / "，" / "：" / fullwidth space
            after_article = re.sub(r"^(规定[，、：\s]*|[，、：　\s]+)\s*", "", after_article)
            if after_article and len(after_article) > 10:
                content = after_article

        if len(content) < 10:
            skipped += 1
            logger.debug("Line %d: content too short (%d chars)", line_num, len(content))
            continue

        meta = {
            "law_name": line_law_name,
            "law_category": law_category,
            "article_no": article_no,
            "source": path.name,
            "page": str(line_num),
            "part": law_category,       # treat category as "part" for display compat
            "chapter": line_law_name,   # treat law name as "chapter" for display compat
            "section": "",
            "crime_name": "",           # only populated for criminal law by splitter
            "law_type": law_type,        # P0.2: "法律" or "司法解释"
        }

        documents.append(Document(page_content=content, metadata=meta))

    logger.info(
        "TXT loader: %s → %d articles (%d skipped), category=%s, type=%s",
        path.name, len(documents), skipped, law_category, law_type,
    )
    return documents


def load_txt_directory(
    directory: str | Path,
    categories: list[str] | None = None,
    incremental: set[str] | None = None,
) -> tuple[list[Document], dict[str, str]]:
    """Load all .txt law files from a directory.

    Args:
        directory: Path to directory containing .txt law files.
        categories: If set, only load laws matching these categories.
        incremental: If set, only load files whose paths are in this set.

    Returns:
        (all_documents, file_hashes) — file_hashes maps filename → MD5.
    """
    import hashlib

    directory = Path(directory)
    if not directory.exists():
        logger.warning("Law directory not found: %s", directory)
        return [], {}

    all_docs: list[Document] = []
    file_hashes: dict[str, str] = {}

    txt_files = sorted(directory.glob("*.txt"))
    logger.info("Scanning %d .txt files in %s", len(txt_files), directory)

    for txt_path in txt_files:
        rel_path = str(txt_path.relative_to(directory.parent))
        fname = txt_path.name

        # Compute MD5
        md5 = hashlib.md5(txt_path.read_bytes()).hexdigest()
        file_hashes[rel_path] = md5

        # Incremental mode: skip unchanged files
        if incremental is not None and rel_path not in incremental:
            continue

        try:
            docs = load_txt(txt_path)
        except Exception:
            logger.exception("Failed to load %s", fname)
            continue

        if not docs:
            continue

        # Category filter
        if categories is not None:
            cat = docs[0].metadata.get("law_category", "其他")
            if cat not in categories:
                logger.debug("Skipping %s (category=%s not in %s)", fname, cat, categories)
                continue

        all_docs.extend(docs)

    logger.info(
        "TXT directory: %d files → %d documents",
        len(txt_files), len(all_docs),
    )
    return all_docs, file_hashes
