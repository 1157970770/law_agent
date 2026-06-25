"""Article-aware text splitter for Chinese legal documents.

Splits criminal law PDF by article (条) boundaries instead of
arbitrary character counts. This keeps each legal provision intact:
  - 编 (Part)  → 章 (Chapter)  → 节 (Section)  → 条 (Article)

Each article becomes one Document with hierarchical metadata.
"""

import re
import logging
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# ── Regex patterns for Chinese legal document hierarchy ──

PART_PATTERN = re.compile(r"(第[一二三四五六七八九十]+编\s*.+)")
CHAPTER_PATTERN = re.compile(r"(第[一二三四五六七八九十\d]+章\s*.+)")
SECTION_PATTERN = re.compile(r"(第[一二三四五六七八九十]+节\s*.+)")
ARTICLE_HEAD_PATTERN = re.compile(r"(第[一二三四五六七八九十百零\d]+条)")
# Article markers must appear at the start of a line (not as cross-references)
ARTICLE_LINE_START_PATTERN = re.compile(r"^(第[一二三四五六七八九十百零\d]+条)", re.MULTILINE)
PAGE_NUM_PATTERN = re.compile(r"^-\d+$")

# Keywords that mark non-substantive content to skip
FILTER_KEYWORDS = [
    "1979 年7 月1 日",
    "历次刑法修正案",
    "目 录",
    "附件一",
    "附件二",
    "全国人民代表大会常务委员会制定的条例",
    "废止",
    "保留",
]


def clean_text(text: str) -> str:
    """Remove page numbers, extra whitespace, empty lines."""
    lines = text.splitlines()
    out = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if PAGE_NUM_PATTERN.match(line):
            continue
        line = re.sub(r"\s+", " ", line)
        out.append(line)
    return "\n".join(out)


def is_filter_block(text: str) -> bool:
    """Check if text is amendment notes / TOC / appendix to discard."""
    for kw in FILTER_KEYWORDS:
        if kw in text:
            return True
    return False


def parse_hierarchy(full_text: str):
    """Walk through full text line-by-line, tracking part/chapter/section.

    Returns:
        (hierarchy_map, lines): map from line index to (part, chapter, section)
    """
    lines = full_text.splitlines()
    hierarchy_map = {}
    current_part = ""
    current_chapter = ""
    current_section = ""

    for idx, raw_line in enumerate(lines):
        line = clean_text(raw_line)
        if not line:
            hierarchy_map[idx] = (current_part, current_chapter, current_section)
            continue
        part_m = PART_PATTERN.match(line)
        if part_m:
            current_part = part_m.group(1)
            current_chapter = ""
            current_section = ""
        chap_m = CHAPTER_PATTERN.match(line)
        if chap_m:
            current_chapter = chap_m.group(1)
            current_section = ""
        sec_m = SECTION_PATTERN.match(line)
        if sec_m:
            current_section = sec_m.group(1)
        hierarchy_map[idx] = (current_part, current_chapter, current_section)

    return hierarchy_map, lines


def split_articles(full_text: str) -> list[tuple[str, str]]:
    """Split text by article markers that appear at line start only.

    Uses line-start matching to avoid treating cross-references
    (e.g. "依照本法第二十条的规定") as article boundaries.
    Returns [(article_title, content), ...].
    """
    splits = ARTICLE_LINE_START_PATTERN.split(full_text)
    titles = ARTICLE_LINE_START_PATTERN.findall(full_text)
    # splits interleaves: [preamble, title1, content1, title2, content2, ...]
    content_blocks = splits[2::2]
    pairs = []
    for title, content in zip(titles, content_blocks):
        content = clean_text(content)
        # Remove leading/trailing hierarchy labels from content
        content = PART_PATTERN.sub("", content)
        content = CHAPTER_PATTERN.sub("", content)
        content = SECTION_PATTERN.sub("", content)
        content = content.strip()
        if len(content) < 10:
            continue
        pairs.append((title, content))
    return pairs


def split_documents_by_article(
    pages: list[dict],
    chunk_size: int = 2048,
    chunk_overlap: int = 64,
    law_name: str = "",
    law_category: str = "刑事",
) -> list[Document]:
    """Main entry point: split PDF pages into article-level Documents.

    Each article (条) is kept intact as one Document. If an article is
    extremely long (> chunk_size), it is further split with overlap.

    Args:
        pages: List of {"page": int, "text": str} from PDF loader.
        chunk_size: Max chars per chunk (for long articles).
        chunk_overlap: Overlap between sub-chunks of a long article.
        law_name: Name of the law (e.g. "中华人民共和国刑法").
        law_category: Category (刑事/民事/行政/经济/商法/宪法/其他).

    Returns:
        List of Document objects with enriched metadata.
    """
    # ── Merge all pages into one text ──
    full_text = ""
    for p in pages:
        t = p.get("text", "")
        if t:
            full_text += t + "\n"

    # ── Skip non-substantive front matter ──
    if is_filter_block(full_text[:2000]):
        start_idx = full_text.find("第一编 总则")
        if start_idx != -1:
            full_text = full_text[start_idx:]
        else:
            logger.warning("Could not find '第一编 总则' marker, using full text")

    full_text = clean_text(full_text)

    # ── Parse hierarchy and articles ──
    hierarchy_map, text_lines = parse_hierarchy(full_text)
    article_pairs = split_articles(full_text)

    # Build a position → hierarchy lookup by matching article titles to line positions
    def find_hierarchy_for_article(art_title: str) -> tuple[str, str, str]:
        """Find the hierarchy (part, chapter, section) active at an article's position."""
        # Search through lines to find the article title, then use the hierarchy
        # from the nearest previous non-empty hierarchy line
        best_part, best_chap, best_sec = "", "", ""
        for idx, line in enumerate(text_lines):
            line_clean = clean_text(line)
            if art_title in line_clean:
                # Walk backward to find the last hierarchy assignment
                for j in range(idx, -1, -1):
                    p, c, s = hierarchy_map.get(j, ("", "", ""))
                    if p:
                        best_part = p
                    if c:
                        best_chap = c
                    if s:
                        best_sec = s
                    if best_part and best_chap:
                        break
                if best_part:
                    break
        return best_part, best_chap, best_sec

    # ── Build Documents ──
    documents = []
    for art_title, art_content in article_pairs:
        # Determine page and hierarchy
        page = "?"
        best_part = ""
        best_chap = ""
        best_sec = ""
        for pg in pages:
            pg_text = pg.get("text", "")
            if art_title in pg_text:
                page = str(pg.get("page", "?"))
                # Find hierarchy from this page
                part, chap, sec = find_hierarchy_for_article(art_title)
                if part:
                    best_part = part
                if chap:
                    best_chap = chap
                if sec:
                    best_sec = sec
                break

        # Extract crime name from first sentence (only for criminal law / 分则)
        crime_name = ""
        if law_category == "刑事" and "分则" in best_part:
            sentences = art_content.split("。")
            if sentences and len(sentences[0]) < 60:
                crime_name = sentences[0].split("，")[0].strip()

        # Derive source filename from law_name
        source = f"{law_name}.pdf" if law_name else "刑法.pdf"

        base_meta = {
            "source": source,
            "law_name": law_name or "中华人民共和国刑法",
            "law_category": law_category,
            "page": page,
            "part": best_part,
            "chapter": best_chap,
            "section": best_sec,
            "article_no": art_title,
            "crime_name": crime_name,
        }

        # If article fits in one chunk, use as-is
        if len(art_content) <= chunk_size:
            documents.append(Document(page_content=art_content, metadata=base_meta))
        else:
            # Long article: split with overlap but keep article metadata
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            sub_splitter = RecursiveCharacterTextSplitter(
                separators=["\n", "。", "；", "，", " ", ""],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                keep_separator=True,
            )
            sub_chunks = sub_splitter.split_text(art_content)
            for j, sub in enumerate(sub_chunks):
                meta = dict(base_meta)
                meta["part_idx"] = j
                documents.append(Document(page_content=sub, metadata=meta))

    logger.info(
        "Article splitter: %d articles → %d chunks (%d to split)",
        len(article_pairs),
        len(documents),
        len(article_pairs) - len([d for d in documents if d.metadata.get("part_idx", 0) == 0]),
    )
    return documents


# ── Legacy API (backward compatible) ──

CHINESE_SEPARATORS = [
    "\n\n", "\n", "。", "；", "，", "、", " ", "",
]


def create_chinese_splitter(
    chunk_size: int = 512,
    chunk_overlap: int = 64,
):
    """Legacy: character-level splitter. Use split_documents_by_article instead."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    return RecursiveCharacterTextSplitter(
        separators=CHINESE_SEPARATORS,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
        keep_separator=True,
    )


def split_documents(
    pages: list[dict],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Document]:
    """Legacy wrapper — delegates to article-aware splitter by default."""
    return split_documents_by_article(pages, chunk_size, chunk_overlap)
