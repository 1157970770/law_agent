"""Chinese-aware text splitter for legal documents.

Uses RecursiveCharacterTextSplitter with separators ordered for
Chinese legal text structure (paragraphs → sentences → clauses).
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Separators ordered by priority for Chinese legal text:
# 1. Double newline (paragraph / article boundary)
# 2. Single newline (line break)
# 3. Chinese period (sentence boundary)
# 4. Chinese semicolon (clause boundary)
# 5. Chinese comma (phrase boundary)
# 6. Enumeration comma (list separator)
# 7. Space (word boundary — rare in Chinese, but safe)
# 8. Character-level (last resort)
CHINESE_SEPARATORS = [
    "\n\n",
    "\n",
    "。",
    "；",
    "，",
    "、",
    " ",
    "",
]


def create_chinese_splitter(
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> RecursiveCharacterTextSplitter:
    """Create a text splitter optimized for Chinese legal documents.

    Args:
        chunk_size: Maximum characters per chunk (~2-5 articles at 512).
        chunk_overlap: Overlap between chunks to maintain context.

    Returns:
        Configured RecursiveCharacterTextSplitter instance.
    """
    return RecursiveCharacterTextSplitter(
        separators=CHINESE_SEPARATORS,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
        keep_separator=True,  # Keep periods/semicolons at end of chunks
    )


def split_documents(
    pages: list[dict],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list:
    """Split page dicts into LangChain Documents with metadata.

    Args:
        pages: List of {"page": int, "text": str} from PDF loader.
        chunk_size: Max characters per chunk.
        chunk_overlap: Overlap between chunks.

    Returns:
        List of langchain.schema.Document with page metadata.
    """
    from langchain_core.documents import Document

    splitter = create_chinese_splitter(chunk_size, chunk_overlap)
    documents = []

    for page in pages:
        chunks = splitter.split_text(page["text"])
        for chunk in chunks:
            doc = Document(
                page_content=chunk,
                metadata={
                    "source": "刑法.pdf",
                    "page": page["page"],
                },
            )
            documents.append(doc)

    return documents
