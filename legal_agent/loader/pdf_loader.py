"""PDF text extraction for Chinese legal documents.

Uses pdfminer.six as primary extractor (better CJK CMap handling).
Falls back to PyMuPDF if pdfminer produces empty results.
"""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def extract_with_pdfminer(pdf_path: str) -> list[dict]:
    """Extract text using pdfminer.six — best for CJK fonts.

    Returns a list of {"page": int, "text": str} dicts.
    """
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LTTextBox, LTTextLine

    pages_content = []
    for page_num, page_layout in enumerate(extract_pages(pdf_path), start=1):
        lines = []
        for element in page_layout:
            if isinstance(element, (LTTextBox, LTTextLine)):
                text = element.get_text().strip()
                if text:
                    lines.append(text)
        full_text = "\n".join(lines)
        if full_text.strip():
            pages_content.append({
                "page": page_num,
                "text": full_text,
            })

    return pages_content


def extract_with_pymupdf(pdf_path: str) -> list[dict]:
    """Fallback: extract text using PyMuPDF (fitz).

    Returns a list of {"page": int, "text": str} dicts.
    """
    import fitz

    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text()
        if text.strip():
            pages.append({"page": i, "text": text.strip()})
    doc.close()
    return pages


def extract_with_pypdf(pdf_path: str) -> list[dict]:
    """Second fallback: extract text using pypdf.

    Returns a list of {"page": int, "text": str} dicts.
    """
    from pypdf import PdfReader

    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            pages.append({"page": i, "text": text.strip()})
    return pages


def load_pdf(pdf_path: str) -> list[dict]:
    """Main entry point: try pdfminer first, then PyMuPDF, then pypdf.

    Args:
        pdf_path: Absolute or relative path to the PDF file.

    Returns:
        List of {"page": int, "text": str} dicts, one per page.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Try pdfminer.six (best for CJK fonts)
    pages = extract_with_pdfminer(str(path))
    if pages and _has_valid_text(pages):
        logger.info("PDF extracted successfully with pdfminer.six (%d pages)", len(pages))
        return pages

    # Fallback 1: PyMuPDF
    logger.warning("pdfminer.six returned no valid text, falling back to PyMuPDF")
    pages = extract_with_pymupdf(str(path))
    if pages and _has_valid_text(pages):
        logger.info("PDF extracted with PyMuPDF fallback (%d pages)", len(pages))
        return pages

    # Fallback 2: pypdf
    logger.warning("PyMuPDF also failed, falling back to pypdf")
    pages = extract_with_pypdf(str(path))
    if pages and _has_valid_text(pages):
        logger.info("PDF extracted with pypdf fallback (%d pages)", len(pages))
        return pages

    raise RuntimeError(
        f"All PDF extraction methods failed for {pdf_path}. "
        "The PDF may be scanned (image-based) or corrupted."
    )


def _has_valid_text(pages: list[dict], min_chars: int = 100) -> bool:
    """Check if at least the first few pages contain meaningful Chinese text."""
    total = sum(len(p["text"]) for p in pages[:3])
    return total >= min_chars
