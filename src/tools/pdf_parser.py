"""PDF text extraction utilities using PyMuPDF (fitz)."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf as fitz


def _clean_page_text(raw_text: str) -> str:
    """Normalize whitespace and strip noise from extracted page text."""
    # Normalize line endings and common non-standard whitespace/null bytes
    text = raw_text.replace("\x00", "").replace("\xa0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        # Collapse runs of spaces/tabs inside a line while keeping single spaces
        compact = re.sub(r"[ \t]{2,}", " ", line).strip()
        cleaned_lines.append(compact)

    joined = "\n".join(cleaned_lines)
    # Collapse 3+ consecutive newlines down to a single blank line
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def extract_text_from_pdf(
    pdf_path: str | Path,
    include_page_markers: bool = True,
) -> str:
    """Extract clean, normalized text from a grant call PDF using PyMuPDF.

    Args:
        pdf_path: Path to the input PDF file.
        include_page_markers: Whether to prefix each non-empty page with `--- Page N ---`.

    Returns:
        Cleaned full-document text string.

    Raises:
        FileNotFoundError: If `pdf_path` does not exist.
        ValueError: If the file is not a valid readable PDF or contains no extractable text.
    """
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Grant PDF not found at: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.name}")

    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise ValueError(f"Failed to open PDF '{path}': {exc}") from exc

    with doc:
        if doc.is_encrypted and not doc.authenticate(""):
            raise ValueError(f"PDF '{path}' is password-protected and cannot be read.")

        pages_output: list[str] = []
        for index, page in enumerate(doc, start=1):
            raw_page = page.get_text("text", sort=True)
            cleaned_page = _clean_page_text(raw_page)
            if not cleaned_page:
                continue
            if include_page_markers:
                pages_output.append(f"--- Page {index} ---\n{cleaned_page}")
            else:
                pages_output.append(cleaned_page)

    if not pages_output:
        raise ValueError(
            f"No extractable text found in '{path}'. The PDF may be scanned images without OCR."
        )

    return "\n\n".join(pages_output)
