"""PDF text extraction utilities using PyMuPDF (fitz)."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf as fitz


def _clean_page_text(raw_text: str) -> str:
    """Normalize whitespace and strip noise from extracted page text."""
    text = raw_text.replace("\x00", "").replace("\xa0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        compact = re.sub(r"[ \t]{2,}", " ", line).strip()
        cleaned_lines.append(compact)

    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def extract_text_from_pdf(
    pdf_path: str | Path,
    include_page_markers: bool = True,
) -> str:
    """Extract clean, normalized text from a grant call PDF using PyMuPDF.

    Always closes the underlying `fitz.Document` inside a `finally:` block so
    shared-RAM cloud containers never leak C-level PDF buffers.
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

    pages_output: list[str] = []
    try:
        if doc.is_encrypted and not doc.authenticate(""):
            raise ValueError(f"PDF '{path}' is password-protected and cannot be read.")

        for index, page in enumerate(doc, start=1):
            raw_page = page.get_text("text", sort=True)
            cleaned_page = _clean_page_text(raw_page)
            if not cleaned_page:
                continue
            if include_page_markers:
                pages_output.append(f"--- Page {index} ---\n{cleaned_page}")
            else:
                pages_output.append(cleaned_page)
    finally:
        doc.close()

    if not pages_output:
        raise ValueError(
            f"No extractable text found in '{path}'. The PDF may be scanned images without OCR."
        )

    return "\n\n".join(pages_output)
