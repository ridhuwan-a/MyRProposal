"""Zero-API-key arXiv Atom 1.0 API client for recent preprints & working papers."""

from __future__ import annotations

import re
import threading
import time
import xml.etree.ElementTree as ET
from typing import Optional

import httpx

from src.state import PaperRecord
from src.tools.semantic_scholar import (
    _escape_bibtex_value,
    generate_bibtex_key,
    normalize_doi,
    normalize_query,
)

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

_RATE_LOCK = threading.Lock()
_LAST_ARXIV_CALL_TS: float = 0.0


class ArxivSearchError(RuntimeError):
    """Raised when arXiv Atom API request or XML parsing fails."""


def _respect_rate_limit(min_interval_seconds: float) -> None:
    """Enforce arXiv's polite >= 3.0s spacing between consecutive API requests."""
    global _LAST_ARXIV_CALL_TS
    if min_interval_seconds <= 0:
        return
    with _RATE_LOCK:
        now = time.monotonic()
        elapsed = now - _LAST_ARXIV_CALL_TS
        if _LAST_ARXIV_CALL_TS > 0 and elapsed < min_interval_seconds:
            time.sleep(min_interval_seconds - elapsed)
        _LAST_ARXIV_CALL_TS = time.monotonic()


def build_arxiv_bibtex(
    *,
    bibtex_key: str,
    title: str,
    authors: list[str],
    year: Optional[int],
    eprint_id: str,
    primary_category: str,
    url: str,
    doi: Optional[str] = None,
) -> str:
    """Build a valid `@misc` BibTeX entry with `eprint` and `archivePrefix = {arXiv}`."""
    author_str = (
        " and ".join(_escape_bibtex_value(a) for a in authors)
        if authors
        else "Unknown Author"
    )
    fields = [
        f"  author = {{{author_str}}}",
        f"  title = {{{{{_escape_bibtex_value(title)}}}}}",
        f"  year = {{{year or 'n.d.'}}}",
        f"  eprint = {{{eprint_id}}}",
        "  archivePrefix = {arXiv}",
        f"  primaryClass = {{{primary_category or 'cs.CY'}}}",
        f"  url = {{{url}}}",
    ]
    if doi:
        fields.append(f"  doi = {{{doi}}}")
    body = ",\n".join(fields)
    return f"@misc{{{bibtex_key},\n{body}\n}}"


def parse_arxiv_atom_feed(
    xml_text: str,
    *,
    min_year: Optional[int] = None,
) -> list[PaperRecord]:
    """Parse arXiv Atom 1.0 XML feed into normalized `PaperRecord` objects (`is_preprint=True`)."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ArxivSearchError(f"Failed to parse arXiv Atom XML: {exc}") from exc

    papers: list[PaperRecord] = []
    for entry in root.findall(f"{ATOM_NS}entry"):
        raw_id = (entry.findtext(f"{ATOM_NS}id") or "").strip()
        short_id = raw_id.rsplit("/abs/", 1)[-1].strip() if "/abs/" in raw_id else raw_id
        short_id = re.sub(r"v\d+$", "", short_id)

        raw_title = entry.findtext(f"{ATOM_NS}title") or ""
        title = re.sub(r"\s+", " ", raw_title).strip()

        raw_summary = entry.findtext(f"{ATOM_NS}summary") or ""
        abstract = re.sub(r"\s+", " ", raw_summary).strip()

        if not title or len(abstract) < 40:
            continue

        published = (entry.findtext(f"{ATOM_NS}published") or "").strip()
        year_match = re.match(r"^(\d{4})", published)
        year = int(year_match.group(1)) if year_match else None
        if min_year is not None and year is not None and year < min_year:
            continue

        authors: list[str] = []
        for auth_el in entry.findall(f"{ATOM_NS}author"):
            name = (auth_el.findtext(f"{ATOM_NS}name") or "").strip()
            if name:
                authors.append(name)

        doi = normalize_doi(entry.findtext(f"{ARXIV_NS}doi"))
        cat_el = entry.find(f"{ARXIV_NS}primary_category")
        primary_cat = (
            str(cat_el.attrib.get("term", "")).strip() if cat_el is not None else "arXiv"
        )

        url = raw_id or f"https://arxiv.org/abs/{short_id}"
        oa_pdf_url = f"https://arxiv.org/pdf/{short_id}.pdf" if short_id else None
        venue = f"arXiv preprint ({primary_cat})" if primary_cat else "arXiv preprint"
        bibtex_key = generate_bibtex_key(authors=authors, year=year, title=title)
        bibtex = build_arxiv_bibtex(
            bibtex_key=bibtex_key,
            title=title,
            authors=authors,
            year=year,
            eprint_id=short_id,
            primary_category=primary_cat,
            url=url,
            doi=doi,
        )

        papers.append(
            PaperRecord(
                paper_id=f"arXiv:{short_id}",
                source_api="arxiv",
                title=title,
                abstract=abstract,
                year=year,
                authors=authors,
                citation_count=0,
                doi=doi,
                url=url,
                venue=venue,
                bibtex_key=bibtex_key,
                bibtex=bibtex,
                doi_verified=False,
                is_preprint=True,
                oa_pdf_url=oa_pdf_url,
            )
        )
    return papers


def search_arxiv(
    query: str,
    limit: int = 5,
    *,
    min_year: Optional[int] = None,
    min_interval_seconds: float = 3.0,
    timeout: float = 15.0,
) -> list[PaperRecord]:
    """Query arXiv Atom 1.0 API over HTTPS (`follow_redirects=True`) with 3.0s polite rate limiting."""
    cleaned_query = normalize_query(query)
    if not cleaned_query:
        return []

    _respect_rate_limit(min_interval_seconds)

    params = {
        "search_query": f"all:{cleaned_query}",
        "start": "0",
        "max_results": str(max(1, min(limit, 25))),
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(ARXIV_API_URL, params=params)
    except httpx.HTTPError as exc:
        raise ArxivSearchError(f"arXiv request failed: {exc}") from exc

    if resp.status_code != 200:
        raise ArxivSearchError(f"arXiv HTTP {resp.status_code}: {resp.text[:250]}")

    return parse_arxiv_atom_feed(resp.text, min_year=min_year)[:limit]
