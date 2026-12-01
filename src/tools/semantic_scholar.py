"""Semantic Scholar Academic Graph API client with a strict 2-attempt cap."""

from __future__ import annotations

import re
import time
import unicodedata
from typing import Any, Optional

import httpx

from src.config import SEMANTIC_SCHOLAR_MAX_ATTEMPTS, get_semantic_scholar_api_key
from src.state import PaperRecord

S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_FIELDS = (
    "paperId,title,abstract,year,authors,citationCount,"
    "externalIds,url,venue,citationStyles,openAccessPdf"
)

_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "into",
    "using",
    "based",
    "study",
    "analysis",
    "towards",
    "toward",
    "between",
    "among",
    "under",
    "over",
    "through",
}


class SemanticScholarSearchError(RuntimeError):
    """Raised when Semantic Scholar fails after the maximum 2 attempts."""


def normalize_query(query: str) -> str:
    """Replace hyphens/dashes with spaces and collapse whitespace."""
    cleaned = query.replace("-", " ").replace("–", " ").replace("—", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_doi(raw_doi: Optional[str]) -> Optional[str]:
    """Normalize a DOI string to bare lowercase prefix/suffix (e.g., '10.1016/j.jfineco...')."""
    if not raw_doi:
        return None
    doi = raw_doi.strip()
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    doi = re.sub(r"^doi:\s*", "", doi, flags=re.IGNORECASE).strip()
    return doi or None


def _ascii_slug(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-zA-Z0-9]", "", ascii_only).lower()


def generate_bibtex_key(
    authors: list[str],
    year: Optional[int],
    title: str,
) -> str:
    """Generate a clean deterministic ASCII BibTeX citation key (e.g., 'smith2024crowdfunding')."""
    surname = "anon"
    if authors:
        first_author = authors[0].strip()
        parts = first_author.replace(",", " ").split()
        if parts:
            # Usually 'First Last', so take last token unless comma format 'Last, First'
            candidate = parts[0] if "," in first_author else parts[-1]
            slug = _ascii_slug(candidate)
            if slug:
                surname = slug

    year_part = str(year) if year else "nd"

    title_word = "paper"
    for raw_word in re.findall(r"[A-Za-z0-9]+", title):
        slug = _ascii_slug(raw_word)
        if len(slug) >= 4 and slug not in _STOPWORDS:
            title_word = slug
            break

    return f"{surname}{year_part}{title_word}"


def _escape_bibtex_value(val: str) -> str:
    """Escape characters that break BibTeX while keeping plain readable text."""
    text = val.replace("\\", "\\textbackslash{}")
    text = text.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
    return re.sub(r"\s+", " ", text).strip()


def build_article_bibtex(
    *,
    bibtex_key: str,
    title: str,
    authors: list[str],
    year: Optional[int],
    venue: Optional[str],
    doi: Optional[str],
    url: Optional[str],
) -> str:
    """Build a clean, valid BibTeX @article entry."""
    author_str = (
        " and ".join(_escape_bibtex_value(a) for a in authors if a.strip())
        or "Unknown"
    )
    title_str = _escape_bibtex_value(title)
    journal_str = _escape_bibtex_value(venue) if venue and venue.strip() else "Preprint / Working Paper"
    year_str = str(year) if year else "n.d."

    fields: list[str] = [
        f"  author = {{{author_str}}}",
        f"  title = {{{{{title_str}}}}}",
        f"  journal = {{{journal_str}}}",
        f"  year = {{{year_str}}}",
    ]
    if doi:
        fields.append(f"  doi = {{{doi}}}")
    if url:
        fields.append(f"  url = {{{url}}}")

    body = ",\n".join(fields)
    return f"@article{{{bibtex_key},\n{body}\n}}"


def rewrite_bibtex_key(raw_bibtex: str, new_key: str) -> str:
    """Rewrite the citation key header of a BibTeX entry so it matches `new_key`."""
    return re.sub(
        r"^(\s*@[A-Za-z]+\s*\{\s*)([^,\s]+)(\s*,)",
        rf"\g<1>{new_key}\g<3>",
        raw_bibtex.strip(),
        count=1,
    )


def _parse_s2_paper(item: dict[str, Any]) -> Optional[PaperRecord]:
    """Convert a raw Semantic Scholar paper JSON object into a normalized PaperRecord."""
    paper_id = (item.get("paperId") or "").strip()
    title = re.sub(r"\s+", " ", (item.get("title") or "")).strip()
    abstract = re.sub(r"\s+", " ", (item.get("abstract") or "")).strip()

    # Strictly filter out papers missing essential metadata or abstracts
    if not paper_id or not title or not abstract:
        return None

    authors = [
        (a.get("name") or "").strip()
        for a in (item.get("authors") or [])
        if isinstance(a, dict) and (a.get("name") or "").strip()
    ]
    year_raw = item.get("year")
    year = int(year_raw) if isinstance(year_raw, int) else None

    citations_raw = item.get("citationCount")
    citation_count = int(citations_raw) if isinstance(citations_raw, int) and citations_raw >= 0 else 0

    ext_ids = item.get("externalIds") or {}
    doi = normalize_doi(ext_ids.get("DOI") if isinstance(ext_ids, dict) else None)

    url = (item.get("url") or "").strip() or (f"https://doi.org/{doi}" if doi else None)
    venue = (item.get("venue") or "").strip() or None

    oa_info = item.get("openAccessPdf")
    oa_pdf_url: Optional[str] = None
    if isinstance(oa_info, dict):
        raw_oa = str(oa_info.get("url") or "").strip()
        if raw_oa.startswith(("http://", "https://")):
            oa_pdf_url = raw_oa

    bibtex_key = generate_bibtex_key(authors=authors, year=year, title=title)

    citation_styles = item.get("citationStyles") or {}
    s2_bibtex = (
        (citation_styles.get("bibtex") or "").strip()
        if isinstance(citation_styles, dict)
        else ""
    )
    if s2_bibtex and s2_bibtex.startswith("@"):
        bibtex = rewrite_bibtex_key(s2_bibtex, bibtex_key)
    else:
        bibtex = build_article_bibtex(
            bibtex_key=bibtex_key,
            title=title,
            authors=authors,
            year=year,
            venue=venue,
            doi=doi,
            url=url,
        )

    return PaperRecord(
        paper_id=paper_id,
        source_api="semantic_scholar",
        title=title,
        abstract=abstract,
        year=year,
        authors=authors,
        citation_count=citation_count,
        doi=doi,
        url=url,
        venue=venue,
        bibtex_key=bibtex_key,
        bibtex=bibtex,
        oa_pdf_url=oa_pdf_url,
    )


def search_semantic_scholar(
    query: str,
    limit: int = 10,
    *,
    max_attempts: int = SEMANTIC_SCHOLAR_MAX_ATTEMPTS,
    backoff_seconds: float = 1.5,
    timeout_seconds: float = 15.0,
) -> list[PaperRecord]:
    """Query Semantic Scholar up to `max_attempts` (default 2) times.

    Replaces hyphens with spaces, filters out papers without abstracts, and raises
    `SemanticScholarSearchError` after attempt 2 if HTTP 429/5xx, timeout, network
    error, or 0 valid papers with abstracts occur.
    """
    clean_query = normalize_query(query)
    if not clean_query:
        raise ValueError("Search query cannot be empty.")

    # Over-fetch slightly so filtering missing abstracts still yields `limit` papers
    request_limit = min(max(limit * 2, 15), 50)
    params = {
        "query": clean_query,
        "fields": S2_FIELDS,
        "limit": request_limit,
    }

    headers: dict[str, str] = {"Accept": "application/json"}
    api_key = get_semantic_scholar_api_key()
    if api_key:
        headers["x-api-key"] = api_key

    attempts = max(1, min(max_attempts, 2))
    last_error = "Unknown failure"

    with httpx.Client(timeout=timeout_seconds, headers=headers) as client:
        for attempt in range(1, attempts + 1):
            print(
                f"[Semantic Scholar] Attempt {attempt}/{attempts} for query: '{clean_query}'"
            )
            try:
                response = client.get(S2_SEARCH_URL, params=params)
                if response.status_code == 429:
                    last_error = "HTTP 429 Too Many Requests (rate limited)"
                elif response.status_code >= 500:
                    last_error = f"HTTP {response.status_code} Server Error"
                elif response.status_code != 200:
                    last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                else:
                    payload = response.json()
                    raw_items = payload.get("data") or []
                    valid_papers: list[PaperRecord] = []
                    for item in raw_items:
                        if isinstance(item, dict):
                            parsed = _parse_s2_paper(item)
                            if parsed is not None:
                                valid_papers.append(parsed)
                                if len(valid_papers) >= limit:
                                    break

                    if valid_papers:
                        print(
                            f"[Semantic Scholar] Retrieved {len(valid_papers)} valid paper(s) with abstracts."
                        )
                        return valid_papers

                    last_error = "0 valid papers with abstracts returned"
            except httpx.TimeoutException as exc:
                last_error = f"Timeout error ({exc})"
            except httpx.RequestError as exc:
                last_error = f"Network error ({exc})"
            except ValueError as exc:
                last_error = f"Invalid JSON response ({exc})"

            print(f"[Semantic Scholar] Attempt {attempt}/{attempts} failed: {last_error}")
            if attempt < attempts and backoff_seconds > 0:
                time.sleep(backoff_seconds)

    raise SemanticScholarSearchError(
        f"Semantic Scholar failed after {attempts} attempts for query '{clean_query}': {last_error}"
    )
