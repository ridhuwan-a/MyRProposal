"""Elsevier Scopus Search API (`STANDARD` view) with Crossref/OpenAlex DOI abstract enrichment."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import httpx

from src.config import get_contact_email, get_elsevier_api_key
from src.state import PaperRecord
from src.tools.crossref import clean_jats_abstract
from src.tools.openalex import reconstruct_abstract
from src.tools.semantic_scholar import (
    build_article_bibtex,
    generate_bibtex_key,
    normalize_doi,
    normalize_query,
)

SCOPUS_SEARCH_URL = "https://api.elsevier.com/content/search/scopus"


class ScopusSearchError(RuntimeError):
    """Raised when Elsevier Scopus search fails."""


def _fetch_abstract_by_doi(doi: str, *, timeout: float = 6.0) -> Optional[str]:
    """Enrich a Scopus STANDARD result with a plain-text abstract via Crossref or OpenAlex."""
    contact_email = get_contact_email()
    headers = {
        "Accept": "application/json",
        "User-Agent": f"MyProposal/1.0 (mailto:{contact_email})",
    }

    # 1. Try Crossref works/{doi}
    try:
        with httpx.Client(timeout=timeout, headers=headers, follow_redirects=True) as client:
            cr_resp = client.get(
                f"https://api.crossref.org/works/{doi}",
                params={"mailto": contact_email},
            )
            if cr_resp.status_code == 200:
                raw_abs = (cr_resp.json().get("message") or {}).get("abstract") or ""
                cleaned = clean_jats_abstract(str(raw_abs))
                if len(cleaned) >= 40:
                    return cleaned

            # 2. Fallback to OpenAlex works/https://doi.org/{doi}
            oa_resp = client.get(
                f"https://api.openalex.org/works/https://doi.org/{doi}",
                params={"select": "abstract_inverted_index"},
            )
            if oa_resp.status_code == 200:
                inv = oa_resp.json().get("abstract_inverted_index")
                cleaned = reconstruct_abstract(inv)
                if len(cleaned) >= 40:
                    return cleaned
    except Exception:
        return None
    return None


def _parse_scopus_entry(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
    title = re.sub(r"\s+", " ", str(entry.get("dc:title") or "")).strip()
    doi = normalize_doi(entry.get("prism:doi"))
    if not title or not doi:
        return None

    paper_id = str(entry.get("dc:identifier") or f"SCOPUS:{doi}").strip()
    creator = str(entry.get("dc:creator") or "").strip()
    authors = [creator] if creator else []

    venue = str(entry.get("prism:publicationName") or "").strip() or None
    cover_date = str(entry.get("prism:coverDate") or "").strip()
    yr_match = re.match(r"^(\d{4})", cover_date)
    year = int(yr_match.group(1)) if yr_match else None

    cited_raw = entry.get("citedby-count")
    try:
        citation_count = max(0, int(cited_raw)) if cited_raw is not None else 0
    except (TypeError, ValueError):
        citation_count = 0

    inline_abs = clean_jats_abstract(str(entry.get("dc:description") or ""))
    return {
        "paper_id": paper_id,
        "title": title,
        "authors": authors,
        "venue": venue,
        "year": year,
        "citation_count": citation_count,
        "doi": doi,
        "url": f"https://doi.org/{doi}",
        "inline_abs": inline_abs if len(inline_abs) >= 40 else "",
    }


def search_scopus(
    query: str,
    limit: int = 10,
    *,
    enrich_abstracts: bool = True,
    timeout: float = 15.0,
) -> list[PaperRecord]:
    """Search Elsevier Scopus (`STANDARD` view) & enrich abstracts via Crossref/OpenAlex."""
    api_key = get_elsevier_api_key()
    if not api_key:
        return []

    cleaned_query = normalize_query(query)
    if not cleaned_query:
        return []

    headers = {
        "X-ELS-APIKey": api_key,
        "Accept": "application/json",
    }
    params = {
        "query": f"TITLE-ABS-KEY({cleaned_query})",
        "count": str(max(1, min(limit, 25))),
        "sort": "-citedby-count",
    }

    try:
        with httpx.Client(timeout=timeout, headers=headers, follow_redirects=True) as client:
            resp = client.get(SCOPUS_SEARCH_URL, params=params)
    except httpx.HTTPError as exc:
        raise ScopusSearchError(f"Scopus request failed: {exc}") from exc

    if resp.status_code != 200:
        raise ScopusSearchError(f"Scopus HTTP {resp.status_code}: {resp.text[:250]}")

    entries = (resp.json().get("search-results") or {}).get("entry") or []
    candidates = [
        parsed
        for e in entries
        if isinstance(e, dict) and (parsed := _parse_scopus_entry(e)) is not None
    ]
    if not candidates:
        return []

    def _finalize(item: dict[str, Any]) -> Optional[PaperRecord]:
        abstract = item["inline_abs"]
        if not abstract and enrich_abstracts:
            abstract = _fetch_abstract_by_doi(item["doi"]) or ""
        if len(abstract) < 40:
            return None

        bibtex_key = generate_bibtex_key(
            authors=item["authors"], year=item["year"], title=item["title"]
        )
        bibtex = build_article_bibtex(
            bibtex_key=bibtex_key,
            title=item["title"],
            authors=item["authors"],
            year=item["year"],
            venue=item["venue"],
            doi=item["doi"],
            url=item["url"],
        )
        return PaperRecord(
            paper_id=item["paper_id"],
            source_api="scopus",
            title=item["title"],
            abstract=abstract,
            year=item["year"],
            authors=item["authors"],
            citation_count=item["citation_count"],
            doi=item["doi"],
            url=item["url"],
            venue=item["venue"],
            bibtex_key=bibtex_key,
            bibtex=bibtex,
            doi_verified=True,
            is_preprint=False,
        )

    with ThreadPoolExecutor(max_workers=min(4, len(candidates))) as pool:
        records = [r for r in pool.map(_finalize, candidates) if r is not None]

    return records[:limit]
