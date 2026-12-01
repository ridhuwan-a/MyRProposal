"""OpenAlex API client with inverted-index abstract reconstruction and BibTeX generation."""

from __future__ import annotations

import re
from typing import Any, Optional

import httpx

from src.config import get_openalex_api_key
from src.state import PaperRecord
from src.tools.semantic_scholar import (
    build_article_bibtex,
    generate_bibtex_key,
    normalize_doi,
    normalize_query,
)

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
OPENALEX_FILTER = "has_abstract:true,is_retracted:false"
OPENALEX_SELECT = (
    "id,doi,title,publication_year,cited_by_count,"
    "authorships,primary_location,best_oa_location,abstract_inverted_index"
)


class OpenAlexSearchError(RuntimeError):
    """Raised when OpenAlex search fails."""


def reconstruct_abstract(abstract_inverted_index: Optional[dict[str, list[int]]]) -> str:
    """Reconstruct a plain-text abstract from OpenAlex's `abstract_inverted_index`."""
    if not abstract_inverted_index or not isinstance(abstract_inverted_index, dict):
        return ""
    words = sorted(
        (pos, word)
        for word, positions in abstract_inverted_index.items()
        if isinstance(positions, list)
        for pos in positions
        if isinstance(pos, int)
    )
    text = " ".join(word for _, word in words)
    return re.sub(r"\s+", " ", text).strip()


def _extract_venue(primary_location: Any) -> Optional[str]:
    """Extract venue display name from `primary_location.source.display_name`."""
    if not isinstance(primary_location, dict):
        return None
    source = primary_location.get("source")
    if not isinstance(source, dict):
        return None
    venue = (source.get("display_name") or "").strip()
    return venue or None


def _extract_landing_url(primary_location: Any) -> Optional[str]:
    if not isinstance(primary_location, dict):
        return None
    landing = (primary_location.get("landing_page_url") or "").strip()
    return landing or None


def _parse_openalex_work(item: dict[str, Any]) -> Optional[PaperRecord]:
    """Convert an OpenAlex work record into a unified `PaperRecord` with valid BibTeX."""
    raw_id = (item.get("id") or "").strip()
    paper_id = raw_id.removeprefix("https://openalex.org/").strip() or raw_id
    title = re.sub(r"\s+", " ", (item.get("title") or "")).strip()
    abstract = reconstruct_abstract(item.get("abstract_inverted_index"))

    if not paper_id or not title or not abstract:
        return None

    authors: list[str] = []
    for authorship in item.get("authorships") or []:
        if isinstance(authorship, dict):
            author_obj = authorship.get("author")
            if isinstance(author_obj, dict):
                name = (author_obj.get("display_name") or "").strip()
                if name:
                    authors.append(name)

    year_raw = item.get("publication_year")
    year = int(year_raw) if isinstance(year_raw, int) else None

    cited_raw = item.get("cited_by_count")
    citation_count = int(cited_raw) if isinstance(cited_raw, int) and cited_raw >= 0 else 0

    doi = normalize_doi(item.get("doi"))
    primary_location = item.get("primary_location")
    best_oa_location = item.get("best_oa_location")
    venue = _extract_venue(primary_location)

    oa_pdf_url: Optional[str] = None
    for loc in (best_oa_location, primary_location):
        if isinstance(loc, dict):
            cand_pdf = str(loc.get("pdf_url") or "").strip()
            if cand_pdf.startswith(("http://", "https://")):
                oa_pdf_url = cand_pdf
                break

    if doi:
        url: Optional[str] = f"https://doi.org/{doi}"
    else:
        url = _extract_landing_url(primary_location) or (raw_id if raw_id.startswith("http") else None)

    bibtex_key = generate_bibtex_key(authors=authors, year=year, title=title)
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
        source_api="openalex",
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


def search_openalex(
    query: str,
    limit: int = 10,
    *,
    per_page: int = 15,
    timeout_seconds: float = 20.0,
) -> list[PaperRecord]:
    """Query OpenAlex `/works` and return normalized `PaperRecord` items."""
    clean_query = normalize_query(query)
    if not clean_query:
        raise ValueError("Search query cannot be empty.")

    effective_per_page = max(per_page, limit)
    params: dict[str, Any] = {
        "search": clean_query,
        "filter": OPENALEX_FILTER,
        "select": OPENALEX_SELECT,
        "per_page": effective_per_page,
    }

    api_key = get_openalex_api_key()
    if api_key:
        params["api_key"] = api_key

    headers = {
        "Accept": "application/json",
        "User-Agent": "GrantAI-AcademicProposalSystem/1.0",
    }

    print(f"[OpenAlex] Querying works for: '{clean_query}' (per_page={effective_per_page})")
    try:
        with httpx.Client(timeout=timeout_seconds, headers=headers) as client:
            response = client.get(OPENALEX_WORKS_URL, params=params)
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as exc:
        raise OpenAlexSearchError(
            f"OpenAlex HTTP {exc.response.status_code} for query '{clean_query}': "
            f"{exc.response.text[:200]}"
        ) from exc
    except httpx.RequestError as exc:
        raise OpenAlexSearchError(
            f"OpenAlex network/timeout error for query '{clean_query}': {exc}"
        ) from exc
    except ValueError as exc:
        raise OpenAlexSearchError(
            f"OpenAlex invalid JSON response for query '{clean_query}': {exc}"
        ) from exc

    results = payload.get("results") or []
    papers: list[PaperRecord] = []
    for item in results:
        if isinstance(item, dict):
            parsed = _parse_openalex_work(item)
            if parsed is not None:
                papers.append(parsed)
                if len(papers) >= limit:
                    break

    print(f"[OpenAlex] Retrieved {len(papers)} valid paper(s) with reconstructed abstracts.")
    return papers
