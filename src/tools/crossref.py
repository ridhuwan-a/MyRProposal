"""Crossref REST API client (Tier-3 Polite Pool Search + Authoritative DOI/BibTeX Verifier)."""

from __future__ import annotations

import html
import re
from typing import Any, Optional

import httpx

from src.config import get_contact_email
from src.state import PaperRecord
from src.tools.semantic_scholar import (
    build_article_bibtex,
    generate_bibtex_key,
    normalize_doi,
    normalize_query,
    rewrite_bibtex_key,
)

CROSSREF_WORKS_URL = "https://api.crossref.org/works"
CROSSREF_SELECT = (
    "DOI,title,abstract,author,published-print,published-online,"
    "container-title,is-referenced-by-count,URL,funder"
)


class CrossrefSearchError(RuntimeError):
    """Raised when Crossref REST API search fails."""


def clean_jats_abstract(raw_abstract: str) -> str:
    """Strip `<jats:...>` / XML / HTML tags and collapse whitespace into clean plain text."""
    if not raw_abstract:
        return ""
    text = html.unescape(raw_abstract)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_crossref_year(item: dict[str, Any]) -> Optional[int]:
    for field in ("published-print", "published-online", "issued", "created"):
        obj = item.get(field)
        if isinstance(obj, dict):
            parts = obj.get("date-parts")
            if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
                yr = parts[0][0]
                if isinstance(yr, int) and 1900 <= yr <= 2100:
                    return yr
    return None


def _extract_crossref_authors(item: dict[str, Any]) -> list[str]:
    authors: list[str] = []
    for auth in item.get("author") or []:
        if not isinstance(auth, dict):
            continue
        given = str(auth.get("given") or "").strip()
        family = str(auth.get("family") or "").strip()
        name = str(auth.get("name") or "").strip()
        if given and family:
            authors.append(f"{given} {family}")
        elif family:
            authors.append(family)
        elif name:
            authors.append(name)
    return authors


def _parse_crossref_item(item: dict[str, Any]) -> Optional[PaperRecord]:
    doi = normalize_doi(item.get("DOI"))
    titles = item.get("title") or []
    title = re.sub(r"\s+", " ", str(titles[0])).strip() if titles else ""
    abstract = clean_jats_abstract(str(item.get("abstract") or ""))

    if not title or len(abstract) < 40:
        return None

    authors = _extract_crossref_authors(item)
    year = _extract_crossref_year(item)

    containers = item.get("container-title") or []
    venue = str(containers[0]).strip() if containers else None

    cited_raw = item.get("is-referenced-by-count")
    citation_count = int(cited_raw) if isinstance(cited_raw, int) and cited_raw >= 0 else 0

    url = f"https://doi.org/{doi}" if doi else (str(item.get("URL") or "").strip() or None)
    paper_id = doi or f"crossref:{abs(hash(title))}"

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
        source_api="crossref",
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
        doi_verified=bool(doi),
        is_preprint=False,
    )


def search_crossref(
    query: str,
    limit: int = 15,
    *,
    timeout: float = 15.0,
) -> list[PaperRecord]:
    """Search Crossref Polite Pool (`has-abstract:true,type:journal-article`) with zero API key."""
    cleaned_query = normalize_query(query)
    if not cleaned_query:
        return []

    contact_email = get_contact_email()
    headers = {
        "Accept": "application/json",
        "User-Agent": f"MyProposal/1.0 (mailto:{contact_email})",
    }
    params = {
        "query.bibliographic": cleaned_query,
        "filter": "has-abstract:true,type:journal-article",
        "rows": str(max(1, min(limit, 50))),
        "select": CROSSREF_SELECT,
        "mailto": contact_email,
    }

    try:
        with httpx.Client(timeout=timeout, headers=headers, follow_redirects=True) as client:
            resp = client.get(CROSSREF_WORKS_URL, params=params)
    except httpx.HTTPError as exc:
        raise CrossrefSearchError(f"Crossref request failed: {exc}") from exc

    if resp.status_code != 200:
        raise CrossrefSearchError(
            f"Crossref HTTP {resp.status_code}: {resp.text[:250]}"
        )

    payload = resp.json()
    items = (payload.get("message") or {}).get("items") or []
    papers: list[PaperRecord] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        parsed = _parse_crossref_item(item)
        if parsed is not None:
            papers.append(parsed)
        if len(papers) >= limit:
            break
    return papers


def verify_and_enrich_doi(
    paper: PaperRecord,
    *,
    timeout: float = 5.0,
) -> PaperRecord:
    """Verify DOI existence via `doi.org` content negotiation & upgrade BibTeX while keeping `bibtex_key`.

    Gracefully falls back to the paper's existing generated BibTeX on timeout, network error, or 404
    so the pipeline never blocks.
    """
    norm_doi = normalize_doi(paper.doi)
    if not norm_doi:
        return paper

    contact_email = get_contact_email()
    headers = {
        "Accept": "application/x-bibtex",
        "User-Agent": f"MyProposal/1.0 (mailto:{contact_email})",
    }
    url = f"https://doi.org/{norm_doi}"

    try:
        with httpx.Client(timeout=timeout, headers=headers, follow_redirects=True) as client:
            resp = client.get(url)
        if resp.status_code == 200:
            raw_bib = (resp.text or "").strip()
            if raw_bib.startswith("@") and "{" in raw_bib:
                updated_bib = (
                    rewrite_bibtex_key(raw_bib, paper.bibtex_key)
                    if paper.bibtex_key
                    else raw_bib
                )
                return paper.model_copy(
                    update={
                        "doi": norm_doi,
                        "bibtex": updated_bib,
                        "doi_verified": True,
                    }
                )
    except Exception:
        pass

    return paper
