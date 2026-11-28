"""Unified literature search router (Semantic Scholar -> 2-strike OpenAlex fallback) and deduplicator."""

from __future__ import annotations

import re
from typing import Iterable

from src.state import PaperRecord
from src.tools.openalex import search_openalex
from src.tools.semantic_scholar import (
    SemanticScholarSearchError,
    normalize_doi,
    rewrite_bibtex_key,
    search_semantic_scholar,
)


def _normalize_title_key(title: str) -> str:
    """Lowercase alphanumeric title fingerprint for deduplication."""
    lowered = title.lower().strip()
    return re.sub(r"[^a-z0-9]+", " ", lowered).strip()


def deduplicate_papers(papers: Iterable[PaperRecord]) -> list[PaperRecord]:
    """Deduplicate papers by normalized DOI first, then normalized lowercase title.

    Also guarantees unique `bibtex_key` values across the returned collection
    (appending 'a', 'b', ... if two distinct papers share the same base key).
    """
    seen_dois: set[str] = set()
    seen_titles: set[str] = set()
    used_bibtex_keys: set[str] = set()
    unique_papers: list[PaperRecord] = []

    for paper in papers:
        norm_doi = normalize_doi(paper.doi)
        if norm_doi:
            doi_key = norm_doi.lower()
            if doi_key in seen_dois:
                continue
        else:
            doi_key = None

        title_key = _normalize_title_key(paper.title)
        if not title_key or title_key in seen_titles:
            continue

        if doi_key:
            seen_dois.add(doi_key)
        seen_titles.add(title_key)

        # Ensure collision-free BibTeX keys across multiple queries
        base_key = paper.bibtex_key or "refndpaper"
        final_key = base_key
        suffix_idx = 0
        while final_key in used_bibtex_keys:
            suffix_idx += 1
            # 'a'..'z', then numeric fallback
            suffix = chr(ord("a") + suffix_idx - 1) if suffix_idx <= 26 else str(suffix_idx)
            final_key = f"{base_key}{suffix}"

        used_bibtex_keys.add(final_key)

        if final_key != paper.bibtex_key or norm_doi != paper.doi:
            updated_bibtex = (
                rewrite_bibtex_key(paper.bibtex, final_key)
                if paper.bibtex
                else paper.bibtex
            )
            paper = paper.model_copy(
                update={
                    "doi": norm_doi,
                    "bibtex_key": final_key,
                    "bibtex": updated_bibtex,
                }
            )

        unique_papers.append(paper)

    return unique_papers


def search_literature(query: str, limit: int = 10) -> list[PaperRecord]:
    """Search Semantic Scholar (max 2 tries); on failure, automatically fall back to OpenAlex."""
    try:
        papers = search_semantic_scholar(query=query, limit=limit, max_attempts=2)
    except SemanticScholarSearchError:
        print("Semantic Scholar failed after 2 attempts — switching to OpenAlex...")
        papers = search_openalex(query=query, limit=limit, per_page=max(15, limit))

    return deduplicate_papers(papers)[:limit]


def search_literature_batch(
    queries: Iterable[str],
    limit_per_query: int = 10,
) -> list[PaperRecord]:
    """Execute multiple search queries via `search_literature` and deduplicate across all results."""
    collected: list[PaperRecord] = []
    for query in queries:
        q = query.strip()
        if not q:
            continue
        results = search_literature(query=q, limit=limit_per_query)
        collected.extend(results)

    return deduplicate_papers(collected)
