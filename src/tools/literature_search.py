"""Unified 3-tier literature search router (S2 -> OpenAlex -> Crossref), arXiv booster, & DOI verifier."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Iterable, Optional

from src.config import get_elsevier_api_key
from src.state import PaperRecord
from src.tools.arxiv_client import search_arxiv
from src.tools.crossref import (
    DOI_TITLE_SIMILARITY_THRESHOLD,
    compute_title_similarity,
    normalize_title_for_matching,
    search_crossref,
    verify_and_enrich_doi,
)
from src.tools.elsevier_scopus import search_scopus
from src.tools.openalex import search_openalex
from src.tools.semantic_scholar import (
    SemanticScholarSearchError,
    build_article_bibtex,
    normalize_doi,
    rewrite_bibtex_key,
    search_semantic_scholar,
)


def _normalize_title_key(title: str) -> str:
    """Lowercase alphanumeric title fingerprint for deduplication."""
    return normalize_title_for_matching(title)


def merge_external_doi_if_verified(
    base: PaperRecord,
    external_doi: Optional[str],
    external_title: str,
    *,
    min_similarity: float = DOI_TITLE_SIMILARITY_THRESHOLD,
) -> PaperRecord:
    """Attach an external DOI onto `base` ONLY when title similarity >= `min_similarity` (0.85).

    Strictly preserves `base.title` and `base.venue` so metadata from two unrelated papers
    is never hybridized.
    """
    norm_ext_doi = normalize_doi(external_doi)
    if not norm_ext_doi or base.doi:
        return base
    if compute_title_similarity(base.title, external_title) < min_similarity:
        return base

    updated_bib = base.bibtex
    if updated_bib and "doi" not in updated_bib.lower():
        closing_idx = updated_bib.rfind("}")
        if closing_idx != -1:
            prefix = updated_bib[:closing_idx].rstrip()
            if not prefix.endswith(","):
                prefix += ","
            updated_bib = f"{prefix}\n  doi = {{{norm_ext_doi}}}\n}}"
    elif not updated_bib:
        updated_bib = build_article_bibtex(
            bibtex_key=base.bibtex_key or "refndpaper",
            title=base.title,
            authors=base.authors,
            year=base.year,
            venue=base.venue,
            doi=norm_ext_doi,
            url=base.url,
        )

    return base.model_copy(
        update={
            "doi": norm_ext_doi,
            "bibtex": updated_bib,
        }
    )


def deduplicate_papers(papers: Iterable[PaperRecord]) -> list[PaperRecord]:
    """Deduplicate papers by normalized DOI first, then verified title similarity (`>= 0.85`).

    Always prefers peer-reviewed journal records (`is_preprint=False`) over preprints
    (`is_preprint=True`), guarantees collision-free `bibtex_key` values, and NEVER merges
    a DOI, title, or venue across records whose title similarity is `< 0.85`.
    """
    ordered = sorted(list(papers), key=lambda p: (1 if p.is_preprint else 0))

    seen_dois: dict[str, int] = {}
    seen_titles: dict[str, int] = {}
    used_bibtex_keys: set[str] = set()
    unique_papers: list[PaperRecord] = []

    for paper in ordered:
        norm_doi = normalize_doi(paper.doi)
        title_key = _normalize_title_key(paper.title)
        if not title_key:
            continue

        dup_idx: Optional[int] = None
        if norm_doi and norm_doi.lower() in seen_dois:
            dup_idx = seen_dois[norm_doi.lower()]
        elif title_key in seen_titles:
            dup_idx = seen_titles[title_key]
        else:
            # Check near-identical title duplicates (>= 0.85) only when at least one record lacks a DOI
            for idx, existing_candidate in enumerate(unique_papers):
                if existing_candidate.doi and norm_doi:
                    continue
                if (
                    compute_title_similarity(existing_candidate.title, paper.title)
                    >= DOI_TITLE_SIMILARITY_THRESHOLD
                ):
                    dup_idx = idx
                    break

        if dup_idx is not None:
            existing = unique_papers[dup_idx]
            sim = compute_title_similarity(existing.title, paper.title)
            if sim >= DOI_TITLE_SIMILARITY_THRESHOLD:
                updated_existing = existing
                if not updated_existing.doi and norm_doi:
                    updated_existing = merge_external_doi_if_verified(
                        updated_existing,
                        norm_doi,
                        paper.title,
                        min_similarity=DOI_TITLE_SIMILARITY_THRESHOLD,
                    )
                    if updated_existing.doi:
                        seen_dois[updated_existing.doi.lower()] = dup_idx
                if not updated_existing.oa_pdf_url and paper.oa_pdf_url:
                    updated_existing = updated_existing.model_copy(
                        update={"oa_pdf_url": paper.oa_pdf_url}
                    )
                unique_papers[dup_idx] = updated_existing
            continue

        cur_idx = len(unique_papers)
        if norm_doi:
            seen_dois[norm_doi.lower()] = cur_idx
        seen_titles[title_key] = cur_idx

        base_key = paper.bibtex_key or "refndpaper"
        final_key = base_key
        suffix_idx = 0
        while final_key in used_bibtex_keys:
            suffix_idx += 1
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


def _blend_with_preprint_cap(
    primary_papers: list[PaperRecord],
    arxiv_papers: list[PaperRecord],
    limit: Optional[int] = None,
) -> list[PaperRecord]:
    """Blend arXiv preprints alongside journal papers, capping preprints at <= 25% of total."""
    combined = deduplicate_papers(list(primary_papers) + list(arxiv_papers))
    journal_docs = [p for p in combined if not p.is_preprint]
    preprints = [p for p in combined if p.is_preprint]

    if journal_docs and preprints:
        target_total = min(limit, len(combined)) if limit else len(combined)
        max_preprints = max(1, target_total // 4) if target_total >= 4 else 1
        preprints = preprints[:max_preprints]
        result = journal_docs + preprints
    else:
        result = combined

    return result[:limit] if limit else result


def verify_papers_dois(
    papers: Iterable[PaperRecord],
    *,
    max_workers: int = 4,
) -> list[PaperRecord]:
    """Run bounded concurrent DOI verification (`verify_and_enrich_doi`) across selected papers."""
    paper_list = list(papers)
    if not paper_list:
        return []
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(paper_list)))) as pool:
        return list(pool.map(verify_and_enrich_doi, paper_list))


def compute_source_stats(
    papers: Iterable[PaperRecord],
    seed_refs: Iterable[Any] = (),
) -> dict[str, int]:
    """Compute counts by `source_api`, `seed_pdf`, and `doi_verified`."""
    paper_list = list(papers)
    stats = {
        "semantic_scholar": 0,
        "openalex": 0,
        "crossref": 0,
        "scopus": 0,
        "arxiv": 0,
        "seed_pdf": len(list(seed_refs)),
        "doi_verified": 0,
        "total_api_papers": len(paper_list),
    }
    for p in paper_list:
        if p.source_api in stats:
            stats[p.source_api] += 1
        if p.doi_verified:
            stats["doi_verified"] += 1
    return stats


def search_literature(
    query: str,
    limit: int = 10,
    *,
    include_arxiv: bool = False,
    verify_dois: bool = False,
) -> list[PaperRecord]:
    """3-Tier Primary Cascade (Semantic Scholar -> OpenAlex -> Crossref) + arXiv Preprint Booster."""
    primary: list[PaperRecord] = []
    try:
        primary = search_semantic_scholar(query=query, limit=limit, max_attempts=2)
    except SemanticScholarSearchError:
        print("Semantic Scholar failed after 2 attempts — switching to OpenAlex (Tier 2)...")
        try:
            primary = search_openalex(query=query, limit=limit, per_page=max(15, limit))
        except Exception:
            primary = []

        if not primary:
            print("OpenAlex failed — switching to Crossref Polite Pool (Tier 3)...")
            primary = search_crossref(query=query, limit=max(15, limit))

    arxiv_hits: list[PaperRecord] = []
    if include_arxiv:
        try:
            min_yr = datetime.now().year - 3
            arxiv_hits = search_arxiv(query=query, limit=min(5, limit), min_year=min_yr)
        except Exception:
            arxiv_hits = []

    blended = _blend_with_preprint_cap(primary, arxiv_hits, limit=limit)
    if verify_dois and blended:
        blended = verify_papers_dois(blended)
    return blended


def search_literature_batch(
    queries: Iterable[str],
    limit_per_query: int = 10,
    *,
    include_arxiv: bool = True,
    include_scopus: bool = True,
    verify_dois: bool = True,
) -> list[PaperRecord]:
    """Execute multiple queries across S2/OpenAlex/Crossref + Scopus (if key set) + arXiv booster."""
    query_list = [q.strip() for q in queries if q and q.strip()]
    primary_collected: list[PaperRecord] = []
    for q in query_list:
        primary_collected.extend(
            search_literature(
                query=q,
                limit=limit_per_query,
                include_arxiv=False,
                verify_dois=False,
            )
        )

    if include_scopus and query_list and get_elsevier_api_key():
        for q in query_list[:2]:
            try:
                primary_collected.extend(search_scopus(query=q, limit=5))
            except Exception:
                continue

    arxiv_collected: list[PaperRecord] = []
    if include_arxiv and query_list:
        min_yr = datetime.now().year - 3
        for q in query_list[:2]:
            try:
                arxiv_collected.extend(
                    search_arxiv(query=q, limit=5, min_year=min_yr)
                )
            except Exception:
                continue

    blended = _blend_with_preprint_cap(primary_collected, arxiv_collected)
    if verify_dois and blended:
        blended = verify_papers_dois(blended)
    return blended
