"""Optional live smoke test script for Crossref Polite Pool & arXiv Atom API (zero API keys)."""

from __future__ import annotations

from src.tools.arxiv_client import search_arxiv
from src.tools.crossref import search_crossref, verify_and_enrich_doi
from src.tools.elsevier_scopus import search_scopus


def main() -> None:
    query = "equity crowdfunding MSME signaling"
    print(f"=== Testing Live Crossref Polite Pool: '{query}' ===")
    cr_papers = search_crossref(query=query, limit=3)
    for i, p in enumerate(cr_papers, 1):
        enriched = verify_and_enrich_doi(p)
        print(
            f"[{i}] {enriched.title[:80]} ({enriched.year}) | DOI={enriched.doi} "
            f"| doi_verified={enriched.doi_verified} | abs_len={len(enriched.abstract)}"
        )

    print(f"\n=== Testing Live arXiv Atom API: '{query}' ===")
    ax_papers = search_arxiv(query=query, limit=3, min_year=2023)
    for i, p in enumerate(ax_papers, 1):
        print(
            f"[{i}] {p.title[:80]} ({p.year}) | {p.venue} | key={p.bibtex_key}"
        )

    print(f"\n=== Testing Live Elsevier Scopus + DOI Abstract Enrichment: '{query}' ===")
    sc_papers = search_scopus(query=query, limit=3)
    for i, p in enumerate(sc_papers, 1):
        print(
            f"[{i}] {p.title[:80]} ({p.year}) | cites={p.citation_count} | abs_len={len(p.abstract)}"
        )


if __name__ == "__main__":
    main()
