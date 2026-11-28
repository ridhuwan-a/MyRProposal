"""Test script for the unified literature router and 2-strike Semantic Scholar -> OpenAlex fallback."""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from unittest.mock import patch

import httpx

from src.tools.literature_search import search_literature


def print_paper_preview(idx: int, paper) -> None:
    authors_preview = ", ".join(paper.authors[:3]) + (
        " et al." if len(paper.authors) > 3 else ""
    )
    abstract_preview = (
        paper.abstract[:180] + "..." if len(paper.abstract) > 180 else paper.abstract
    )
    print(f"\n  [{idx}] {paper.title} ({paper.year or 'n.d.'})")
    print(f"      source_api : {paper.source_api} | paper_id: {paper.paper_id}")
    print(f"      authors    : {authors_preview or 'Unknown'}")
    print(f"      venue      : {paper.venue or 'N/A'} | citations: {paper.citation_count}")
    print(f"      doi / url  : {paper.doi or 'N/A'} | {paper.url or 'N/A'}")
    print(f"      bibtex_key : {paper.bibtex_key}")
    print(f"      abstract   : {abstract_preview}")
    print("      bibtex     :")
    for line in paper.bibtex.splitlines():
        print(f"        {line}")


def run_live_unified_search() -> None:
    print("=" * 76)
    print("TEST 1: LIVE UNIFIED LITERATURE SEARCH")
    print("=" * 76)
    query = "entrepreneurial finance equity crowdfunding"
    papers = search_literature(query=query, limit=3)

    assert len(papers) > 0, "Expected at least 1 paper from live unified search."
    print(f"\nReturned {len(papers)} unified PaperRecord(s):")
    for idx, paper in enumerate(papers, start=1):
        assert paper.abstract.strip(), "Paper abstract must be non-empty."
        assert paper.bibtex_key.strip(), "Paper bibtex_key must be non-empty."
        assert paper.bibtex.strip().startswith("@"), "Paper bibtex must be a valid BibTeX entry."
        print_paper_preview(idx, paper)

    print("\n[PASS] Test 1 succeeded.")


def run_simulated_fallback_test() -> None:
    print("\n" + "=" * 76)
    print("TEST 2: SIMULATED SEMANTIC SCHOLAR 2-STRIKE FAILURE -> OPENALEX FALLBACK")
    print("=" * 76)

    call_counter = {"s2_calls": 0}
    real_client_cls = httpx.Client

    # Intercept only Semantic Scholar requests (Attempt 1 -> HTTP 429, Attempt 2 -> ReadTimeout)
    # while letting OpenAlex requests execute normally against the live OpenAlex API.
    class SelectiveMockClient:
        def __init__(self, *args, **kwargs):
            self._real_client = real_client_cls(*args, **kwargs)

        def __enter__(self):
            self._real_client.__enter__()
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return self._real_client.__exit__(exc_type, exc_val, exc_tb)

        def get(self, url: str, *args, **kwargs):
            if "semanticscholar.org" in url:
                call_counter["s2_calls"] += 1
                if call_counter["s2_calls"] == 1:
                    request = httpx.Request("GET", url)
                    return httpx.Response(
                        status_code=429, request=request, text="Simulated HTTP 429"
                    )
                raise httpx.ReadTimeout("Simulated Semantic Scholar timeout on attempt 2")
            return self._real_client.get(url, *args, **kwargs)

    buf = io.StringIO()
    with (
        patch("httpx.Client", SelectiveMockClient),
        patch("src.tools.semantic_scholar.time.sleep", return_value=None),
        redirect_stdout(buf),
    ):
        papers = search_literature(query="venture capital startup innovation", limit=3)

    captured_log = buf.getvalue()
    print(captured_log.rstrip())

    # Verify exact 2-strike behavior and fallback log
    assert call_counter["s2_calls"] == 2, (
        f"Expected exactly 2 Semantic Scholar attempts, got {call_counter['s2_calls']}"
    )
    assert "Semantic Scholar failed after 2 attempts — switching to OpenAlex..." in captured_log, (
        "Expected fallback log message was not printed."
    )
    assert len(papers) > 0, "Expected OpenAlex fallback to return papers."

    print(f"\nVerified Semantic Scholar attempts: {call_counter['s2_calls']} (capped at 2)")
    print(f"OpenAlex fallback returned {len(papers)} PaperRecord(s):")

    for idx, paper in enumerate(papers, start=1):
        assert paper.source_api == "openalex", f"Expected source_api='openalex', got {paper.source_api}"
        assert len(paper.abstract.split()) >= 10, "Expected reconstructed plain-text abstract."
        assert paper.bibtex.startswith(f"@article{{{paper.bibtex_key},"), (
            f"Expected valid @article BibTeX header matching {paper.bibtex_key}"
        )
        assert "author = {" in paper.bibtex and "title = {{" in paper.bibtex and "year = {" in paper.bibtex
        print_paper_preview(idx, paper)

    print("\n[PASS] Test 2 succeeded: 2-strike fallback, abstract reconstruction, and BibTeX verified.")


def main() -> int:
    run_live_unified_search()
    run_simulated_fallback_test()
    print("\nALL LITERATURE FALLBACK TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
