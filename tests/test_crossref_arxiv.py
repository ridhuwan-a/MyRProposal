"""Offline mocked tests for Crossref Tier-3 cascade, DOI verifier, and arXiv preprint booster."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from src.state import PaperRecord
from src.tools.arxiv_client import parse_arxiv_atom_feed, search_arxiv
from src.tools.crossref import clean_jats_abstract, search_crossref, verify_and_enrich_doi
from src.tools.elsevier_scopus import search_scopus
from src.tools.literature_search import (
    compute_source_stats,
    deduplicate_papers,
    search_literature,
)
from src.tools.openalex import OpenAlexSearchError

SAMPLE_ARXIV_ATOM_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2504.12345v1</id>
    <updated>2025-04-20T00:00:00Z</updated>
    <published>2025-04-18T00:00:00Z</published>
    <title>Programmable Risk-Sharing in
      ASEAN Equity Crowdfunding</title>
    <summary>We examine smart escrow contracts across 500 ASEAN MSME equity crowdfunding campaigns and find significant hazard reductions.</summary>
    <author><name>Amina Ibrahim</name></author>
    <author><name>Elena Rostova</name></author>
    <arxiv:doi>10.1016/j.jbusvent.2025.106999</arxiv:doi>
    <arxiv:primary_category term="q-fin.GN" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2505.54321v1</id>
    <published>2025-05-01T00:00:00Z</published>
    <title>Decentralized Credit Scoring for Rural MSMEs</title>
    <summary>A novel graph neural network credit scoring architecture designed for unbanked rural micro-enterprises in Southeast Asia.</summary>
    <author><name>Hafiz Rahman</name></author>
    <arxiv:primary_category term="cs.LG" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
</feed>
"""


def test_crossref_jats_abstract_cleaning_and_tier3_cascade(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Verify JATS XML abstract cleaner
    raw_jats = "<jats:sec><jats:title>Purpose</jats:title><jats:p>We study &amp; evaluate <b>hybrid</b> crowdfunding.</jats:p></jats:sec>"
    assert clean_jats_abstract(raw_jats) == "Purpose We study & evaluate hybrid crowdfunding."

    # 2. Simulate Tier 1 (S2) 2-strike failure + Tier 2 (OpenAlex) failure -> Tier 3 (Crossref) recovery
    class _FakeS2Client:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeS2Client":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str, params: Any = None) -> httpx.Response:
            return httpx.Response(
                429,
                request=httpx.Request("GET", url),
                json={"error": "rate limited"},
            )

    monkeypatch.setattr("src.tools.semantic_scholar.httpx.Client", _FakeS2Client)
    monkeypatch.setattr("src.tools.semantic_scholar.time.sleep", lambda *_: None)

    def _failing_openalex(*args: Any, **kwargs: Any) -> list[PaperRecord]:
        raise OpenAlexSearchError("Simulated OpenAlex 503 outage")

    monkeypatch.setattr("src.tools.literature_search.search_openalex", _failing_openalex)

    class _FakeCrossrefClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeCrossrefClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str, params: Any = None) -> httpx.Response:
            if "api.crossref.org" in url:
                return httpx.Response(
                    200,
                    request=httpx.Request("GET", url),
                    json={
                        "message": {
                            "items": [
                                {
                                    "DOI": "10.1016/j.jbusvent.2024.106001",
                                    "title": ["Blended Crowdfunding Governance in Emerging Markets"],
                                    "abstract": "<jats:p>This empirical paper investigates blended equity crowdfunding governance across 420 MSMEs with significant survival gains.</jats:p>",
                                    "author": [{"given": "Elena", "family": "Rostova"}],
                                    "published-print": {"date-parts": [[2024, 3]]},
                                    "container-title": ["Journal of Business Venturing"],
                                    "is-referenced-by-count": 42,
                                },
                                {
                                    "DOI": "10.1000/too-short",
                                    "title": ["Short Abstract Paper"],
                                    "abstract": "<jats:p>Too short.</jats:p>",
                                },
                            ]
                        }
                    },
                )
            return httpx.Response(404, request=httpx.Request("GET", url))

    monkeypatch.setattr("src.tools.crossref.httpx.Client", _FakeCrossrefClient)

    results = search_literature(
        "blended crowdfunding governance",
        limit=10,
        include_arxiv=False,
        verify_dois=False,
    )
    out = capsys.readouterr().out
    assert "switching to OpenAlex (Tier 2)" in out
    assert "switching to Crossref Polite Pool (Tier 3)" in out
    assert len(results) == 1
    assert results[0].source_api == "crossref"
    assert results[0].doi == "10.1016/j.jbusvent.2024.106001"
    assert results[0].doi_verified is True
    assert "<jats:" not in results[0].abstract
    assert "empirical paper investigates" in results[0].abstract


def test_verify_and_enrich_doi_upgrades_bibtex_and_falls_back_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = PaperRecord(
        paper_id="W123",
        source_api="openalex",
        title="Signaling in Equity Crowdfunding",
        abstract="Long enough abstract for testing DOI content negotiation verification.",
        year=2024,
        authors=["Elena Rostova"],
        doi="https://doi.org/10.1016/j.jbusvent.2024.106001",
        bibtex_key="rostova2024signaling",
        bibtex="@article{rostova2024signaling,\n  title={Signaling in Equity Crowdfunding}\n}",
    )

    class _SuccessDoiClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_SuccessDoiClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str) -> httpx.Response:
            return httpx.Response(
                200,
                request=httpx.Request("GET", url),
                text="@article{PublisherOriginalKey_2024,\n  author={Rostova, Elena},\n  journal={Journal of Business Venturing},\n  year={2024}\n}",
            )

    monkeypatch.setattr("src.tools.crossref.httpx.Client", _SuccessDoiClient)
    verified = verify_and_enrich_doi(paper)
    assert verified.doi_verified is True
    assert verified.bibtex_key == "rostova2024signaling"
    assert verified.bibtex.startswith("@article{rostova2024signaling,")
    assert "Journal of Business Venturing" in verified.bibtex

    # Graceful fallback on timeout / error
    class _TimeoutDoiClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_TimeoutDoiClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str) -> httpx.Response:
            raise httpx.ReadTimeout("Simulated 5s timeout")

    monkeypatch.setattr("src.tools.crossref.httpx.Client", _TimeoutDoiClient)
    fallback = verify_and_enrich_doi(paper)
    assert fallback.doi_verified is False
    assert fallback.bibtex == paper.bibtex


def test_arxiv_atom_parsing_and_journal_dedup_preference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parsed = parse_arxiv_atom_feed(SAMPLE_ARXIV_ATOM_XML, min_year=2023)
    assert len(parsed) == 2
    assert parsed[0].source_api == "arxiv"
    assert parsed[0].is_preprint is True
    assert parsed[0].venue == "arXiv preprint (q-fin.GN)"
    assert "archivePrefix = {arXiv}" in parsed[0].bibtex
    assert "eprint = {2504.12345}" in parsed[0].bibtex

    # Deduplication MUST prefer the peer-reviewed journal record over the identical arXiv preprint!
    journal_version = PaperRecord(
        paper_id="S2_999",
        source_api="semantic_scholar",
        title="Programmable Risk-Sharing in ASEAN Equity Crowdfunding",
        abstract="Published journal version of smart escrow contracts across 500 ASEAN MSMEs.",
        year=2025,
        authors=["Amina Ibrahim", "Elena Rostova"],
        citation_count=18,
        doi="10.1016/j.jbusvent.2025.106999",
        venue="Journal of Business Venturing",
        bibtex_key="ibrahim2025programmable",
        bibtex="@article{ibrahim2025programmable,\n  title={Programmable Risk-Sharing}\n}",
        doi_verified=True,
        is_preprint=False,
    )

    deduped = deduplicate_papers([parsed[0], parsed[1], journal_version])
    assert len(deduped) == 2
    by_title = {p.title: p for p in deduped}
    assert by_title["Programmable Risk-Sharing in ASEAN Equity Crowdfunding"].source_api == "semantic_scholar"
    assert by_title["Programmable Risk-Sharing in ASEAN Equity Crowdfunding"].is_preprint is False
    assert by_title["Decentralized Credit Scoring for Rural MSMEs"].source_api == "arxiv"

    stats = compute_source_stats(deduped, seed_refs=[{"file_name": "policy.pdf"}])
    assert stats["semantic_scholar"] == 1
    assert stats["arxiv"] == 1
    assert stats["seed_pdf"] == 1
    assert stats["doi_verified"] == 1


def test_elsevier_scopus_standard_search_with_crossref_abstract_enrichment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Without ELSEVIER_API_KEY -> returns [] cleanly
    monkeypatch.delenv("ELSEVIER_API_KEY", raising=False)
    assert search_scopus("equity crowdfunding") == []

    # 2. With ELSEVIER_API_KEY -> fetches Scopus STANDARD entries & enriches abstract by DOI
    monkeypatch.setenv("ELSEVIER_API_KEY", "fake-elsevier-key")

    class _FakeScopusAndDoiClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeScopusAndDoiClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str, params: Any = None) -> httpx.Response:
            if "api.elsevier.com" in url:
                return httpx.Response(
                    200,
                    request=httpx.Request("GET", url),
                    json={
                        "search-results": {
                            "entry": [
                                {
                                    "dc:identifier": "SCOPUS_ID:85199999999",
                                    "dc:title": "Equity Crowdfunding Signaling in Emerging Markets",
                                    "dc:creator": "Rostova E.",
                                    "prism:publicationName": "Journal of Business Venturing",
                                    "prism:coverDate": "2024-06-01",
                                    "prism:doi": "10.1016/j.jbusvent.2024.106001",
                                    "citedby-count": "38",
                                }
                            ]
                        }
                    },
                )
            if "api.crossref.org/works/" in url:
                return httpx.Response(
                    200,
                    request=httpx.Request("GET", url),
                    json={
                        "message": {
                            "abstract": "<jats:p>This Scopus-indexed empirical study investigates equity crowdfunding signaling across 450 MSMEs.</jats:p>"
                        }
                    },
                )
            return httpx.Response(404, request=httpx.Request("GET", url))

    monkeypatch.setattr("src.tools.elsevier_scopus.httpx.Client", _FakeScopusAndDoiClient)

    papers = search_scopus("equity crowdfunding", limit=5)
    assert len(papers) == 1
    assert papers[0].source_api == "scopus"
    assert papers[0].citation_count == 38
    assert papers[0].doi == "10.1016/j.jbusvent.2024.106001"
    assert papers[0].doi_verified is True
    assert "Scopus-indexed empirical study" in papers[0].abstract
    assert "journal = {Journal of Business Venturing}" in papers[0].bibtex

