"""Offline unit & integration tests for HITL Full-Text PDF Enrichment (`hitl_upload_fulltexts`)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pymupdf as fitz
import pytest

import main as cli_main
from src.agents.lit_reviewer import (
    DraftedGap,
    LiteratureDraftOutput,
    SearchQueryPlan,
    extract_cite_keys,
)
from src.graph import Command, open_phase1_graph
from src.state import (
    EvaluationCriterion,
    GrantAnalystOutput,
    GrantRubric,
    PaperRecord,
    ProjectIdea,
)
from src.tools.arxiv_client import parse_arxiv_atom_feed
from src.tools.fulltext_extractor import (
    FullTextEvidenceLLMOutput,
    UploadedPaperMetadataLLM,
    extract_evidence_card,
    match_uploaded_pdfs_to_papers,
    sample_fulltext_sections,
    try_fetch_oa_pdfs,
)
from src.tools.openalex import _parse_openalex_work
from src.tools.semantic_scholar import _parse_s2_paper


def _make_scholarly_pdf(path: Path, pages: list[str]) -> Path:
    """Create a multi-page synthetic scholarly PDF via PyMuPDF and close its handle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    try:
        for txt in pages:
            page = doc.new_page()
            page.insert_textbox(fitz.Rect(50, 50, 545, 790), txt, fontsize=10.5)
        doc.save(path)
    finally:
        doc.close()
    return path


def _parse_bib_keys(bib_text: str) -> set[str]:
    return set(
        re.findall(r"^\s*@[A-Za-z]+\s*\{\s*([^,\s]+)\s*,", bib_text, flags=re.MULTILINE)
    )


class FullTextOfflineMockLLM:
    """Mock LLM supporting Agent 1, Agent 2A/2B, and FullTextEvidenceLLMOutput / UploadedPaperMetadataLLM."""

    def __init__(self) -> None:
        self.counts = {
            "grant_analyst": 0,
            "query_plan": 0,
            "evidence_card": 0,
            "upload_meta": 0,
            "lit_synthesis": 0,
        }
        self.last_synthesis_prompt = ""

    def with_structured_output(self, schema: Any) -> Any:
        parent = self

        class _Invoker:
            def invoke(self, messages: list[Any]) -> Any:
                prompt_text = "\n".join(getattr(m, "content", str(m)) for m in messages)

                if schema is GrantAnalystOutput:
                    parent.counts["grant_analyst"] += 1
                    rubric = GrantRubric(
                        grant_title="Fundamental Research Grant Scheme (FRGS)",
                        funding_agency="Ministry of Higher Education Malaysia",
                        budget_ceiling="RM250,000",
                        project_duration="24 months",
                        thematic_priorities=["Digital Finance", "SME Resilience"],
                        evaluation_criteria=[
                            EvaluationCriterion(
                                name="Novelty & Gap",
                                weight="40%",
                                description="Addresses concrete methodological & theoretical gaps.",
                            )
                        ],
                        key_keywords=["crowdfunding", "signaling", "msme"],
                        summary="Supports rigorous fundamental academic inquiry.",
                    )
                    ideas = [
                        ProjectIdea(
                            idea_id=f"IDEA-{i}",
                            title=f"Signaling & Governance in ASEAN Crowdfunding #{i}",
                            target_theme="Digital Finance",
                            core_concept="Combines signaling theory with smart escrow governance for MSMEs.",
                            rubric_alignment="Fits FRGS fundamental theory & policy priorities.",
                            preliminary_keywords=["crowdfunding", "signaling", "msme"],
                        )
                        for i in range(1, 4)
                    ]
                    return GrantAnalystOutput(grant_rubric=rubric, proposed_ideas=ideas)

                if schema is SearchQueryPlan:
                    parent.counts["query_plan"] += 1
                    return SearchQueryPlan(
                        queries=[
                            "equity crowdfunding signaling msme survival",
                            "blended islamic venture finance governance",
                            "smart escrow crowdfunding investor protection",
                        ]
                    )

                if schema is FullTextEvidenceLLMOutput:
                    parent.counts["evidence_card"] += 1
                    return FullTextEvidenceLLMOutput(
                        theoretical_framework_used="Spence Signaling Theory & Institutional Theory",
                        sample_and_context="420 Malaysian & Indonesian ECF offerings (2019-2024)",
                        methodology_and_instruments="2SLS panel instrumental-variables regression and Cox hazard model",
                        key_empirical_findings="Lead-investor co-investment reduces campaign failure by 28.4% (p < 0.01).",
                        author_stated_limitations_and_future_gaps=[
                            "Cross-platform post-campaign governance mechanisms remain unmeasured.",
                            "Future research should examine Shariah-compliant risk-sharing contracts.",
                        ],
                    )

                if schema is UploadedPaperMetadataLLM:
                    parent.counts["upload_meta"] += 1
                    return UploadedPaperMetadataLLM(
                        title="Smart Mudarabah Escrow Protocols for Micro-Enterprises",
                        authors=["Amina Hassan", "Farid Zulkifli"],
                        year=2025,
                        venue="Pacific-Basin Finance Journal",
                        doi="10.1016/j.pacfin.2025.102345",
                        abstract="Introduces milestone-based Mudarabah escrow contracts reducing moral hazard across 180 micro-enterprises.",
                    )

                if schema is LiteratureDraftOutput:
                    parent.counts["lit_synthesis"] += 1
                    parent.last_synthesis_prompt = prompt_text
                    # Cite extra uploaded paper if its bibtex_key is in ALLOWED_BIBTEX_KEYS!
                    has_hassan = "hassan2025smart" in prompt_text
                    extra_cite = ", hassan2025smart" if has_hassan else ""
                    extra_keys = ["hassan2025smart"] if has_hassan else []
                    return LiteratureDraftOutput(
                        state_of_the_art_markdown=(
                            "### Signaling & Post-Offering Governance\n"
                            f"Empirical full-text evidence confirms lead-investor signaling effects "
                            f"\\cite{{doe2023signaling, razak2024blended{extra_cite}, unverified9999ghost}}."
                        ),
                        key_themes=[
                            "Signaling under information asymmetry",
                            "Post-campaign governance & moral hazard",
                            "Shariah-compliant risk-sharing escrow",
                        ],
                        identified_gaps=[
                            DraftedGap(
                                gap_id="GAP-1",
                                title="Unmeasured Post-Campaign Smart Escrow Governance",
                                description=(
                                    f"Prior studies leave post-campaign governance unmeasured "
                                    f"\\cite{{doe2023signaling{extra_cite}}}."
                                ),
                                supporting_bibtex_keys=["doe2023signaling"] + extra_keys,
                                alignment_with_grant="Directly addresses FRGS Digital Finance priority.",
                                novelty_rationale="Integrates full-text limitation insights into a unified model.",
                                feasibility_notes="24-month panel + field experiment.",
                            ),
                            DraftedGap(
                                gap_id="GAP-2",
                                title="Longitudinal MSME Hazard Dynamics",
                                description="Short observation windows limit survival inference \\cite{razak2024blended}.",
                                supporting_bibtex_keys=["razak2024blended"],
                                alignment_with_grant="Supports SME resilience KPIs.",
                                novelty_rationale="Multi-year survival tracking.",
                                feasibility_notes="SSM corporate registry linkage.",
                            ),
                            DraftedGap(
                                gap_id="GAP-3",
                                title="Cross-Jurisdiction Regulatory Sandbox Spillovers",
                                description="Single-country samples restrict external validity \\cite{doe2023signaling, razak2024blended}.",
                                supporting_bibtex_keys=["doe2023signaling", "razak2024blended"],
                                alignment_with_grant="Regional ASEAN policy impact.",
                                novelty_rationale="Comparative sandbox design.",
                                feasibility_notes="Public regulator disclosures.",
                            ),
                        ],
                        recommended_focus=f"Prioritize GAP-1 \\cite{{doe2023signaling{extra_cite}}}.",
                    )

                raise AssertionError(f"Unexpected schema requested: {schema}")

        return _Invoker()


def _sample_shortlist_papers() -> list[PaperRecord]:
    return [
        PaperRecord(
            paper_id="S2-101",
            source_api="semantic_scholar",
            title="Signaling Dynamics in Equity Crowdfunding Markets",
            abstract="Examines investor signaling across 420 equity crowdfunding campaigns.",
            year=2023,
            authors=["Jane Doe", "ikram Malik"],
            citation_count=48,
            doi="10.1016/j.jbusvent.2023.106001",
            url="https://doi.org/10.1016/j.jbusvent.2023.106001",
            venue="Journal of Business Venturing",
            bibtex_key="doe2023signaling",
            bibtex=(
                "@article{doe2023signaling,\n"
                "  author = {Jane Doe and Ikram Malik},\n"
                "  title = {{Signaling Dynamics in Equity Crowdfunding Markets}},\n"
                "  journal = {Journal of Business Venturing},\n"
                "  year = {2023},\n"
                "  doi = {10.1016/j.jbusvent.2023.106001}\n"
                "}"
            ),
            oa_pdf_url="https://example.org/oa/doe2023signaling.pdf",
        ),
        PaperRecord(
            paper_id="W-202",
            source_api="openalex",
            title="Blended Islamic Venture Finance for ASEAN Micro Enterprises",
            abstract="Evaluates Mudarabah-based blended finance adoption among ASEAN MSMEs.",
            year=2024,
            authors=["Ahmad Razak"],
            citation_count=19,
            doi="10.1108/imefm-02-2024-0099",
            url="https://doi.org/10.1108/imefm-02-2024-0099",
            venue="International Journal of Islamic Finance",
            bibtex_key="razak2024blended",
            bibtex=(
                "@article{razak2024blended,\n"
                "  author = {Ahmad Razak},\n"
                "  title = {{Blended Islamic Venture Finance for ASEAN Micro Enterprises}},\n"
                "  journal = {International Journal of Islamic Finance},\n"
                "  year = {2024},\n"
                "  doi = {10.1108/imefm-02-2024-0099}\n"
                "}"
            ),
            oa_pdf_url=None,
        ),
    ]


def test_oa_pdf_url_capture_across_s2_openalex_arxiv_and_safe_fetch(tmp_path: Path) -> None:
    # 1. Semantic Scholar openAccessPdf extraction
    s2_rec = _parse_s2_paper(
        {
            "paperId": "s2p1",
            "title": "Algorithmic Credit Scoring for Rural MSMEs",
            "abstract": "Detailed empirical study of machine learning credit scoring for rural micro-firms.",
            "year": 2024,
            "authors": [{"name": "Lin Wei"}],
            "citationCount": 14,
            "externalIds": {"DOI": "10.1000/s2.oa.1"},
            "openAccessPdf": {"url": "https://arxiv.org/pdf/2401.99999.pdf", "status": "GREEN"},
        }
    )
    assert s2_rec is not None
    assert s2_rec.oa_pdf_url == "https://arxiv.org/pdf/2401.99999.pdf"

    # 2. OpenAlex best_oa_location.pdf_url extraction
    oa_rec = _parse_openalex_work(
        {
            "id": "https://openalex.org/W999",
            "doi": "https://doi.org/10.1000/oa.best.2",
            "title": "Digital Waqf Governance in Southeast Asia",
            "publication_year": 2024,
            "cited_by_count": 9,
            "authorships": [{"author": {"display_name": "Nurul Huda"}}],
            "primary_location": {"source": {"display_name": "Journal of FinTech"}},
            "best_oa_location": {"pdf_url": "https://repo.univ.edu/waqf2024.pdf"},
            "abstract_inverted_index": {
                "Digital": [0],
                "waqf": [1],
                "governance": [2],
                "improves": [3],
                "transparency.": [4],
            },
        }
    )
    assert oa_rec is not None
    assert oa_rec.oa_pdf_url == "https://repo.univ.edu/waqf2024.pdf"

    # 3. arXiv direct PDF URL derivation
    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>http://arxiv.org/abs/2503.54321v2</id>
        <published>2025-03-15T00:00:00Z</published>
        <title>Smart Crowdfunding Contracts</title>
        <summary>Formal verification of milestone-based crowdfunding escrow contracts for startups.</summary>
        <author><name>Elena Vance</name></author>
        <arxiv:primary_category term="q-fin.GN"/>
      </entry>
    </feed>"""
    arxiv_recs = parse_arxiv_atom_feed(atom_xml)
    assert len(arxiv_recs) == 1
    assert arxiv_recs[0].oa_pdf_url == "https://arxiv.org/pdf/2503.54321.pdf"

    # 4. try_fetch_oa_pdfs: valid PDF succeeds, 403 & HTML paywall gracefully fall back to abstract_only
    real_pdf_bytes = _make_scholarly_pdf(tmp_path / "valid_oa.pdf", ["Sample OA full text content."]).read_bytes()

    class _MockOAClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_MockOAClient":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def stream(self, method: str, url: str) -> Any:
            class _StreamResp:
                def __init__(self, code: int, body: bytes) -> None:
                    self.status_code = code
                    self._body = body
                    self.headers = {"Content-Length": str(len(body))}

                def __enter__(self) -> "_StreamResp":
                    return self

                def __exit__(self, *args: Any) -> bool:
                    return False

                def iter_bytes(self, chunk_size: int = 65536):
                    yield self._body

            if "good.pdf" in url:
                return _StreamResp(200, real_pdf_bytes)
            if "paywall.pdf" in url:
                return _StreamResp(200, b"<html><body>403 Institutional Login Required</body></html>")
            return _StreamResp(403, b"Forbidden")

    shortlist = [
        {"bibtex_key": "wei2024algo", "title": "Good OA", "oa_pdf_url": "https://ok.org/good.pdf", "fulltext_status": "abstract_only"},
        {"bibtex_key": "huda2024waqf", "title": "HTML Paywall", "oa_pdf_url": "https://bad.org/paywall.pdf", "fulltext_status": "abstract_only"},
        {"bibtex_key": "vance2025smart", "title": "403 Blocked", "oa_pdf_url": "https://bad.org/forbidden.pdf", "fulltext_status": "abstract_only"},
    ]
    proj_dir = tmp_path / "workspace" / "oa_proj"
    with patch("src.tools.fulltext_extractor.httpx.Client", _MockOAClient):
        updated = try_fetch_oa_pdfs(shortlist, proj_dir, max_downloads=4)

    assert updated[0]["fulltext_status"] == "oa_fetched"
    assert (proj_dir / "fulltext_pdfs" / "wei2024algo.pdf").exists()
    assert updated[1]["fulltext_status"] == "abstract_only"
    assert updated[2]["fulltext_status"] == "abstract_only"


def test_match_uploaded_pdfs_and_extract_evidence_card_closes_handles(tmp_path: Path) -> None:
    proj_dir = tmp_path / "workspace" / "match_proj"
    proj_dir.mkdir(parents=True)
    bib_path = proj_dir / "references.bib"
    papers = _sample_shortlist_papers()
    bib_path.write_text("\n\n".join(p.bibtex for p in papers) + "\n", encoding="utf-8")

    shortlisted = [
        {
            "bibtex_key": p.bibtex_key,
            "paper_id": p.paper_id,
            "title": p.title,
            "authors": p.authors,
            "year": p.year,
            "venue": p.venue,
            "doi": p.doi,
            "url": p.url,
            "oa_pdf_url": p.oa_pdf_url,
            "fulltext_status": "abstract_only",
            "local_pdf_path": None,
        }
        for p in papers
    ]

    # PDF 1 matches paper #1 by DOI; PDF 2 matches paper #2 by normalized title; PDF 3 is brand-new!
    pdf_doi_match = _make_scholarly_pdf(
        tmp_path / "uploads" / "library_download_1.pdf",
        [
            "Journal of Business Venturing (2023)\nDOI: 10.1016/j.jbusvent.2023.106001\n"
            "Abstract: Signaling in equity crowdfunding.",
            "Methodology: 2SLS panel model across N=420 campaigns. Limitation: Post-offering escrow unmeasured.",
        ],
    )
    pdf_title_match = _make_scholarly_pdf(
        tmp_path / "uploads" / "asean_islamic_paper.pdf",
        [
            "Blended Islamic Venture Finance for ASEAN Micro Enterprises\nAhmad Razak (2024)\n"
            "Abstract: Evaluates Mudarabah risk-sharing adoption.",
            "Results & Limitations: Sample limited to two countries; future research should test smart contracts.",
        ],
    )
    pdf_brand_new = _make_scholarly_pdf(
        tmp_path / "uploads" / "new_mudarabah_escrow_2025.pdf",
        [
            "Smart Mudarabah Escrow Protocols for Micro-Enterprises\nAmina Hassan, Farid Zulkifli (2025)\n"
            "DOI: 10.1016/j.pacfin.2025.102345\nAbstract: Milestone-based Mudarabah escrow lowers moral hazard.",
            "Discussion & Limitations: Field experiment limited to 180 micro-enterprises over 12 months.",
        ],
    )

    mock_llm = FullTextOfflineMockLLM()
    res = match_uploaded_pdfs_to_papers(
        [pdf_doi_match, pdf_title_match, pdf_brand_new],
        shortlisted,
        workspace_dir=proj_dir,
        references_bib_path=bib_path,
        existing_papers=papers,
        llm=mock_llm,
    )

    assert set(res["matched_keys"]) == {"doe2023signaling", "razak2024blended"}
    assert res["added_keys"] == ["hassan2025smart"]
    assert len(res["shortlisted_papers"]) == 3
    assert all(p["fulltext_status"] == "user_uploaded" for p in res["shortlisted_papers"])

    # Brand-new PDF must be appended automatically to references.bib!
    updated_bib_keys = _parse_bib_keys(bib_path.read_text(encoding="utf-8"))
    assert updated_bib_keys == {"doe2023signaling", "razak2024blended", "hassan2025smart"}

    # Verify smart section sampling caps huge text at <= 18,000 chars
    huge_text = (
        "Introduction theory signaling. " * 400
        + "\n\nMethodology sample N=500 regression instrument. " * 500
        + "\n\nEmpirical results significant p < 0.01 table 2. " * 500
        + "\n\nLimitations and future research directions. " * 300
        + "\n\nReferences\n" + "Smith (2020) Journal. " * 600
    )
    sampled = sample_fulltext_sections(huge_text)
    assert len(sampled) <= 18_000

    # Verify extract_evidence_card closes fitz.Document cleanly via finally: block
    close_counter = {"closed": 0}
    orig_open = fitz.open

    def _tracked_open(*args: Any, **kwargs: Any) -> Any:
        doc = orig_open(*args, **kwargs)
        orig_close = doc.close

        def _counting_close() -> None:
            close_counter["closed"] += 1
            orig_close()

        doc.close = _counting_close  # type: ignore[method-assign]
        return doc

    with patch("src.tools.pdf_parser.fitz.open", side_effect=_tracked_open):
        card = extract_evidence_card(
            res["shortlisted_papers"][0]["local_pdf_path"],
            res["shortlisted_papers"][0],
            llm=mock_llm,
        )

    assert close_counter["closed"] == 1
    assert card["bibtex_key"] == "doe2023signaling"
    assert "Signaling Theory" in card["theoretical_framework_used"]
    assert len(card["author_stated_limitations_and_future_gaps"]) >= 2


def test_hitl_upload_fulltexts_graph_both_upload_and_skip_paths_without_re_searching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grant_pdf = _make_scholarly_pdf(
        tmp_path / "grant_call.pdf",
        ["FRGS 2026 Grant Call Guideline. Ceiling: RM250,000. Duration: 24 months."],
    )
    uploaded_extra_pdf = _make_scholarly_pdf(
        tmp_path / "extra_library_pdfs" / "hassan_2025.pdf",
        [
            "Smart Mudarabah Escrow Protocols for Micro-Enterprises\nAmina Hassan, Farid Zulkifli (2025)\n"
            "DOI: 10.1016/j.pacfin.2025.102345\nAbstract: Milestone escrow contracts.",
            "Methodology & Limitations: 180 micro-enterprises; post-exit outcomes remain future research.",
        ],
    )
    # Also create a matched PDF for doe2023signaling
    _make_scholarly_pdf(
        tmp_path / "extra_library_pdfs" / "doe_2023.pdf",
        [
            "Signaling Dynamics in Equity Crowdfunding Markets\nDOI: 10.1016/j.jbusvent.2023.106001",
            "Limitations: Post-campaign smart governance unmeasured.",
        ],
    )

    ws_dir = tmp_path / "workspace"
    db_path = ws_dir / "checkpoints.db"

    # Disable outbound OA network call in offline test
    monkeypatch.setattr(
        "src.agents.lit_reviewer.try_fetch_oa_pdfs",
        lambda shortlisted, proj_dir, max_downloads=4: shortlisted,
    )

    # --- PATH A: Upload Full-Text PDFs at hitl_upload_fulltexts ---
    mock_llm_upload = FullTextOfflineMockLLM()
    search_calls_a = {"count": 0}

    def _fake_search_a(qs: list[str], lim: int) -> list[PaperRecord]:
        search_calls_a["count"] += 1
        return _sample_shortlist_papers()

    cfg_a = {"configurable": {"thread_id": "proj_upload_path"}}
    with open_phase1_graph(db_path=db_path, llm=mock_llm_upload, search_fn=_fake_search_a) as graph_a:
        graph_a.invoke(
            {
                "project_id": "proj_upload_path",
                "workspace_dir": str(ws_dir),
                "grant_pdf_path": str(grant_pdf),
                "research_topic": "digital crowdfunding",
            },
            config=cfg_a,
        )
        assert graph_a.get_state(cfg_a).next == ("hitl_select_idea",)

        # Select Idea #1 -> runs lit_search_and_rank -> pauses at hitl_upload_fulltexts!
        graph_a.invoke(Command(resume=1), config=cfg_a)
        snap_ft = graph_a.get_state(cfg_a)
        assert snap_ft.next == ("hitl_upload_fulltexts",)
        assert search_calls_a["count"] == 1
        assert len(snap_ft.values["shortlisted_papers"]) == 2
        assert snap_ft.values["fulltext_step_completed"] is False

        # Resume hitl_upload_fulltexts with uploaded PDFs -> MUST NOT re-run search APIs!
        pdf_list = [
            str(tmp_path / "extra_library_pdfs" / "doe_2023.pdf"),
            str(uploaded_extra_pdf),
        ]
        graph_a.invoke(
            Command(resume={"uploaded_pdf_paths": pdf_list, "skip": False}),
            config=cfg_a,
        )
        snap_gap = graph_a.get_state(cfg_a)
        assert snap_gap.next == ("hitl_approve_gap",)
        assert search_calls_a["count"] == 1, "lit_search_and_rank must NEVER re-run on resume!"
        assert snap_gap.values["fulltext_step_completed"] is True
        assert len(snap_gap.values["fulltext_evidence_cards"]) == 2
        assert "DEEP FULL-TEXT EVIDENCE CARDS" in mock_llm_upload.last_synthesis_prompt

        proj_a_dir = ws_dir / "proj_upload_path"
        assert (proj_a_dir / "fulltext_evidence.json").exists()
        ev_json = json.loads((proj_a_dir / "fulltext_evidence.json").read_text(encoding="utf-8"))
        assert {c["bibtex_key"] for c in ev_json} == {"doe2023signaling", "hassan2025smart"}

        bib_keys_a = _parse_bib_keys((proj_a_dir / "references.bib").read_text(encoding="utf-8"))
        assert bib_keys_a == {"doe2023signaling", "razak2024blended", "hassan2025smart"}

        lit_md_a = (proj_a_dir / "lit_review.md").read_text(encoding="utf-8")
        gap_md_a = (proj_a_dir / "research_gap.md").read_text(encoding="utf-8")
        assert "hassan2025smart" in extract_cite_keys(lit_md_a)
        assert "unverified9999ghost" not in lit_md_a
        for k in extract_cite_keys(lit_md_a) + extract_cite_keys(gap_md_a):
            assert k in bib_keys_a

        # Approve gaps -> Phase 1 completes cleanly
        graph_a.invoke(Command(resume={"approved": True}), config=cfg_a)
        assert graph_a.get_state(cfg_a).next == ()

    # --- PATH B: Skip Full-Text Upload at hitl_upload_fulltexts (+ CLI --fulltext-dir smoke check) ---
    mock_llm_skip = FullTextOfflineMockLLM()
    search_calls_b = {"count": 0}

    def _fake_search_b(qs: list[str], lim: int) -> list[PaperRecord]:
        search_calls_b["count"] += 1
        return _sample_shortlist_papers()

    cfg_b = {"configurable": {"thread_id": "proj_skip_path"}}
    with open_phase1_graph(db_path=db_path, llm=mock_llm_skip, search_fn=_fake_search_b) as graph_b:
        graph_b.invoke(
            {
                "project_id": "proj_skip_path",
                "workspace_dir": str(ws_dir),
                "grant_pdf_path": str(grant_pdf),
                "research_topic": "digital crowdfunding",
            },
            config=cfg_b,
        )
        graph_b.invoke(Command(resume=1), config=cfg_b)
        assert graph_b.get_state(cfg_b).next == ("hitl_upload_fulltexts",)

        graph_b.invoke(
            Command(resume={"uploaded_pdf_paths": [], "skip": True}),
            config=cfg_b,
        )
        snap_gap_b = graph_b.get_state(cfg_b)
        assert snap_gap_b.next == ("hitl_approve_gap",)
        assert search_calls_b["count"] == 1
        assert snap_gap_b.values["fulltext_evidence_cards"] == []

        proj_b_dir = ws_dir / "proj_skip_path"
        bib_keys_b = _parse_bib_keys((proj_b_dir / "references.bib").read_text(encoding="utf-8"))
        assert bib_keys_b == {"doe2023signaling", "razak2024blended"}
        for k in extract_cite_keys((proj_b_dir / "lit_review.md").read_text(encoding="utf-8")):
            assert k in bib_keys_b

    # Verify CLI `--fulltext-dir` flag runs non-interactively through hitl_upload_fulltexts
    monkeypatch.setenv("WORKSPACE_DIR", str(ws_dir))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(db_path))
    monkeypatch.setattr(
        cli_main,
        "open_phase1_graph",
        lambda *, db_path=None, **_: open_phase1_graph(
            db_path=db_path,
            llm=FullTextOfflineMockLLM(),
            search_fn=lambda qs, lim: _sample_shortlist_papers(),
        ),
    )
    cli_inputs = iter(["1", "A"])  # Idea #1, then Approve Gaps (--fulltext-dir auto-handles 1b!)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(cli_inputs))
    rc = cli_main.main(
        [
            "--pdf",
            str(grant_pdf),
            "--project-id",
            "cli_ft_dir_proj",
            "--fulltext-dir",
            str(tmp_path / "extra_library_pdfs"),
        ]
    )
    assert rc == 0
    assert (ws_dir / "cli_ft_dir_proj" / "fulltext_evidence.json").exists()


def test_streamlit_fulltext_enrichment_card_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    from src.config import PROJECT_ROOT
    from src.graph import open_graph
    from src.ui import state_bridge

    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("WORKSPACE_DIR", str(ws))
    monkeypatch.setenv("APP_MODE", "local")
    monkeypatch.setattr(
        "src.agents.lit_reviewer.try_fetch_oa_pdfs",
        lambda shortlisted, proj_dir, max_downloads=4: shortlisted,
    )

    mock_llm = FullTextOfflineMockLLM()

    def _mock_opener(*, db_path: Any = None, max_phase: int = 3, **_: Any):
        return open_graph(
            db_path=db_path,
            llm=mock_llm,
            search_fn=lambda qs, lim: _sample_shortlist_papers(),
            max_phase=max_phase,
            compile_pdf=False,
        )

    monkeypatch.setattr(state_bridge, "DEFAULT_GRAPH_OPENER", _mock_opener)

    at = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=45)
    at.run()
    assert not at.exception

    at.checkbox(key="intake_use_sample_pdf").check()
    at.text_input(key="intake_domain").set_value("crowdfunding")
    at.text_input(key="intake_custom_pid").set_value("ft_ui_proj")
    at.button(key="btn_launch_pipeline").click()
    at.run()
    assert not at.exception

    # Confirm Idea #1 -> pauses at hitl_upload_fulltexts and renders Full-Text Enrichment card!
    at.button(key="confirm_idea_ft_ui_proj").click()
    at.run()
    assert not at.exception

    assert any(
        "Optional Full-Text PDF Enrichment" in md.value for md in at.markdown
    )
    assert any(
        "https://doi.org/10.1016/j.jbusvent.2023.106001" in md.value
        for md in at.markdown
    )
    btn_labels = [b.label for b in at.button]
    assert any("Process Uploaded PDFs & Synthesize Literature Review" in lbl for lbl in btn_labels)
    assert any("Skip Full-Text Upload & Synthesize Now" in lbl for lbl in btn_labels)

    # Clicking Skip advances cleanly to HITL Checkpoint 2 (hitl_approve_gap)
    at.button(key="skip_fulltext_ft_ui_proj").click()
    at.run()
    assert not at.exception
    assert (
        state_bridge.inspect_project("ft_ui_proj", graph_opener=_mock_opener).active_checkpoint
        == "hitl_approve_gap"
    )

