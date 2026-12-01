"""Offline automated pytest suite for Phase 1 (PDF parser, 2-strike router, Agent 1/2, HITL graph, and CLI)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pymupdf as fitz
import pytest
from langgraph.types import Command

import main as cli_main
from src.agents.lit_reviewer import (
    DraftedGap,
    GapRefinementOutput,
    LiteratureDraftOutput,
    SearchQueryPlan,
    extract_cite_keys,
)
from src.graph import open_phase1_graph
from src.state import (
    EvaluationCriterion,
    GrantAnalystOutput,
    GrantRubric,
    PaperRecord,
    ProjectIdea,
)
from src.tools.literature_search import deduplicate_papers, search_literature
from src.tools.pdf_parser import extract_text_from_pdf


# ---------------------------------------------------------------------------
# Helpers & Mock Fixtures
# ---------------------------------------------------------------------------


def _create_synthetic_grant_pdf(pdf_path: Path) -> Path:
    """Create a 2-page synthetic grant call PDF using PyMuPDF."""
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "MINISTRY OF HIGHER EDUCATION\n\n"
        "EXPLORATORY & TRANSFORMATIVE GRANT (GET)\n"
        "Maximum Ceiling:   RM250,000   \n\n\n"
        "Duration: 24 to 36 months.",
    )
    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "EVALUATION RUBRIC\n"
        "1. Scientific Novelty (40%)\n"
        "2. Socio-Economic Impact (30%)\n"
        "3. Methodology & Governance (30%)",
    )
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def _parse_bib_keys(bib_text: str) -> set[str]:
    """Extract all `@entry{key,` citation keys from a `.bib` file."""
    return set(re.findall(r"^\s*@[A-Za-z]+\s*\{\s*([^,\s]+)\s*,", bib_text, flags=re.MULTILINE))


def _sample_verified_papers() -> list[PaperRecord]:
    return [
        PaperRecord(
            paper_id="S2-001",
            source_api="semantic_scholar",
            title="Signaling Dynamics in Equity Crowdfunding Markets",
            abstract="We examine signaling mechanisms in entrepreneurial finance platforms.",
            year=2023,
            authors=["Jane Doe", "Alan Turing"],
            citation_count=45,
            doi="10.1016/j.jbusvent.2023.106001",
            url="https://doi.org/10.1016/j.jbusvent.2023.106001",
            venue="Journal of Business Venturing",
            bibtex_key="doe2023signaling",
            bibtex=(
                "@article{doe2023signaling,\n"
                "  author = {Jane Doe and Alan Turing},\n"
                "  title = {{Signaling Dynamics in Equity Crowdfunding Markets}},\n"
                "  journal = {Journal of Business Venturing},\n"
                "  year = {2023},\n"
                "  doi = {10.1016/j.jbusvent.2023.106001}\n"
                "}"
            ),
        ),
        PaperRecord(
            paper_id="W99887766",
            source_api="openalex",
            title="Blended Islamic Venture Finance for Agrotech Micro-Enterprises",
            abstract="This study investigates blended risk-sharing contracts in ASEAN MSMEs.",
            year=2024,
            authors=["Ahmad Razak", "Mei Ling Lee"],
            citation_count=19,
            doi="10.1007/s11187-024-00999-x",
            url="https://doi.org/10.1007/s11187-024-00999-x",
            venue="Small Business Economics",
            bibtex_key="razak2024blended",
            bibtex=(
                "@article{razak2024blended,\n"
                "  author = {Ahmad Razak and Mei Ling Lee},\n"
                "  title = {{Blended Islamic Venture Finance for Agrotech Micro-Enterprises}},\n"
                "  journal = {Small Business Economics},\n"
                "  year = {2024},\n"
                "  doi = {10.1007/s11187-024-00999-x}\n"
                "}"
            ),
        ),
    ]


class OfflineMockLLM:
    """Deterministic offline mock supporting `.with_structured_output(Schema)` and call counting."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {
            "grant_analyst": 0,
            "query_plan": 0,
            "lit_synthesis": 0,
            "gap_refine": 0,
        }
        self.last_refine_prompt: str = ""

    def with_structured_output(self, schema: Any) -> Any:
        parent = self

        class _Runner:
            def invoke(self, messages: list[Any]) -> Any:
                prompt_text = "\n".join(getattr(m, "content", str(m)) for m in messages)

                if schema is GrantAnalystOutput:
                    parent.counts["grant_analyst"] += 1
                    rubric = GrantRubric(
                        grant_title="Exploratory & Transformative Grant (GET)",
                        funding_agency="Ministry of Higher Education (KPT)",
                        program_or_call_id="GET-2026",
                        budget_ceiling="RM250,000",
                        project_duration="24-36 months",
                        thematic_priorities=["Digital FinTech", "Sustainable MSMEs", "Deep-Tech Venture"],
                        expected_outputs_kpis=["2 Indexed Journal Articles", "1 PhD Talent"],
                        evaluation_criteria=[
                            EvaluationCriterion(
                                name="Scientific Novelty",
                                weight="40%",
                                description="Transformative theoretical leap.",
                            ),
                            EvaluationCriterion(
                                name="Impact",
                                weight="30%",
                                description="Economic and societal benefit.",
                            ),
                        ],
                        key_keywords=["entrepreneurial finance", "crowdfunding", "fintech"],
                        summary="Supports high-risk exploratory academic research.",
                    )
                    ideas = [
                        ProjectIdea(
                            idea_id=f"IDEA-{idx}",
                            title=f"Transformative FinTech Architecture #{idx}",
                            target_theme="Digital FinTech",
                            core_concept=f"Core exploratory mechanism for proposal idea #{idx}.",
                            rubric_alignment="Directly addresses GET novelty and MSME impact.",
                            preliminary_keywords=["crowdfunding", "islamic fintech", "msme"],
                            estimated_duration_and_scope="24 months, 1 GRA",
                        )
                        for idx in range(1, 4)
                    ]
                    return GrantAnalystOutput(grant_rubric=rubric, proposed_ideas=ideas)

                if schema is SearchQueryPlan:
                    parent.counts["query_plan"] += 1
                    return SearchQueryPlan(
                        queries=[
                            "equity crowdfunding signaling entrepreneurial finance",
                            "blended islamic venture finance msme",
                            "algorithmic credit scoring micro enterprises",
                        ]
                    )

                if schema is LiteratureDraftOutput:
                    parent.counts["lit_synthesis"] += 1
                    # Deliberately mix valid \cite{}, [@key], and hallucinated keys to test sanitization!
                    return LiteratureDraftOutput(
                        state_of_the_art_markdown=(
                            "### Digital Signaling and Risk Sharing\n"
                            "Prior studies demonstrate strong signaling effects in equity crowdfunding "
                            "\\cite{doe2023signaling, hallucinated2099fake}. Recent regional work also "
                            "highlights blended risk-sharing contracts [@razak2024blended; @ghost2025bogus]."
                        ),
                        key_themes=[
                            "Information asymmetry in crowdfunding",
                            "Blended Shariah-compliant venture structures",
                            "ASEAN MSME financing gaps",
                        ],
                        identified_gaps=[
                            DraftedGap(
                                gap_id="GAP-1",
                                title="Lack of Hybrid Signaling-Risk-Sharing Protocols",
                                description=(
                                    "Existing models treat investor signaling \\cite{doe2023signaling} and "
                                    "Islamic blended contracts \\cite{razak2024blended, fake9999bad} separately."
                                ),
                                supporting_bibtex_keys=[
                                    "doe2023signaling",
                                    "razak2024blended",
                                    "fake9999bad",
                                ],
                                alignment_with_grant="Fits GET exploratory FinTech priority.",
                                novelty_rationale="Unifies asymmetric signaling with smart Mudarabah contracts.",
                                feasibility_notes="Feasible within 24 months using Malaysian ECF platform data.",
                            ),
                            DraftedGap(
                                gap_id="GAP-2",
                                title="Cross-Cycle Post-Campaign Survival Metrics",
                                description=(
                                    "Limited longitudinal evidence tracks post-funding survival \\cite{doe2023signaling}."
                                ),
                                supporting_bibtex_keys=["doe2023signaling"],
                                alignment_with_grant="Supports MSME resilience KPIs.",
                                novelty_rationale="First multi-year hazard model in emerging ASEAN.",
                                feasibility_notes="Uses public company registry filings.",
                            ),
                            DraftedGap(
                                gap_id="GAP-3",
                                title="Governance Automation in Micro-Syndicates",
                                description=(
                                    "Manual governance increases transaction costs \\cite{razak2024blended}."
                                ),
                                supporting_bibtex_keys=["razak2024blended"],
                                alignment_with_grant="Advances digital economy governance.",
                                novelty_rationale="Introduces milestone-gated smart disbursements.",
                                feasibility_notes="Testable via field lab experiment.",
                            ),
                        ],
                        recommended_focus=(
                            "Prioritize GAP-1 building directly on \\cite{doe2023signaling, razak2024blended}."
                        ),
                    )

                if schema is GapRefinementOutput:
                    parent.counts["gap_refine"] += 1
                    parent.last_refine_prompt = prompt_text
                    return GapRefinementOutput(
                        identified_gaps=[
                            DraftedGap(
                                gap_id="GAP-1",
                                title="Refined Longitudinal Regulatory Sandbox & Blended Risk Protocol",
                                description=(
                                    "Incorporating reviewer feedback: longitudinal panel evaluation across ASEAN "
                                    "regulatory sandboxes \\cite{doe2023signaling, razak2024blended, unverified2030x}."
                                ),
                                supporting_bibtex_keys=["doe2023signaling", "razak2024blended"],
                                alignment_with_grant="Directly aligned with GET transformative policy impact.",
                                novelty_rationale="Bridges sandbox policy experiments with crowdfunding signals.",
                                feasibility_notes="24-month panel dataset across licensed ECF operators.",
                            ),
                            DraftedGap(
                                gap_id="GAP-2",
                                title="Post-Offering Governance Retention",
                                description="Examines syndicate governance retention \\cite{doe2023signaling}.",
                                supporting_bibtex_keys=["doe2023signaling"],
                                alignment_with_grant="Strengthens MSME sustainability.",
                                novelty_rationale="Captures multi-round follow-on dynamics.",
                                feasibility_notes="Archival + survey design.",
                            ),
                        ],
                        recommended_focus=(
                            "Focus Phase 2 architecture on the refined sandbox-linked GAP-1 \\cite{razak2024blended}."
                        ),
                    )

                raise AssertionError(f"Unexpected schema requested: {schema}")

        return _Runner()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_pdf_parser_extracts_clean_text(tmp_path: Path) -> None:
    pdf_file = _create_synthetic_grant_pdf(tmp_path / "grant_call.pdf")
    extracted = extract_text_from_pdf(pdf_file)

    assert "--- Page 1 ---" in extracted
    assert "--- Page 2 ---" in extracted
    assert "Maximum Ceiling: RM250,000" in extracted
    assert "\n\n\n" not in extracted

    with pytest.raises(FileNotFoundError):
        extract_text_from_pdf(tmp_path / "missing.pdf")

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected a .pdf file"):
        extract_text_from_pdf(txt_file)

    # Also verify real sample_grant.pdf if available in repo root
    sample_pdf = Path("sample_grant.pdf")
    if sample_pdf.exists():
        sample_text = extract_text_from_pdf(sample_pdf)
        assert len(sample_text) > 50_000
        assert "--- Page 1 ---" in sample_text


def test_offline_two_strike_fallback_and_deduplication() -> None:
    calls = {"s2": 0, "oa": 0}

    class OfflineTransportClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "OfflineTransportClient":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def get(self, url: str, params: dict[str, Any] | None = None) -> httpx.Response:
            req = httpx.Request("GET", url, params=params)
            if "semanticscholar.org" in url:
                calls["s2"] += 1
                return httpx.Response(status_code=429, request=req, text="Rate limited")

            calls["oa"] += 1
            oa_payload = {
                "results": [
                    {
                        "id": "https://openalex.org/W1001",
                        "doi": "https://doi.org/10.1000/test.doi.1",
                        "title": "Venture Capital Syndication in Deep-Tech",
                        "publication_year": 2024,
                        "cited_by_count": 31,
                        "authorships": [
                            {"author": {"display_name": " Clara Oswald "}},
                            {"author": {"display_name": "Rory Williams"}},
                        ],
                        "primary_location": {
                            "source": {"display_name": "Journal of Finance & Innovation"}
                        },
                        "abstract_inverted_index": {
                            "Venture": [0],
                            "syndicates": [1],
                            "accelerate": [2],
                            "deep-tech": [3],
                            "commercialization": [4],
                            "across": [5],
                            "emerging": [6],
                            "markets.": [7],
                        },
                    },
                    # Duplicate DOI entry to test deduplication
                    {
                        "id": "https://openalex.org/W1002",
                        "doi": "10.1000/TEST.DOI.1",
                        "title": "Duplicate DOI Work",
                        "publication_year": 2024,
                        "cited_by_count": 5,
                        "authorships": [{"author": {"display_name": "Clara Oswald"}}],
                        "primary_location": {"source": {"display_name": "Preprint"}},
                        "abstract_inverted_index": {"Duplicate": [0], "entry.": [1]},
                    },
                ]
            }
            return httpx.Response(status_code=200, request=req, json=oa_payload)

    with (
        patch("httpx.Client", OfflineTransportClient),
        patch("src.tools.semantic_scholar.time.sleep", return_value=None),
    ):
        results = search_literature("deep-tech venture syndication", limit=5)

    assert calls["s2"] == 2, "Semantic Scholar must be capped at exactly 2 failed attempts."
    assert calls["oa"] == 1, "OpenAlex fallback must execute automatically after 2 strikes."
    assert len(results) == 1, "Duplicate DOI must be deduplicated."

    paper = results[0]
    assert paper.source_api == "openalex"
    assert paper.paper_id == "W1001"
    assert (
        paper.abstract
        == "Venture syndicates accelerate deep-tech commercialization across emerging markets."
    )
    assert paper.bibtex_key == "oswald2024venture"
    assert paper.bibtex.startswith("@article{oswald2024venture,")
    assert "Journal of Finance \\& Innovation" in paper.bibtex

    # Also test title-based deduplication when DOI is absent
    p_a = paper.model_copy(update={"doi": None, "paper_id": "A1"})
    p_b = paper.model_copy(
        update={
            "doi": None,
            "paper_id": "A2",
            "title": "  venture capital syndication in deep tech!! ",
        }
    )
    assert len(deduplicate_papers([p_a, p_b])) == 1


def test_phase1_graph_pause_resume_citation_integrity_and_direct_approval(
    tmp_path: Path,
) -> None:
    pdf_file = _create_synthetic_grant_pdf(tmp_path / "grant.pdf")
    workspace_dir = tmp_path / "workspace"
    db_path = workspace_dir / "checkpoints.db"

    mock_llm = OfflineMockLLM()
    search_calls = {"count": 0}

    def fake_search_fn(queries: list[str], limit: int) -> list[PaperRecord]:
        search_calls["count"] += 1
        assert 3 <= len(queries) <= 4
        return _sample_verified_papers()

    project_id = "proj_direct_approval"
    config = {"configurable": {"thread_id": project_id}}

    with open_phase1_graph(
        db_path=db_path,
        llm=mock_llm,
        search_fn=fake_search_fn,
    ) as graph:
        # 1. Start run -> should run grant_analyst once and pause at hitl_select_idea
        graph.invoke(
            {
                "project_id": project_id,
                "workspace_dir": str(workspace_dir),
                "grant_pdf_path": str(pdf_file),
                "research_topic": "entrepreneurial finance",
            },
            config=config,
        )

        snap1 = graph.get_state(config)
        assert snap1.next == ("hitl_select_idea",)
        assert mock_llm.counts["grant_analyst"] == 1
        assert search_calls["count"] == 0

        proj_dir = workspace_dir / project_id
        assert (proj_dir / "grant_rubric.json").exists()
        assert (proj_dir / "ideas.md").exists()

        # 2. Resume HITL 1 choosing Idea #2 -> pauses at hitl_upload_fulltexts without re-running grant_analyst
        graph.invoke(Command(resume=2), config=config)
        snap_ft = graph.get_state(config)
        assert snap_ft.next == ("hitl_upload_fulltexts",)
        assert mock_llm.counts["grant_analyst"] == 1, "grant_analyst must not re-run on resume!"
        assert search_calls["count"] == 1
        assert mock_llm.counts["lit_synthesis"] == 0

        # 2b. Skip optional full-text upload -> runs lit_synthesize_and_gap WITHOUT re-running search APIs -> pauses at hitl_approve_gap
        graph.invoke(Command(resume={"uploaded_pdf_paths": [], "skip": True}), config=config)

        snap2 = graph.get_state(config)
        assert snap2.next == ("hitl_approve_gap",)
        assert mock_llm.counts["grant_analyst"] == 1, "grant_analyst must not re-run on resume!"
        assert search_calls["count"] == 1
        assert mock_llm.counts["lit_synthesis"] == 1

        selected_json = json.loads((proj_dir / "selected_idea.json").read_text(encoding="utf-8"))
        assert selected_json["idea_id"] == "IDEA-2"

        # 3. Verify allAgent 2 files & strict \cite{key} integrity against references.bib
        papers_raw = json.loads((proj_dir / "papers_raw.json").read_text(encoding="utf-8"))
        assert {p["source_api"] for p in papers_raw} == {"semantic_scholar", "openalex"}

        bib_text = (proj_dir / "references.bib").read_text(encoding="utf-8")
        bib_keys = _parse_bib_keys(bib_text)
        assert bib_keys == {"doe2023signaling", "razak2024blended"}

        lit_review_md = (proj_dir / "lit_review.md").read_text(encoding="utf-8")
        research_gap_md = (proj_dir / "research_gap.md").read_text(encoding="utf-8")

        lr_cites = extract_cite_keys(lit_review_md)
        rg_cites = extract_cite_keys(research_gap_md)
        assert len(lr_cites) >= 2
        assert len(rg_cites) >= 2
        for cited_key in lr_cites + rg_cites:
            assert cited_key in bib_keys, f"Unverified citation key '{cited_key}' leaked!"

        for forbidden in ("hallucinated2099fake", "ghost2025bogus", "fake9999bad"):
            assert forbidden not in lit_review_md
            assert forbidden not in research_gap_md

        # 4. Resume HITL 2 with direct approval -> routes to END without re-running lit_reviewer
        final_state = graph.invoke(Command(resume={"approved": True}), config=config)

        snap3 = graph.get_state(config)
        assert snap3.next == ()
        assert final_state["gap_approved"] is True
        assert final_state["current_stage"] == "phase_1_complete"
        assert search_calls["count"] == 1
        assert mock_llm.counts["gap_refine"] == 0


def test_hitl_refinement_loop_and_sqlite_checkpoint_reopen(tmp_path: Path) -> None:
    pdf_file = _create_synthetic_grant_pdf(tmp_path / "grant.pdf")
    workspace_dir = tmp_path / "workspace"
    db_path = workspace_dir / "checkpoints.db"

    mock_llm = OfflineMockLLM()
    search_calls = {"count": 0}

    def fake_search_fn(queries: list[str], limit: int) -> list[PaperRecord]:
        search_calls["count"] += 1
        return _sample_verified_papers()

    project_id = "proj_refine_loop"
    config = {"configurable": {"thread_id": project_id}}

    # Session 1: Run until first HITL gate, then close SQLite connection completely
    with open_phase1_graph(
        db_path=db_path,
        llm=mock_llm,
        search_fn=fake_search_fn,
    ) as graph1:
        graph1.invoke(
            {
                "project_id": project_id,
                "workspace_dir": str(workspace_dir),
                "grant_pdf_path": str(pdf_file),
                "research_topic": "fintech",
            },
            config=config,
        )
        assert graph1.get_state(config).next == ("hitl_select_idea",)

    # Session 2: Reopen checkpoints.db, resume with custom modification, request 1 gap refinement, then approve
    with open_phase1_graph(
        db_path=db_path,
        llm=mock_llm,
        search_fn=fake_search_fn,
    ) as graph2:
        resumed_snap = graph2.get_state(config)
        assert resumed_snap.next == ("hitl_select_idea",)

        # Resume Checkpoint 1 with modified choice string -> pauses at hitl_upload_fulltexts -> skip -> hitl_approve_gap
        graph2.invoke(
            Command(resume="1: focus specifically on ASEAN regulatory sandboxes"),
            config=config,
        )
        assert graph2.get_state(config).next == ("hitl_upload_fulltexts",)
        assert search_calls["count"] == 1
        graph2.invoke(Command(resume={"skip": True}), config=config)
        assert graph2.get_state(config).next == ("hitl_approve_gap",)
        assert search_calls["count"] == 1

        proj_dir = workspace_dir / project_id
        saved_idea = json.loads((proj_dir / "selected_idea.json").read_text(encoding="utf-8"))
        assert "ASEAN regulatory sandboxes" in saved_idea["core_concept"]

        # Resume Checkpoint 2 with revision feedback (1 refinement loop)
        feedback_msg = "Add longitudinal panel evaluation across ASEAN regulatory sandboxes."
        graph2.invoke(
            Command(resume={"approved": False, "feedback": feedback_msg}),
            config=config,
        )

        snap_after_refine = graph2.get_state(config)
        assert snap_after_refine.next == ("hitl_approve_gap",)
        assert snap_after_refine.values["gap_feedback"] == feedback_msg
        assert snap_after_refine.values["revision_count"] == 1
        assert mock_llm.counts["gap_refine"] == 1
        assert feedback_msg in mock_llm.last_refine_prompt
        assert (
            search_calls["count"] == 1
        ), "refine_gap must reuse cached papers without re-fetching external APIs!"

        # Verify refined research_gap.md updated on disk and maintains strict citation integrity
        bib_keys = _parse_bib_keys((proj_dir / "references.bib").read_text(encoding="utf-8"))
        refined_md = (proj_dir / "research_gap.md").read_text(encoding="utf-8")
        assert "Refined Longitudinal Regulatory Sandbox" in refined_md
        assert "unverified2030x" not in refined_md
        for key in extract_cite_keys(refined_md):
            assert key in bib_keys

        # Now approve the refined gaps -> graph finishes at END
        final_state = graph2.invoke(Command(resume={"approved": True}), config=config)
        assert graph2.get_state(config).next == ()
        assert final_state["gap_approved"] is True


def test_cli_main_end_to_end_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_file = _create_synthetic_grant_pdf(tmp_path / "cli_grant.pdf")
    workspace_dir = tmp_path / "workspace"
    db_path = workspace_dir / "checkpoints.db"

    monkeypatch.setenv("WORKSPACE_DIR", str(workspace_dir))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(db_path))

    mock_llm = OfflineMockLLM()
    real_open = open_phase1_graph

    def patched_open_graph(*, db_path: Any = None, **_: Any):
        return real_open(
            db_path=db_path,
            llm=mock_llm,
            search_fn=lambda qs, lim: _sample_verified_papers(),
        )

    user_inputs = iter(["1", "", "A"])
    monkeypatch.setattr(cli_main, "open_phase1_graph", patched_open_graph)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(user_inputs))

    exit_code = cli_main.main(
        [
            "--pdf",
            str(pdf_file),
            "--domain",
            "entrepreneurial finance",
            "--project-id",
            "cli_smoke_run",
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "HITL CHECKPOINT 1" in out
    assert "HITL CHECKPOINT 2" in out
    assert "PHASE 1 COMPLETE" in out

    expected_files = {
        "grant_rubric.json",
        "ideas.md",
        "selected_idea.json",
        "papers_raw.json",
        "references.bib",
        "lit_review.md",
        "research_gap.md",
    }
    actual_files = {p.name for p in (workspace_dir / "cli_smoke_run").iterdir() if p.is_file()}
    assert expected_files.issubset(actual_files)
