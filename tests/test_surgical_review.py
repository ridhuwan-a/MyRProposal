"""Offline unit & integration tests for Agent 5 surgical citation lookup & adaptive early stopping."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from src.agents.lit_reviewer import extract_cite_keys
from src.agents.research_architect import parse_bib_keys_from_file
from src.agents.review_committee import (
    format_review_scorecard_markdown,
    revise_proposal_node,
)
from src.config import PROJECT_ROOT
from src.graph import load_phase2_workspace_state, open_graph
from src.state import (
    CitationAuditFlag,
    CriterionScore,
    PaperRecord,
    ProposalRevisionOutput,
    ReviewPanelLLMOutput,
)
from tests.test_phase3 import _seed_phase2_workspace


def test_bounded_surgical_citation_lookup_caps_at_2_queries_and_replaces_misattribution(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    proj_id = "surgical_cap_proj"
    proj_dir = _seed_phase2_workspace(ws, proj_id)

    # Seed papers_raw.json with existing rostova_2023 + ibrahim2024smart
    (proj_dir / "papers_raw.json").write_text(
        json.dumps(
            [
                {
                    "paper_id": "p1",
                    "source_api": "semantic_scholar",
                    "title": "Asymmetric Information in Equity Crowdfunding Syndicates",
                    "abstract": "Examines syndicate signaling in European equity crowdfunding.",
                    "year": 2023,
                    "authors": ["Elena Rostova", "Marcus Vance"],
                    "doi": "10.1016/j.jfineco.2023.01.005",
                    "bibtex_key": "rostova_2023",
                    "bibtex": "@article{rostova_2023,\n  title={Asymmetric Information in Equity Crowdfunding Syndicates},\n  year={2023}\n}",
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    search_queries_called: list[str] = []

    def _fake_search_literature(query: str, limit: int = 5, **kwargs: Any) -> list[PaperRecord]:
        search_queries_called.append(query)
        if "malaysian graduate" in query.lower():
            return [
                # Duplicate DOI of existing rostova_2023 -> MUST be deduplicated!
                PaperRecord(
                    paper_id="dup1",
                    source_api="openalex",
                    title="Asymmetric Information in Equity Crowdfunding Syndicates",
                    abstract="Duplicate paper.",
                    year=2023,
                    authors=["Elena Rostova"],
                    doi="10.1016/j.jfineco.2023.01.005",
                    bibtex_key="rostova2023dup",
                    bibtex="@article{rostova2023dup,\n  title={Dup},\n  year={2023}\n}",
                ),
                # Genuinely new verified paper!
                PaperRecord(
                    paper_id="new1",
                    source_api="crossref",
                    title="Malaysian Graduate Employability and Digital Micro-Ventures",
                    abstract="Tracks 1,200 Malaysian graduates transitioning into digital micro-enterprises (2020-2024).",
                    year=2024,
                    authors=["Siti Aminah", "Hafiz Rahman"],
                    doi="10.1016/j.edudev.2024.100555",
                    url="https://doi.org/10.1016/j.edudev.2024.100555",
                    venue="International Journal of Educational Development",
                    bibtex_key="aminah2024malaysian",
                    bibtex=(
                        "@article{aminah2024malaysian,\n"
                        "  author = {Siti Aminah and Hafiz Rahman},\n"
                        "  title = {{Malaysian Graduate Employability and Digital Micro-Ventures}},\n"
                        "  journal = {International Journal of Educational Development},\n"
                        "  year = {2024},\n"
                        "  doi = {10.1016/j.edudev.2024.100555}\n"
                        "}"
                    ),
                    doi_verified=True,
                ),
            ]
        return [
            PaperRecord(
                paper_id="new2",
                source_api="semantic_scholar",
                title="Shariah Escrow Smart Contracts in ASEAN FinTech",
                abstract="Evaluates smart-contract escrow compliance in ASEAN Islamic crowdfunding.",
                year=2025,
                authors=["Zainab Omar"],
                doi="10.1016/j.pacfin.2025.102777",
                url="https://doi.org/10.1016/j.pacfin.2025.102777",
                venue="Pacific-Basin Finance Journal",
                bibtex_key="omar2025shariah",
                bibtex=(
                    "@article{omar2025shariah,\n"
                    "  author = {Zainab Omar},\n"
                    "  title = {{Shariah Escrow Smart Contracts in ASEAN FinTech}},\n"
                    "  journal = {Pacific-Basin Finance Journal},\n"
                    "  year = {2025},\n"
                    "  doi = {10.1016/j.pacfin.2025.102777}\n"
                    "}"
                ),
                doi_verified=True,
            )
        ]

    captured_prompt: dict[str, str] = {"text": ""}

    class _SurgicalReviserLLM:
        def with_structured_output(self, schema: Any) -> Any:
            class _Runner:
                def invoke(self, messages: list[Any]) -> Any:
                    captured_prompt["text"] = "\n".join(getattr(m, "content", str(m)) for m in messages)
                    # Replace misattributed rostova_2023 with newly retrieved aminah2024malaysian,
                    # and include an unverified key before a period to verify clean punctuation (" ." -> ".")
                    return ProposalRevisionOutput(
                        revised_proposal_md=(
                            "# Programmable Risk-Sharing & Signaling Protocol\n\n"
                            "## 1. Executive Summary\n\n"
                            "Malaysian graduate micro-venture transition rates rose 18% \\cite{aminah2024malaysian}. "
                            "Smart escrow governance builds on \\cite{omar2025shariah} \\cite{ghost_unverified_999} .\n"
                        ),
                        revision_changelog=[
                            "Replaced misattributed citation with aminah2024malaysian.",
                            "Added omar2025shariah for Shariah escrow governance.",
                        ],
                    )

            return _Runner()

    # Deliberately provide 4 citation_audit_flags -> MUST cap at 2 search_literature calls!
    four_flags = [
        CitationAuditFlag(
            claim_or_location="Section 1: Malaysian graduate statistics",
            current_cited_key="rostova_2023",
            issue_type="misattributed_source",
            suggested_search_query="Malaysian graduate employability digital micro ventures",
        ).model_dump(),
        CitationAuditFlag(
            claim_or_location="Section 5: Shariah smart escrow compliance",
            current_cited_key=None,
            issue_type="missing_citation",
            suggested_search_query="Shariah escrow smart contracts ASEAN fintech",
        ).model_dump(),
        CitationAuditFlag(
            claim_or_location="Section 2: 2015 regulatory baseline",
            current_cited_key="old2015ref",
            issue_type="outdated_evidence",
            suggested_search_query="ASEAN equity crowdfunding regulation 2024",
        ).model_dump(),
        CitationAuditFlag(
            claim_or_location="Section 7: Policy spillover estimate",
            current_cited_key=None,
            issue_type="missing_citation",
            suggested_search_query="MSME digital finance policy impact",
        ).model_dump(),
    ]

    state: dict[str, Any] = {
        "project_id": proj_id,
        "workspace_dir": str(ws),
        "review_round": 1,
        "current_proposal_md": (proj_dir / "proposal_v1.md").read_text(encoding="utf-8"),
        "review_history": [
            {
                "round_number": 1,
                "criterion_scores": [
                    {
                        "criterion_name": "Novelty",
                        "weight": 100.0,
                        "score_out_of_100": 75.0,
                        "justification": "Good.",
                    }
                ],
                "overall_weighted_score": 75.0,
                "panel_verdict": "Major Revisions",
                "domain_specialist_critique": ["Replace misattributed Malaysian stats citation."],
                "methodologist_critique": ["Solid."],
                "grant_officer_critique": ["Solid."],
                "required_fixes": ["Fix citation mismatch in Section 1."],
                "citation_audit_flags": four_flags,
                "revision_changelog": [],
            }
        ],
    }

    with patch("src.agents.review_committee.search_literature", side_effect=_fake_search_literature):
        out = revise_proposal_node(state, llm=_SurgicalReviserLLM())  # type: ignore[arg-type]

    assert len(search_queries_called) == 2, (
        f"Expected bounded cap of 2 search_literature calls, got {len(search_queries_called)}"
    )
    assert "aminah2024malaysian" in captured_prompt["text"]
    assert "omar2025shariah" in captured_prompt["text"]

    # Check references.bib & papers_raw.json updated without duplicates
    bib_keys = parse_bib_keys_from_file(proj_dir / "references.bib")
    assert {"rostova_2023", "ibrahim2024smart", "aminah2024malaysian", "omar2025shariah"} == bib_keys
    assert "rostova2023dup" not in bib_keys

    # Check proposal_v2.md has clean punctuation (no " .") and verified keys only
    v2_md = (proj_dir / "proposal_v2.md").read_text(encoding="utf-8")
    assert " ." not in v2_md
    assert "ghost_unverified_999" not in v2_md
    assert set(extract_cite_keys(v2_md)) == {"aminah2024malaysian", "omar2025shariah"}

    mid_added = out["mid_review_citations_added"]
    assert len(mid_added) == 2
    assert {m["bibtex_key"] for m in mid_added} == {"aminah2024malaysian", "omar2025shariah"}
    assert (proj_dir / "mid_review_citations.json").exists()


def test_adaptive_early_stopping_after_round_2_at_90_plus_and_ui_display(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "workspace"
    proj_id = "early_stop_proj"
    proj_dir = _seed_phase2_workspace(ws, proj_id)
    db_path = proj_dir / "checkpoints.db"

    class _EarlyStopMockLLM:
        def __init__(self) -> None:
            self.review_calls: list[int] = []
            self.revision_llm_calls: int = 0

        def with_structured_output(self, schema: Any) -> Any:
            parent = self

            class _Invoker:
                def invoke(self, messages: list[Any]) -> Any:
                    if schema is ReviewPanelLLMOutput:
                        r_num = len(parent.review_calls) + 1
                        parent.review_calls.append(r_num)
                        if r_num == 1:
                            return ReviewPanelLLMOutput(
                                criterion_scores=[
                                    CriterionScore(
                                        criterion_name="Novelty",
                                        weight=40.0,
                                        score_out_of_100=76.0,
                                        justification="Needs one citation upgrade.",
                                    ),
                                    CriterionScore(
                                        criterion_name="Methods",
                                        weight=60.0,
                                        score_out_of_100=78.0,
                                        justification="Solid.",
                                    ),
                                ],
                                panel_verdict="Minor Revisions",
                                domain_specialist_critique=["Cite Malaysian micro-venture baseline."],
                                methodologist_critique=["Clear identification."],
                                grant_officer_critique=["Budget compliant."],
                                required_fixes=["Add Malaysian baseline citation in Section 1."],
                                citation_audit_flags=[
                                    CitationAuditFlag(
                                        claim_or_location="Section 1: Malaysian baseline",
                                        current_cited_key=None,
                                        issue_type="missing_citation",
                                        suggested_search_query="Malaysian micro venture financing baseline",
                                    )
                                ],
                            )
                        # Round 2 reaches >= 90.0 with ZERO required_fixes and ZERO citation_audit_flags!
                        return ReviewPanelLLMOutput(
                            criterion_scores=[
                                CriterionScore(
                                    criterion_name="Novelty",
                                    weight=40.0,
                                    score_out_of_100=93.0,
                                    justification="Excellent.",
                                ),
                                CriterionScore(
                                    criterion_name="Methods",
                                    weight=60.0,
                                    score_out_of_100=91.0,
                                    justification="Rigorous.",
                                ),
                            ],
                            panel_verdict="Fundable as is",
                            domain_specialist_critique=["All citations verified and domain-matched."],
                            methodologist_critique=["Fully coherent design."],
                            grant_officer_critique=["Budget & KPIs ready."],
                            required_fixes=[],
                            citation_audit_flags=[],
                        )

                    if schema is ProposalRevisionOutput:
                        parent.revision_llm_calls += 1
                        return ProposalRevisionOutput(
                            revised_proposal_md=(
                                "# Programmable Risk-Sharing & Signaling Protocol\n\n"
                                "## 1. Executive Summary\n\n"
                                "Grounded in \\cite{rostova_2023, kamal2024malaysian}.\n"
                            ),
                            revision_changelog=["Added verified Malaysian baseline citation."],
                        )

                    raise AssertionError(f"Unexpected schema: {schema}")

            return _Invoker()

    def _fake_cit_search(q: str, lim: int) -> list[PaperRecord]:
        return [
            PaperRecord(
                paper_id="k1",
                source_api="crossref",
                title="Malaysian Micro-Venture Financing Baseline Report",
                abstract="Empirical baseline of Malaysian micro-venture capital access.",
                year=2024,
                authors=["Kamal Azmi"],
                doi="10.1016/j.aseanfin.2024.100111",
                url="https://doi.org/10.1016/j.aseanfin.2024.100111",
                bibtex_key="kamal2024malaysian",
                bibtex="@article{kamal2024malaysian,\n  author={Kamal Azmi},\n  title={Malaysian Micro-Venture Financing Baseline Report},\n  year={2024},\n  doi={10.1016/j.aseanfin.2024.100111}\n}",
                doi_verified=True,
            )
        ]

    mock_llm = _EarlyStopMockLLM()
    initial_p3 = load_phase2_workspace_state(proj_id, workspace_dir=ws)
    config = {"configurable": {"thread_id": proj_id}}

    with open_graph(
        db_path=db_path,
        llm=mock_llm,
        citation_search_fn=_fake_cit_search,
        compile_pdf=False,
    ) as graph:
        graph.invoke(initial_p3, config=config)
        snap = graph.get_state(config)

    assert snap.next == ("hitl_approve_final_proposal",)
    assert mock_llm.review_calls == [1, 2], "Should stop early after Round 2 without running Round 3!"
    assert mock_llm.revision_llm_calls == 1, "Round 2 early-stop should NOT burn an extra revision LLM call!"
    assert snap.values["review_loop_complete"] is True
    assert len(snap.values["review_history"]) == 2
    assert len(snap.values["mid_review_citations_added"]) == 1

    scorecard_txt = (proj_dir / "review_scorecard.md").read_text(encoding="utf-8")
    assert "Early stopping triggered at Round 2" in scorecard_txt
    assert "proposal achieved" in scorecard_txt and "90/100" in scorecard_txt
    assert (proj_dir / "proposal_final.md").exists()

    # Also verify Streamlit UI renders the Mid-Review Verified Sources Added expander at Gate 4
    from streamlit.testing.v1 import AppTest
    from src.ui import state_bridge

    monkeypatch.setenv("WORKSPACE_DIR", str(ws))
    monkeypatch.setenv("APP_MODE", "local")
    monkeypatch.setattr(
        state_bridge,
        "DEFAULT_GRAPH_OPENER",
        lambda *, db_path=None, max_phase=3, **_: open_graph(
            db_path=db_path, llm=mock_llm, max_phase=max_phase, compile_pdf=False
        ),
    )

    at = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=30)
    at.session_state["my_projects"] = [proj_id]
    at.session_state["selected_project_id"] = proj_id
    at.run()
    assert not at.exception
    assert any("kamal2024malaysian" in md.value for md in at.markdown)
    assert any(
        "Mid-Review Verified Sources Added (1)" in exp.label for exp in at.expander
    )
