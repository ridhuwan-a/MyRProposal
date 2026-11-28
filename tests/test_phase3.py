"""Offline automated pytest suite for Phase 3 (3-Round Review Committee, HITL 4, & LaTeX Exporter)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from langgraph.types import Command

import main as cli_main
from src.agents.latex_exporter import (
    check_balanced_latex_environments,
    escape_latex,
)
from src.agents.lit_reviewer import extract_cite_keys
from src.agents.research_architect import parse_bib_keys_from_file
from src.agents.review_committee import (
    compute_weighted_score,
    format_review_scorecard_markdown,
)
from src.graph import open_graph
from src.state import (
    CriterionScore,
    EvaluationCriterion,
    GrantRubric,
    ProjectIdea,
    ProposalRevisionOutput,
    ReviewPanelLLMOutput,
)
from tests.test_phase2 import _make_sample_research_design


# ---------------------------------------------------------------------------
# Helpers & Phase 3 Mock Fixtures
# ---------------------------------------------------------------------------


def _seed_phase2_workspace(workspace_dir: Path, project_id: str) -> Path:
    """Create a complete, realistic Phase 2 workspace folder on disk for Phase 3 testing."""
    proj_dir = workspace_dir / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)

    rubric = GrantRubric(
        grant_title="Geran Penyelidikan Eksploratori & Transformatif (GET)",
        funding_agency="Ministry of Higher Education (KPT)",
        program_or_call_id="GET-2026",
        budget_ceiling="RM250,000",
        project_duration="24 months",
        thematic_priorities=["FinTech & Islamic Social Finance", "MSME Digitalization"],
        expected_outputs_kpis=["2 Q1 Journal Articles", "1 PhD Graduate", "1 Policy Blueprint"],
        evaluation_criteria=[
            EvaluationCriterion(
                name="Scientific Novelty",
                weight="40%",
                description="Transformative theoretical and conceptual leap.",
            ),
            EvaluationCriterion(
                name="Methodological Rigor",
                weight="35%",
                description="Identification strategy, data quality, and risk governance.",
            ),
            EvaluationCriterion(
                name="Socio-Economic Impact & ROI",
                weight="25%",
                description="Tangible national ecosystem benefit and KPI delivery.",
            ),
        ],
        summary="Supports high-impact 24-month exploratory research.",
    )
    idea = ProjectIdea(
        idea_id="IDEA-1",
        title="Programmable Risk-Sharing & Signaling Protocol for ASEAN MSMEs",
        target_theme="FinTech & Islamic Social Finance",
        core_concept="Integrates equity crowdfunding signaling with smart Mudarabah contracts.",
        rubric_alignment="Aligned with GET novelty, methodology, and KPIs.",
        preliminary_keywords=["crowdfunding", "sukuk", "msme"],
        estimated_duration_and_scope="24 months",
    )
    design = _make_sample_research_design(refined=True, include_unquoted_mermaid=False)

    bib_content = (
        "@article{rostova_2023,\n"
        "  author = {Elena Rostova and Marcus Vance},\n"
        "  title = {{Asymmetric Information in Equity Crowdfunding Syndicates}},\n"
        "  journal = {Journal of Financial Economics},\n"
        "  year = {2023},\n"
        "  doi = {10.1016/j.jfineco.2023.01.005}\n"
        "}\n\n"
        "@article{ibrahim2024smart,\n"
        "  author = {Farid Ibrahim and Nurul Huda},\n"
        "  title = {{Smart Sukuk and Blended Risk-Sharing for ASEAN Agrotech Ventures}},\n"
        "  journal = {Small Business Economics},\n"
        "  year = {2024},\n"
        "  doi = {10.1007/s11187-024-00888-1}\n"
        "}\n"
    )

    flowchart_mmd = (
        'flowchart TD\n'
        '    P1["Phase 1: MSME & Platform Data (N=500, 40% rural)"] --> P2["Phase 2: 2SLS & Smart_Contract Simulation"]\n'
        '    P2 --> P3["Phase 3: Regulatory Policy #1 & R&D Outputs"]\n'
    )
    timeline_mmd = (
        "gantt\n"
        "    title Schedule - 24 Months\n"
        "    dateFormat YYYY-MM-DD\n"
        "    section WP1 - Data & Ethics\n"
        "    Panel Data & IRB :wp1, 2027-01-01, 180d\n"
        "    section WP2 - Modeling & Field Lab\n"
        "    Econometrics & Lab Trial :wp2, 2027-07-01, 365d\n"
    )

    proposal_v1_md = (
        "# Programmable Risk-Sharing & Signaling Protocol for ASEAN MSMEs\n\n"
        "**Grant Scheme:** GET  \n\n"
        "---\n\n"
        "## 1. Executive Summary\n\n"
        "This proposal targets a 35% reduction in MSME financing friction & costs under R&D Priority #1 "
        "using panel_data_v1 \\cite{rostova_2023, ibrahim2024smart}.\n\n"
        "## 2. Background & Literature Synthesis\n\n"
        "Syndicate signaling shapes crowdfunding outcomes \\cite{rostova_2023}, while smart Islamic "
        "contracts expand agrotech inclusion \\cite{ibrahim2024smart}.\n\n"
        "## 3. Problem Statement & Research Gap\n\n"
        "Fragmented risk-sharing limits MSME survival \\cite{rostova_2023}.\n\n"
        "## 4. Research Questions, Objectives & Alignment Matrix\n\n"
        "- **RQ1:** How does signaling reduce adverse selection?\n"
        "- **RO1:** To formulate a multi-dimensional signaling index.\n\n"
        "| RQ | RO | Data Source / Sample | Method & Analysis | Expected Output |\n"
        "| :---: | :---: | :--- | :--- | :--- |\n"
        "| **RQ1** | **RO1** | 500 MSMEs (40% rural) | 2SLS & Hazard_Model | Q1 Paper #1 |\n\n"
        "## 5. Comprehensive Research Methodology\n\n"
        "Sequential econometric & experimental design \\cite{ibrahim2024smart}.\n\n"
        "```mermaid\n"
        f"{flowchart_mmd.strip()}\n"
        "```\n\n"
        "## 6. Project Schedule, Gantt Chart & Milestones\n\n"
        "24-month execution across WP1 & WP2.\n\n"
        "```mermaid\n"
        f"{timeline_mmd.strip()}\n"
        "```\n\n"
        "## 7. Expected Outcomes, KPIs & National/Academic Impact\n\n"
        "Produces 2 Q1 papers & 1 PhD graduate.\n\n"
        "## 8. Budget Justification Summary\n\n"
        "Total requested: RM248,500 (99.4% of RM250,000 cap; benchmark US$55,000).\n"
    )

    (proj_dir / "grant_rubric.json").write_text(rubric.model_dump_json(indent=2), encoding="utf-8")
    (proj_dir / "selected_idea.json").write_text(idea.model_dump_json(indent=2), encoding="utf-8")
    (proj_dir / "references.bib").write_text(bib_content, encoding="utf-8")
    (proj_dir / "lit_review.md").write_text("Verified review \\cite{rostova_2023}.\n", encoding="utf-8")
    (proj_dir / "research_gap.md").write_text("Verified gap \\cite{ibrahim2024smart}.\n", encoding="utf-8")
    (proj_dir / "research_design.json").write_text(design.model_dump_json(indent=2), encoding="utf-8")
    (proj_dir / "research_design.md").write_text("# Design\n", encoding="utf-8")
    (proj_dir / "flowchart.mmd").write_text(flowchart_mmd, encoding="utf-8")
    (proj_dir / "timeline.mmd").write_text(timeline_mmd, encoding="utf-8")
    (proj_dir / "proposal_v1.md").write_text(proposal_v1_md, encoding="utf-8")
    return proj_dir


class Phase3OfflineMockLLM:
    """Deterministic offline mock for Agent 5 (Reviewer, Reviser, & Polisher)."""

    def __init__(self) -> None:
        self.review_calls: list[int] = []
        self.revision_calls: int = 0
        self.polish_calls: int = 0

    def with_structured_output(self, schema: Any) -> Any:
        parent = self

        class _Invoker:
            def invoke(self, messages: list[Any]) -> Any:
                prompt_text = "\n".join(getattr(m, "content", str(m)) for m in messages)

                if schema is ReviewPanelLLMOutput:
                    m = re.search(r"REVIEW ROUND:\s*(\d+)\s*of\s*3", prompt_text)
                    r_num = int(m.group(1)) if m else (len(parent.review_calls) + 1)
                    parent.review_calls.append(r_num)

                    # Progressive criterion scores across Rounds 1 -> 2 -> 3
                    base_scores = {
                        1: (70.0, 68.0, 72.0, "Major Revisions"),
                        2: (82.0, 80.0, 84.0, "Minor Revisions"),
                        3: (91.0, 90.0, 92.0, "Fundable as is"),
                    }[r_num]
                    s_nov, s_meth, s_imp, verdict = base_scores

                    return ReviewPanelLLMOutput(
                        criterion_scores=[
                            CriterionScore(
                                criterion_name="Scientific Novelty",
                                weight=40.0,
                                score_out_of_100=s_nov,
                                justification=f"Round {r_num} novelty evaluation.",
                            ),
                            CriterionScore(
                                criterion_name="Methodological Rigor",
                                weight=35.0,
                                score_out_of_100=s_meth,
                                justification=f"Round {r_num} methodology evaluation.",
                            ),
                            CriterionScore(
                                criterion_name="Socio-Economic Impact & ROI",
                                weight=25.0,
                                score_out_of_100=s_imp,
                                justification=f"Round {r_num} impact evaluation.",
                            ),
                        ],
                        panel_verdict=verdict,  # type: ignore[arg-type]
                        domain_specialist_critique=[
                            f"Round {r_num}: Sharpen theoretical boundary on hybrid signaling."
                        ],
                        methodologist_critique=[
                            f"Round {r_num}: Specify attrition power calculation for N=500 MSMEs."
                        ],
                        grant_officer_critique=[
                            f"Round {r_num}: Detail open-source policy dissemination KPIs."
                        ],
                        required_fixes=[
                            f"Fix {r_num}.1: Expand power analysis & attrition buffer (15% margin).",
                            f"Fix {r_num}.2: Clarify R&D governance #1 & msme_panel_v{r_num} specification.",
                        ],
                    )

                if schema is ProposalRevisionOutput:
                    is_polish = "FINAL_FEEDBACK" in prompt_text
                    if is_polish:
                        parent.polish_calls += 1
                        tag = "Polished with ASEAN Regulatory Sandbox Highlight"
                    else:
                        parent.revision_calls += 1
                        tag = f"Revised Draft Iteration #{parent.revision_calls}"

                    # Deliberately include `%`, `&`, `_`, `#`, `$` AND a hallucinated citation to test guardrails!
                    revised_md = (
                        f"# Programmable Risk-Sharing & Signaling Protocol ({tag})\n\n"
                        "## 1. Executive Summary\n\n"
                        f"{tag}: Achieves 42% lower default risk & addresses Priority #1 across "
                        "msme_panel_data (benchmark US$55,000) \\cite{rostova_2023, ibrahim2024smart, fake_hallucinated_2099}.\n\n"
                        "## 2. Background & Literature Synthesis\n\n"
                        "Empirical crowdfunding signaling ($\\beta_1 = 0.34, p < 0.01$) builds on "
                        "\\cite{rostova_2023} and **50% co-investment** \\cite{ibrahim2024smart}.\n\n"
                        "## 3. Problem Statement & Research Gap\n\n"
                        "Addresses asymmetric capital rationing & contract rigidity [@rostova_2023; @ghost_ref_2050].\n\n"
                        "## 4. Research Questions, Objectives & Alignment Matrix\n\n"
                        "- **RQ1:** How do hybrid signals cut adverse selection by 25%?\n"
                        "- **RO1:** To formulate a multi-signal crowdfunding index.\n\n"
                        "## 5. Comprehensive Research Methodology\n\n"
                        "Uses 2SLS & Cox hazard estimation on `msme_panel_v2` \\cite{rostova_2023, ibrahim2024smart}.\n\n"
                        "## 6. Project Schedule, Gantt Chart & Milestones\n\n"
                        "24-month schedule across Work Packages #1 & #2.\n\n"
                        "## 7. Expected Outcomes, KPIs & National/Academic Impact\n\n"
                        "Delivers 2 Q1 publications, 1 PhD talent, & open regulatory toolkit.\n\n"
                        "## 8. Budget Justification Summary\n\n"
                        "Total budget RM248,500 (99.4% utilization under RM250,000 cap).\n"
                    )
                    return ProposalRevisionOutput(
                        revised_proposal_md=revised_md,
                        revision_changelog=[
                            f"Applied {tag} methodological & power-analysis enhancements.",
                            "Strengthened KPI verifiability without adding unverified citations.",
                        ],
                    )

                raise AssertionError(f"Unexpected schema requested in Phase 3 mock: {schema}")

        return _Invoker()


# ---------------------------------------------------------------------------
# Unit & Full Phase 3 Graph Tests
# ---------------------------------------------------------------------------


def test_weighted_score_calculation_and_scorecard_generation() -> None:
    # 40% * 70 + 35% * 68 + 25% * 72 = 28 + 23.8 + 18 = 69.80
    scores_r1 = [
        CriterionScore(criterion_name="Novelty", weight=40.0, score_out_of_100=70.0, justification="Good"),
        CriterionScore(criterion_name="Methods", weight=35.0, score_out_of_100=68.0, justification="Solid"),
        CriterionScore(criterion_name="Impact", weight=25.0, score_out_of_100=72.0, justification="Clear"),
    ]
    assert compute_weighted_score(scores_r1) == 69.80

    # Fractional weights: 0.5 * 90 + 0.5 * 80 = 85.00
    scores_frac = [
        CriterionScore(criterion_name="A", weight=0.5, score_out_of_100=90.0, justification="A"),
        CriterionScore(criterion_name="B", weight=0.5, score_out_of_100=80.0, justification="B"),
    ]
    assert compute_weighted_score(scores_frac) == 85.00

    # Zero-weight fallback -> arithmetic mean
    scores_zero = [
        CriterionScore(criterion_name="A", weight=0.0, score_out_of_100=75.0, justification="A"),
        CriterionScore(criterion_name="B", weight=0.0, score_out_of_100=85.0, justification="B"),
    ]
    assert compute_weighted_score(scores_zero) == 80.00

    scorecard_md = format_review_scorecard_markdown(
        [
            {
                "round_number": 1,
                "overall_weighted_score": 69.80,
                "panel_verdict": "Major Revisions",
                "criterion_scores": [c.model_dump() for c in scores_r1],
                "revision_changelog": ["Added power calculation"],
            },
            {
                "round_number": 2,
                "overall_weighted_score": 81.80,
                "panel_verdict": "Minor Revisions",
                "criterion_scores": [c.model_dump() for c in scores_r1],
                "revision_changelog": ["Refined governance matrix"],
            },
            {
                "round_number": 3,
                "overall_weighted_score": 90.90,
                "panel_verdict": "Fundable as is",
                "criterion_scores": [c.model_dump() for c in scores_r1],
                "revision_changelog": ["Polished budget & KPI milestones"],
            },
        ]
    )
    assert "69.80" in scorecard_md
    assert "+12.00" in scorecard_md
    assert "+9.10" in scorecard_md
    assert "`proposal_final.md`" in scorecard_md


def test_escape_latex_preserves_commands_and_escapes_special_chars() -> None:
    sample = (
        "Target 42% R&D efficiency under Priority #1 for msme_panel_v1 (cost US$55,000) "
        "with $\\beta_1 = 0.34, p < 0.01$ and \\textbf{50% & #1 gain} \\cite{rostova_2023, fake_key}."
    )
    escaped = escape_latex(sample, valid_bib_keys={"rostova_2023", "ibrahim2024smart"})

    assert "42\\%" in escaped
    assert "R\\&D" in escaped
    assert "Priority \\#1" in escaped
    assert "msme\\_panel\\_v1" in escaped
    assert "US\\$55,000" in escaped
    # Intentional math & commands preserved intact
    assert "$\\beta_1 = 0.34, p < 0.01$" in escaped
    assert "\\textbf{50\\% \\& \\#1 gain}" in escaped
    # Underscore inside verified \cite{rostova_2023} MUST remain unescaped, and fake_key stripped!
    assert "\\cite{rostova_2023}" in escaped
    assert "fake_key" not in escaped


def test_phase3_three_round_loop_citations_hitl4_polish_and_latex_export(
    tmp_path: Path,
) -> None:
    workspace_dir = tmp_path / "workspace"
    project_id = "phase3_full_test"
    proj_dir = _seed_phase2_workspace(workspace_dir, project_id)
    db_path = workspace_dir / "checkpoints.db"

    from src.graph import load_phase2_workspace_state

    initial_p3_state = load_phase2_workspace_state(project_id, workspace_dir=workspace_dir)
    mock_llm = Phase3OfflineMockLLM()
    config = {"configurable": {"thread_id": project_id}}

    with open_graph(
        db_path=db_path,
        llm=mock_llm,
        compile_pdf=False,
    ) as graph:
        # 1. Invoke Phase 3 -> runs exact 3 rounds (1, 2, 3) and pauses at hitl_approve_final_proposal
        graph.invoke(initial_p3_state, config=config)

        snap_hitl4 = graph.get_state(config)
        assert snap_hitl4.next == ("hitl_approve_final_proposal",)
        assert mock_llm.review_calls == [1, 2, 3], (
            f"Expected exact 3 review rounds [1, 2, 3], got {mock_llm.review_calls}"
        )
        assert mock_llm.revision_calls == 3
        assert snap_hitl4.values["review_round"] == 3

        history = snap_hitl4.values["review_history"]
        assert len(history) == 3
        # Verify exact Python weighted math for each round:
        # R1: 0.40*70 + 0.35*68 + 0.25*72 = 69.80
        # R2: 0.40*82 + 0.35*80 + 0.25*84 = 81.80
        # R3: 0.40*91 + 0.35*90 + 0.25*92 = 90.90
        assert [h["overall_weighted_score"] for h in history] == [69.80, 81.80, 90.90]

        # Check all intermediate & final files exist
        for expected in (
            "review_round_1.json",
            "review_round_1.md",
            "review_round_2.json",
            "review_round_2.md",
            "review_round_3.json",
            "review_round_3.md",
            "proposal_v2.md",
            "proposal_v3.md",
            "proposal_final.md",
            "review_scorecard.md",
        ):
            assert (proj_dir / expected).exists(), f"Missing expected artifact: {expected}"

        # Verify strict \cite{key} integrity across all 3 revised drafts
        bib_keys = parse_bib_keys_from_file(proj_dir / "references.bib")
        assert bib_keys == {"rostova_2023", "ibrahim2024smart"}

        for draft_name in ("proposal_v2.md", "proposal_v3.md", "proposal_final.md"):
            draft_text = (proj_dir / draft_name).read_text(encoding="utf-8")
            cites = extract_cite_keys(draft_text)
            assert len(cites) >= 2
            for key in cites:
                assert key in bib_keys, f"Unverified citation '{key}' leaked into {draft_name}!"
            assert "fake_hallucinated_2099" not in draft_text
            assert "ghost_ref_2050" not in draft_text

        # 2. Request 1 manual polish pass at HITL Checkpoint 4
        graph.invoke(
            Command(
                resume={
                    "approved": False,
                    "feedback": "Highlight ASEAN Regulatory Sandbox in the Executive Summary.",
                }
            ),
            config=config,
        )
        snap_after_polish = graph.get_state(config)
        assert snap_after_polish.next == ("hitl_approve_final_proposal",)
        assert mock_llm.polish_calls == 1
        assert mock_llm.review_calls == [1, 2, 3], "3-round review must NOT re-run during polish!"
        assert "ASEAN Regulatory Sandbox Highlight" in (
            proj_dir / "proposal_final.md"
        ).read_text(encoding="utf-8")

        # 3. Approve HITL Checkpoint 4 -> exports proposal.tex & README_LATEX.md -> reaches END
        final_state = graph.invoke(Command(resume={"approved": True}), config=config)
        assert graph.get_state(config).next == ()
        assert final_state["final_approved"] is True
        assert final_state["current_stage"] == "phase_3_complete"

        tex_path = proj_dir / "proposal.tex"
        readme_path = proj_dir / "README_LATEX.md"
        assert tex_path.exists()
        assert readme_path.exists()
        assert "Overleaf" in readme_path.read_text(encoding="utf-8")

        tex_content = tex_path.read_text(encoding="utf-8")
        balanced, msg = check_balanced_latex_environments(tex_content)
        assert balanced, f"Unbalanced LaTeX tags in proposal.tex: {msg}"

        # Check LaTeX special character escaping, TikZ flowchart, booktabs tables, & citations
        assert "42\\%" in tex_content
        assert "Priority \\#1" in tex_content
        assert "msme\\_panel\\_data" in tex_content
        assert "\\includegraphics[width=\\textwidth]{figures/research_flowchart.png}" in tex_content
        assert "\\toprule" in tex_content and "\\bottomrule" in tex_content
        assert "\\bibliography{references}" in tex_content
        assert "\\cite{rostova_2023, ibrahim2024smart}" in tex_content
        assert "fake_hallucinated_2099" not in tex_content


def test_cli_start_phase3_and_graceful_missing_pdflatex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace_dir = tmp_path / "workspace"
    project_id = "cli_phase3_proj"
    _seed_phase2_workspace(workspace_dir, project_id)
    db_path = workspace_dir / "checkpoints.db"

    monkeypatch.setenv("WORKSPACE_DIR", str(workspace_dir))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(db_path))

    # Simulate an environment where `pdflatex` is NOT installed -> must skip gracefully without error
    monkeypatch.setattr("src.agents.latex_exporter.shutil.which", lambda cmd: None)

    mock_llm = Phase3OfflineMockLLM()

    def patched_open(*, db_path: Any = None, **_: Any):
        return open_graph(db_path=db_path, llm=mock_llm, compile_pdf=True)

    user_inputs = iter(["A"])  # Approve HITL Checkpoint 4
    monkeypatch.setattr(cli_main, "open_phase1_graph", patched_open)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(user_inputs))

    exit_code = cli_main.main(["--start-phase3", "--project-id", project_id])
    assert exit_code == 0

    out = capsys.readouterr().out
    assert "[Review Committee — Round 1/3]" in out
    assert "[Review Committee — Round 2/3]" in out
    assert "[Review Committee — Round 3/3]" in out
    assert "HITL CHECKPOINT 4" in out
    assert "PHASE 3 COMPLETE" in out
    assert (workspace_dir / project_id / "proposal.tex").exists()
    assert (workspace_dir / project_id / "README_LATEX.md").exists()
