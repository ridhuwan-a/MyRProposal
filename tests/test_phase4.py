"""Offline automated pytest suite for Phase 4 (Agent 6b: IMRaD Journal Manuscript Converter & LaTeX Exporter)."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import pytest
from langgraph.types import Command

import main as cli_main
from src.agents.latex_exporter import check_balanced_latex_environments
from src.agents.lit_reviewer import extract_cite_keys
from src.agents.research_architect import parse_bib_keys_from_file
from src.graph import load_phase3_workspace_state, open_phase4_graph
from src.state import IMRaDManuscriptOutput, ResultFinding
from tests.test_phase3 import _seed_phase2_workspace

PNG_MAGIC_BYTES = b"\x89PNG\r\n\x1a\n"


class Phase4OfflineMockLLM:
    """Deterministic offline mock for Agent 6b (`manuscript_converter` & `refine_manuscript`)."""

    def __init__(self) -> None:
        self.convert_calls = 0
        self.refine_calls = 0
        self.last_prompt = ""

    def with_structured_output(self, schema: Any) -> Any:
        parent = self

        class _Invoker:
            def invoke(self, messages: list[Any]) -> Any:
                assert schema is IMRaDManuscriptOutput
                prompt_text = "\n".join(getattr(m, "content", str(m)) for m in messages)
                parent.last_prompt = prompt_text

                is_refine = "MANUSCRIPT_FEEDBACK" in prompt_text
                if is_refine:
                    parent.refine_calls += 1
                    het_sentence = (
                        "Subgroup heterogeneity confirms 38% stronger survival gains for women-led rural MSMEs."
                    )
                else:
                    parent.convert_calls += 1
                    het_sentence = ""

                # Deliberately inject a citation inside abstract & a hallucinated citation in body to test guardrails!
                return IMRaDManuscriptOutput(
                    manuscript_title="Syndicate Signaling and Programmable Risk-Sharing in ASEAN Equity Crowdfunding",
                    running_head="Signaling & Risk-Sharing in ASEAN Crowdfunding",
                    abstract=(
                        "We examine how syndicate investor signaling and programmable risk-sharing contracts "
                        "affect post-campaign MSME survival across 600 ASEAN offerings \\cite{rostova_2023}. "
                        "Using instrumental variables and staggered difference-in-differences, we find a 31% "
                        "reduction in 24-month hazard rates."
                    ),
                    keywords=[
                        "entrepreneurial finance",
                        "equity crowdfunding",
                        "blended Islamic finance",
                        "MSME survival",
                    ],
                    introduction_md=(
                        "Information asymmetry remains a central friction in early-stage entrepreneurial finance "
                        "\\cite{rostova_2023, fake_intro_2099}. Recent work highlights programmable Shariah-compliant "
                        "risk-sharing for smallholder ventures \\cite{ibrahim2024smart}."
                    ),
                    methods_md=(
                        "### Sample and Empirical Identification\n"
                        "We analyze `msme_panel_v2` (N=600 campaigns, 40% rural) using 2SLS ($\\beta_1 = -0.31, p < 0.01$) "
                        "and Cox proportional hazards \\cite{rostova_2023, ibrahim2024smart}."
                    ),
                    results_findings=[
                        ResultFinding(
                            finding_id="F1",
                            linked_rq_ro="RQ1 / RO1",
                            hypothesis_or_focus="Multi-dimensional syndicate signaling reduces adverse selection",
                            primary_result="Lead-investor co-investment (>15%) increases campaign completion by 28.4%",
                            validation_and_robustness="2SLS first-stage F = 34.2, p < 0.01",
                        ),
                        ResultFinding(
                            finding_id="F2",
                            linked_rq_ro="RQ2 / RO2",
                            hypothesis_or_focus="Programmable Mudarabah contracts lower post-offering hazard",
                            primary_result="24-month firm exit hazard declines by 31.0% (HR = 0.69)",
                            validation_and_robustness="Callaway-Sant'Anna staggered DiD pre-trend p = 0.74",
                        ),
                        ResultFinding(
                            finding_id="F3",
                            linked_rq_ro="RQ3 / RO3",
                            hypothesis_or_focus="Milestone-gated smart disbursements curb moral hazard",
                            primary_result="19.5% higher working-capital productivity in randomized trial (N=160)",
                            validation_and_robustness="Holm-Bonferroni adjusted p = 0.004",
                        ),
                    ],
                    results_md=(
                        "Main estimates confirm substantial hazard reductions across all specifications. "
                        f"{het_sentence}".strip()
                    ),
                    discussion_md=(
                        "Our findings extend signaling theory \\cite{rostova_2023} and blended venture governance "
                        "[@ibrahim2024smart; @hallucinated_disc_2088] by demonstrating strong R&D & policy complementarity "
                        "(cost benchmark US$55,000 under Priority #1). "
                        f"{het_sentence}".strip()
                    ),
                    conclusion_md=(
                        "Integrating credible syndicate signals with programmable risk-sharing unlocks resilient MSME capital."
                    ),
                    declarations_md=(
                        "**Funding Acknowledgment:** Supported by Geran Penyelidikan Eksploratori & Transformatif (GET-2026), "
                        "Ministry of Higher Education (KPT). **Competing Interests:** None."
                    ),
                )

        return _Invoker()


def _prepare_phase3_workspace(workspace_dir: Path, project_id: str) -> Path:
    proj_dir = _seed_phase2_workspace(workspace_dir, project_id)
    (proj_dir / "proposal_final.md").write_text(
        (proj_dir / "proposal_v1.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return proj_dir


def test_phase4_graph_imrad_hitl5_refinement_latex_and_overleaf_zip(
    tmp_path: Path,
) -> None:
    workspace_dir = tmp_path / "workspace"
    project_id = "phase4_imrad_run"
    proj_dir = _prepare_phase3_workspace(workspace_dir, project_id)
    db_path = workspace_dir / "checkpoints.db"

    p4_state = load_phase3_workspace_state(
        project_id,
        workspace_dir=workspace_dir,
        target_journal="Journal of Business Venturing",
        research_outputs_notes="2SLS shows 28.4% funding lift; Cox hazard ratio = 0.69 (p < 0.01).",
    )

    mock_llm = Phase4OfflineMockLLM()
    config = {"configurable": {"thread_id": project_id}}

    with open_phase4_graph(
        db_path=db_path,
        llm=mock_llm,
        compile_pdf=False,
    ) as graph:
        # 1. Start Phase 4 -> runs manuscript_converter once & pauses at hitl_approve_manuscript
        graph.invoke(p4_state, config=config)

        snap_hitl5 = graph.get_state(config)
        assert snap_hitl5.next == ("hitl_approve_manuscript",)
        assert mock_llm.convert_calls == 1
        assert mock_llm.refine_calls == 0
        assert "28.4% funding lift" in mock_llm.last_prompt

        ms_json = proj_dir / "manuscript_imrad.json"
        ms_md = proj_dir / "manuscript_imrad.md"
        results_png = proj_dir / "figures" / "manuscript_results_summary.png"
        assert ms_json.exists()
        assert ms_md.exists()
        assert results_png.exists() and results_png.read_bytes()[:8] == PNG_MAGIC_BYTES

        md_text = ms_md.read_text(encoding="utf-8")
        for imrad_heading in (
            "## Abstract",
            "## 1. Introduction",
            "## 2. Data and Methodology",
            "## 3. Results",
            "## 4. Discussion",
            "## 5. Conclusion",
        ):
            assert imrad_heading in md_text

        # Abstract must be stripped of \cite{}, and body must contain ONLY verified bibtex keys!
        abstract_val = snap_hitl5.values["manuscript_data"]["abstract"]
        assert "\\cite" not in abstract_val

        bib_keys = parse_bib_keys_from_file(proj_dir / "references.bib")
        cited = extract_cite_keys(md_text)
        assert len(cited) >= 2
        for k in cited:
            assert k in bib_keys, f"Unverified citation '{k}' leaked into manuscript_imrad.md!"
        assert "fake_intro_2099" not in md_text
        assert "hallucinated_disc_2088" not in md_text

        # 2. Request 1 refinement pass at HITL Checkpoint 5
        feedback = "Add heterogeneity analysis for women-led rural MSMEs."
        graph.invoke(
            Command(resume={"approved": False, "feedback": feedback}),
            config=config,
        )
        snap_refined = graph.get_state(config)
        assert snap_refined.next == ("hitl_approve_manuscript",)
        assert mock_llm.convert_calls == 1, "manuscript_converter must not re-run during refinement!"
        assert mock_llm.refine_calls == 1
        assert "women-led rural MSMEs" in (proj_dir / "manuscript_imrad.md").read_text(
            encoding="utf-8"
        )

        # 3. Approve HITL Checkpoint 5 -> exports manuscript.tex & manuscript_overleaf_bundle.zip -> END
        final_state = graph.invoke(Command(resume={"approved": True}), config=config)
        assert graph.get_state(config).next == ()
        assert final_state["manuscript_approved"] is True
        assert final_state["current_stage"] == "phase_4_complete"

        tex_path = proj_dir / "manuscript.tex"
        zip_path = proj_dir / "manuscript_overleaf_bundle.zip"
        readme_path = proj_dir / "README_MANUSCRIPT_LATEX.md"
        assert tex_path.exists()
        assert zip_path.exists()
        assert readme_path.exists()

        tex_content = tex_path.read_text(encoding="utf-8")
        balanced, msg = check_balanced_latex_environments(tex_content)
        assert balanced, f"Unbalanced LaTeX environments in manuscript.tex: {msg}"

        assert "\\begin{abstract}" in tex_content
        assert "Journal of Business Venturing" in tex_content
        assert "\\includegraphics[width=\\textwidth]{figures/research_flowchart.png}" in tex_content
        assert "\\includegraphics[width=\\textwidth]{figures/manuscript_results_summary.png}" in tex_content
        assert "US\\$55,000" in tex_content
        assert "Priority \\#1" in tex_content
        assert "\\bibliography{references}" in tex_content
        assert "fake_intro_2099" not in tex_content

        with zipfile.ZipFile(zip_path, "r") as zf:
            members = set(zf.namelist())
            expected = {
                "manuscript.tex",
                "references.bib",
                "figures/research_flowchart.png",
                "figures/manuscript_results_summary.png",
            }
            assert expected.issubset(members)


def test_cli_start_phase4_with_results_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace_dir = tmp_path / "workspace"
    project_id = "cli_p4_proj"
    _prepare_phase3_workspace(workspace_dir, project_id)
    db_path = workspace_dir / "checkpoints.db"

    results_file = tmp_path / "empirical_findings.md"
    results_file.write_text(
        "Empirical Findings:\n- F1: 28.4% completion lift (p < 0.01)\n- F2: Hazard ratio 0.69\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("WORKSPACE_DIR", str(workspace_dir))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(db_path))

    mock_llm = Phase4OfflineMockLLM()

    def patched_open_p4(*, db_path: Any = None, **_: Any):
        return open_phase4_graph(db_path=db_path, llm=mock_llm, compile_pdf=False)

    user_inputs = iter(["A"])  # Approve HITL Checkpoint 5
    monkeypatch.setattr(cli_main, "open_phase4_graph", patched_open_p4)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(user_inputs))

    exit_code = cli_main.main(
        [
            "--start-phase4",
            "--project-id",
            project_id,
            "--target-journal",
            "Small Business Economics",
            "--results-file",
            str(results_file),
        ]
    )
    assert exit_code == 0

    out = capsys.readouterr().out
    assert "HITL CHECKPOINT 5" in out
    assert "PHASE 4 COMPLETE" in out
    assert (workspace_dir / project_id / "manuscript.tex").exists()
    assert (workspace_dir / project_id / "manuscript_overleaf_bundle.zip").exists()
