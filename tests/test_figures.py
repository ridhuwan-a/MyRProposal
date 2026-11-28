"""Unit & integration tests for 300-DPI academic PNG figure generation & Overleaf bundle export."""

from __future__ import annotations

import zipfile
from pathlib import Path

from src.agents.latex_exporter import latex_exporter_node
from src.agents.research_architect import research_architect_node
from src.state import (
    AlignmentMapping,
    EvaluationCriterion,
    FlowchartStage,
    GanttTask,
    GrantRubric,
    MethodologyDesign,
    MilestoneItem,
    ProjectIdea,
    ResearchDesign,
    ResearchObjective,
    ResearchQuestion,
)
from src.tools.figure_generator import (
    generate_flowchart_png,
    generate_gantt_png,
    generate_milestones_png,
)
from tests.test_phase3 import _seed_phase2_workspace

PNG_MAGIC_BYTES = b"\x89PNG\r\n\x1a\n"


def _assert_valid_png(path: Path) -> None:
    assert path.exists(), f"Expected PNG file to exist: {path}"
    raw = path.read_bytes()
    assert len(raw) > 5_000, f"Expected non-trivial 300-DPI PNG size, got {len(raw)} bytes"
    assert raw[:8] == PNG_MAGIC_BYTES, f"Invalid PNG magic header on {path}"


def _sample_rich_research_design() -> ResearchDesign:
    return ResearchDesign(
        problem_statement=(
            "Information asymmetry and rigid collateral covenants constrain ASEAN deep-tech "
            "and agrotech MSMEs \\cite{rostova_2023, ibrahim2024smart}."
        ),
        research_questions=[
            ResearchQuestion(
                rq_id="RQ1",
                question="How do multi-dimensional syndicate signals reduce adverse selection in MSME equity crowdfunding?",
            ),
            ResearchQuestion(
                rq_id="RQ2",
                question="To what extent do programmable risk-sharing contracts improve 24-month post-offering survival?",
            ),
            ResearchQuestion(
                rq_id="RQ3",
                question="How effectively do milestone-gated smart disbursements mitigate moral hazard in field experiments?",
            ),
        ],
        research_objectives=[
            ResearchObjective(
                ro_id="RO1",
                rq_id="RQ1",
                objective="To formulate an econometric investor-signaling index across ASEAN crowdfunding platforms.",
            ),
            ResearchObjective(
                ro_id="RO2",
                rq_id="RQ2",
                objective="To empirically evaluate survival hazard reductions under blended Islamic risk-sharing contracts.",
            ),
            ResearchObjective(
                ro_id="RO3",
                rq_id="RQ3",
                objective="To validate a programmable milestone-gated disbursement protocol via a lab-in-the-field trial.",
            ),
        ],
        alignment_matrix=[
            AlignmentMapping(
                rq_id="RQ1",
                ro_id="RO1",
                data_source_or_sample="10 licensed ASEAN ECF platforms (N=600 campaigns, 2019-2026)",
                method_and_analysis="2SLS instrumental variables & panel structural modeling",
                expected_output="Q1 Journal Article #1 + Open Signaling Index",
            ),
            AlignmentMapping(
                rq_id="RQ2",
                ro_id="RO2",
                data_source_or_sample="Matched MSME company registry & Shariah crowdfunding cohort (N=1,200)",
                method_and_analysis="Staggered Difference-in-Differences & Cox proportional hazards",
                expected_output="Q1 Journal Article #2 + Longitudinal Replication Dataset",
            ),
            AlignmentMapping(
                rq_id="RQ3",
                ro_id="RO3",
                data_source_or_sample="160 institutional & angel investors in randomized field experiment",
                method_and_analysis="Incentive-compatible mechanism design & smart-contract simulation",
                expected_output="Regulatory Sandbox Blueprint + Copyrighted Toolkit",
            ),
        ],
        methodology=MethodologyDesign(
            overview_and_paradigm="Three-stage sequential econometric & experimental paradigm.",
            sampling_and_data_collection="Stratified panel across Malaysia, Indonesia, and Singapore.",
            instruments_variables_or_architecture="Lead-investor skin-in-the-game, Mudarabah profit-sharing ratio, survival time.",
            analytical_techniques="2SLS, Callaway-Sant'Anna staggered DiD, Cox frailty models, and Bayesian hierarchical estimation.",
            ethical_considerations="University IRB approval and full PDPA firm-level anonymization.",
            risk_mitigation="Registry administrative linkage if platform API schemas change.",
        ),
        gantt_tasks=[
            GanttTask(
                task_id="T1",
                phase_name="Phase 1: Data & IRB Governance",
                task_name="Ethics Clearance & Multi-Platform ECF Panel Extraction",
                start_month=1,
                end_month=5,
                linked_ro="RO1",
            ),
            GanttTask(
                task_id="T2",
                phase_name="Phase 1: Data & IRB Governance",
                task_name="Administrative Company Registry Matching & Cleaning",
                start_month=3,
                end_month=8,
                linked_ro="RO1-RO2",
            ),
            GanttTask(
                task_id="T3",
                phase_name="Phase 2: Econometric Identification",
                task_name="2SLS Signaling Index & Staggered DiD Survival Estimation",
                start_month=7,
                end_month=15,
                linked_ro="RO1-RO2",
            ),
            GanttTask(
                task_id="T4",
                phase_name="Phase 3: Mechanism & Sandbox Trial",
                task_name="Smart-Contract Prototype & Lab-in-the-Field Experiment (N=160)",
                start_month=13,
                end_month=20,
                linked_ro="RO3",
            ),
            GanttTask(
                task_id="T5",
                phase_name="Phase 4: Policy & Q1 Dissemination",
                task_name="Robustness Synthesis, Policy Whitepaper & Q1 Journal Submissions",
                start_month=19,
                end_month=24,
                linked_ro="All ROs",
            ),
        ],
        milestones=[
            MilestoneItem(
                milestone_id="M1",
                title="IRB Approval & Harmonized ECF Panel",
                target_month=5,
                deliverable="Anonymized 600-campaign relational database",
                kpi_metric="PhD Candidate Research Proposal Defense",
            ),
            MilestoneItem(
                milestone_id="M2",
                title="Signaling & Survival Econometric Benchmark",
                target_month=12,
                deliverable="Working Paper #1 submitted to Q1 Finance Journal",
                kpi_metric="Q1 Indexed Journal Submission #1",
            ),
            MilestoneItem(
                milestone_id="M3",
                title="Experimental Validation of Smart Governance",
                target_month=19,
                deliverable="Validated smart-disbursement simulation & experimental dataset",
                kpi_metric="Software Copyright / IP Filing",
            ),
            MilestoneItem(
                milestone_id="M4",
                title="ASEAN Regulatory Toolkit & Final Synthesis",
                target_month=24,
                deliverable="Policy blueprint + Manuscript #2 submitted",
                kpi_metric="Q1 Indexed Journal Submission #2 & PhD Thesis",
            ),
        ],
        detailed_flowchart_stages=[
            FlowchartStage(
                stage_number=1,
                phase_title="Archival Panel & Registry Linkage",
                linked_rqs_ros="RQ1 / RO1",
                inputs_and_data="10 ASEAN ECF platforms (N=600) + Companies Commission filings (N=1,200)",
                methods_and_models="Fuzzy entity resolution, text-mined disclosure scores, & signaling index",
                validation_or_robustness="IRB compliance audit, variance inflation checks, & selection bias tests",
                key_outputs="Harmonized longitudinal MSME crowdfunding panel",
            ),
            FlowchartStage(
                stage_number=2,
                phase_title="Causal Econometric & Hazard Estimation",
                linked_rqs_ros="RQ1–RQ2 / RO1–RO2",
                inputs_and_data="Harmonized campaign-firm panel with macro & sector controls",
                methods_and_models="2SLS instrumental variables, Callaway-Sant'Anna DiD, & Cox frailty models",
                validation_or_robustness="Weak-instrument F-tests, pre-trend placebo falsification, & Oster bounds",
                key_outputs="Q1 Manuscripts #1 & #2 + Empirical Survival Benchmark",
            ),
            FlowchartStage(
                stage_number=3,
                phase_title="Smart-Disbursement Field Experiment",
                linked_rqs_ros="RQ3 / RO3",
                inputs_and_data="N=160 accredited & retail syndicate investors across 4 treatment arms",
                methods_and_models="Randomized mechanism design & milestone-gated smart-contract simulation",
                validation_or_robustness="Randomization balance, Holm-Bonferroni multiple-testing correction",
                key_outputs="Open-Source ASEAN Regulatory Sandbox Toolkit & IP Filing",
            ),
        ],
        flowchart_mermaid='flowchart TD\n    S1["Stage 1: Panel"] --> S2["Stage 2: 2SLS & DiD"] --> S3["Stage 3: Field Lab"]\n',
        gantt_mermaid=(
            "gantt\n"
            "    title 24-Month Research Schedule\n"
            "    dateFormat YYYY-MM-DD\n"
            "    section Phase 1\n"
            "    Data & IRB :t1, 2027-01-01, 150d\n"
        ),
    )


def test_direct_300_dpi_figure_generators_create_valid_pngs(tmp_path: Path) -> None:
    design = _sample_rich_research_design()
    fig_dir = tmp_path / "figures"

    gantt_png = generate_gantt_png(design.gantt_tasks, 24, fig_dir / "gantt_chart.png")
    ms_png = generate_milestones_png(
        design.milestones, 24, fig_dir / "milestones_roadmap.png"
    )
    fc_png = generate_flowchart_png(
        design.detailed_flowchart_stages, fig_dir / "research_flowchart.png"
    )

    _assert_valid_png(gantt_png)
    _assert_valid_png(ms_png)
    _assert_valid_png(fc_png)


def test_architect_and_latex_exporter_embed_all_three_figures_and_overleaf_zip(
    tmp_path: Path,
) -> None:
    workspace_dir = tmp_path / "workspace"
    project_id = "fig_pipeline_proj"
    proj_dir = _seed_phase2_workspace(workspace_dir, project_id)

    # 1. Run Agent 3 (research_architect_node) with rich structured schedule & flowchart mock
    rich_design = _sample_rich_research_design()

    class _MockArchitectLLM:
        def with_structured_output(self, schema):
            assert schema is ResearchDesign
            return type("_R", (), {"invoke": lambda self, msgs: rich_design})()

    arch_out = research_architect_node(
        {"project_id": project_id, "workspace_dir": str(workspace_dir)},
        llm=_MockArchitectLLM(),
    )

    for key in ("flowchart_png_path", "gantt_png_path", "milestones_png_path"):
        p = Path(arch_out[key])
        _assert_valid_png(p)

    design_md = (proj_dir / "research_design.md").read_text(encoding="utf-8")
    assert "figures/research_flowchart.png" in design_md
    assert "figures/gantt_chart.png" in design_md
    assert "figures/milestones_roadmap.png" in design_md

    # 2. Run Agent 6a (latex_exporter_node) -> verify \includegraphics, \label, \ref, & Overleaf ZIP
    (proj_dir / "proposal_final.md").write_text(
        (proj_dir / "proposal_v1.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    export_out = latex_exporter_node(
        {
            "project_id": project_id,
            "workspace_dir": str(workspace_dir),
            "research_design": arch_out["research_design"],
        },
        compile_pdf=False,
    )

    tex_content = Path(export_out["proposal_tex_path"]).read_text(encoding="utf-8")
    assert "\\includegraphics[width=\\textwidth]{figures/research_flowchart.png}" in tex_content
    assert "\\includegraphics[width=\\textwidth]{figures/gantt_chart.png}" in tex_content
    assert "\\includegraphics[width=\\textwidth]{figures/milestones_roadmap.png}" in tex_content
    assert "\\label{fig:flowchart}" in tex_content and "Figure~\\ref{fig:flowchart}" in tex_content
    assert "\\label{fig:gantt}" in tex_content and "Figure~\\ref{fig:gantt}" in tex_content
    assert "\\label{fig:milestones}" in tex_content and "Figure~\\ref{fig:milestones}" in tex_content

    # 3. Verify proposal_overleaf_bundle.zip contains proposal.tex, references.bib, and all 3 PNGs
    zip_path = Path(export_out["overleaf_bundle_zip_path"])
    assert zip_path.exists() and zip_path.name == "proposal_overleaf_bundle.zip"

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        expected_members = {
            "proposal.tex",
            "references.bib",
            "figures/research_flowchart.png",
            "figures/gantt_chart.png",
            "figures/milestones_roadmap.png",
        }
        assert expected_members.issubset(names), f"Missing zip members: {expected_members - names}"
        for fig_member in (
            "figures/research_flowchart.png",
            "figures/gantt_chart.png",
            "figures/milestones_roadmap.png",
        ):
            assert zf.read(fig_member)[:8] == PNG_MAGIC_BYTES
