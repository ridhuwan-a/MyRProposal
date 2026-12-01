"""Offline automated pytest suite for Phase 2 (Research Architect, HITL Checkpoint 3, Proposal Drafter, & CLI)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pymupdf as fitz
import pytest
from langgraph.types import Command

import main as cli_main
from src.agents.lit_reviewer import (
    DraftedGap,
    LiteratureDraftOutput,
    SearchQueryPlan,
    extract_cite_keys,
)
from src.agents.research_architect import (
    parse_bib_keys_from_file,
    sanitize_flowchart_mermaid,
    sanitize_gantt_mermaid,
    validate_and_normalize_research_design,
)
from src.graph import open_phase1_graph, open_phase2_graph as open_graph
from src.state import (
    AlignmentMapping,
    EvaluationCriterion,
    GrantAnalystOutput,
    GrantRubric,
    MethodologyDesign,
    MilestoneItem,
    PaperRecord,
    ProjectIdea,
    ProposalDraftOutput,
    ResearchDesign,
    ResearchObjective,
    ResearchQuestion,
)


# ---------------------------------------------------------------------------
# Test Fixtures & Mock LLM
# ---------------------------------------------------------------------------


def _create_synthetic_pdf(pdf_path: Path) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "MINISTRY OF HIGHER EDUCATION — GET GRANT\n"
        "Ceiling: RM250,000 | Duration: 24 months\n"
        "Evaluation: Novelty (40%), Methodology (30%), Impact (30%)",
    )
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def _verified_papers() -> list[PaperRecord]:
    return [
        PaperRecord(
            paper_id="S2-101",
            source_api="semantic_scholar",
            title="Asymmetric Information in Equity Crowdfunding Syndicates",
            abstract="Investigates signaling and syndicate co-investment in equity crowdfunding.",
            year=2023,
            authors=["Elena Rostova", "Marcus Vance"],
            citation_count=62,
            doi="10.1016/j.jfineco.2023.01.005",
            url="https://doi.org/10.1016/j.jfineco.2023.01.005",
            venue="Journal of Financial Economics",
            bibtex_key="rostova2023asymmetric",
            bibtex=(
                "@article{rostova2023asymmetric,\n"
                "  author = {Elena Rostova and Marcus Vance},\n"
                "  title = {{Asymmetric Information in Equity Crowdfunding Syndicates}},\n"
                "  journal = {Journal of Financial Economics},\n"
                "  year = {2023},\n"
                "  doi = {10.1016/j.jfineco.2023.01.005}\n"
                "}"
            ),
        ),
        PaperRecord(
            paper_id="W202499",
            source_api="openalex",
            title="Smart Sukuk and Blended Risk-Sharing for ASEAN Agrotech Ventures",
            abstract="Evaluates programmable risk-sharing instruments for smallholder agrotech MSMEs.",
            year=2024,
            authors=["Farid Ibrahim", "Nurul Huda"],
            citation_count=28,
            doi="10.1007/s11187-024-00888-1",
            url="https://doi.org/10.1007/s11187-024-00888-1",
            venue="Small Business Economics",
            bibtex_key="ibrahim2024smart",
            bibtex=(
                "@article{ibrahim2024smart,\n"
                "  author = {Farid Ibrahim and Nurul Huda},\n"
                "  title = {{Smart Sukuk and Blended Risk-Sharing for ASEAN Agrotech Ventures}},\n"
                "  journal = {Small Business Economics},\n"
                "  year = {2024},\n"
                "  doi = {10.1007/s11187-024-00888-1}\n"
                "}"
            ),
        ),
    ]


def _make_sample_research_design(
    *,
    refined: bool = False,
    include_unquoted_mermaid: bool = True,
) -> ResearchDesign:
    iv_tag = " with Instrumental Variables (2SLS) robustness" if refined else ""
    flowchart_raw = (
        "```mermaid\n"
        "flowchart TD\n"
        "    P1[Phase 1: Archival ECF & MSME Data (N=500)] --> P2[Phase 2: Econometric & ML Modeling]\n"
        "    P2 --> P3{Validation: Out-of-Sample & Sandbox}\n"
        "    P3 --> P4[Phase 3: Policy Toolkit & Journal Outputs]\n"
        "```"
        if include_unquoted_mermaid
        else 'flowchart TD\n    A["Phase 1"] --> B["Phase 2"]'
    )
    gantt_raw = (
        "```mermaid\n"
        "gantt\n"
        "    title Project Schedule: 24-Month GET Grant\n"
        "    dateFormat YYYY-MM-DD\n"
        "    section Work Package 1: Data & Theory\n"
        "    Dataset Construction & Ethics: wp1, 2027-01-01, 180d\n"
        "    section Work Package 2: Modeling & Validation\n"
        "    Econometric Estimation & Sandbox Trial: wp2, 2027-07-01, 365d\n"
        "    section Work Package 3: Dissemination\n"
        "    Manuscripts & Policy Briefs: wp3, 2028-07-01, 180d\n"
        "```"
    )

    return ResearchDesign(
        problem_statement=(
            "Fragmented signaling in equity crowdfunding \\cite{rostova2023asymmetric, fake2099ghost} "
            "and rigid collateral rules constrain ASEAN agrotech MSMEs \\cite{ibrahim2024smart}."
        ),
        research_questions=[
            ResearchQuestion(
                rq_id="RQ1",
                question="How do hybrid signaling mechanisms reduce adverse selection in MSME equity crowdfunding?",
            ),
            ResearchQuestion(
                rq_id="RQ2",
                question=f"To what extent do blended risk-sharing contracts improve post-campaign survival{iv_tag}?",
            ),
            ResearchQuestion(
                rq_id="RQ3",
                question="How can algorithmic governance protocols optimize milestone-based capital disbursement?",
            ),
        ],
        research_objectives=[
            ResearchObjective(
                ro_id="RO1",
                rq_id="RQ1",
                objective="To formulate a multi-dimensional investor signaling model for ASEAN equity crowdfunding.",
            ),
            ResearchObjective(
                ro_id="RO2",
                rq_id="RQ2",
                objective=f"To empirically evaluate blended risk-sharing effects on venture survival{iv_tag}.",
            ),
            ResearchObjective(
                ro_id="RO3",
                rq_id="RQ3",
                objective="To validate a milestone-gated smart disbursement framework via field simulation.",
            ),
        ],
        alignment_matrix=[
            AlignmentMapping(
                rq_id="RQ1",
                ro_id="RO1",
                data_source_or_sample="10 licensed ASEAN ECF platforms (2019-2026, N=500 campaigns)",
                method_and_analysis="Panel structural equation & signaling hazard models",
                expected_output="Q1 Journal Article #1 + Validated Signaling Index",
            ),
            AlignmentMapping(
                rq_id="RQ2",
                ro_id="RO2",
                data_source_or_sample="Matched MSME registry & Islamic crowdfunding cohort",
                method_and_analysis=f"Difference-in-differences{iv_tag} & survival analysis",
                expected_output="Q1 Journal Article #2 + Empirical Dataset",
            ),
            AlignmentMapping(
                rq_id="RQ3",
                ro_id="RO3",
                data_source_or_sample="120 institutional & angel investors in lab-in-the-field experiment",
                method_and_analysis="Randomized mechanism design & smart-contract simulation",
                expected_output="Open-Source Governance Blueprint + Policy Whitepaper",
            ),
        ],
        methodology=MethodologyDesign(
            overview_and_paradigm=(
                "Sequential mixed-methods econometrics and mechanism-design paradigm building on "
                "\\cite{rostova2023asymmetric, unverified2050bad}."
            ),
            sampling_and_data_collection="Stratified census of 500 Malaysian & Indonesian ECF offerings.",
            instruments_variables_or_architecture="Signaling scorecards, Mudarabah ratio parameters, survival hazard.",
            analytical_techniques=f"Cox proportional hazards, DiD{iv_tag}, and Bayesian hierarchical modeling.",
            ethical_considerations="Institutional Review Board (IRB) clearance and PDPA anonymization.",
            risk_mitigation="Secondary registry fallback if platform API schemas change.",
        ),
        milestones=[
            MilestoneItem(
                milestone_id="M1",
                title="Ethics Approval & Panel Dataset Assembly",
                target_period="Month 6 (Q2)",
                deliverables="Cleaned 500-campaign dataset & IRB certificate",
                kpi_link="PhD Student Confirmation",
            ),
            MilestoneItem(
                milestone_id="M2",
                title="Signaling & Blended Finance Econometric Models",
                target_period="Month 12 (Q4)",
                deliverables="Working Paper #1 submitted to Q1 journal",
                kpi_link="Indexed Journal Publication #1",
            ),
            MilestoneItem(
                milestone_id="M3",
                title="Lab-in-the-Field Governance Experiment",
                target_period="Month 18 (Q6)",
                deliverables="Experimental validation report & prototype ruleset",
                kpi_link="Intellectual Property / Copyright Filing",
            ),
            MilestoneItem(
                milestone_id="M4",
                title="Final Synthesis, Policy Toolkit & Manuscript #2",
                target_period="Month 24 (Q8)",
                deliverables="Final grant report, policy brief, Manuscript #2",
                kpi_link="Indexed Journal Publication #2 & PhD Thesis Submission",
            ),
        ],
        flowchart_mermaid=flowchart_raw,
        gantt_mermaid=gantt_raw,
    )


class Phase2OfflineMockLLM:
    """Offline mock LLM handling Phase 1 & Phase 2 structured schemas with call tracking."""

    def __init__(self) -> None:
        self.counts = {
            "grant_analyst": 0,
            "query_plan": 0,
            "lit_synthesis": 0,
            "architect_or_refine": 0,
            "proposal_drafter": 0,
        }
        self.last_architect_prompt = ""

    def with_structured_output(self, schema: Any) -> Any:
        parent = self

        class _Invoker:
            def invoke(self, messages: list[Any]) -> Any:
                prompt_text = "\n".join(getattr(m, "content", str(m)) for m in messages)

                if schema is GrantAnalystOutput:
                    parent.counts["grant_analyst"] += 1
                    rubric = GrantRubric(
                        grant_title="Exploratory & Transformative Grant (GET)",
                        funding_agency="KPT Malaysia",
                        program_or_call_id="GET-2026",
                        budget_ceiling="RM250,000",
                        project_duration="24 months",
                        thematic_priorities=["FinTech & Islamic Finance", "MSME Resilience"],
                        mandatory_sections=[
                            "Executive Summary",
                            "Literature Review & Gap",
                            "Objectives & Methodology",
                            "Schedule & Budget",
                        ],
                        expected_outputs_kpis=["2 Q1 Publications", "1 PhD Graduate"],
                        evaluation_criteria=[
                            EvaluationCriterion(
                                name="Novelty",
                                weight="40%",
                                description="Transformative conceptual leap.",
                            ),
                            EvaluationCriterion(
                                name="Methodology",
                                weight="30%",
                                description="Rigorous empirical & analytical design.",
                            ),
                            EvaluationCriterion(
                                name="Impact",
                                weight="30%",
                                description="National socio-economic value.",
                            ),
                        ],
                        key_keywords=["equity crowdfunding", "blended finance"],
                        summary="Funds high-impact 24-month exploratory research.",
                    )
                    ideas = [
                        ProjectIdea(
                            idea_id=f"IDEA-{i}",
                            title=f"Blended Crowdfunding Protocol #{i}",
                            target_theme="FinTech & Islamic Finance",
                            core_concept=f"Exploratory concept #{i} for MSME crowdfunding.",
                            rubric_alignment="Aligned with GET novelty and KPIs.",
                            preliminary_keywords=["crowdfunding", "sukuk", "msme"],
                            estimated_duration_and_scope="24 months",
                        )
                        for i in range(1, 4)
                    ]
                    return GrantAnalystOutput(grant_rubric=rubric, proposed_ideas=ideas)

                if schema is SearchQueryPlan:
                    parent.counts["query_plan"] += 1
                    return SearchQueryPlan(
                        queries=[
                            "equity crowdfunding asymmetric signaling",
                            "blended islamic finance agrotech msme",
                            "smart contract venture governance",
                        ]
                    )

                if schema is LiteratureDraftOutput:
                    parent.counts["lit_synthesis"] += 1
                    return LiteratureDraftOutput(
                        state_of_the_art_markdown=(
                            "### Crowdfunding & Blended Risk Sharing\n"
                            "Syndicate signals mitigate adverse selection \\cite{rostova2023asymmetric}, "
                            "while programmable risk-sharing supports ASEAN MSMEs \\cite{ibrahim2024smart}."
                        ),
                        key_themes=["Signaling", "Blended Islamic Finance", "Smart Governance"],
                        identified_gaps=[
                            DraftedGap(
                                gap_id=f"GAP-{i}",
                                title=f"Research Gap #{i}",
                                description="Unresolved mechanism \\cite{rostova2023asymmetric, ibrahim2024smart}.",
                                supporting_bibtex_keys=["rostova2023asymmetric", "ibrahim2024smart"],
                                alignment_with_grant="Matches GET priority.",
                                novelty_rationale="First integrated protocol.",
                                feasibility_notes="24-month archival + lab scope.",
                            )
                            for i in range(1, 4)
                        ],
                        recommended_focus="Focus on GAP-1 \\cite{rostova2023asymmetric}.",
                    )

                if schema is ResearchDesign:
                    parent.counts["architect_or_refine"] += 1
                    parent.last_architect_prompt = prompt_text
                    is_refinement = "DESIGN_FEEDBACK" in prompt_text
                    return _make_sample_research_design(refined=is_refinement)

                if schema is ProposalDraftOutput:
                    parent.counts["proposal_drafter"] += 1
                    # Deliberately inject hallucinated citations alongside valid ones to test Agent 4 guardrail!
                    return ProposalDraftOutput(
                        proposal_title="Smart Blended Equity Crowdfunding Architecture for ASEAN MSMEs",
                        executive_summary=(
                            "This 24-month GET proposal addresses asymmetric signaling "
                            "\\cite{rostova2023asymmetric} and blended risk-sharing \\cite{ibrahim2024smart}."
                        ),
                        background_and_literature_synthesis=(
                            "Prior entrepreneurial finance studies establish strong syndicate signaling "
                            "\\cite{rostova2023asymmetric, fabricated2099citation} and Islamic blended "
                            "structures [@ibrahim2024smart; @nonexistent2028key]."
                        ),
                        problem_statement_and_research_gap=(
                            "Despite rapid platform growth \\cite{rostova2023asymmetric}, smallholder MSMEs "
                            "face severe post-campaign governance friction \\cite{ibrahim2024smart, bogus1999ref}."
                        ),
                        research_questions_and_objectives_narrative=(
                            "Three 1-to-1 coupled Research Questions and Objectives structure the inquiry."
                        ),
                        comprehensive_methodology_narrative=(
                            "Building on empirical crowdfunding specifications \\cite{rostova2023asymmetric}, "
                            "we combine panel econometrics with lab-in-the-field validation \\cite{ibrahim2024smart}."
                        ),
                        project_schedule_and_governance_narrative=(
                            "Executed over 24 months across 3 work packages and 4 milestones (M1-M4)."
                        ),
                        expected_outcomes_impact_and_kpis=(
                            "Delivers 2 Q1 journal publications, 1 PhD graduate, and an open policy toolkit."
                        ),
                        budget_justification_summary=(
                            "Total requested budget of RM248,000 within the RM250,000 GET ceiling "
                            "(Vote 11000 GRA stipend, Vote 21000 domestic fieldwork, Vote 29000 data services)."
                        ),
                    )

                raise AssertionError(f"Unexpected structured schema: {schema}")

        return _Invoker()


# ---------------------------------------------------------------------------
# Unit & Pipeline Tests
# ---------------------------------------------------------------------------


def test_rq_ro_one_to_one_alignment_validation() -> None:
    valid_keys = {"rostova2023asymmetric", "ibrahim2024smart"}
    raw_design = _make_sample_research_design()

    # Check normalization & stripping of hallucinated citation in problem_statement / methodology
    normalized = validate_and_normalize_research_design(raw_design, valid_keys)
    assert len(normalized.research_questions) == 3
    assert len(normalized.research_objectives) == 3
    assert len(normalized.alignment_matrix) == 3
    assert "fake2099ghost" not in normalized.problem_statement
    assert "unverified2050bad" not in normalized.methodology.overview_and_paradigm
    assert "\\cite{rostova2023asymmetric}" in normalized.problem_statement

    for idx, (rq, ro, row) in enumerate(
        zip(
            normalized.research_questions,
            normalized.research_objectives,
            normalized.alignment_matrix,
        ),
        start=1,
    ):
        assert rq.rq_id == f"RQ{idx}"
        assert ro.ro_id == f"RO{idx}"
        assert ro.rq_id == f"RQ{idx}"
        assert ro.objective.startswith("To ")
        assert row.rq_id == f"RQ{idx}" and row.ro_id == f"RO{idx}"

    # Mismatched RQ vs RO count must fail validation
    broken_count = raw_design.model_copy(
        update={"research_objectives": raw_design.research_objectives[:2]}
    )
    with pytest.raises(ValueError, match="RQ-RO 1-to-1 alignment failed"):
        validate_and_normalize_research_design(broken_count, valid_keys)

    # Misaligned RO->RQ reference must fail validation
    bad_ro = raw_design.research_objectives[1].model_copy(update={"rq_id": "RQ3"})
    broken_ref = raw_design.model_copy(
        update={
            "research_objectives": [
                raw_design.research_objectives[0],
                bad_ro,
                raw_design.research_objectives[2],
            ]
        }
    )
    with pytest.raises(ValueError, match="expected 1-to-1 match"):
        validate_and_normalize_research_design(broken_ref, valid_keys)


def test_mermaid_syntax_hygiene_flowchart_and_gantt() -> None:
    raw_flowchart = (
        "```mermaid\n"
        "graph LR\n"
        "    N1[Phase 1: Data Collection (N=500) & Cleaning] --> N2( Econometric / ML Model: 2SLS )\n"
        "    N2 --> N3{Decision: p < 0.05?}\n"
        "```"
    )
    clean_fc = sanitize_flowchart_mermaid(raw_flowchart)
    assert "```" not in clean_fc
    assert clean_fc.startswith("flowchart TD\n")
    assert 'N1["Phase 1: Data Collection (N=500) & Cleaning"]' in clean_fc
    assert 'N2(["Econometric / ML Model: 2SLS"])' in clean_fc
    assert 'N3{"Decision: p < 0.05?"}' in clean_fc

    raw_gantt = (
        "```mermaid\n"
        "gantt\n"
        "    title Schedule: 24 Months\n"
        "    section Phase 1: Setup\n"
        "    WP1: Data & IRB :a1, 2027-01-01, 180d\n"
        "```"
    )
    clean_gt = sanitize_gantt_mermaid(raw_gantt)
    assert "```" not in clean_gt
    assert clean_gt.startswith("gantt\n")
    assert "dateFormat YYYY-MM-DD" in clean_gt
    assert "section Phase 1 - Setup" in clean_gt
    assert "WP1 - Data & IRB :a1, 2027-01-01, 180d" in clean_gt


def test_phase2_full_graph_design_hitl_refinement_and_proposal_citation_guardrail(
    tmp_path: Path,
) -> None:
    pdf_file = _create_synthetic_pdf(tmp_path / "grant.pdf")
    workspace_dir = tmp_path / "workspace"
    db_path = workspace_dir / "checkpoints.db"

    mock_llm = Phase2OfflineMockLLM()
    project_id = "phase2_e2e_run"
    config = {"configurable": {"thread_id": project_id}}

    with open_graph(
        db_path=db_path,
        llm=mock_llm,
        search_fn=lambda qs, lim: _verified_papers(),
    ) as graph:
        # 1. Start -> pauses at HITL Checkpoint 1 (hitl_select_idea)
        graph.invoke(
            {
                "project_id": project_id,
                "workspace_dir": str(workspace_dir),
                "grant_pdf_path": str(pdf_file),
                "research_topic": "entrepreneurial finance",
            },
            config=config,
        )
        assert graph.get_state(config).next == ("hitl_select_idea",)

        # 2. Resume HITL 1 -> runs Agent 2A -> hitl_upload_fulltexts -> skip -> Agent 2B -> hitl_approve_gap
        graph.invoke(Command(resume=1), config=config)
        assert graph.get_state(config).next == ("hitl_upload_fulltexts",)
        graph.invoke(Command(resume={"skip": True}), config=config)
        assert graph.get_state(config).next == ("hitl_approve_gap",)

        # 3. Approve HITL 2 -> routes directly into Agent 3 (research_architect) -> pauses at HITL 3!
        graph.invoke(Command(resume={"approved": True}), config=config)
        snap_design_1 = graph.get_state(config)
        assert snap_design_1.next == ("hitl_approve_design",)
        assert mock_llm.counts["architect_or_refine"] == 1
        assert mock_llm.counts["proposal_drafter"] == 0

        proj_dir = workspace_dir / project_id
        for fname in (
            "research_design.json",
            "research_design.md",
            "flowchart.mmd",
            "timeline.mmd",
        ):
            assert (proj_dir / fname).exists(), f"Expected {fname} in project workspace"

        assert (proj_dir / "flowchart.mmd").read_text(encoding="utf-8").startswith("flowchart TD")
        assert (proj_dir / "timeline.mmd").read_text(encoding="utf-8").startswith("gantt")

        # 4. Request 1 design refinement loop at HITL Checkpoint 3
        design_feedback = "Add Instrumental Variables (2SLS) robustness to RO2."
        graph.invoke(
            Command(resume={"approved": False, "feedback": design_feedback}),
            config=config,
        )
        snap_design_2 = graph.get_state(config)
        assert snap_design_2.next == ("hitl_approve_design",)
        assert snap_design_2.values["design_feedback"] == design_feedback
        assert mock_llm.counts["architect_or_refine"] == 2
        assert design_feedback in mock_llm.last_architect_prompt
        assert "Instrumental Variables (2SLS)" in (proj_dir / "research_design.md").read_text(
            encoding="utf-8"
        )

        # 5. Approve HITL Checkpoint 3 -> runs Agent 4 (proposal_drafter) -> finishes at END!
        final_state = graph.invoke(Command(resume={"approved": True}), config=config)
        snap_end = graph.get_state(config)
        assert snap_end.next == ()
        assert final_state["design_approved"] is True
        assert final_state["current_stage"] == "phase_2_complete"
        assert mock_llm.counts["architect_or_refine"] == 2, (
            "research_architect/refine_design must NOT re-run when hitl_approve_design is approved!"
        )
        assert mock_llm.counts["proposal_drafter"] == 1

        # 6. Verify proposal_v1.md content, Mermaid blocks, and strict citation guardrail
        proposal_md = (proj_dir / "proposal_v1.md").read_text(encoding="utf-8")
        assert "```mermaid\nflowchart TD" in proposal_md
        assert "```mermaid\ngantt" in proposal_md

        bib_keys = parse_bib_keys_from_file(proj_dir / "references.bib")
        assert bib_keys == {"rostova2023asymmetric", "ibrahim2024smart"}

        cited_in_proposal = extract_cite_keys(proposal_md)
        assert len(cited_in_proposal) >= 4
        for key in cited_in_proposal:
            assert key in bib_keys, f"Unverified citation key '{key}' leaked into proposal_v1.md!"

        for hallucinated in ("fabricated2099citation", "nonexistent2028key", "bogus1999ref"):
            assert hallucinated not in proposal_md


def test_resume_completed_phase1_project_into_phase2_via_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_file = _create_synthetic_pdf(tmp_path / "grant.pdf")
    workspace_dir = tmp_path / "workspace"
    db_path = workspace_dir / "checkpoints.db"

    monkeypatch.setenv("WORKSPACE_DIR", str(workspace_dir))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(db_path))

    mock_llm = Phase2OfflineMockLLM()
    project_id = "legacy_phase1_proj"
    config = {"configurable": {"thread_id": project_id}}

    # Step 1: Simulate an existing project that completed Phase 1 earlier (stopped at Phase 1 END)
    with open_phase1_graph(
        db_path=db_path,
        llm=mock_llm,
        search_fn=lambda qs, lim: _verified_papers(),
    ) as p1_graph:
        p1_graph.invoke(
            {
                "project_id": project_id,
                "workspace_dir": str(workspace_dir),
                "grant_pdf_path": str(pdf_file),
                "research_topic": "entrepreneurial finance",
            },
            config=config,
        )
        p1_graph.invoke(Command(resume=1), config=config)
        p1_graph.invoke(Command(resume={"skip": True}), config=config)
        p1_graph.invoke(Command(resume={"approved": True}), config=config)
        assert p1_graph.get_state(config).next == ()

    # Step 2: Run main.py with `--project-id legacy_phase1_proj` -> should seamlessly advance into Phase 2!
    def patched_open_full_graph(*, db_path: Any = None, **_: Any):
        return open_graph(
            db_path=db_path,
            llm=mock_llm,
            search_fn=lambda qs, lim: _verified_papers(),
        )

    user_inputs = iter(["A"])  # Approve HITL Checkpoint 3
    monkeypatch.setattr(cli_main, "open_phase1_graph", patched_open_full_graph)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(user_inputs))

    exit_code = cli_main.main(["--project-id", project_id])
    assert exit_code == 0

    out = capsys.readouterr().out
    assert "HITL CHECKPOINT 3" in out
    assert "PHASE 2 COMPLETE" in out
    assert (workspace_dir / project_id / "proposal_v1.md").exists()
