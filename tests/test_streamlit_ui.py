"""Headless Streamlit `AppTest` & state bridge suite verifying the Guided Phase Wizard UI."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

import src.ui.state_bridge as state_bridge
from src.config import PROJECT_ROOT
from src.graph import open_graph
from src.state import (
    CriterionScore,
    GrantAnalystOutput,
    IMRaDManuscriptOutput,
    ProposalDraftOutput,
    ProposalRevisionOutput,
    ResearchDesign,
    ResultFinding,
    ReviewPanelLLMOutput,
)
from src.ui.state_bridge import (
    extract_uploaded_results_notes,
    inspect_project,
    list_workspace_projects,
    save_direct_markdown_file,
)
from tests.test_phase1 import _create_synthetic_grant_pdf
from tests.test_phase2 import Phase2OfflineMockLLM, _verified_papers
from tests.test_phase3 import _seed_phase2_workspace


class FullPipelineMockLLM:
    """Unified offline mock LLM supporting Phases 1, 2, 3, & 4 for Streamlit UI testing."""

    def __init__(self) -> None:
        self._p2 = Phase2OfflineMockLLM()
        self._round = 0

    def with_structured_output(self, schema: Any) -> Any:
        parent = self
        if schema in {
            GrantAnalystOutput,
            ResearchDesign,
            ProposalDraftOutput,
        } or schema.__name__ in {"SearchQueryPlan", "LiteratureDraftOutput", "GapRefinementOutput"}:
            return self._p2.with_structured_output(schema)

        class _Invoker:
            def invoke(self, messages: list[Any]) -> Any:
                if schema is ReviewPanelLLMOutput:
                    parent._round = min(3, parent._round + 1)
                    sc = {1: 72.0, 2: 83.0, 3: 92.0}[parent._round]
                    verdict = {
                        1: "Major Revisions",
                        2: "Minor Revisions",
                        3: "Fundable as is",
                    }[parent._round]
                    return ReviewPanelLLMOutput(
                        criterion_scores=[
                            CriterionScore(
                                criterion_name="Scientific Novelty",
                                weight=50.0,
                                score_out_of_100=sc,
                                justification="Strong conceptual contribution.",
                            ),
                            CriterionScore(
                                criterion_name="Methodological Rigor",
                                weight=50.0,
                                score_out_of_100=sc,
                                justification="Clear 2SLS & field-lab validation.",
                            ),
                        ],
                        panel_verdict=verdict,  # type: ignore[arg-type]
                        domain_specialist_critique=["Tighten ASEAN institutional boundary."],
                        methodologist_critique=["Report power sensitivity table."],
                        grant_officer_critique=["Align milestones with Q1 journal cycle."],
                        required_fixes=["Add power sensitivity note."],
                    )

                if schema is ProposalRevisionOutput:
                    return ProposalRevisionOutput(
                        revised_proposal_md=(
                            "# Smart Blended Equity Crowdfunding Architecture\n\n"
                            "## 1. Executive Summary\n\n"
                            "Peer-reviewed proposal \\cite{rostova2023asymmetric, ibrahim2024smart}.\n\n"
                            "## 2. Background, Literature Synthesis & Theoretical Framework\n\n"
                            "Signaling & blended contracts \\cite{rostova2023asymmetric}.\n\n"
                            "## 5. Comprehensive Research Methodology\n\n"
                            "2SLS & Cox hazards \\cite{ibrahim2024smart}.\n"
                        ),
                        revision_changelog=["Added power sensitivity & KPI schedule clarity."],
                    )

                if schema is IMRaDManuscriptOutput:
                    return IMRaDManuscriptOutput(
                        manuscript_title="Syndicate Signaling in ASEAN Equity Crowdfunding",
                        running_head="Signaling in ASEAN Crowdfunding",
                        abstract="Empirical analysis of 500 ASEAN equity crowdfunding offerings.",
                        keywords=["crowdfunding", "signaling", "Islamic finance", "MSMEs"],
                        introduction_md="Introduction anchored in \\cite{rostova2023asymmetric}.",
                        methods_md="Panel 2SLS specification \\cite{ibrahim2024smart}.",
                        results_findings=[
                            ResultFinding(
                                finding_id="F1",
                                linked_rq_ro="RQ1 / RO1",
                                hypothesis_or_focus="Signaling increases funding success",
                                primary_result="+26.5% completion probability",
                                validation_and_robustness="p < 0.01",
                            ),
                            ResultFinding(
                                finding_id="F2",
                                linked_rq_ro="RQ2 / RO2",
                                hypothesis_or_focus="Mudarabah sharing lowers hazard",
                                primary_result="HR = 0.71",
                                validation_and_robustness="Pre-trend p = 0.68",
                            ),
                            ResultFinding(
                                finding_id="F3",
                                linked_rq_ro="RQ3 / RO3",
                                hypothesis_or_focus="Smart milestones cut moral hazard",
                                primary_result="+18.2% productivity",
                                validation_and_robustness="p = 0.005",
                            ),
                        ],
                        results_md="Empirical results confirm all three hypotheses.",
                        discussion_md="Extends \\cite{rostova2023asymmetric, ibrahim2024smart}.",
                        conclusion_md="Concludes with policy recommendations.",
                        declarations_md="Supported by KPT GET Grant.",
                    )

                raise AssertionError(f"Unexpected schema in UI mock: {schema}")

        return _Invoker()


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def test_state_bridge_inspection_and_uploads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "workspace"
    db = ws / "checkpoints.db"
    monkeypatch.setenv("WORKSPACE_DIR", str(ws))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(db))

    _seed_phase2_workspace(ws, "demo_ui_proj")
    projects = list_workspace_projects()
    assert len(projects) == 1
    assert projects[0].project_id == "demo_ui_proj"
    assert projects[0].badge == "Phase 2 Complete"

    save_direct_markdown_file("demo_ui_proj", "research_gap.md", "# Updated Gap\nCustom edit.")
    assert "Custom edit." in (ws / "demo_ui_proj" / "research_gap.md").read_text(encoding="utf-8")

    pdf_res = _create_synthetic_grant_pdf(tmp_path / "res.pdf")
    extracted = extract_uploaded_results_notes(
        "demo_ui_proj", _FakeUpload("results.pdf", pdf_res.read_bytes())
    )
    assert "RM250,000" in extracted


def test_streamlit_guided_wizard_end_to_end_apptest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    db = ws / "checkpoints.db"
    monkeypatch.setenv("WORKSPACE_DIR", str(ws))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(db))

    mock_llm = FullPipelineMockLLM()

    def _mock_opener(*, db_path: Any = None, max_phase: int = 3, **_: Any):
        return open_graph(
            db_path=db_path or db,
            llm=mock_llm,
            search_fn=lambda qs, lim: _verified_papers(),
            max_phase=max_phase,
            compile_pdf=False,
        )

    monkeypatch.setattr(state_bridge, "DEFAULT_GRAPH_OPENER", _mock_opener)

    at = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=45)
    at.run()
    assert not at.exception

    # 1. Fill intake form using bundled sample_grant.pdf & launch pipeline
    at.checkbox(key="intake_use_sample_pdf").check()
    at.text_input(key="intake_domain").set_value("entrepreneurial finance")
    at.text_input(key="intake_custom_pid").set_value("ui_e2e_proj")
    at.button(key="btn_launch_pipeline").click()
    at.run()
    assert not at.exception

    # Should now be paused at HITL Checkpoint 1 (hitl_select_idea)
    info_1 = inspect_project("ui_e2e_proj", graph_opener=_mock_opener)
    assert info_1.active_checkpoint == "hitl_select_idea"

    # 2. Confirm Idea #1 at Gate 1 -> advances to HITL Checkpoint 2 (hitl_approve_gap)
    at.button(key="confirm_idea_ui_e2e_proj").click()
    at.run()
    assert not at.exception
    assert inspect_project("ui_e2e_proj", graph_opener=_mock_opener).active_checkpoint == "hitl_approve_gap"

    # 3. Test Dual-Mode Direct Edit toggle at Gate 2, edit research_gap.md, & Approve -> Gate 3
    at.toggle(key="direct_edit_ui_e2e_proj_research_gap.md").set_value(True)
    at.run()
    assert not at.exception
    at.text_area(key="ta_ui_e2e_proj_research_gap.md").set_value(
        "# Edited Research Gap\nResearcher hand-edited gap \\cite{rostova2023asymmetric}."
    )
    at.button(key="approve_ui_e2e_proj_research_gap.md").click()
    at.run()
    assert not at.exception

    assert "Researcher hand-edited gap" in (
        ws / "ui_e2e_proj" / "research_gap.md"
    ).read_text(encoding="utf-8")
    assert (
        inspect_project("ui_e2e_proj", graph_opener=_mock_opener).active_checkpoint
        == "hitl_approve_design"
    )

    # 4. Approve Design at Gate 3 -> runs Proposal Drafter + 3-Round Review -> Gate 4!
    at.button(key="approve_ui_e2e_proj_research_design.md").click()
    at.run()
    assert not at.exception
    info_4 = inspect_project("ui_e2e_proj", graph_opener=_mock_opener)
    assert info_4.active_checkpoint == "hitl_approve_final_proposal"
    assert len(info_4.review_history) == 3

    # 5. Approve Final Proposal at Gate 4 -> exports proposal.tex & finishes cleanly at Proposal Ready
    at.button(key="approve_ui_e2e_proj_proposal_final.md").click()
    at.run()
    assert not at.exception
    info_p3_done = inspect_project("ui_e2e_proj", graph_opener=_mock_opener)
    assert info_p3_done.active_checkpoint is None
    assert info_p3_done.badge == "Proposal Ready"
    assert (ws / "ui_e2e_proj" / "proposal.tex").exists()
    assert (ws / "ui_e2e_proj" / "proposal_overleaf_bundle.zip").exists()

    # 6. Trigger On-Demand Step 4 IMRaD Manuscript Converter card -> pauses at Gate 5
    at.text_area(key="p4_notes_ui_e2e_proj").set_value(
        "2SLS first-stage F = 34.2; co-investment lifts completion by 26.5% (p < 0.01)."
    )
    at.button(key="run_p4_ui_e2e_proj").click()
    at.run()
    assert not at.exception
    info_5 = inspect_project("ui_e2e_proj", graph_opener=_mock_opener)
    assert info_5.active_checkpoint == "hitl_approve_manuscript"

    # 7. Approve IMRaD Manuscript at Gate 5 -> exports manuscript.tex & manuscript_overleaf_bundle.zip
    at.button(key="approve_ui_e2e_proj_manuscript_imrad.md").click()
    at.run()
    assert not at.exception
    info_p4_done = inspect_project("ui_e2e_proj", graph_opener=_mock_opener)
    assert info_p4_done.active_checkpoint is None
    assert info_p4_done.badge == "IMRaD Ready"
    assert (ws / "ui_e2e_proj" / "manuscript.tex").exists()
    assert (ws / "ui_e2e_proj" / "manuscript_overleaf_bundle.zip").exists()
