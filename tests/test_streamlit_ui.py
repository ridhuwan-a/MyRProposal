"""Headless Streamlit `AppTest` & state bridge suite verifying the Guided Phase Wizard UI."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import os

import pytest
from streamlit.testing.v1 import AppTest

import src.ui.state_bridge as state_bridge
from src.config import (
    CUSTOM_MODEL_SENTINEL,
    DEFAULT_GEMINI_MODEL,
    PROJECT_ROOT,
    PROVIDER_MODEL_CATALOG,
    create_llm,
)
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
    assert at.selectbox(key="ui_llm_provider").value == "gemini"
    assert at.selectbox(key="ui_model_choice_gemini").value == "gemini-2.5-flash"
    assert any(
        "Research Grant Proposal and Output Crafter" in md.value
        and "Developed by ARA" in md.value
        for md in at.markdown
    )
    assert any("User Guide" in md.value for md in at.markdown)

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

    # 2. Confirm Idea #1 at Gate 1 -> advances to HITL 1b (hitl_upload_fulltexts) -> Skip -> Gate 2 (hitl_approve_gap)
    at.button(key="confirm_idea_ui_e2e_proj").click()
    at.run()
    assert not at.exception
    assert (
        inspect_project("ui_e2e_proj", graph_opener=_mock_opener).active_checkpoint
        == "hitl_upload_fulltexts"
    )
    at.button(key="skip_fulltext_ui_e2e_proj").click()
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
    assert (ws / "ui_e2e_proj" / "proposal.docx").exists()
    assert (ws / "ui_e2e_proj" / "proposal.pdf").exists()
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

    # 7. Approve IMRaD Manuscript at Gate 5 -> exports manuscript.tex, .docx, .pdf, & Overleaf ZIP
    at.button(key="approve_ui_e2e_proj_manuscript_imrad.md").click()
    at.run()
    assert not at.exception
    info_p4_done = inspect_project("ui_e2e_proj", graph_opener=_mock_opener)
    assert info_p4_done.active_checkpoint is None
    assert info_p4_done.badge == "IMRaD Ready"
    assert (ws / "ui_e2e_proj" / "manuscript.tex").exists()
    assert (ws / "ui_e2e_proj" / "manuscript.docx").exists()
    assert (ws / "ui_e2e_proj" / "manuscript.pdf").exists()
    assert (ws / "ui_e2e_proj" / "manuscript_overleaf_bundle.zip").exists()


def test_multi_provider_llm_factory_no_env_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("ZAI_API_KEY", raising=False)

    assert DEFAULT_GEMINI_MODEL == "gemini-2.5-flash"
    assert PROVIDER_MODEL_CATALOG["gemini"][0] == "gemini-2.5-flash"
    assert PROVIDER_MODEL_CATALOG["deepseek"][0] == "deepseek-chat"
    assert PROVIDER_MODEL_CATALOG["qwen"][0] == "qwen-max"
    assert PROVIDER_MODEL_CATALOG["openai"][0] == "gpt-4.1"
    assert PROVIDER_MODEL_CATALOG["anthropic"][0] == "claude-sonnet-4-5"
    assert "Custom Model ID..." in PROVIDER_MODEL_CATALOG["gemini"]

    gem_llm = create_llm(provider="gemini", api_key="AIza-fake-test")
    assert "gemini-2.5-flash" in gem_llm.model
    assert gem_llm.with_structured_output(GrantAnalystOutput) is not None

    ds_llm = create_llm(provider="deepseek", api_key="sk-fake-deepseek")
    assert getattr(ds_llm, "model_name", "") == "deepseek-chat"
    assert ds_llm.with_structured_output(GrantAnalystOutput) is not None

    qwen_llm = create_llm(provider="qwen", api_key="sk-fake-qwen")
    assert getattr(qwen_llm, "model_name", "") == "qwen-max"
    assert qwen_llm.with_structured_output(GrantAnalystOutput) is not None

    zai_llm = create_llm(provider="zai", api_key="zai-fake-key")
    assert getattr(zai_llm, "model_name", "") == "glm-5"
    assert zai_llm.with_structured_output(GrantAnalystOutput) is not None

    oai_llm = create_llm(provider="openai", api_key="sk-fake-openai-key")
    assert getattr(oai_llm, "model_name", "") == "gpt-4.1"
    assert oai_llm.with_structured_output(GrantAnalystOutput) is not None
    assert oai_llm.with_structured_output(ResearchDesign) is not None

    ant_llm = create_llm(provider="anthropic", api_key="sk-ant-fake-key")
    assert getattr(ant_llm, "model", "") == "claude-sonnet-4-5" or getattr(ant_llm, "model_name", "") == "claude-sonnet-4-5"
    assert ant_llm.with_structured_output(GrantAnalystOutput) is not None

    # Critical security guarantee: BYOK keys must NEVER leak into process-global os.environ
    assert "OPENAI_API_KEY" not in os.environ
    assert "ANTHROPIC_API_KEY" not in os.environ
    assert "DEEPSEEK_API_KEY" not in os.environ
    assert "DASHSCOPE_API_KEY" not in os.environ
    assert "ZAI_API_KEY" not in os.environ


def test_cloud_mode_byok_enforcement_and_private_session_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("WORKSPACE_DIR", str(ws))
    monkeypatch.setenv("APP_MODE", "cloud")

    # 1. Without entering an API key in cloud mode, clicking Launch shows a friendly error
    monkeypatch.setattr(state_bridge, "DEFAULT_GRAPH_OPENER", None)
    at_unauth = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=30)
    at_unauth.run()
    assert not at_unauth.exception
    at_unauth.checkbox(key="intake_use_sample_pdf").check()
    at_unauth.text_input(key="intake_domain").set_value("fintech")
    at_unauth.button(key="btn_launch_pipeline").click()
    at_unauth.run()
    assert not at_unauth.exception
    assert any("API key" in err.value for err in at_unauth.error)

    # 2. Friend A selects OpenAI + Custom Model ID + enters own key -> isolated session folder
    mock_llm = FullPipelineMockLLM()
    captured_llms: list[Any] = []

    def _cloud_mock_opener(*, db_path: Any = None, max_phase: int = 3, llm: Any = None, **_: Any):
        captured_llms.append(llm)
        return open_graph(
            db_path=db_path,
            llm=mock_llm,
            search_fn=lambda qs, lim: _verified_papers(),
            max_phase=max_phase,
            compile_pdf=False,
        )

    monkeypatch.setattr(state_bridge, "DEFAULT_GRAPH_OPENER", _cloud_mock_opener)

    friend_a = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=45)
    friend_a.run()
    friend_a.selectbox(key="ui_llm_provider").set_value("openai")
    friend_a.run()
    friend_a.selectbox(key="ui_model_choice_openai").set_value(CUSTOM_MODEL_SENTINEL)
    friend_a.run()
    friend_a.text_input(key="ui_custom_model_openai").set_value("gpt-4.1-mini")
    friend_a.text_input(key="ui_api_key_openai").set_value("sk-friend-a-private-key")
    friend_a.checkbox(key="intake_use_sample_pdf").check()
    friend_a.text_input(key="intake_domain").set_value("islamic fintech")
    friend_a.text_input(key="intake_custom_pid").set_value("friend_a_secret_proj")
    friend_a.button(key="btn_launch_pipeline").click()
    friend_a.run()
    assert not friend_a.exception

    # Friend A's project is stored in its own per-project directory + per-project checkpoints.db
    assert (ws / "friend_a_secret_proj" / "ideas.md").exists()
    assert (ws / "friend_a_secret_proj" / "checkpoints.db").exists()
    assert "friend_a_secret_proj" in friend_a.session_state["my_projects"]
    assert any(obj is not None and getattr(obj, "model_name", "") == "gpt-4.1-mini" for obj in captured_llms)

    # 3. Friend B opens a brand-new browser tab -> CANNOT see Friend A's project or key in sidebar!
    friend_b = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=30)
    friend_b.run()
    assert not friend_b.exception
    assert friend_b.session_state["my_projects"] == []
    sidebar_button_labels = [b.label for b in friend_b.sidebar.button]
    assert not any("friend_a_secret_proj" in lbl for lbl in sidebar_button_labels)


def test_agent_phase_errors_surface_try_again_button_and_recover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("WORKSPACE_DIR", str(ws))
    monkeypatch.setenv("APP_MODE", "local")

    base_llm = FullPipelineMockLLM()
    fail_once_flags = {
        "grant_analyst": True,
        "lit_search": True,
        "research_architect": True,
        "review_round_2": True,
    }
    grant_analyst_calls = 0

    class FlakyMockLLM:
        def with_structured_output(self, schema: Any) -> Any:
            inner = base_llm.with_structured_output(schema)

            class _FlakyInvoker:
                def invoke(self, messages: list[Any]) -> Any:
                    nonlocal grant_analyst_calls
                    if schema is GrantAnalystOutput:
                        grant_analyst_calls += 1
                        if fail_once_flags["grant_analyst"]:
                            fail_once_flags["grant_analyst"] = False
                            raise RuntimeError("429 Quota exceeded on Grant Analyst")
                    elif schema is ResearchDesign and fail_once_flags["research_architect"]:
                        fail_once_flags["research_architect"] = False
                        raise RuntimeError("503 Model overloaded on Research Architect")
                    elif (
                        schema is ReviewPanelLLMOutput
                        and base_llm._round == 1
                        and fail_once_flags["review_round_2"]
                    ):
                        fail_once_flags["review_round_2"] = False
                        raise RuntimeError("Connection reset during Review Round 2")
                    return inner.invoke(messages)

            return _FlakyInvoker()

    flaky_llm = FlakyMockLLM()

    def _flaky_search(qs: list[str], lim: int):
        if fail_once_flags["lit_search"]:
            fail_once_flags["lit_search"] = False
            raise RuntimeError("Upstream literature API timeout")
        return _verified_papers()

    def _flaky_opener(*, db_path: Any = None, max_phase: int = 3, **_: Any):
        return open_graph(
            db_path=db_path,
            llm=flaky_llm,
            search_fn=_flaky_search,
            max_phase=max_phase,
            compile_pdf=False,
        )

    monkeypatch.setattr(state_bridge, "DEFAULT_GRAPH_OPENER", _flaky_opener)

    at = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=45)
    at.run()

    # 1. Phase 1 Launch fails on Agent 1 -> renders error + `btn_retry_phase_retry_proj`
    at.checkbox(key="intake_use_sample_pdf").check()
    at.text_input(key="intake_domain").set_value("fintech")
    at.text_input(key="intake_custom_pid").set_value("retry_proj")
    at.button(key="btn_launch_pipeline").click()
    at.run()
    assert not at.exception
    assert any("429 Quota exceeded on Grant Analyst" in err.value for err in at.error)

    # Click `🔄 Try Again` -> Agent 1 succeeds & pauses at HITL Gate 1!
    at.button(key="btn_retry_phase_retry_proj").click()
    at.run()
    assert not at.exception
    assert inspect_project("retry_proj", graph_opener=_flaky_opener).active_checkpoint == "hitl_select_idea"
    assert grant_analyst_calls == 2

    # 2. Gate 1 confirm fails inside Agent 2A (`lit_search_and_rank`) -> SqliteSaver poised at `('lit_search_and_rank',)`
    at.button(key="confirm_idea_retry_proj").click()
    at.run()
    assert not at.exception
    info_err_p1 = inspect_project("retry_proj", graph_opener=_flaky_opener)
    assert info_err_p1.pending_retry_nodes == ("lit_search_and_rank",)
    assert any("Upstream literature API timeout" in err.value for err in at.error)

    # Click `🔄 Try Again` -> resumes Agent 2A WITHOUT re-running Agent 1 -> pauses at hitl_upload_fulltexts -> skip -> hitl_approve_gap!
    at.button(key="btn_retry_phase_retry_proj").click()
    at.run()
    assert not at.exception
    assert grant_analyst_calls == 2, "Retrying Agent 2A must NOT re-execute Agent 1!"
    assert (
        inspect_project("retry_proj", graph_opener=_flaky_opener).active_checkpoint
        == "hitl_upload_fulltexts"
    )
    at.button(key="skip_fulltext_retry_proj").click()
    at.run()
    assert not at.exception
    assert inspect_project("retry_proj", graph_opener=_flaky_opener).active_checkpoint == "hitl_approve_gap"

    # 3. Gate 2 approve fails inside Agent 3 (`research_architect`) -> click `🔄 Try Again` -> Gate 3
    at.button(key="approve_retry_proj_research_gap.md").click()
    at.run()
    assert not at.exception
    assert inspect_project("retry_proj", graph_opener=_flaky_opener).pending_retry_nodes == (
        "research_architect",
    )
    at.button(key="btn_retry_phase_retry_proj").click()
    at.run()
    assert not at.exception
    assert inspect_project("retry_proj", graph_opener=_flaky_opener).active_checkpoint == "hitl_approve_design"

    # 4. Gate 3 approve fails mid-Phase 3 on Review Round 2 -> click `🔄 Try Again` -> finishes Rounds 2 & 3 -> Gate 4!
    at.button(key="approve_retry_proj_research_design.md").click()
    at.run()
    assert not at.exception
    assert inspect_project("retry_proj", graph_opener=_flaky_opener).pending_retry_nodes == (
        "review_committee",
    )
    at.button(key="btn_retry_phase_retry_proj").click()
    at.run()
    assert not at.exception
    info_gate4 = inspect_project("retry_proj", graph_opener=_flaky_opener)
    assert info_gate4.active_checkpoint == "hitl_approve_final_proposal"
    assert len(info_gate4.review_history) == 3
