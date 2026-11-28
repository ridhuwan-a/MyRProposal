"""Streamlit Dashboard for the Multi-Agent Academic Grant & Publication System (Phases 1-4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import streamlit as st

from src.config import PROJECT_ROOT
from src.state import GraphState
from src.ui.components import (
    inject_academic_styles,
    render_active_hitl_gate,
    render_export_and_artifact_hub,
    render_hero_header,
    render_phase_wizard_stepper,
)
from src.ui.state_bridge import (
    inspect_project,
    list_workspace_projects,
    make_project_id,
    run_new_project_until_pause,
    save_uploaded_grant_pdf,
    save_uploaded_seed_pdfs,
)

def _render_sidebar_project_switcher() -> Optional[str]:
    """Render the left sidebar Project Switcher and return the active `project_id` (or `None` for New)."""
    projects = list_workspace_projects()

    if "selected_project_id" not in st.session_state:
        st.session_state["selected_project_id"] = None

    with st.sidebar:
        st.markdown("### Grant & Manuscript Projects")
        if st.button(
            "➕ Start New Grant Project",
            type="primary" if st.session_state["selected_project_id"] is None else "secondary",
            width="stretch",
            key="btn_new_project",
        ):
            st.session_state["selected_project_id"] = None
            st.rerun()

        st.divider()
        if not projects:
            st.caption("No existing workspace runs yet. Start a new grant project on the right.")
        else:
            st.caption(f"Existing Workspace Runs ({len(projects)})")
            for proj in projects:
                is_selected = st.session_state["selected_project_id"] == proj.project_id
                btn_label = f"{'▶ ' if is_selected else ''}{proj.project_id}\n[{proj.badge}]"
                if st.button(
                    btn_label,
                    type="primary" if is_selected else "secondary",
                    width="stretch",
                    key=f"proj_sel_{proj.project_id}",
                ):
                    st.session_state["selected_project_id"] = proj.project_id
                    st.rerun()

    return st.session_state["selected_project_id"]


def _render_new_project_intake() -> None:
    """Render the Progressive Disclosure New Project Setup Screen."""
    st.subheader("Start a New Academic Grant Proposal")
    st.caption(
        "Upload your funding agency's Grant Call PDF and specify your research domain. Expand Advanced Rigor Settings below to add seed policy/statistical PDFs, philosophical paradigm, theory, datasets, or budget overrides."
    )

    sample_pdf = PROJECT_ROOT / "sample_grant.pdf"
    has_sample = sample_pdf.exists()

    with st.container(border=True):
        grant_upload = st.file_uploader(
            "1. Upload Grant Call / Guideline PDF",
            type=["pdf"],
            key="intake_grant_pdf",
        )
        use_sample = False
        if has_sample and grant_upload is None:
            use_sample = st.checkbox(
                "Use bundled `sample_grant.pdf` (KPT Exploratory & Transformative Grant — GET)",
                value=False,
                key="intake_use_sample_pdf",
            )

        domain = st.text_input(
            "2. Research Domain / Disciplinary Focus",
            placeholder="e.g., Entrepreneurial Finance, AI in Precision Oncology, Renewable Microgrids",
            key="intake_domain",
        )

        col_aim, col_mode = st.columns([2, 1])
        with col_aim:
            overarching_aim = st.text_area(
                "3. Overarching Research Aim (Optional)",
                placeholder="Leave blank to explore 3 diverse flagship ideas, or enter your core research aim...",
                height=85,
                key="intake_aim",
            )
        with col_mode:
            aim_mode_label = st.radio(
                "Aim Handling Mode",
                options=[
                    "Guided (Propose 3 Variations)",
                    "Fast-Track (Sharpen & Skip Gate 1)",
                ],
                key="intake_aim_mode",
            )
            aim_mode = "fast_track" if aim_mode_label.startswith("Fast-Track") else "guided"

        with st.expander("Advanced Academic Rigor & Seed Reference PDFs (Optional)"):
            seed_uploads = st.file_uploader(
                "Upload Seed Reference PDFs (Journal Articles, Policy Blueprints, DOSM/World Bank Statistical Reports)",
                type=["pdf"],
                accept_multiple_files=True,
                key="intake_seed_pdfs",
            )
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                paradigm_choice = st.selectbox(
                    "Philosophical Paradigm",
                    options=[
                        "Auto-Recommend (Justified at Gate 3)",
                        "positivism",
                        "interpretivism",
                        "pragmatism",
                    ],
                    key="intake_paradigm",
                )
                theory = st.text_input(
                    "Guiding Theoretical Lens",
                    placeholder="e.g., Signaling Theory and Institutional Theory",
                    key="intake_theory",
                )
                datasets = st.text_input(
                    "Known Datasets or Target Sample Frame",
                    placeholder="e.g., Securities Commission ECF filings + SME Survey N=300",
                    key="intake_datasets",
                )
            with r_col2:
                c_curr, c_bud = st.columns([1, 2])
                with c_curr:
                    currency = st.text_input("Currency", value="RM", key="intake_currency")
                with c_bud:
                    budget_ceiling = st.number_input(
                        "Budget Ceiling Override (0 = use PDF)",
                        min_value=0.0,
                        value=0.0,
                        step=10000.0,
                        key="intake_budget",
                    )
                duration_months = st.number_input(
                    "Project Duration in Months (0 = use PDF)",
                    min_value=0,
                    max_value=120,
                    value=0,
                    step=6,
                    key="intake_duration",
                )
                team_kpis = st.text_input(
                    "Team Composition & KPI Targets",
                    placeholder="e.g., 1 PI, 2 Co-Is, 1 PhD GRA, 2 Q1 journals",
                    key="intake_team_kpis",
                )

        custom_proj_id = st.text_input(
            "Custom Project ID (Optional — auto-generated if blank)",
            placeholder="e.g., get_fintech_2026",
            key="intake_custom_pid",
        )

        if st.button(
            "🚀 Launch Grant Analysis Pipeline",
            type="primary",
            width="stretch",
            key="btn_launch_pipeline",
        ):
            if grant_upload is None and not use_sample:
                st.error("Please upload a Grant Call PDF (or check `Use bundled sample_grant.pdf`).")
                return

            pdf_name_hint = grant_upload.name if grant_upload is not None else sample_pdf.name
            project_id = (
                custom_proj_id.strip()
                if custom_proj_id.strip()
                else make_project_id(domain, pdf_name_hint)
            )

            if grant_upload is not None:
                pdf_path: Path = save_uploaded_grant_pdf(project_id, grant_upload)
            else:
                pdf_path = sample_pdf

            seed_dir = save_uploaded_seed_pdfs(project_id, list(seed_uploads or []))

            paradigm_val = (
                paradigm_choice
                if paradigm_choice in {"positivism", "interpretivism", "pragmatism"}
                else None
            )

            grant_constraints: Optional[dict[str, Any]] = None
            if budget_ceiling > 0 or duration_months > 0 or team_kpis.strip():
                grant_constraints = {
                    "budget_ceiling": float(budget_ceiling) if budget_ceiling > 0 else None,
                    "currency": currency.strip() or "RM",
                    "duration_months": int(duration_months) if duration_months > 0 else None,
                    "team_and_kpis": team_kpis.strip() or None,
                }

            initial_state: GraphState = {
                "project_id": project_id,
                "thread_id": project_id,
                "grant_pdf_path": str(pdf_path),
                "research_topic": domain.strip(),
                "overarching_aim": overarching_aim.strip() or None,
                "aim_mode": aim_mode,  # type: ignore[typeddict-item]
                "seed_refs_dir": str(seed_dir) if seed_dir else None,
                "paradigm": paradigm_val,  # type: ignore[typeddict-item]
                "theoretical_lens": theory.strip() or None,
                "known_datasets_or_sample": datasets.strip() or None,
                "grant_constraints": grant_constraints,
                "current_stage": "initialized",
            }

            with st.status(
                f"Initializing `{project_id}` & running Agent 1 (Grant Analyst)...",
                expanded=True,
            ) as status:
                logs = run_new_project_until_pause(initial_state)
                if logs.strip():
                    st.code(logs, language="text")
                status.update(label="Ready for review!", state="complete")

            st.session_state["selected_project_id"] = project_id
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Academic Grant & Publication Studio",
        page_icon="🎓",
        layout="wide",
    )
    inject_academic_styles()

    selected_pid = _render_sidebar_project_switcher()

    if not selected_pid:
        render_hero_header()
        _render_new_project_intake()
        return

    info = inspect_project(selected_pid)
    render_hero_header(
        subtitle=f"Project: {info.project_id}  •  Status: {info.badge}"
    )
    render_phase_wizard_stepper(info)

    if info.active_checkpoint:
        render_active_hitl_gate(info)
        st.divider()

    render_export_and_artifact_hub(info)


if __name__ == "__main__":
    main()
