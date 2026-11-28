"""Streamlit Dashboard for the Multi-Agent Academic Grant & Publication System (Phases 1-4)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import streamlit as st

import src.ui.state_bridge as state_bridge
from src.config import (
    CUSTOM_MODEL_SENTINEL,
    DEFAULT_GEMINI_MODEL,
    PROJECT_ROOT,
    PROVIDER_KEY_URLS,
    PROVIDER_LABELS,
    PROVIDER_MODEL_CATALOG,
    QWEN_REGION_ENDPOINTS,
    create_llm,
    fetch_google_gemini_models,
    get_workspace_root,
    has_local_env_key,
    is_shared_cloud_mode,
)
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


def _resolve_session_workspace_context() -> tuple[Optional[Path], Optional[Path], bool]:
    """Return `(workspace_dir, db_path, cloud_mode)`.

    - In **Local Laptop Mode** (`cloud_mode=False`), returns `(None, None, False)` so the app
      uses full `workspace/` and `workspace/checkpoints.db` alongside `.env`.
    - In **Shared Cloud Mode** (`cloud_mode=True`), isolates each browser tab into its own
      `workspace/sessions/<browser_session_id>/` directory and private `checkpoints.db` so
      friends never see or overwrite one another's projects.
    """
    cloud_mode = is_shared_cloud_mode()
    if not cloud_mode:
        return None, None, False

    if "browser_session_id" not in st.session_state:
        st.session_state["browser_session_id"] = uuid.uuid4().hex[:12]

    session_id = st.session_state["browser_session_id"]
    session_ws = get_workspace_root() / "sessions" / session_id
    session_ws.mkdir(parents=True, exist_ok=True)
    session_db = session_ws / "checkpoints.db"
    return session_ws, session_db, True


def _render_sidebar_model_and_key_selector(cloud_mode: bool) -> Callable[[], Any]:
    """Render the Bring-Your-Own-Key (BYOK) + Multi-Provider Model Selector in `st.sidebar`.

    API keys are held strictly inside per-tab `st.session_state` (never written to disk or
    `os.environ`) so concurrent users on a shared server cannot access each other's keys.
    """
    provider_keys = list(PROVIDER_LABELS.keys())

    with st.sidebar:
        st.markdown("### 🔑 AI Model & API Key")
        provider = st.selectbox(
            "AI Provider",
            options=provider_keys,
            format_func=lambda k: PROVIDER_LABELS[k],
            key="ui_llm_provider",
        )

        if provider == "gemini" and "live_gemini_models" in st.session_state:
            catalog = st.session_state["live_gemini_models"]
        else:
            catalog = PROVIDER_MODEL_CATALOG[provider]

        default_idx = 0
        if provider == "gemini" and DEFAULT_GEMINI_MODEL in catalog:
            default_idx = catalog.index(DEFAULT_GEMINI_MODEL)

        model_choice = st.selectbox(
            "Model",
            options=catalog,
            index=default_idx,
            key=f"ui_model_choice_{provider}",
        )

        if model_choice == CUSTOM_MODEL_SENTINEL:
            custom_model = st.text_input(
                "Custom Model ID",
                placeholder="e.g., gemini-3.8-flash, deepseek-v4-pro, qwen3.8-max",
                key=f"ui_custom_model_{provider}",
            )
            resolved_model = custom_model.strip()
        else:
            resolved_model = model_choice

        selected_base_url: Optional[str] = None
        if provider == "qwen":
            qwen_region = st.selectbox(
                "Qwen DashScope Region",
                options=list(QWEN_REGION_ENDPOINTS.keys()),
                index=0,
                key="ui_qwen_region",
            )
            selected_base_url = QWEN_REGION_ENDPOINTS[qwen_region]

        key_placeholder = {
            "gemini": "AIzaSy...",
            "deepseek": "sk-...",
            "qwen": "sk-...",
            "openai": "sk-...",
            "anthropic": "sk-ant-...",
        }[provider]

        entered_key = st.text_input(
            f"{PROVIDER_LABELS[provider]} API Key",
            type="password",
            placeholder=key_placeholder,
            help="Stored strictly in your current browser tab memory (`st.session_state`). Never saved to disk or shared with other users.",
            key=f"ui_api_key_{provider}",
        )

        local_has_key = (not cloud_mode) and has_local_env_key(provider)

        if provider == "gemini" and (entered_key.strip() or local_has_key):
            if st.button(
                "🔄 Fetch All Live Google Models",
                width="stretch",
                key="btn_refresh_google_models",
            ):
                try:
                    live_list = fetch_google_gemini_models(
                        entered_key.strip() or None
                    )
                    st.session_state["live_gemini_models"] = live_list
                    st.toast(f"Loaded {len(live_list) - 1} Google Gemini models!")
                    st.rerun()
                except Exception as exc:
                    st.warning(f"Could not fetch live model list ({exc}). Using built-in Google catalog.")

        if entered_key.strip():
            st.caption(f"✅ Using your entered **{PROVIDER_LABELS[provider]}** key (`{resolved_model or 'custom'}`).")
        elif local_has_key:
            st.caption(f"✅ Using local `.env` key (`{resolved_model or 'custom'}`).")
        else:
            key_url = PROVIDER_KEY_URLS[provider]
            st.caption(
                f"🔒 Enter your own **{PROVIDER_LABELS[provider]}** key above ([Get API Key]({key_url}))."
            )

        if cloud_mode:
            st.info(
                "🔒 **Private Browser Session:** Your API key & projects are visible only in this tab. Download your Word/PDF/Overleaf `.zip` before closing.",
            )

    def _build_session_llm() -> Any:
        # If an offline test injected DEFAULT_GRAPH_OPENER, allow mock LLM passthrough when no key is entered
        if (
            state_bridge.DEFAULT_GRAPH_OPENER is not None
            and not entered_key.strip()
            and not local_has_key
        ):
            return None
        if not resolved_model:
            raise ValueError("Please enter a valid Custom Model ID in the left sidebar.")
        # In shared cloud mode, never fall back to server environment keys—require the user's own key
        if cloud_mode and not entered_key.strip():
            raise ValueError(
                f"Please enter your {PROVIDER_LABELS[provider]} API key in the left sidebar before running."
            )
        return create_llm(
            provider=provider,
            model=resolved_model,
            api_key=entered_key.strip() or None,
            base_url=selected_base_url,
        )

    return _build_session_llm


def _render_sidebar_project_switcher(
    *,
    workspace_dir: Optional[Path],
    db_path: Optional[Path],
) -> Optional[str]:
    """Render the left sidebar Project Switcher and return the active `project_id` (or `None` for New)."""
    projects = list_workspace_projects(workspace_dir=workspace_dir, db_path=db_path)

    if "selected_project_id" not in st.session_state:
        st.session_state["selected_project_id"] = None

    # Reset selection if project does not belong to current scoped workspace
    valid_ids = {p.project_id for p in projects}
    if (
        st.session_state["selected_project_id"] is not None
        and st.session_state["selected_project_id"] not in valid_ids
    ):
        st.session_state["selected_project_id"] = None

    with st.sidebar:
        st.divider()
        st.markdown("### 📂 Grant & Manuscript Projects")
        if st.button(
            "➕ Start New Grant Project",
            type="primary" if st.session_state["selected_project_id"] is None else "secondary",
            width="stretch",
            key="btn_new_project",
        ):
            st.session_state["selected_project_id"] = None
            st.rerun()

        if not projects:
            st.caption("No projects in this workspace yet. Start a new grant project on the right.")
        else:
            st.caption(f"Projects ({len(projects)})")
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

        st.divider()
        st.caption("**Research Grant Proposal and Output Crafter**  \nDeveloped by ARA")

    return st.session_state["selected_project_id"]


def _render_new_project_intake(
    *,
    llm_resolver: Callable[[], Any],
    workspace_dir: Optional[Path],
    db_path: Optional[Path],
) -> None:
    """Render the Progressive Disclosure New Project Setup Screen."""
    st.subheader("Start a New Academic Grant Proposal")
    st.caption(
        "Select your preferred AI model & enter your API key in the left sidebar, then upload your funding agency's Grant Call PDF below."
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

            try:
                resolved_llm = llm_resolver()
            except ValueError as exc:
                st.error(str(exc))
                return

            pdf_name_hint = grant_upload.name if grant_upload is not None else sample_pdf.name
            project_id = (
                custom_proj_id.strip()
                if custom_proj_id.strip()
                else make_project_id(domain, pdf_name_hint)
            )

            if grant_upload is not None:
                pdf_path: Path = save_uploaded_grant_pdf(
                    project_id, grant_upload, workspace_dir=workspace_dir
                )
            else:
                pdf_path = sample_pdf

            seed_dir = save_uploaded_seed_pdfs(
                project_id, list(seed_uploads or []), workspace_dir=workspace_dir
            )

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
            if workspace_dir is not None:
                initial_state["workspace_dir"] = str(workspace_dir)

            with st.status(
                f"Initializing `{project_id}` & running Agent 1 (Grant Analyst)...",
                expanded=True,
            ) as status:
                logs = run_new_project_until_pause(
                    initial_state,
                    llm=resolved_llm,
                    workspace_dir=workspace_dir,
                    db_path=db_path,
                )
                if logs.strip():
                    st.code(logs, language="text")
                status.update(label="Ready for review!", state="complete")

            st.session_state["selected_project_id"] = project_id
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Research Grant Proposal and Output Crafter | Developed by ARA",
        page_icon="🎓",
        layout="wide",
    )
    inject_academic_styles()

    workspace_dir, db_path, cloud_mode = _resolve_session_workspace_context()
    llm_resolver = _render_sidebar_model_and_key_selector(cloud_mode)
    selected_pid = _render_sidebar_project_switcher(
        workspace_dir=workspace_dir,
        db_path=db_path,
    )

    if not selected_pid:
        render_hero_header()
        _render_new_project_intake(
            llm_resolver=llm_resolver,
            workspace_dir=workspace_dir,
            db_path=db_path,
        )
        return

    info = inspect_project(
        selected_pid,
        workspace_dir=workspace_dir,
        db_path=db_path,
    )
    render_hero_header(
        subtitle=f"Project: {info.project_id}  •  Status: {info.badge}"
    )
    render_phase_wizard_stepper(info)

    if info.active_checkpoint:
        render_active_hitl_gate(
            info,
            llm_resolver=llm_resolver,
            workspace_dir=workspace_dir,
            db_path=db_path,
        )
        st.divider()

    render_export_and_artifact_hub(
        info,
        llm_resolver=llm_resolver,
        workspace_dir=workspace_dir,
        db_path=db_path,
    )


if __name__ == "__main__":
    main()
