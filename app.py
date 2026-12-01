"""Streamlit Dashboard for Research Grant Proposal and Output Crafter (Phases 1-4)."""

from __future__ import annotations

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
    ZAI_ENDPOINTS,
    create_llm,
    fetch_google_gemini_models,
    get_app_invite_code,
    get_workspace_root,
    has_local_env_key,
    is_shared_cloud_mode,
)
from src.state import GraphState
from src.ui.components import (
    clear_phase_error,
    get_phase_error,
    inject_academic_styles,
    record_phase_error,
    render_active_hitl_gate,
    render_export_and_artifact_hub,
    render_hero_header,
    render_phase_retry_card,
    render_phase_wizard_stepper,
    render_user_guide_panel,
)
from src.ui.state_bridge import (
    inspect_project,
    list_workspace_projects,
    make_project_id,
    run_new_project_until_pause,
    save_uploaded_grant_pdf,
    save_uploaded_seed_pdfs,
)
from src.ui_helpers import (
    cleanup_stale_workspaces,
    export_workspace_backup_zip,
    restore_workspace_backup_zip,
    sanitize_project_id,
)


def _run_startup_cleanup_once(cloud_mode: bool) -> None:
    """Clean abandoned `workspace/` folders older than 24h once per cloud server boot."""
    if not cloud_mode:
        return
    if not st.session_state.get("_cleanup_checked"):
        cleanup_stale_workspaces(max_age_hours=24.0)
        st.session_state["_cleanup_checked"] = True


def _ensure_session_project_lists() -> list[str]:
    """Initialize per-tab `st.session_state['my_projects']` for strict multi-user isolation."""
    if "my_projects" not in st.session_state:
        st.session_state["my_projects"] = []
    if "selected_project_id" not in st.session_state:
        st.session_state["selected_project_id"] = None
    return st.session_state["my_projects"]


def _register_session_project(project_id: str) -> None:
    my_projs = _ensure_session_project_lists()
    if project_id not in my_projs:
        my_projs.insert(0, project_id)
    st.session_state["selected_project_id"] = project_id


def _render_sidebar_model_and_key_selector(cloud_mode: bool) -> Callable[[], Any]:
    """Render BYOK + Invite Gate & Multi-Provider Model Selector in `st.sidebar`.

    API keys are held strictly inside per-tab `st.session_state` (never logged or saved to disk).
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
                placeholder="e.g., gemini-2.5-flash, deepseek-chat, qwen-max, gpt-4.1",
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
        elif provider == "zai":
            zai_plan = st.selectbox(
                "Z.ai API Endpoint",
                options=list(ZAI_ENDPOINTS.keys()),
                index=0,
                key="ui_zai_endpoint",
            )
            selected_base_url = ZAI_ENDPOINTS[zai_plan]

        key_placeholder = {
            "gemini": "AIzaSy...",
            "deepseek": "sk-...",
            "qwen": "sk-...",
            "zai": "your-zai-api-key...",
            "openai": "sk-...",
            "anthropic": "sk-ant-...",
        }[provider]

        entered_key = st.text_input(
            f"{PROVIDER_LABELS[provider]} API Key",
            type="password",
            placeholder=key_placeholder,
            help="Stored strictly in your current browser tab memory (`st.session_state`). Never saved to disk or shared.",
            key=f"ui_api_key_{provider}",
        )

        configured_invite = get_app_invite_code()
        invite_unlocked = False
        if cloud_mode and configured_invite and not entered_key.strip():
            invite_input = st.text_input(
                "Or Enter Invite Code (Server Key)",
                type="password",
                placeholder="Invite code...",
                key="ui_invite_code",
            )
            if invite_input.strip() and invite_input.strip() == configured_invite:
                invite_unlocked = True

        local_has_key = (not cloud_mode) and has_local_env_key(provider)
        server_has_key = invite_unlocked and has_local_env_key(provider)

        if provider == "gemini" and (entered_key.strip() or local_has_key or server_has_key):
            if st.button(
                "🔄 Fetch All Live Google Models",
                width="stretch",
                key="btn_refresh_google_models",
            ):
                try:
                    live_list = fetch_google_gemini_models(entered_key.strip() or None)
                    st.session_state["live_gemini_models"] = live_list
                    st.toast(f"Loaded {len(live_list) - 1} Google Gemini models!")
                    st.rerun()
                except Exception as exc:
                    st.warning(f"Could not fetch live model list ({exc}). Using built-in catalog.")

        if entered_key.strip():
            st.caption(f"✅ Using your entered **{PROVIDER_LABELS[provider]}** key (`{resolved_model or 'custom'}`).")
        elif invite_unlocked and server_has_key:
            st.caption(f"✅ Invite Code accepted (`{resolved_model or 'custom'}`).")
        elif local_has_key:
            st.caption(f"✅ Using local `.env` key (`{resolved_model or 'custom'}`).")
        else:
            key_url = PROVIDER_KEY_URLS[provider]
            st.caption(
                f"🔒 Enter your own **{PROVIDER_LABELS[provider]}** key ([Get API Key]({key_url}))"
                + (" or an Invite Code." if configured_invite else ".")
            )

    def _build_session_llm() -> Any:
        if (
            state_bridge.DEFAULT_GRAPH_OPENER is not None
            and not entered_key.strip()
            and not local_has_key
            and not invite_unlocked
        ):
            return None
        if not resolved_model:
            raise ValueError("Please enter a valid Custom Model ID in the left sidebar.")
        if cloud_mode and not entered_key.strip() and not invite_unlocked:
            raise ValueError(
                f"Please enter your own {PROVIDER_LABELS[provider]} API key"
                + (" (or a valid Invite Code)" if configured_invite else "")
                + " in the left sidebar before running."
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
    cloud_mode: bool,
    workspace_dir: Optional[Path] = None,
) -> Optional[str]:
    """Render token-isolated Project Switcher, Secret Token Unlocker, and Backup/Restore ZIP."""
    my_projects = _ensure_session_project_lists()
    allowed_ids = my_projects if cloud_mode else None
    projects = list_workspace_projects(
        allowed_project_ids=allowed_ids,
        workspace_dir=workspace_dir,
    )

    valid_ids = {p.project_id for p in projects}
    if (
        st.session_state["selected_project_id"] is not None
        and st.session_state["selected_project_id"] not in valid_ids
    ):
        st.session_state["selected_project_id"] = None

    with st.sidebar:
        st.divider()
        st.markdown("### 📂 My Grant Projects")
        if st.button(
            "➕ Start New Grant Project",
            type="primary" if st.session_state["selected_project_id"] is None else "secondary",
            width="stretch",
            key="btn_new_project",
        ):
            st.session_state["selected_project_id"] = None
            st.rerun()

        if not projects:
            st.caption("No projects in this session yet. Start a new project or restore a `.zip` below.")
        else:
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

        # Backup & Restore Workspace ZIP (survives 12h Streamlit Cloud sleep!)
        active_pid = st.session_state.get("selected_project_id")
        if active_pid:
            try:
                _, backup_bytes = export_workspace_backup_zip(
                    active_pid, workspace_dir=workspace_dir
                )
                st.download_button(
                    label="💾 Download Full Project Workspace (.zip)",
                    data=backup_bytes,
                    file_name=f"{active_pid}_workspace_backup.zip",
                    mime="application/zip",
                    width="stretch",
                    key=f"btn_backup_zip_{active_pid}",
                )
            except Exception:
                pass

        with st.expander("🔑 Unlock or Restore Project"):
            token_input = st.text_input(
                "Unlock Project by Secret Token",
                placeholder="e.g., frgs-fintech-9x4k2m",
                key="ui_unlock_token_input",
            )
            if st.button("Unlock Project", width="stretch", key="btn_unlock_token"):
                safe_tok = sanitize_project_id(token_input)
                ws_root = get_workspace_root(workspace_dir)
                target_dir = ws_root / safe_tok
                if token_input.strip() and target_dir.is_dir() and any(target_dir.iterdir()):
                    _register_session_project(safe_tok)
                    st.success(f"Unlocked `{safe_tok}`.")
                    st.rerun()
                else:
                    st.error("Project token not found in active cloud workspace.")

            restore_zip = st.file_uploader(
                "📂 Restore Project Workspace (.zip)",
                type=["zip"],
                key="ui_restore_zip_uploader",
            )
            if restore_zip is not None and st.button(
                "Restore Workspace", width="stretch", key="btn_restore_zip"
            ):
                try:
                    restored_pid = restore_workspace_backup_zip(
                        restore_zip, workspace_dir=workspace_dir
                    )
                    _register_session_project(restored_pid)
                    st.success(f"Restored `{restored_pid}`!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not restore ZIP: {exc}")

        st.divider()
        st.caption("**Research Grant Proposal and Output Crafter**  \nDeveloped by ARA")

    return st.session_state["selected_project_id"]


def _render_new_project_intake(
    *,
    llm_resolver: Callable[[], Any],
    workspace_dir: Optional[Path] = None,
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
            "Custom Project ID (Optional — auto-generated with 6-char secret token if blank)",
            placeholder="e.g., frgs_fintech",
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
                sanitize_project_id(custom_proj_id)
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

            try:
                with st.status(
                    f"Initializing `{project_id}` & running Agent 1 (Grant Analyst)...",
                    expanded=True,
                ) as status:
                    logs = run_new_project_until_pause(
                        initial_state,
                        llm=resolved_llm,
                        workspace_dir=workspace_dir,
                    )
                    if logs.strip():
                        st.code(logs, language="text")
                    status.update(label="Ready for review!", state="complete")

                clear_phase_error(project_id)
                _register_session_project(project_id)
                st.rerun()
            except Exception as exc:
                _register_session_project(project_id)
                record_phase_error(
                    project_id,
                    phase_label="Phase 1 — Agent 1: Grant Analyst",
                    error_text=f"{type(exc).__name__}: {exc}",
                    retry_action={"mode": "launch", "initial_state": initial_state},
                )
                st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Research Grant Proposal and Output Crafter | Developed by ARA",
        page_icon="🎓",
        layout="wide",
    )
    inject_academic_styles()

    cloud_mode = is_shared_cloud_mode()
    _run_startup_cleanup_once(cloud_mode)

    llm_resolver = _render_sidebar_model_and_key_selector(cloud_mode)
    selected_pid = _render_sidebar_project_switcher(cloud_mode=cloud_mode)

    if cloud_mode:
        st.info(
            "☁️ **Cloud Session Notice:** Streamlit Community Cloud workspaces reset after idle sleep. "
            "Use **💾 Download Full Project Workspace (.zip)** in the sidebar to save your work and restore it anytime (including for Phase 4 Journal Publication)."
        )

    if not selected_pid:
        render_hero_header()
        render_user_guide_panel()
        _render_new_project_intake(llm_resolver=llm_resolver)
        return

    info = inspect_project(selected_pid)

    # Compact live token & cost meter in sidebar for active project
    totals = (info.token_ledger or {}).get("totals") or {}
    if int(totals.get("total_tokens") or 0) > 0:
        with st.sidebar:
            st.divider()
            st.markdown("### 📊 Project Token Usage")
            st.metric(
                label="Total Tokens (Input + Output)",
                value=f"{int(totals['total_tokens']):,}",
                delta=f"~${float(totals.get('estimated_cost_usd') or 0.0):.4f} est.",
            )
            st.caption(
                f"{int(totals.get('input_tokens') or 0):,} in • "
                f"{int(totals.get('output_tokens') or 0):,} out • "
                f"{int(totals.get('llm_calls') or 0)} LLM calls *(approx. estimate)*"
            )

    render_hero_header(
        subtitle=f"Secret Project Token: {info.project_id}  •  Status: {info.badge}"
    )
    render_user_guide_panel()
    render_phase_wizard_stepper(info)

    if info.pending_retry_nodes or get_phase_error(info.project_id):
        render_phase_retry_card(
            info,
            llm_resolver=llm_resolver,
        )
        st.divider()

    if info.active_checkpoint:
        render_active_hitl_gate(
            info,
            llm_resolver=llm_resolver,
        )
        st.divider()

    render_export_and_artifact_hub(
        info,
        llm_resolver=llm_resolver,
    )


if __name__ == "__main__":
    main()
