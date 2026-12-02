"""Reusable Streamlit UI components for the 4-Step Academic Grant & Publication Wizard."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import PROJECT_ROOT  # noqa: E402
from src.tools.document_exporter import (  # noqa: E402
    export_manuscript_docx_and_pdf,
    export_proposal_docx_and_pdf,
)
from src.ui.state_bridge import (  # noqa: E402
    ProjectInspection,
    advance_completed_phase,
    extract_uploaded_results_notes,
    resume_project_checkpoint,
    retry_interrupted_phase,
    run_new_project_until_pause,
    save_direct_markdown_file,
    save_uploaded_fulltext_pdfs,
)

ACADEMIC_CSS = """
<style>
.block-container {
    padding-top: 1.6rem;
    padding-bottom: 3rem;
    max-width: 1220px;
}
.agy-hero {
    background: linear-gradient(135deg, #1F4E79 0%, #163A5F 100%);
    color: #FFFFFF;
    padding: 1.35rem 1.6rem;
    border-radius: 12px;
    margin-bottom: 1.2rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08);
}
.agy-hero-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.25rem;
}
.agy-hero h1 {
    color: #FFFFFF !important;
    font-size: 1.55rem !important;
    margin: 0 !important;
    font-weight: 700 !important;
}
.agy-dev-badge {
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #F8FAFC !important;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    padding: 0.22rem 0.7rem;
    border-radius: 999px;
    white-space: nowrap;
}
.agy-hero p {
    color: #E2E8F0 !important;
    font-size: 0.94rem !important;
    margin: 0 !important;
}
.wizard-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
    margin-bottom: 1.35rem;
}
.wizard-step {
    border: 1px solid #CBD5E1;
    background: #F8FAFC;
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    text-align: left;
}
.wizard-step.active {
    border: 2px solid #1F4E79;
    background: #EFF6FF;
}
.wizard-step.done {
    border: 1px solid #2B7A68;
    background: #ECFDF5;
}
.wizard-step .step-num {
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #475569;
}
.wizard-step.active .step-num { color: #1F4E79; }
.wizard-step.done .step-num { color: #2B7A68; }
.wizard-step .step-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #0F172A;
    margin-top: 0.15rem;
}
.wizard-step .step-sub {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 0.1rem;
}
.hitl-banner {
    border-left: 5px solid #1F4E79;
    background: #F8FAFC;
    border-top: 1px solid #E2E8F0;
    border-right: 1px solid #E2E8F0;
    border-bottom: 1px solid #E2E8F0;
    padding: 1rem 1.25rem;
    border-radius: 8px;
    margin-bottom: 1rem;
}
</style>
"""


def inject_academic_styles() -> None:
    st.markdown(ACADEMIC_CSS, unsafe_allow_html=True)


def render_hero_header(subtitle: Optional[str] = None) -> None:
    sub = (
        subtitle
        or "Human-in-the-Loop Multi-Agent System: Grant Call PDF → Verified Literature → Methodological Rigor → 3-Round Peer Review → Word, PDF, Overleaf LaTeX & IMRaD Manuscript"
    )
    st.markdown(
        '<div class="agy-hero">'
        '<div class="agy-hero-top">'
        "<h1>Research Grant Proposal and Output Crafter</h1>"
        '<span class="agy-dev-badge">Developed by ARA</span>'
        "</div>"
        f"<p>{sub}</p>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_user_guide_panel() -> None:
    """Render an expandable User Guide & How-to-Use panel backed by `USER_GUIDE.md`."""
    guide_path = PROJECT_ROOT / "USER_GUIDE.md"
    if not guide_path.exists():
        return
    guide_text = guide_path.read_text(encoding="utf-8")
    with st.expander("📖 User Guide & How to Use This App", expanded=False):
        st.download_button(
            label="⬇ Download User Guide (USER_GUIDE.md)",
            data=guide_text.encode("utf-8"),
            file_name="USER_GUIDE.md",
            mime="text/markdown",
            key="dl_user_guide_md",
        )
        st.markdown(guide_text)


def render_phase_wizard_stepper(info: ProjectInspection) -> None:
    """Render the horizontal 4-step guided phase progress bar."""
    steps_meta = [
        (1, "Phase 1: Grant & Literature", "Rubric, Ideas, S2/OpenAlex & Gaps"),
        (2, "Phase 2: Architecture & Draft", "Paradigm, RQs/ROs, 4 PNGs & v1 Draft"),
        (3, "Phase 3: 3-Round Review & LaTeX", "Committee Scoring, Final & Overleaf ZIP"),
        (4, "Phase 4: IMRaD Manuscript", "Post-Grant Journal Article & LaTeX"),
    ]
    cards_html: list[str] = ['<div class="wizard-grid">']
    for num, title, sub in steps_meta:
        if (
            (num == 1 and info.has_phase1_files and info.wizard_step > 1)
            or (num == 2 and info.has_phase2_files and info.wizard_step > 2)
            or (
                num == 3
                and info.has_proposal_tex
                and info.wizard_step >= 3
                and info.active_checkpoint != "hitl_approve_final_proposal"
            )
            or (
                num == 4
                and info.has_manuscript_tex
                and info.active_checkpoint != "hitl_approve_manuscript"
            )
        ):
            cls = "done"
            tag = f"Step {num} • Complete"
        elif num == info.wizard_step:
            cls = "active"
            tag = f"Step {num} • Active"
        else:
            cls = ""
            tag = f"Step {num}"
        cards_html.append(
            f'<div class="wizard-step {cls}">'
            f'<div class="step-num">{tag}</div>'
            f'<div class="step-title">{title}</div>'
            f'<div class="step-sub">{sub}</div>'
            f"</div>"
        )
    cards_html.append("</div>")
    st.markdown("".join(cards_html), unsafe_allow_html=True)


def _read_text_safe(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _count_bib_entries(bib_path: Path) -> int:
    if not bib_path.exists():
        return 0
    return len(
        re.findall(
            r"^\s*@[A-Za-z]+\s*\{",
            bib_path.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
    )


def render_score_progression_chart(review_history: list[dict[str, Any]]) -> None:
    """Plot Round 1 -> 2 -> 3 weighted score progression using Matplotlib."""
    if not review_history:
        return
    rounds = [f"Round {item.get('round_number', i)}" for i, item in enumerate(review_history, 1)]
    scores = [float(item.get("overall_weighted_score", 0.0)) for item in review_history]

    fig, ax = plt.subplots(figsize=(7.2, 2.7), dpi=180)
    try:
        ax.plot(rounds, scores, marker="o", markersize=8, linewidth=2.4, color="#1F4E79")
        ax.fill_between(range(len(rounds)), scores, color="#2E75B6", alpha=0.10)
        for idx, sc in enumerate(scores):
            ax.annotate(
                f"{sc:.2f}/100",
                (idx, sc),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=9,
                fontweight="bold",
                color="#0F172A",
            )
        low_y = max(0.0, min(scores) - 12.0)
        ax.set_ylim(low_y, 105.0)
        ax.set_ylabel("Weighted Score (/100)", fontsize=9, fontweight="bold", color="#1E293B")
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
    finally:
        plt.close(fig)


def render_figures_gallery(
    project_dir: Path,
    *,
    include_manuscript_fig: bool = False,
    key_prefix: str = "hub",
) -> None:
    """Render 300-DPI PNG figures in a clean 2-column gallery with individual download buttons."""
    fig_dir = project_dir / "figures"
    if not fig_dir.exists():
        st.info("No 300-DPI figures generated yet for this project.")
        return

    catalog = [
        ("conceptual_framework.png", "Theoretical & Conceptual Framework (300 DPI)"),
        ("research_flowchart.png", "Multi-Stage Research Methodology Architecture (300 DPI)"),
        ("gantt_chart.png", "Work-Package Gantt Schedule (300 DPI)"),
        ("milestones_roadmap.png", "Milestones & Grant KPI Roadmap (300 DPI)"),
    ]
    if include_manuscript_fig:
        catalog.append(
            ("manuscript_results_summary.png", "IMRaD Findings & Robustness Summary (300 DPI)")
        )

    available = [(fname, title) for fname, title in catalog if (fig_dir / fname).exists()]
    if not available:
        st.info("No PNG figures found in `figures/`.")
        return

    for idx in range(0, len(available), 2):
        cols = st.columns(2)
        for col, (fname, title) in zip(cols, available[idx : idx + 2]):
            fpath = fig_dir / fname
            with col:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.image(str(fpath), width="stretch")
                    st.download_button(
                        label=f"Download {fname}",
                        data=fpath.read_bytes(),
                        file_name=fname,
                        mime="image/png",
                        key=f"dl_fig_{key_prefix}_{project_dir.name}_{fname}",
                    )


def _resolve_llm_or_show_error(
    llm_resolver: Optional[Callable[[], Any]],
) -> tuple[bool, Optional[Any]]:
    """Invoke `llm_resolver()` safely, showing a friendly `st.error` if the user forgot their API key."""
    if llm_resolver is None:
        return True, None
    try:
        return True, llm_resolver()
    except ValueError as exc:
        st.error(str(exc))
        return False, None


def record_phase_error(
    project_id: str,
    *,
    phase_label: str,
    error_text: str,
    retry_action: Optional[dict[str, Any]] = None,
) -> None:
    """Persist the latest agent phase error in `st.session_state` so the Try Again button survives reruns."""
    store: dict[str, dict[str, Any]] = st.session_state.setdefault("project_phase_errors", {})
    store[project_id] = {
        "phase_label": phase_label,
        "error_text": error_text,
        "retry_action": retry_action or {},
    }


def clear_phase_error(project_id: str) -> None:
    """Clear any stored error for `project_id` once a retry or step succeeds."""
    store = st.session_state.get("project_phase_errors")
    if isinstance(store, dict):
        store.pop(project_id, None)


def get_phase_error(project_id: str) -> Optional[dict[str, Any]]:
    """Return any stored phase error dict for `project_id`."""
    store = st.session_state.get("project_phase_errors")
    if isinstance(store, dict):
        return store.get(project_id)
    return None


def render_phase_retry_card(
    info: ProjectInspection,
    *,
    llm_resolver: Optional[Callable[[], Any]] = None,
    workspace_dir: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    graph_opener: Optional[Callable[..., Any]] = None,
) -> None:
    """Render an error banner + `🔄 Try Again` button when an agent phase fails or pauses mid-flight."""
    stored = get_phase_error(info.project_id) or {}
    if not info.pending_retry_nodes and not stored:
        return

    phase_label = (
        info.retry_phase_label
        or stored.get("phase_label")
        or f"Phase {info.wizard_step} Agent"
    )
    error_text = stored.get("error_text") or (
        f"Interrupted before `{info.pending_retry_nodes[0]}` finished — ready to resume from saved checkpoint."
        if info.pending_retry_nodes
        else "Agent execution encountered an error."
    )
    retry_action: dict[str, Any] = stored.get("retry_action") or {}

    with st.container(border=True):
        st.error(f"⚠️ **{phase_label}** encountered an error:\n\n`{error_text}`")
        st.caption(
            "💡 **Tip:** You can switch **AI Provider / Model** or update your **API Key** in the left sidebar first — all completed upstream work is safely checkpointed."
        )

        show_dismiss = not info.pending_retry_nodes
        if show_dismiss:
            col_retry, col_dismiss = st.columns([3, 1])
        else:
            col_retry = st.container()
            col_dismiss = None

        with col_retry:
            if st.button(
                f"🔄 Try Again — {phase_label}",
                type="primary",
                width="stretch",
                key=f"btn_retry_phase_{info.project_id}",
            ):
                exporter_only = bool(
                    info.pending_retry_nodes
                    and info.pending_retry_nodes[0] in {"latex_exporter", "manuscript_latex_exporter"}
                )
                resolved_llm: Optional[Any] = None
                if not exporter_only:
                    ok, resolved_llm = _resolve_llm_or_show_error(llm_resolver)
                    if not ok:
                        return

                try:
                    with st.status(f"Retrying {phase_label}...", expanded=True) as status:
                        if info.pending_retry_nodes:
                            logs = retry_interrupted_phase(
                                info.project_id,
                                use_phase4=info.retry_use_phase4,
                                llm=resolved_llm,
                                workspace_dir=workspace_dir,
                                db_path=db_path,
                                graph_opener=graph_opener,
                            )
                        elif retry_action.get("mode") == "resume":
                            logs = resume_project_checkpoint(
                                info.project_id,
                                retry_action["payload"],
                                use_phase4=bool(retry_action.get("use_phase4")),
                                llm=resolved_llm,
                                workspace_dir=workspace_dir,
                                db_path=db_path,
                                graph_opener=graph_opener,
                            )
                        elif retry_action.get("mode") == "advance":
                            logs = advance_completed_phase(
                                info.project_id,
                                int(retry_action["target_phase"]),
                                target_journal=str(retry_action.get("target_journal") or ""),
                                research_outputs_notes=str(
                                    retry_action.get("research_outputs_notes") or ""
                                ),
                                llm=resolved_llm,
                                workspace_dir=workspace_dir,
                                db_path=db_path,
                                graph_opener=graph_opener,
                            )
                        elif retry_action.get("mode") == "launch":
                            logs = run_new_project_until_pause(
                                retry_action["initial_state"],
                                llm=resolved_llm,
                                workspace_dir=workspace_dir,
                                db_path=db_path,
                                graph_opener=graph_opener,
                            )
                        else:
                            logs = retry_interrupted_phase(
                                info.project_id,
                                use_phase4=info.retry_use_phase4,
                                llm=resolved_llm,
                                workspace_dir=workspace_dir,
                                db_path=db_path,
                                graph_opener=graph_opener,
                            )

                        if logs.strip():
                            st.code(logs, language="text")
                        status.update(label=f"{phase_label} succeeded!", state="complete")

                    clear_phase_error(info.project_id)
                    st.rerun()
                except Exception as exc:
                    record_phase_error(
                        info.project_id,
                        phase_label=phase_label,
                        error_text=f"{type(exc).__name__}: {exc}",
                        retry_action=retry_action,
                    )
                    st.rerun()

        if col_dismiss is not None:
            with col_dismiss:
                if st.button(
                    "Dismiss",
                    width="stretch",
                    key=f"btn_dismiss_err_{info.project_id}",
                ):
                    clear_phase_error(info.project_id)
                    st.rerun()


def _render_dual_mode_hitl_markdown_gate(
    *,
    info: ProjectInspection,
    gate_title: str,
    gate_subtitle: str,
    markdown_filename: str,
    approve_button_label: str,
    feedback_placeholder: str,
    use_phase4: bool = False,
    llm_resolver: Optional[Callable[[], Any]] = None,
    workspace_dir: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    graph_opener: Optional[Callable[..., Any]] = None,
) -> None:
    """Reusable Dual-Mode HITL Gate: Preview OR Direct Edit Markdown + AI Refinement + Approve."""
    st.markdown(
        f'<div class="hitl-banner"><strong>{gate_title}</strong><br/>'
        f'<span style="color:#475569;font-size:0.9rem;">{gate_subtitle}</span></div>',
        unsafe_allow_html=True,
    )

    md_path = info.project_dir / markdown_filename
    current_md = _read_text_safe(md_path)

    edit_toggle_key = f"direct_edit_{info.project_id}_{markdown_filename}"
    direct_edit = st.toggle(
        f"Direct Edit `{markdown_filename}` before approving",
        key=edit_toggle_key,
    )

    edited_md_value: Optional[str] = None
    if direct_edit:
        new_text = st.text_area(
            f"Editing `{markdown_filename}`",
            value=current_md,
            height=380,
            key=f"ta_{info.project_id}_{markdown_filename}",
        )
        edited_md_value = new_text
        if st.button(
            f"Save Direct Edits to {markdown_filename}",
            key=f"save_btn_{info.project_id}_{markdown_filename}",
        ):
            save_direct_markdown_file(
                info.project_id,
                markdown_filename,
                new_text,
                workspace_dir=workspace_dir,
            )
            st.success(f"Saved manual edits to `{markdown_filename}`.")
            st.rerun()
    else:
        with st.container(border=True):
            st.markdown(current_md or "_Artifact file is empty._")

    st.divider()
    col_approve, col_refine = st.columns([1, 2])

    with col_approve:
        st.markdown("**Ready to proceed?**")
        if st.button(
            approve_button_label,
            type="primary",
            width="stretch",
            key=f"approve_{info.project_id}_{markdown_filename}",
        ):
            # Approving Gate 4 or Gate 5 runs pure deterministic LaTeX export (no LLM call needed!)
            needs_llm = markdown_filename not in {"proposal_final.md", "manuscript_imrad.md"}
            resolved_llm: Optional[Any] = None
            if needs_llm:
                ok, resolved_llm = _resolve_llm_or_show_error(llm_resolver)
                if not ok:
                    return

            if edited_md_value is not None and edited_md_value.strip() != current_md.strip():
                save_direct_markdown_file(
                    info.project_id,
                    markdown_filename,
                    edited_md_value,
                    workspace_dir=workspace_dir,
                )
            latest_disk_md = _read_text_safe(md_path)
            resume_payload = {"approved": True, "edited_markdown": latest_disk_md}
            try:
                with st.status("Advancing pipeline...", expanded=True) as status:
                    logs = resume_project_checkpoint(
                        info.project_id,
                        resume_payload,
                        use_phase4=use_phase4,
                        llm=resolved_llm,
                        workspace_dir=workspace_dir,
                        db_path=db_path,
                        graph_opener=graph_opener,
                    )
                    if logs.strip():
                        st.code(logs, language="text")
                    status.update(label="Completed stage transition!", state="complete")
                clear_phase_error(info.project_id)
                st.rerun()
            except Exception as exc:
                record_phase_error(
                    info.project_id,
                    phase_label=approve_button_label,
                    error_text=f"{type(exc).__name__}: {exc}",
                    retry_action={
                        "mode": "resume",
                        "payload": resume_payload,
                        "use_phase4": use_phase4,
                    },
                )
                st.rerun()

    with col_refine:
        feedback_txt = st.text_area(
            "Or request AI Agent refinement:",
            placeholder=feedback_placeholder,
            height=95,
            key=f"fb_{info.project_id}_{markdown_filename}",
        )
        if st.button(
            "Run AI Refinement",
            width="stretch",
            key=f"refine_{info.project_id}_{markdown_filename}",
        ):
            if not feedback_txt.strip():
                st.warning("Please enter refinement instructions first.")
            else:
                ok, resolved_llm = _resolve_llm_or_show_error(llm_resolver)
                if not ok:
                    return
                if edited_md_value is not None and edited_md_value.strip() != current_md.strip():
                    save_direct_markdown_file(
                        info.project_id,
                        markdown_filename,
                        edited_md_value,
                        workspace_dir=workspace_dir,
                    )
                latest_disk_md = _read_text_safe(md_path)
                refine_payload = {
                    "approved": False,
                    "feedback": feedback_txt.strip(),
                    "edited_markdown": latest_disk_md,
                }
                try:
                    with st.status("Refining artifact based on your feedback...", expanded=True) as status:
                        logs = resume_project_checkpoint(
                            info.project_id,
                            refine_payload,
                            use_phase4=use_phase4,
                            llm=resolved_llm,
                            workspace_dir=workspace_dir,
                            db_path=db_path,
                            graph_opener=graph_opener,
                        )
                        if logs.strip():
                            st.code(logs, language="text")
                        status.update(label="Refinement complete!", state="complete")
                    clear_phase_error(info.project_id)
                    st.rerun()
                except Exception as exc:
                    record_phase_error(
                        info.project_id,
                        phase_label=f"AI Refinement ({markdown_filename})",
                        error_text=f"{type(exc).__name__}: {exc}",
                        retry_action={
                            "mode": "resume",
                            "payload": refine_payload,
                            "use_phase4": use_phase4,
                        },
                    )
                    st.rerun()


def render_active_hitl_gate(
    info: ProjectInspection,
    *,
    llm_resolver: Optional[Callable[[], Any]] = None,
    workspace_dir: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    graph_opener: Optional[Callable[..., Any]] = None,
) -> None:
    """Render the currently paused HITL checkpoint action card (Checkpoints 1..5)."""
    ckpt = info.active_checkpoint
    payload = info.interrupt_payload

    if ckpt == "hitl_select_idea":
        st.markdown(
            '<div class="hitl-banner"><strong>HITL Checkpoint 1 — Select or Customize Project Idea</strong><br/>'
            '<span style="color:#475569;font-size:0.9rem;">Review the candidate concepts tailored to your grant rubric, then select one or add custom modifications to launch Literature & Gap Search.</span></div>',
            unsafe_allow_html=True,
        )
        ideas = payload.get("proposed_ideas") or []
        cols = st.columns(min(3, max(1, len(ideas))))
        for idx, idea in enumerate(ideas):
            with cols[idx % len(cols)]:
                with st.container(border=True):
                    st.markdown(f"#### {idea.get('idea_id', f'IDEA-{idx+1}')}")
                    st.markdown(f"**{idea.get('title', '')}**")
                    st.caption(f"Theme: {idea.get('target_theme', 'N/A')}")
                    st.write(idea.get("core_concept", ""))
                    with st.expander("Rubric Alignment & Keywords"):
                        st.write(idea.get("rubric_alignment", ""))
                        kws = ", ".join(idea.get("preliminary_keywords") or [])
                        if kws:
                            st.caption(f"Keywords: {kws}")

        direct_edit_ideas = st.toggle(
            "Direct Edit `ideas.md` reference notes",
            key=f"de_ideas_{info.project_id}",
        )
        if direct_edit_ideas:
            ideas_md = _read_text_safe(info.project_dir / "ideas.md")
            updated_ideas = st.text_area(
                "Editing `ideas.md`", value=ideas_md, height=260, key=f"ta_ideas_{info.project_id}"
            )
            if st.button("Save `ideas.md`", key=f"save_ideas_{info.project_id}"):
                save_direct_markdown_file(
                    info.project_id, "ideas.md", updated_ideas, workspace_dir=workspace_dir
                )
                st.success("Saved `ideas.md`.")

        options = [
            f"{i+1}. {idea.get('idea_id', f'IDEA-{i+1}')}: {idea.get('title', '')[:75]}"
            for i, idea in enumerate(ideas)
        ] + ["Custom Project Idea (write from scratch)"]
        selected_label = st.radio(
            "Choose Idea Direction:",
            options=options,
            key=f"idea_radio_{info.project_id}",
        )
        mod_text = st.text_area(
            "Optional Modifications (or full Custom Idea if selected above):",
            placeholder="e.g., Focus empirical sample specifically on women-led rural agrotech MSMEs...",
            height=85,
            key=f"idea_mod_{info.project_id}",
        )
        if st.button(
            "Confirm Selection & Run Literature Search (Agent 2)",
            type="primary",
            key=f"confirm_idea_{info.project_id}",
        ):
            ok, resolved_llm = _resolve_llm_or_show_error(llm_resolver)
            if not ok:
                return
            if selected_label.startswith("Custom Project Idea"):
                if not mod_text.strip():
                    st.warning("Please describe your custom project idea in the box above.")
                    return
                resume_val: Any = mod_text.strip()
            else:
                choice_idx = int(selected_label.split(".", 1)[0])
                resume_val = (
                    f"{choice_idx}: {mod_text.strip()}"
                    if mod_text.strip()
                    else choice_idx
                )
            try:
                with st.status(
                    "Running Agent 2 (Semantic Scholar -> OpenAlex 2-Strike Router & Gap Synthesis)...",
                    expanded=True,
                ) as status:
                    logs = resume_project_checkpoint(
                        info.project_id,
                        resume_val,
                        llm=resolved_llm,
                        workspace_dir=workspace_dir,
                        db_path=db_path,
                        graph_opener=graph_opener,
                    )
                    if logs.strip():
                        st.code(logs, language="text")
                    status.update(label="Literature & Gap Synthesis ready!", state="complete")
                clear_phase_error(info.project_id)
                st.rerun()
            except Exception as exc:
                record_phase_error(
                    info.project_id,
                    phase_label="Phase 1 — Agent 2: Literature & Gap Search",
                    error_text=f"{type(exc).__name__}: {exc}",
                    retry_action={
                        "mode": "resume",
                        "payload": resume_val,
                        "use_phase4": False,
                    },
                )
                st.rerun()

    elif ckpt == "hitl_upload_fulltexts":
        shortlisted = list(
            payload.get("shortlisted_papers")
            or info.state_values.get("shortlisted_papers")
            or []
        )
        if not shortlisted and (info.project_dir / "shortlisted_papers.json").exists():
            try:
                shortlisted = json.loads(
                    (info.project_dir / "shortlisted_papers.json").read_text(encoding="utf-8")
                )
            except Exception:
                shortlisted = []

        oa_ready = sum(
            1 for p in shortlisted if p.get("fulltext_status") in {"oa_fetched", "user_uploaded"}
        )
        st.markdown(
            '<div class="hitl-banner">'
            "<strong>📄 Optional Full-Text PDF Enrichment (Recommended for Deeper Research Gaps)</strong><br/>"
            '<span style="color:#475569;font-size:0.9rem;">'
            f"Agent 2 shortlisted the top <b>{len(shortlisted)}</b> most relevant papers "
            f"(<b>{oa_ready}</b> Open-Access full text(s) already fetched automatically). "
            "Optionally click any DOI link to download paywalled PDFs via your university library and upload them below "
            "— or skip to synthesize immediately."
            "</span></div>",
            unsafe_allow_html=True,
        )

        if shortlisted:
            table_rows: list[dict[str, Any]] = []
            doi_md_lines: list[str] = []
            for idx, p in enumerate(shortlisted, start=1):
                ft_status = p.get("fulltext_status") or "abstract_only"
                status_badge = (
                    "✅ OA Full Text Ready"
                    if ft_status == "oa_fetched"
                    else (
                        "✅ User PDF Ready"
                        if ft_status == "user_uploaded"
                        else "🔒 Abstract Only — Upload PDF if Available"
                    )
                )
                doi_raw = str(p.get("doi") or "").strip()
                doi_link = (
                    f"https://doi.org/{doi_raw}"
                    if doi_raw
                    else str(p.get("url") or "").strip()
                )
                authors_list = p.get("authors") or []
                auth_disp = ", ".join(authors_list[:2]) + (
                    " et al." if len(authors_list) > 2 else ""
                )
                table_rows.append(
                    {
                        "#": idx,
                        "Status": status_badge,
                        "Year": p.get("year") or "n.d.",
                        "Title": p.get("title") or "",
                        "Authors": auth_disp or "—",
                        "Venue": p.get("venue") or "—",
                        "DOI / Source Link": doi_link or None,
                    }
                )
                if doi_link:
                    doi_md_lines.append(
                        f"{idx}. **{p.get('title', '')}** ({p.get('year') or 'n.d.'}) — "
                        f"{status_badge} — [{doi_link}]({doi_link})"
                    )

            st.dataframe(
                table_rows,
                width="stretch",
                hide_index=True,
                column_config={
                    "DOI / Source Link": st.column_config.LinkColumn(
                        "DOI / Institutional Link",
                        display_text="Open DOI / Article ↗",
                    )
                },
            )
            if doi_md_lines:
                with st.expander("🔗 Direct Clickable DOI Links (1-Click Institutional Library Access)", expanded=False):
                    st.markdown("\n".join(doi_md_lines))

        uploaded_ft_files = st.file_uploader(
            "Upload Full-Text PDFs for Any Shortlisted (or Additional) Key Papers",
            type=["pdf"],
            accept_multiple_files=True,
            help=(
                "Uploaded PDFs are matched automatically by DOI or title (first 2 pages). "
                "Any brand-new relevant paper is automatically parsed and added to `references.bib`."
            ),
            key=f"ft_uploader_{info.project_id}",
        )

        col_proc, col_skip = st.columns(2)
        with col_proc:
            if st.button(
                "📚 Process Uploaded PDFs & Synthesize Literature Review",
                type="primary",
                width="stretch",
                key=f"process_fulltext_{info.project_id}",
            ):
                if not uploaded_ft_files:
                    st.warning(
                        "Please upload at least one PDF first, or click **⏭️ Skip Full-Text Upload & Synthesize Now**."
                    )
                    return
                ok, resolved_llm = _resolve_llm_or_show_error(llm_resolver)
                if not ok:
                    return
                saved_pdf_paths = save_uploaded_fulltext_pdfs(
                    info.project_id,
                    list(uploaded_ft_files),
                    workspace_dir=workspace_dir,
                )
                resume_payload_ft = {
                    "uploaded_pdf_paths": saved_pdf_paths,
                    "skip": False,
                }
                try:
                    with st.status(
                        f"Matching {len(saved_pdf_paths)} PDF(s), extracting full-text evidence cards, & synthesizing gaps...",
                        expanded=True,
                    ) as status:
                        logs = resume_project_checkpoint(
                            info.project_id,
                            resume_payload_ft,
                            llm=resolved_llm,
                            workspace_dir=workspace_dir,
                            db_path=db_path,
                            graph_opener=graph_opener,
                        )
                        if logs.strip():
                            st.code(logs, language="text")
                        status.update(label="Full-text synthesis & research gaps ready!", state="complete")
                    clear_phase_error(info.project_id)
                    st.rerun()
                except Exception as exc:
                    record_phase_error(
                        info.project_id,
                        phase_label="Phase 1 — Agent 2B: Full-Text & Gap Synthesis",
                        error_text=f"{type(exc).__name__}: {exc}",
                        retry_action={
                            "mode": "resume",
                            "payload": resume_payload_ft,
                            "use_phase4": False,
                        },
                    )
                    st.rerun()

        with col_skip:
            if st.button(
                "⏭️ Skip Full-Text Upload & Synthesize Now",
                width="stretch",
                key=f"skip_fulltext_{info.project_id}",
            ):
                ok, resolved_llm = _resolve_llm_or_show_error(llm_resolver)
                if not ok:
                    return
                skip_payload = {"uploaded_pdf_paths": [], "skip": True}
                try:
                    with st.status(
                        "Synthesizing Literature Review & Research Gaps from verified papers...",
                        expanded=True,
                    ) as status:
                        logs = resume_project_checkpoint(
                            info.project_id,
                            skip_payload,
                            llm=resolved_llm,
                            workspace_dir=workspace_dir,
                            db_path=db_path,
                            graph_opener=graph_opener,
                        )
                        if logs.strip():
                            st.code(logs, language="text")
                        status.update(label="Literature & Gap Synthesis ready!", state="complete")
                    clear_phase_error(info.project_id)
                    st.rerun()
                except Exception as exc:
                    record_phase_error(
                        info.project_id,
                        phase_label="Phase 1 — Agent 2B: Full-Text & Gap Synthesis",
                        error_text=f"{type(exc).__name__}: {exc}",
                        retry_action={
                            "mode": "resume",
                            "payload": skip_payload,
                            "use_phase4": False,
                        },
                    )
                    st.rerun()

    elif ckpt == "hitl_approve_gap":
        bib_count = _count_bib_entries(info.project_dir / "references.bib")
        _render_dual_mode_hitl_markdown_gate(
            info=info,
            gate_title=f"HITL Checkpoint 2 — Review Research Gaps ({bib_count} Verified BibTeX References)",
            gate_subtitle="Inspect or hand-edit research_gap.md, request refinement over cached papers, or approve to design the Research Architecture.",
            markdown_filename="research_gap.md",
            approve_button_label="Approve Gaps & Run Research Architect (Agent 3)",
            feedback_placeholder="e.g., Sharpen GAP-1 around ASEAN regulatory sandboxes and longitudinal survival...",
            llm_resolver=llm_resolver,
            workspace_dir=workspace_dir,
            db_path=db_path,
            graph_opener=graph_opener,
        )

    elif ckpt == "hitl_approve_design":
        st.subheader("Generated 300-DPI Architecture & Schedule Visuals")
        render_figures_gallery(info.project_dir, key_prefix="gate3")
        _render_dual_mode_hitl_markdown_gate(
            info=info,
            gate_title="HITL Checkpoint 3 — Approve Research Architecture, Paradigm & Budget",
            gate_subtitle="Verify 1-to-1 RQs/ROs, Paradigm Rigor, Conceptual Framework, 300-DPI Figures, and Itemized Budget before drafting & 3-round peer review.",
            markdown_filename="research_design.md",
            approve_button_label="Approve Design -> Draft & Run 3-Round Review (Agents 4 & 5)",
            feedback_placeholder="e.g., Add Callaway-Sant'Anna staggered DiD robustness check to RO2...",
            llm_resolver=llm_resolver,
            workspace_dir=workspace_dir,
            db_path=db_path,
            graph_opener=graph_opener,
        )

    elif ckpt == "hitl_approve_final_proposal":
        render_phase3_review_analytics(info)
        _render_dual_mode_hitl_markdown_gate(
            info=info,
            gate_title="HITL Checkpoint 4 — Final Proposal Approval & Document Export",
            gate_subtitle="Review the 3-round committee progression and proposal_final.md, then approve to export Word (.docx), Google Docs, PDF (.pdf), & Overleaf LaTeX (.zip).",
            markdown_filename="proposal_final.md",
            approve_button_label="Approve & Export Word, PDF & Overleaf Bundle (Agent 6a)",
            feedback_placeholder="e.g., Emphasize open-source policy toolkit adoption in the Executive Summary...",
            llm_resolver=llm_resolver,
            workspace_dir=workspace_dir,
            db_path=db_path,
            graph_opener=graph_opener,
        )

    elif ckpt == "hitl_approve_manuscript":
        render_figures_gallery(info.project_dir, include_manuscript_fig=True, key_prefix="gate5")
        _render_dual_mode_hitl_markdown_gate(
            info=info,
            gate_title="HITL Checkpoint 5 — Approve IMRaD Journal Manuscript",
            gate_subtitle="Review or directly edit manuscript_imrad.md before exporting manuscript.docx, manuscript.pdf, manuscript.tex & Overleaf ZIP.",
            markdown_filename="manuscript_imrad.md",
            approve_button_label="Approve & Export IMRaD Word, PDF & Overleaf Bundle (Agent 6b)",
            feedback_placeholder="e.g., Expand subgroup heterogeneity discussion in Section 4...",
            use_phase4=True,
            llm_resolver=llm_resolver,
            workspace_dir=workspace_dir,
            db_path=db_path,
            graph_opener=graph_opener,
        )


def render_phase3_review_analytics(info: ProjectInspection) -> None:
    """Render Full Interactive Phase 3 Analytics: score chart, persona critiques, & version switcher."""
    history = info.review_history
    if not history:
        return

    st.subheader("3-Round Grant Review Committee Analytics")
    cols_m = st.columns(len(history))
    prev: Optional[float] = None
    for col, item in zip(cols_m, history):
        r_num = item.get("round_number")
        sc = float(item.get("overall_weighted_score", 0.0))
        verdict = item.get("panel_verdict", "")
        delta = None if prev is None else f"{sc - prev:+.2f}"
        prev = sc
        with col:
            st.metric(
                label=f"Round {r_num} ({verdict})",
                value=f"{sc:.2f} / 100",
                delta=delta,
            )

    render_score_progression_chart(history)

    mid_citations = list(info.state_values.get("mid_review_citations_added") or [])
    if not mid_citations and (info.project_dir / "mid_review_citations.json").exists():
        try:
            mid_citations = json.loads(
                (info.project_dir / "mid_review_citations.json").read_text(encoding="utf-8")
            )
        except Exception:
            mid_citations = []

    if mid_citations:
        with st.expander(
            f"🔎 Mid-Review Verified Sources Added ({len(mid_citations)})",
            expanded=True,
        ):
            for idx, item in enumerate(mid_citations, start=1):
                r_n = item.get("round_number", "?")
                b_key = item.get("bibtex_key", "")
                title = item.get("title", "")
                yr = item.get("year") or "n.d."
                src = item.get("source_api", "scholarly_api")
                claim = item.get("triggered_by_claim", "")
                doi_raw = str(item.get("doi") or "").strip()
                doi_link = (
                    f"https://doi.org/{doi_raw}"
                    if doi_raw and not doi_raw.startswith("http")
                    else doi_raw
                )
                doi_md = f" • [DOI ↗]({doi_link})" if doi_link else ""
                st.markdown(
                    f"{idx}. **Round {r_n}** (`\\cite{{{b_key}}}` — *{src}*, {yr}): "
                    f"**{title}**{doi_md}  \n"
                    f"   <span style='color:#475569;font-size:0.86rem;'>Triggered by: {claim}</span>",
                    unsafe_allow_html=True,
                )

    round_tabs = st.tabs([f"Round {item.get('round_number')} Critiques" for item in history])
    for r_tab, item in zip(round_tabs, history):
        with r_tab:
            c_scores = item.get("criterion_scores") or []
            if c_scores:
                st.dataframe(
                    [
                        {
                            "Criterion": c.get("criterion_name"),
                            "Weight": c.get("weight"),
                            "Score (/100)": c.get("score_out_of_100"),
                            "Justification": c.get("justification"),
                        }
                        for c in c_scores
                    ],
                    width="stretch",
                    hide_index=True,
                )
            p_tabs = st.tabs(
                [
                    "Domain Specialist",
                    "Methodologist",
                    "Grant Officer",
                    "Applied Changelog",
                ]
            )
            with p_tabs[0]:
                for pt in item.get("domain_specialist_critique") or []:
                    st.markdown(f"- {pt}")
            with p_tabs[1]:
                for pt in item.get("methodologist_critique") or []:
                    st.markdown(f"- {pt}")
            with p_tabs[2]:
                for pt in item.get("grant_officer_critique") or []:
                    st.markdown(f"- {pt}")
            with p_tabs[3]:
                chg = item.get("revision_changelog") or []
                if chg:
                    for pt in chg:
                        st.markdown(f"- {pt}")
                else:
                    st.caption("No changelog recorded for this round.")


def render_export_and_artifact_hub(
    info: ProjectInspection,
    *,
    llm_resolver: Optional[Callable[[], Any]] = None,
    workspace_dir: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    graph_opener: Optional[Callable[..., Any]] = None,
) -> None:
    """Render completed deliverables, draft version switcher, figure gallery, .tex preview, & Step 4 card."""
    pdir = info.project_dir
    docx_mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    # Backfill Word/PDF automatically for older completed workspace runs (<0.3s pure Python, no LLM)
    if (pdir / "proposal.tex").exists() and (
        not (pdir / "proposal.docx").exists() or not (pdir / "proposal.pdf").exists()
    ):
        try:
            export_proposal_docx_and_pdf(
                pdir, overwrite_pdf=not (pdir / "proposal.pdf").exists()
            )
        except Exception:
            pass

    if (pdir / "manuscript.tex").exists() and (pdir / "manuscript_imrad.json").exists() and (
        not (pdir / "manuscript.docx").exists() or not (pdir / "manuscript.pdf").exists()
    ):
        try:
            export_manuscript_docx_and_pdf(
                pdir, overwrite_pdf=not (pdir / "manuscript.pdf").exists()
            )
        except Exception:
            pass

    prop_items: list[tuple[str, Path, str]] = []
    if (pdir / "proposal.docx").exists():
        prop_items.append(("📝 Word / Google Docs (.docx)", pdir / "proposal.docx", docx_mime))
    if (pdir / "proposal.pdf").exists():
        prop_items.append(("📕 Proposal PDF (.pdf)", pdir / "proposal.pdf", "application/pdf"))
    if (pdir / "proposal_overleaf_bundle.zip").exists():
        prop_items.append(
            ("📦 Overleaf Bundle (.zip)", pdir / "proposal_overleaf_bundle.zip", "application/zip")
        )
    if (pdir / "proposal.tex").exists():
        prop_items.append(("📄 proposal.tex", pdir / "proposal.tex", "application/x-tex"))

    ms_items: list[tuple[str, Path, str]] = []
    if (pdir / "manuscript.docx").exists():
        ms_items.append(("📝 IMRaD Word / GDocs (.docx)", pdir / "manuscript.docx", docx_mime))
    if (pdir / "manuscript.pdf").exists():
        ms_items.append(("📕 IMRaD PDF (.pdf)", pdir / "manuscript.pdf", "application/pdf"))
    if (pdir / "manuscript_overleaf_bundle.zip").exists():
        ms_items.append(
            ("📦 IMRaD Overleaf (.zip)", pdir / "manuscript_overleaf_bundle.zip", "application/zip")
        )
    if (pdir / "manuscript.tex").exists():
        ms_items.append(("📄 manuscript.tex", pdir / "manuscript.tex", "application/x-tex"))

    if prop_items or ms_items:
        st.subheader("1-Click Proposal & Manuscript Downloads (Word, Google Docs, PDF & Overleaf)")
        if prop_items:
            st.caption("**Final Grant Proposal** — Tip: upload `proposal.docx` to [Google Docs (`docs.new`)](https://docs.new) or Google Drive for 1-click live editing.")
            dcols = st.columns(len(prop_items))
            for col, (lbl, path, mime) in zip(dcols, prop_items):
                with col:
                    st.download_button(
                        label=lbl,
                        data=path.read_bytes(),
                        file_name=path.name,
                        mime=mime,
                        width="stretch",
                        key=f"hub_dl_{info.project_id}_{path.name}",
                    )
        if ms_items:
            st.caption("**Phase 4 IMRaD Journal Manuscript**")
            mcols = st.columns(len(ms_items))
            for col, (lbl, path, mime) in zip(mcols, ms_items):
                with col:
                    st.download_button(
                        label=lbl,
                        data=path.read_bytes(),
                        file_name=path.name,
                        mime=mime,
                        width="stretch",
                        key=f"hub_dl_ms_{info.project_id}_{path.name}",
                    )

    if info.active_checkpoint is None and not info.pending_retry_nodes:
        if info.has_phase1_files and not info.has_phase2_files:
            with st.container(border=True):
                st.markdown("#### Phase 1 Complete — Ready for Phase 2 (Research Architect)")
                if st.button(
                    "Advance into Phase 2 (Research Architect)",
                    type="primary",
                    key=f"adv_p2_{info.project_id}",
                ):
                    ok, resolved_llm = _resolve_llm_or_show_error(llm_resolver)
                    if not ok:
                        return
                    try:
                        with st.status("Running Agent 3 (Research Architect & 300-DPI Figures)...", expanded=True):
                            advance_completed_phase(
                                info.project_id,
                                2,
                                llm=resolved_llm,
                                workspace_dir=workspace_dir,
                                db_path=db_path,
                                graph_opener=graph_opener,
                            )
                        clear_phase_error(info.project_id)
                        st.rerun()
                    except Exception as exc:
                        record_phase_error(
                            info.project_id,
                            phase_label="Phase 2 — Agent 3: Research Architect & Figures",
                            error_text=f"{type(exc).__name__}: {exc}",
                            retry_action={"mode": "advance", "target_phase": 2},
                        )
                        st.rerun()
        elif info.has_phase2_files and not info.has_proposal_tex:
            with st.container(border=True):
                st.markdown("#### Phase 2 Complete — Ready for Phase 3 (3-Round Review Committee)")
                if st.button(
                    "Run Phase 3 (3-Round Review Committee)",
                    type="primary",
                    key=f"adv_p3_{info.project_id}",
                ):
                    ok, resolved_llm = _resolve_llm_or_show_error(llm_resolver)
                    if not ok:
                        return
                    try:
                        with st.status("Running 3-Round Grant Review Committee...", expanded=True) as status:
                            logs = advance_completed_phase(
                                info.project_id,
                                3,
                                llm=resolved_llm,
                                workspace_dir=workspace_dir,
                                db_path=db_path,
                                graph_opener=graph_opener,
                            )
                            if logs.strip():
                                st.code(logs, language="text")
                            status.update(label="3-Round Review Complete!", state="complete")
                        clear_phase_error(info.project_id)
                        st.rerun()
                    except Exception as exc:
                        record_phase_error(
                            info.project_id,
                            phase_label="Phase 3 — Agent 5: 3-Round Review Committee",
                            error_text=f"{type(exc).__name__}: {exc}",
                            retry_action={"mode": "advance", "target_phase": 3},
                        )
                        st.rerun()

    if info.active_checkpoint is None and not info.pending_retry_nodes and (
        info.has_proposal_tex or info.has_phase2_files
    ):
        with st.container(border=True):
            st.markdown("### Step 4 — On-Demand IMRaD Journal Manuscript Converter (Agent 6b)")
            st.caption(
                "Convert your research design, verified bibliography, and empirical findings into a journal-ready IMRaD manuscript (`manuscript.tex` + Overleaf ZIP). Leave empirical results empty to generate a Stage-1 Registered Report shell with explicit `[EMPIRICAL PLACEHOLDER]` markers."
            )
            c1, c2 = st.columns([1, 1])
            with c1:
                target_journal = st.text_input(
                    "Target Academic Journal",
                    value="Journal of Business Venturing",
                    key=f"p4_journal_{info.project_id}",
                )
                results_upload = st.file_uploader(
                    "Upload Empirical Results / Findings (Optional: .pdf, .md, .txt, .csv)",
                    type=["pdf", "md", "txt", "csv", "json"],
                    key=f"p4_res_up_{info.project_id}",
                )
            with c2:
                inline_notes = st.text_area(
                    "Or Paste Key Empirical Estimates / Findings Notes (Optional)",
                    placeholder="e.g., 2SLS first-stage F = 34.2; lead-investor co-investment lifts completion by 28.4% (p < 0.01)...",
                    height=122,
                    key=f"p4_notes_{info.project_id}",
                )

            btn_lbl = (
                "Re-Generate IMRaD Journal Manuscript"
                if info.has_manuscript_tex
                else "Convert Project to IMRaD Journal Manuscript"
            )
            if st.button(btn_lbl, type="primary", key=f"run_p4_{info.project_id}"):
                ok, resolved_llm = _resolve_llm_or_show_error(llm_resolver)
                if not ok:
                    return
                file_notes = extract_uploaded_results_notes(
                    info.project_id, results_upload, workspace_dir=workspace_dir
                )
                combined_notes = "\n\n".join(
                    part for part in (file_notes.strip(), inline_notes.strip()) if part
                )
                try:
                    with st.status(
                        "Running Agent 6b (IMRaD Manuscript Converter & Results Synthesis Figure)...",
                        expanded=True,
                    ) as status:
                        logs = advance_completed_phase(
                            info.project_id,
                            4,
                            target_journal=target_journal,
                            research_outputs_notes=combined_notes,
                            llm=resolved_llm,
                            workspace_dir=workspace_dir,
                            db_path=db_path,
                            graph_opener=graph_opener,
                        )
                        if logs.strip():
                            st.code(logs, language="text")
                        status.update(label="IMRaD Draft Ready for HITL Review!", state="complete")
                    clear_phase_error(info.project_id)
                    st.rerun()
                except Exception as exc:
                    record_phase_error(
                        info.project_id,
                        phase_label="Phase 4 — Agent 6b: IMRaD Manuscript Converter",
                        error_text=f"{type(exc).__name__}: {exc}",
                        retry_action={
                            "mode": "advance",
                            "target_phase": 4,
                            "target_journal": target_journal,
                            "research_outputs_notes": combined_notes,
                        },
                    )
                    st.rerun()

    st.divider()
    st.subheader("Workspace Artifact Explorer")
    tabs = st.tabs(
        [
            "Proposal Drafts (v1→Final)",
            "3-Round Scorecard",
            "300-DPI Figures",
            "LaTeX & BibTeX Source",
            "Phase 1 & 2 Foundations",
            "IMRaD Manuscript",
            "📊 Token & Cost Ledger",
        ]
    )

    with tabs[0]:
        draft_candidates = [
            ("Final Proposal (`proposal_final.md`)", pdir / "proposal_final.md"),
            ("Round 2 Revision (`proposal_v3.md`)", pdir / "proposal_v3.md"),
            ("Round 1 Revision (`proposal_v2.md`)", pdir / "proposal_v2.md"),
            ("Initial Draft (`proposal_v1.md`)", pdir / "proposal_v1.md"),
        ]
        avail_drafts = [(lbl, p) for lbl, p in draft_candidates if p.exists()]
        if avail_drafts:
            chosen_lbl = st.segmented_control(
                "Select Proposal Version:",
                options=[lbl for lbl, _ in avail_drafts],
                default=avail_drafts[0][0],
                key=f"ver_switch_{info.project_id}",
            )
            chosen_path = dict(avail_drafts).get(chosen_lbl or avail_drafts[0][0], avail_drafts[0][1])
            st.markdown(_read_text_safe(chosen_path))
        else:
            st.info("Proposal drafts will appear here once Phase 2 completes.")

    with tabs[1]:
        if info.review_history and info.active_checkpoint != "hitl_approve_final_proposal":
            render_phase3_review_analytics(info)
        elif (pdir / "review_scorecard.md").exists():
            st.markdown(_read_text_safe(pdir / "review_scorecard.md"))
        else:
            st.info("3-round review analytics will appear here once Phase 3 runs.")

    with tabs[2]:
        render_figures_gallery(pdir, include_manuscript_fig=True, key_prefix="explorer")

    with tabs[3]:
        src_subtabs = st.tabs(["proposal.tex", "references.bib", "manuscript.tex"])
        with src_subtabs[0]:
            tex_txt = _read_text_safe(pdir / "proposal.tex")
            if tex_txt:
                st.code(tex_txt, language="latex")
            else:
                st.info("`proposal.tex` not exported yet.")
        with src_subtabs[1]:
            bib_txt = _read_text_safe(pdir / "references.bib")
            if bib_txt:
                st.code(bib_txt, language="bibtex")
            else:
                st.info("`references.bib` not generated yet.")
        with src_subtabs[2]:
            mtex_txt = _read_text_safe(pdir / "manuscript.tex")
            if mtex_txt:
                st.code(mtex_txt, language="latex")
            else:
                st.info("`manuscript.tex` not exported yet.")

    with tabs[4]:
        f_sub = st.tabs(
            ["Grant Rubric", "Candidate Ideas", "Literature Review", "Research Gaps", "Research Design"]
        )
        with f_sub[0]:
            if (pdir / "grant_rubric.json").exists():
                st.json(json.loads(_read_text_safe(pdir / "grant_rubric.json")))
            else:
                st.info("No `grant_rubric.json` yet.")
        with f_sub[1]:
            st.markdown(_read_text_safe(pdir / "ideas.md") or "_No ideas.md yet._")
        with f_sub[2]:
            st.markdown(_read_text_safe(pdir / "lit_review.md") or "_No lit_review.md yet._")
        with f_sub[3]:
            st.markdown(_read_text_safe(pdir / "research_gap.md") or "_No research_gap.md yet._")
        with f_sub[4]:
            st.markdown(_read_text_safe(pdir / "research_design.md") or "_No research_design.md yet._")

    with tabs[5]:
        if (pdir / "manuscript_imrad.md").exists():
            st.markdown(_read_text_safe(pdir / "manuscript_imrad.md"))
        else:
            st.info("Use the Step 4 card above to generate `manuscript_imrad.md`.")

    with tabs[6]:
        render_token_usage_ledger(info)


def render_token_usage_ledger(info: ProjectInspection) -> None:
    """Render cumulative & per-agent token usage + approximate USD cost estimates."""
    ledger = info.token_ledger or {}
    totals = ledger.get("totals") or {}
    total_tok = int(totals.get("total_tokens") or 0)
    if total_tok == 0:
        st.info(
            "No token usage recorded yet for this project. Token counts and approximate USD cost estimates are tracked automatically as agents run."
        )
        return

    in_tok = int(totals.get("input_tokens") or 0)
    out_tok = int(totals.get("output_tokens") or 0)
    calls = int(totals.get("llm_calls") or 0)
    est_cost = float(totals.get("estimated_cost_usd") or 0.0)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Input Tokens", f"{in_tok:,}")
    with c2:
        st.metric("Output Tokens", f"{out_tok:,}")
    with c3:
        st.metric("Total Tokens", f"{total_tok:,}", delta=f"{calls} LLM calls")
    with c4:
        st.metric("Approx. Est. Cost", f"~${est_cost:.4f}")

    st.caption(
        "*Cost figures are approximate USD estimates based on published per-1M-token rates for the selected model; actual billing depends on your provider tier/caching.*"
    )

    by_agent = ledger.get("by_agent") or {}
    if by_agent:
        st.markdown("#### Breakdown by Agent Node")
        agent_rows = [
            {
                "Agent Node": node,
                "LLM Calls": stats.get("llm_calls", 0),
                "Input Tokens": f"{int(stats.get('input_tokens', 0)):,}",
                "Output Tokens": f"{int(stats.get('output_tokens', 0)):,}",
                "Total Tokens": f"{int(stats.get('total_tokens', 0)):,}",
                "Approx. Cost (USD)": f"~${float(stats.get('estimated_cost_usd') or 0.0):.4f}",
            }
            for node, stats in by_agent.items()
        ]
        st.dataframe(agent_rows, width="stretch", hide_index=True)

    runs = ledger.get("runs") or []
    if runs:
        st.markdown("#### Run-by-Run History")
        run_rows = [
            {
                "Timestamp": r.get("timestamp_utc", ""),
                "Action": r.get("action", ""),
                "Model": r.get("model", ""),
                "Calls": r.get("llm_calls", 0),
                "Input": f"{int(r.get('input_tokens', 0)):,}",
                "Output": f"{int(r.get('output_tokens', 0)):,}",
                "Total": f"{int(r.get('total_tokens', 0)):,}",
                "Approx. Cost": (
                    f"~${float(r['estimated_cost_usd']):.4f}"
                    if r.get("estimated_cost_usd") is not None
                    else "N/A"
                ),
            }
            for r in reversed(runs)
        ]
        st.dataframe(run_rows, width="stretch", hide_index=True)
