"""Bridge between Streamlit UI, per-project LangGraph `SqliteSaver`, & `workspace/<project_id>/`."""

from __future__ import annotations

import io
import json
import re
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from langgraph.types import Command

from src.config import (
    get_checkpoint_db_path,
    get_project_checkpoint_db_path,
    get_project_workspace,
    get_workspace_root,
)
from src.graph import (
    load_phase1_workspace_state,
    load_phase2_workspace_state,
    load_phase3_workspace_state,
    open_graph,
)
from src.state import GraphState
from src.tools.pdf_parser import extract_text_from_pdf
from src.tools.token_tracker import (
    TokenUsageCallback,
    empty_token_ledger,
    format_run_token_summary,
    load_token_usage_ledger,
    record_token_usage_run,
)
from src.ui_helpers import generate_secret_project_id, sanitize_project_id

# Optional test hook so Streamlit AppTest reruns use an injected offline graph opener
DEFAULT_GRAPH_OPENER: Optional[Callable[..., Any]] = None


def _resolve_db_path(
    *,
    project_id: Optional[str] = None,
    db_path: Optional[str | Path] = None,
    workspace_dir: Optional[str | Path] = None,
) -> Path:
    """Resolve per-project `workspace/<project_id>/checkpoints.db` to avoid multi-user SQLite locks."""
    if db_path is not None:
        p = Path(db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    if project_id:
        return get_project_checkpoint_db_path(project_id, workspace_dir=workspace_dir)
    if workspace_dir is not None:
        ws = get_workspace_root(workspace_dir)
        return ws / "checkpoints.db"
    return get_checkpoint_db_path()


def _open_configured_graph(
    *,
    db_path: Path,
    max_phase: int = 3,
    llm: Optional[Any] = None,
    graph_opener: Optional[Callable[..., Any]] = None,
):
    opener = graph_opener or DEFAULT_GRAPH_OPENER
    if opener is not None:
        return opener(db_path=db_path, max_phase=max_phase, llm=llm)
    return open_graph(db_path=db_path, max_phase=max_phase, llm=llm)


@dataclass
class ProjectInspection:
    """Unified snapshot combining `checkpoints.db` state and `workspace/<project_id>/` disk files."""

    project_id: str
    project_dir: Path
    badge: str
    wizard_step: int  # 1, 2, 3, or 4
    active_checkpoint: Optional[str] = None
    interrupt_payload: dict[str, Any] = field(default_factory=dict)
    state_values: dict[str, Any] = field(default_factory=dict)
    review_history: list[dict[str, Any]] = field(default_factory=list)
    has_phase1_files: bool = False
    has_phase2_files: bool = False
    has_proposal_tex: bool = False
    has_manuscript_tex: bool = False
    last_modified: float = 0.0
    token_ledger: dict[str, Any] = field(default_factory=empty_token_ledger)


def make_project_id(domain: str, pdf_filename: str) -> str:
    """Generate a clean `<slug>-<6char_token>` project ID."""
    return generate_secret_project_id(domain, pdf_filename)


def save_uploaded_grant_pdf(
    project_id: str,
    uploaded_file: Any,
    *,
    workspace_dir: Optional[str | Path] = None,
) -> Path:
    """Persist an uploaded Grant Call PDF inside `<workspace_dir>/<project_id>/inputs/`."""
    proj_dir = get_project_workspace(project_id, workspace_dir=workspace_dir)
    inputs_dir = proj_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", uploaded_file.name or "grant_call.pdf")
    if not safe_name.lower().endswith(".pdf"):
        safe_name += ".pdf"
    dest = inputs_dir / safe_name
    dest.write_bytes(uploaded_file.getvalue())
    return dest


def save_uploaded_seed_pdfs(
    project_id: str,
    uploaded_files: list[Any],
    *,
    workspace_dir: Optional[str | Path] = None,
) -> Optional[Path]:
    """Persist multi-uploaded Seed Reference PDFs inside `<workspace_dir>/<project_id>/seed_refs/`."""
    if not uploaded_files:
        return None
    proj_dir = get_project_workspace(project_id, workspace_dir=workspace_dir)
    seed_dir = proj_dir / "seed_refs"
    seed_dir.mkdir(parents=True, exist_ok=True)
    saved_any = False
    for idx, uf in enumerate(uploaded_files, start=1):
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", uf.name or f"seed_{idx}.pdf")
        if not safe_name.lower().endswith(".pdf"):
            safe_name += ".pdf"
        (seed_dir / safe_name).write_bytes(uf.getvalue())
        saved_any = True
    return seed_dir if saved_any else None


def extract_uploaded_results_notes(
    project_id: str,
    uploaded_file: Any,
    *,
    workspace_dir: Optional[str | Path] = None,
) -> str:
    """Persist and extract plain-text research findings from `.pdf`, `.md`, `.txt`, `.csv`, or `.json`."""
    if uploaded_file is None:
        return ""
    proj_dir = get_project_workspace(project_id, workspace_dir=workspace_dir)
    inputs_dir = proj_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", uploaded_file.name or "results.txt")
    dest = inputs_dir / safe_name
    raw_bytes = uploaded_file.getvalue()
    dest.write_bytes(raw_bytes)

    if dest.suffix.lower() == ".pdf":
        return extract_text_from_pdf(dest, include_page_markers=False)
    return raw_bytes.decode("utf-8", errors="replace")


def _extract_interrupt_from_snapshot(snapshot: Any) -> tuple[Optional[str], dict[str, Any]]:
    for task in getattr(snapshot, "tasks", ()) or ():
        interrupts = getattr(task, "interrupts", ()) or ()
        if interrupts:
            val = interrupts[0].value
            if isinstance(val, dict):
                return val.get("checkpoint"), val
            return "custom_interrupt", {"value": val}
    return None, {}


def _load_review_history_from_disk(project_dir: Path) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    for r_num in (1, 2, 3):
        p = project_dir / f"review_round_{r_num}.json"
        if p.exists():
            try:
                history.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
    return history


def inspect_project(
    project_id: str,
    *,
    workspace_dir: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    graph_opener: Optional[Callable[..., Any]] = None,
) -> ProjectInspection:
    """Inspect a project's live HITL state and workspace artifacts."""
    safe_id = sanitize_project_id(project_id)
    proj_dir = get_project_workspace(safe_id, workspace_dir=workspace_dir)
    resolved_db = _resolve_db_path(
        project_id=safe_id, db_path=db_path, workspace_dir=workspace_dir
    )

    active_ckpt: Optional[str] = None
    intr_payload: dict[str, Any] = {}
    values: dict[str, Any] = {}

    if resolved_db.exists():
        try:
            with _open_configured_graph(
                db_path=resolved_db, max_phase=4, graph_opener=graph_opener
            ) as graph:
                snap = graph.get_state({"configurable": {"thread_id": safe_id}})
                if snap and snap.values:
                    values = dict(snap.values)
                if snap and snap.next:
                    active_ckpt, intr_payload = _extract_interrupt_from_snapshot(snap)
        except Exception:
            pass

    has_p1 = all(
        (proj_dir / fn).exists()
        for fn in ("grant_rubric.json", "lit_review.md", "research_gap.md", "references.bib")
    )
    has_p2 = (proj_dir / "proposal_v1.md").exists() and (proj_dir / "research_design.json").exists()
    has_p3_tex = (proj_dir / "proposal.tex").exists()
    has_p4_tex = (proj_dir / "manuscript.tex").exists()

    review_hist = list(values.get("review_history") or []) or _load_review_history_from_disk(proj_dir)

    if active_ckpt == "hitl_select_idea":
        step, badge = 1, "HITL 1: Select Idea"
    elif active_ckpt == "hitl_approve_gap":
        step, badge = 1, "HITL 2: Approve Gaps"
    elif active_ckpt == "hitl_approve_design":
        step, badge = 2, "HITL 3: Approve Design"
    elif active_ckpt == "hitl_approve_final_proposal":
        step, badge = 3, "HITL 4: Final Proposal"
    elif active_ckpt == "hitl_approve_manuscript":
        step, badge = 4, "HITL 5: IMRaD Review"
    elif has_p4_tex:
        step, badge = 4, "IMRaD Ready"
    elif has_p3_tex:
        step, badge = 3, "Proposal Ready"
    elif has_p2:
        step, badge = 2, "Phase 2 Complete"
    elif has_p1:
        step, badge = 1, "Phase 1 Complete"
    elif (proj_dir / "ideas.md").exists():
        step, badge = 1, "Ideas Generated"
    else:
        step, badge = 1, "Initialized"

    mtimes = [f.stat().st_mtime for f in proj_dir.rglob("*") if f.is_file()]
    last_mod = max(mtimes) if mtimes else proj_dir.stat().st_mtime

    return ProjectInspection(
        project_id=safe_id,
        project_dir=proj_dir,
        badge=badge,
        wizard_step=step,
        active_checkpoint=active_ckpt,
        interrupt_payload=intr_payload,
        state_values=values,
        review_history=review_hist,
        has_phase1_files=has_p1,
        has_phase2_files=has_p2,
        has_proposal_tex=has_p3_tex,
        has_manuscript_tex=has_p4_tex,
        last_modified=last_mod,
        token_ledger=load_token_usage_ledger(proj_dir),
    )


def list_workspace_projects(
    *,
    allowed_project_ids: Optional[list[str]] = None,
    workspace_dir: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    graph_opener: Optional[Callable[..., Any]] = None,
) -> list[ProjectInspection]:
    """List non-empty projects. When `allowed_project_ids` is set, strictly filters to those IDs."""
    ws_root = get_workspace_root(workspace_dir)
    inspections: list[ProjectInspection] = []

    if allowed_project_ids is not None:
        for pid in dict.fromkeys(allowed_project_ids):
            safe_id = sanitize_project_id(pid)
            pdir = ws_root / safe_id
            if pdir.is_dir() and any(pdir.iterdir()):
                inspections.append(
                    inspect_project(
                        safe_id,
                        workspace_dir=ws_root,
                        db_path=db_path,
                        graph_opener=graph_opener,
                    )
                )
    else:
        for child in ws_root.iterdir():
            if not child.is_dir() or child.name.startswith(".") or child.name == "sessions":
                continue
            if not any(child.iterdir()):
                continue
            inspections.append(
                inspect_project(
                    child.name,
                    workspace_dir=ws_root,
                    db_path=db_path,
                    graph_opener=graph_opener,
                )
            )

    inspections.sort(key=lambda item: item.last_modified, reverse=True)
    return inspections


def save_direct_markdown_file(
    project_id: str,
    filename: str,
    content: str,
    *,
    workspace_dir: Optional[str | Path] = None,
) -> Path:
    """Overwrite a Markdown artifact on disk when edited via 'Direct Edit Markdown'."""
    proj_dir = get_project_workspace(project_id, workspace_dir=workspace_dir)
    target = proj_dir / filename
    target.write_text(content.strip() + "\n", encoding="utf-8")
    return target


def _infer_model_name(llm: Optional[Any]) -> str:
    if llm is None:
        return ""
    return str(
        getattr(llm, "model", None) or getattr(llm, "model_name", None) or ""
    ).strip()


def run_new_project_until_pause(
    initial_state: GraphState,
    *,
    llm: Optional[Any] = None,
    workspace_dir: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    graph_opener: Optional[Callable[..., Any]] = None,
) -> str:
    """Start a new Phase 1->3 grant project and run until the first HITL pause."""
    state_copy: GraphState = dict(initial_state)  # type: ignore[assignment]
    if workspace_dir is not None and not state_copy.get("workspace_dir"):
        state_copy["workspace_dir"] = str(get_workspace_root(workspace_dir))

    project_id = state_copy["project_id"]
    resolved_db = _resolve_db_path(
        project_id=project_id, db_path=db_path, workspace_dir=workspace_dir
    )
    proj_dir = get_project_workspace(project_id, workspace_dir=workspace_dir)
    model_hint = _infer_model_name(llm)
    cb = TokenUsageCallback(default_model=model_hint)
    config: dict[str, Any] = {"configurable": {"thread_id": project_id}, "callbacks": [cb]}

    buf = io.StringIO()
    with redirect_stdout(buf):
        with _open_configured_graph(
            db_path=resolved_db,
            max_phase=3,
            llm=llm,
            graph_opener=graph_opener,
        ) as graph:
            graph.invoke(state_copy, config=config)

    if cb.events:
        rec = record_token_usage_run(
            proj_dir,
            action_label="Launch Grant Analysis (Phase 1)",
            model_name=model_hint,
            events=cb.events,
        )
        return (buf.getvalue() + "\n" + format_run_token_summary(rec)).strip()
    return buf.getvalue()


def resume_project_checkpoint(
    project_id: str,
    resume_payload: Any,
    *,
    use_phase4: bool = False,
    llm: Optional[Any] = None,
    workspace_dir: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    graph_opener: Optional[Callable[..., Any]] = None,
) -> str:
    """Resume an active HITL `interrupt()` checkpoint via `Command(resume=...)`."""
    resolved_db = _resolve_db_path(
        project_id=project_id, db_path=db_path, workspace_dir=workspace_dir
    )
    proj_dir = get_project_workspace(project_id, workspace_dir=workspace_dir)
    model_hint = _infer_model_name(llm)
    cb = TokenUsageCallback(default_model=model_hint)
    config: dict[str, Any] = {"configurable": {"thread_id": project_id}, "callbacks": [cb]}

    buf = io.StringIO()
    with redirect_stdout(buf):
        with _open_configured_graph(
            db_path=resolved_db,
            max_phase=4 if use_phase4 else 3,
            llm=llm,
            graph_opener=graph_opener,
        ) as graph:
            graph.invoke(Command(resume=resume_payload), config=config)

    if cb.events:
        action_lbl = "Resume Phase 4 IMRaD" if use_phase4 else "Resume HITL Checkpoint"
        rec = record_token_usage_run(
            proj_dir,
            action_label=action_lbl,
            model_name=model_hint,
            events=cb.events,
        )
        return (buf.getvalue() + "\n" + format_run_token_summary(rec)).strip()
    return buf.getvalue()


def advance_completed_phase(
    project_id: str,
    target_phase: int,
    *,
    target_journal: str = "",
    research_outputs_notes: str = "",
    llm: Optional[Any] = None,
    workspace_dir: Optional[str | Path] = None,
    db_path: Optional[str | Path] = None,
    graph_opener: Optional[Callable[..., Any]] = None,
) -> str:
    """Advance a disk/checkpoint-completed Phase 1, 2, or 3 project into Phase 2, 3, or 4."""
    resolved_db = _resolve_db_path(
        project_id=project_id, db_path=db_path, workspace_dir=workspace_dir
    )
    proj_dir = get_project_workspace(project_id, workspace_dir=workspace_dir)
    model_hint = _infer_model_name(llm)
    cb = TokenUsageCallback(default_model=model_hint)
    config: dict[str, Any] = {"configurable": {"thread_id": project_id}, "callbacks": [cb]}

    buf = io.StringIO()
    with redirect_stdout(buf):
        with _open_configured_graph(
            db_path=resolved_db,
            max_phase=4 if target_phase == 4 else 3,
            llm=llm,
            graph_opener=graph_opener,
        ) as graph:
            snap = graph.get_state(config)
            has_ckpt = bool(snap and snap.values)

            if target_phase == 2:
                if has_ckpt:
                    graph.update_state(
                        config,
                        {"gap_approved": True, "current_stage": "research_architecture"},
                        as_node="hitl_approve_gap",
                    )
                    graph.invoke(None, config=config)
                else:
                    p1_state = load_phase1_workspace_state(project_id, workspace_dir=workspace_dir)
                    graph.invoke(p1_state, config=config)

            elif target_phase == 3:
                if has_ckpt:
                    graph.update_state(
                        config,
                        {"design_approved": True, "current_stage": "review_loop"},
                        as_node="proposal_drafter",
                    )
                    graph.invoke(None, config=config)
                else:
                    p2_state = load_phase2_workspace_state(project_id, workspace_dir=workspace_dir)
                    graph.invoke(p2_state, config=config)

            elif target_phase == 4:
                if has_ckpt and snap.values.get("proposal_final_md"):
                    upd: dict[str, Any] = {
                        "final_approved": True,
                        "current_stage": "manuscript_conversion",
                        "target_journal": target_journal.strip()
                        or "Peer-Reviewed International Academic Journal",
                        "research_outputs_notes": research_outputs_notes,
                    }
                    graph.update_state(config, upd, as_node="latex_exporter")
                    graph.invoke(None, config=config)
                else:
                    p3_state = load_phase3_workspace_state(
                        project_id,
                        workspace_dir=workspace_dir,
                        target_journal=target_journal,
                        research_outputs_notes=research_outputs_notes,
                    )
                    graph.invoke(p3_state, config=config)

    if cb.events:
        rec = record_token_usage_run(
            proj_dir,
            action_label=f"Advance to Phase {target_phase}",
            model_name=model_hint,
            events=cb.events,
        )
        return (buf.getvalue() + "\n" + format_run_token_summary(rec)).strip()
    return buf.getvalue()
