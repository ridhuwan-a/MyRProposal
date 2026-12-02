"""Phases 1-4 LangGraph state machine with SqliteSaver and 5 dedicated HITL gate nodes."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Optional

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.agents.grant_analyst import grant_analyst_node
from src.agents.latex_exporter import latex_exporter_node
from src.agents.lit_reviewer import (
    lit_reviewer_node,
    lit_search_and_rank_node,
    lit_synthesize_and_gap_node,
    refine_gap_node,
)
from src.agents.manuscript_converter import (
    manuscript_converter_node,
    manuscript_latex_exporter_node,
    refine_manuscript_node,
)
from src.agents.proposal_drafter import proposal_drafter_node
from src.agents.research_architect import refine_design_node, research_architect_node
from src.agents.review_committee import (
    init_review_loop_node,
    polish_final_proposal_node,
    review_committee_node,
    revise_proposal_node,
)
from src.config import get_checkpoint_db_path, get_project_workspace
from src.state import (
    GrantRubric,
    GraphState,
    HumanFeedback,
    PaperRecord,
    ProjectIdea,
)

__all__ = [
    "Command",
    "build_graph",
    "open_graph",
    "build_phase1_graph",
    "open_phase1_graph",
    "build_phase2_graph",
    "open_phase2_graph",
    "build_phase4_graph",
    "open_phase4_graph",
    "load_phase1_workspace_state",
    "load_phase2_workspace_state",
    "load_phase3_workspace_state",
    "hitl_select_idea_node",
    "hitl_upload_fulltexts_node",
    "hitl_approve_gap_node",
    "hitl_approve_design_node",
    "hitl_approve_final_proposal_node",
    "hitl_approve_manuscript_node",
]


def _extract_keywords_from_text(text: str) -> list[str]:
    words = [
        w.lower()
        for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", text)
        if w.lower()
        not in {"with", "from", "that", "this", "into", "focus", "project", "study"}
    ]
    return list(dict.fromkeys(words))[:6]


def _resolve_idea_choice(
    resume_value: Any,
    proposed_ideas: list[ProjectIdea],
    rubric: Optional[GrantRubric],
) -> tuple[ProjectIdea, str]:
    """Parse human resume payload from `hitl_select_idea` into a `ProjectIdea` and note."""
    if isinstance(resume_value, ProjectIdea):
        return resume_value, f"Selected ProjectIdea {resume_value.idea_id}"

    if isinstance(resume_value, int):
        if 1 <= resume_value <= len(proposed_ideas):
            chosen = proposed_ideas[resume_value - 1]
            return chosen, f"Selected idea #{resume_value} ({chosen.idea_id})"
        raise ValueError(
            f"Choice index {resume_value} out of range (1..{len(proposed_ideas)})."
        )

    if isinstance(resume_value, dict):
        if "choice" in resume_value:
            idx = int(resume_value["choice"])
            if not (1 <= idx <= len(proposed_ideas)):
                raise ValueError(
                    f"Choice index {idx} out of range (1..{len(proposed_ideas)})."
                )
            base = proposed_ideas[idx - 1]
            mods = str(resume_value.get("modifications") or "").strip()
            updates: dict[str, Any] = {}
            if resume_value.get("title"):
                updates["title"] = str(resume_value["title"]).strip()
            if resume_value.get("target_theme"):
                updates["target_theme"] = str(resume_value["target_theme"]).strip()
            if resume_value.get("preliminary_keywords"):
                updates["preliminary_keywords"] = list(resume_value["preliminary_keywords"])
            if mods:
                updates["core_concept"] = (
                    f"{base.core_concept}\n\nResearcher Modifications: {mods}"
                )
                extra_kw = _extract_keywords_from_text(mods)
                updates["preliminary_keywords"] = list(
                    dict.fromkeys(base.preliminary_keywords + extra_kw)
                )
            updated = base.model_copy(update=updates) if updates else base
            return updated, mods or f"Selected idea #{idx} ({base.idea_id})"

        default_theme = (
            rubric.thematic_priorities[0]
            if rubric and rubric.thematic_priorities
            else "Custom Grant Priority Theme"
        )
        title = str(resume_value.get("title") or "Custom Researcher Proposal Idea").strip()
        core_concept = str(
            resume_value.get("core_concept")
            or resume_value.get("description")
            or title
        ).strip()
        idea = ProjectIdea(
            idea_id=str(resume_value.get("idea_id") or "IDEA-CUSTOM"),
            title=title,
            target_theme=str(resume_value.get("target_theme") or default_theme),
            core_concept=core_concept,
            rubric_alignment=str(
                resume_value.get("rubric_alignment")
                or f"Researcher-specified concept aligned with {rubric.grant_title if rubric else 'grant rubric'}."
            ),
            preliminary_keywords=list(
                resume_value.get("preliminary_keywords")
                or _extract_keywords_from_text(f"{title} {core_concept}")
            ),
            estimated_duration_and_scope=resume_value.get("estimated_duration_and_scope"),
        )
        return idea, "Custom idea dictionary provided by researcher"

    if isinstance(resume_value, str):
        raw = resume_value.strip()
        if not raw:
            chosen = proposed_ideas[0]
            return chosen, f"Defaulted to {chosen.idea_id}"

        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(proposed_ideas):
                chosen = proposed_ideas[idx - 1]
                return chosen, f"Selected idea #{idx} ({chosen.idea_id})"
            raise ValueError(
                f"Choice index {idx} out of range (1..{len(proposed_ideas)})."
            )

        for candidate in proposed_ideas:
            if raw.upper() == candidate.idea_id.upper():
                return candidate, f"Selected {candidate.idea_id}"

        idx_mod_match = re.match(r"^(\d+)\s*[:\-]\s*(.+)$", raw, flags=re.DOTALL)
        if idx_mod_match:
            idx = int(idx_mod_match.group(1))
            mods = idx_mod_match.group(2).strip()
            if 1 <= idx <= len(proposed_ideas):
                base = proposed_ideas[idx - 1]
                extra_kw = _extract_keywords_from_text(mods)
                modified = base.model_copy(
                    update={
                        "core_concept": f"{base.core_concept}\n\nResearcher Modifications: {mods}",
                        "preliminary_keywords": list(
                            dict.fromkeys(base.preliminary_keywords + extra_kw)
                        ),
                    }
                )
                return modified, f"Modified idea #{idx}: {mods}"

        default_theme = (
            rubric.thematic_priorities[0]
            if rubric and rubric.thematic_priorities
            else "Custom Grant Priority Theme"
        )
        first_line = raw.splitlines()[0].strip()
        title = first_line[:120] if len(first_line) >= 8 else f"Custom Proposal: {raw[:80]}"
        custom = ProjectIdea(
            idea_id="IDEA-CUSTOM",
            title=title,
            target_theme=default_theme,
            core_concept=raw,
            rubric_alignment=(
                f"Custom researcher-directed idea aligned with {rubric.grant_title if rubric else 'the grant call'}."
            ),
            preliminary_keywords=_extract_keywords_from_text(raw),
            estimated_duration_and_scope=rubric.project_duration if rubric else None,
        )
        return custom, "Custom free-text idea provided by researcher"

    raise ValueError(f"Unsupported resume payload for hitl_select_idea: {type(resume_value)}")


def hitl_select_idea_node(state: GraphState) -> dict[str, Any]:
    """Dedicated HITL gate node 1: pauses to let the user select or customize an idea."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    proposed_ideas = list(state.get("proposed_ideas") or [])
    if not proposed_ideas:
        raise ValueError("Cannot run hitl_select_idea without proposed_ideas in GraphState.")

    resume_value = interrupt(
        {
            "checkpoint": "hitl_select_idea",
            "project_id": project_id,
            "proposed_ideas": [idea.model_dump() for idea in proposed_ideas],
            "ideas_path": state.get("ideas_path"),
            "prompt": (
                "Choose an idea number (1, 2, 3...) or provide custom/modified idea instructions."
            ),
        }
    )

    selected_idea, comment = _resolve_idea_choice(
        resume_value=resume_value,
        proposed_ideas=proposed_ideas,
        rubric=state.get("grant_rubric"),
    )

    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))
    selected_idea_path = project_dir / "selected_idea.json"
    selected_idea_path.write_text(
        selected_idea.model_dump_json(indent=2),
        encoding="utf-8",
    )

    feedback_entry = HumanFeedback(
        stage="hitl_select_idea",
        status="approved",
        comments=comment,
        selected_idea_id=selected_idea.idea_id,
    )

    return {
        "selected_idea": selected_idea,
        "selected_idea_path": str(selected_idea_path),
        "grant_approval_status": "approved",
        "current_stage": "literature_review",
        "feedback_history": [feedback_entry],
    }


def _parse_approval_decision(
    resume_value: Any,
    *,
    default_feedback: str,
) -> tuple[bool, str, bool]:
    """Parse resume payload for HITL approval gates into `(approved, feedback, refetch)`."""
    if isinstance(resume_value, bool):
        return (
            resume_value,
            "" if resume_value else default_feedback,
            False,
        )

    if isinstance(resume_value, dict):
        approved = bool(resume_value.get("approved", False))
        feedback = str(
            resume_value.get("feedback") or resume_value.get("comments") or ""
        ).strip()
        refetch = bool(resume_value.get("refetch_papers", False))
        if not approved and not feedback:
            feedback = default_feedback
        return approved, feedback, refetch

    if isinstance(resume_value, str):
        cleaned = resume_value.strip()
        if cleaned.lower() in {"a", "approve", "approved", "yes", "y", "ok", "lgtm"}:
            return True, "", False
        refetch = any(
            kw in cleaned.lower()
            for kw in ("refetch", "re-fetch", "new search", "search again")
        )
        return False, cleaned, refetch

    raise ValueError(f"Unsupported HITL resume payload: {type(resume_value)}")


def _parse_fulltext_upload_decision(resume_value: Any) -> tuple[list[str], bool]:
    """Parse resume payload for `hitl_upload_fulltexts` into `(uploaded_pdf_paths, skip)`."""
    if resume_value is None or isinstance(resume_value, bool):
        return [], True

    if isinstance(resume_value, dict):
        skip = bool(resume_value.get("skip", False))
        raw_paths = resume_value.get("uploaded_pdf_paths") or []
        if skip or not raw_paths:
            return [], True
        resolved: list[str] = []
        for item in raw_paths:
            p = Path(str(item))
            if p.is_dir():
                resolved.extend(str(f) for f in sorted(p.glob("*.pdf")))
            elif p.is_file() and p.suffix.lower() == ".pdf":
                resolved.append(str(p))
            elif str(item).strip():
                resolved.append(str(item).strip())
        return resolved, (len(resolved) == 0)

    if isinstance(resume_value, (list, tuple)):
        paths = [str(x).strip() for x in resume_value if str(x).strip()]
        return paths, (len(paths) == 0)

    if isinstance(resume_value, str):
        cleaned = resume_value.strip()
        if not cleaned or cleaned.lower() in {"s", "skip", "none", "no", "n", "continue"}:
            return [], True
        candidate = Path(cleaned)
        if candidate.is_dir():
            pdfs = [str(f) for f in sorted(candidate.glob("*.pdf"))]
            return pdfs, (len(pdfs) == 0)
        if candidate.is_file() and candidate.suffix.lower() == ".pdf":
            return [str(candidate)], False
        # Support comma- or semicolon-separated file paths
        parts = [
            p.strip()
            for p in re.split(r"[,;]", cleaned)
            if p.strip() and Path(p.strip()).is_file()
        ]
        return parts, (len(parts) == 0)

    return [], True


def hitl_upload_fulltexts_node(state: GraphState) -> dict[str, Any]:
    """Dedicated HITL gate node 1b: surfaces `shortlisted_papers` for optional full-text PDF upload."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    shortlisted = list(state.get("shortlisted_papers") or [])
    oa_ready_count = sum(
        1 for p in shortlisted if p.get("fulltext_status") == "oa_fetched"
    )

    resume_value = interrupt(
        {
            "checkpoint": "hitl_upload_fulltexts",
            "project_id": project_id,
            "shortlisted_papers": shortlisted,
            "oa_ready_count": oa_ready_count,
            "references_bib_path": state.get("references_bib_path"),
            "prompt": (
                "Optionally upload full-text PDFs for shortlisted papers "
                "(or skip to synthesize literature review & research gaps immediately)."
            ),
        }
    )

    uploaded_paths, skipped = _parse_fulltext_upload_decision(resume_value)
    comment = (
        "Skipped optional full-text PDF upload; proceeding with OA PDFs & verified abstracts."
        if skipped
        else f"Provided {len(uploaded_paths)} full-text PDF(s) for deep synthesis."
    )
    feedback_entry = HumanFeedback(
        stage="hitl_upload_fulltexts",
        status="approved",
        comments=comment,
    )

    return {
        "uploaded_fulltext_pdf_paths": uploaded_paths,
        "fulltext_step_completed": True,
        "current_stage": "literature_synthesis",
        "feedback_history": [feedback_entry],
    }


def hitl_approve_gap_node(state: GraphState) -> dict[str, Any]:
    """Dedicated HITL gate node 2: pauses to approve `research_gap.md` or gather feedback."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    research_gap_md = state.get("research_gap_md") or ""
    retrieved_papers = state.get("retrieved_papers") or []

    resume_value = interrupt(
        {
            "checkpoint": "hitl_approve_gap",
            "project_id": project_id,
            "research_gap_md": research_gap_md,
            "research_gap_path": state.get("research_gap_path"),
            "lit_review_path": state.get("lit_review_path"),
            "references_bib_path": state.get("references_bib_path"),
            "citation_count": len(retrieved_papers),
            "prompt": "Approve research_gap.md ([A]pprove) or provide revision feedback.",
        }
    )

    approved, feedback, refetch = _parse_approval_decision(
        resume_value,
        default_feedback="Please refine the research gaps and strengthen alignment.",
    )
    edited_md = (
        resume_value.get("edited_markdown")
        if isinstance(resume_value, dict) and resume_value.get("edited_markdown")
        else None
    )

    if approved:
        feedback_entry = HumanFeedback(
            stage="hitl_approve_gap",
            status="approved",
            comments="Research gap analysis approved.",
        )
        out_ok: dict[str, Any] = {
            "gap_approved": True,
            "gap_feedback": "",
            "refetch_requested": False,
            "lit_approval_status": "approved",
            "current_stage": "phase_1_complete",
            "feedback_history": [feedback_entry],
        }
        if edited_md is not None:
            out_ok["research_gap_md"] = edited_md
        return out_ok

    revision_count = int(state.get("revision_count") or 0) + 1
    feedback_entry = HumanFeedback(
        stage="hitl_approve_gap",
        status="revision_requested",
        comments=feedback,
    )
    out_rev: dict[str, Any] = {
        "gap_approved": False,
        "gap_feedback": feedback,
        "lit_human_feedback": feedback,
        "refetch_requested": refetch,
        "lit_approval_status": "revision_requested",
        "current_stage": "gap_refinement",
        "revision_count": revision_count,
        "feedback_history": [feedback_entry],
    }
    if edited_md is not None:
        out_rev["research_gap_md"] = edited_md
    return out_rev


def hitl_approve_design_node(state: GraphState) -> dict[str, Any]:
    """Dedicated HITL gate node 3: pauses to approve `research_design` or route to `refine_design`."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"

    resume_value = interrupt(
        {
            "checkpoint": "hitl_approve_design",
            "project_id": project_id,
            "research_design": state.get("research_design") or {},
            "research_design_md": state.get("research_design_md") or "",
            "research_design_md_path": state.get("research_design_md_path"),
            "flowchart_mmd_path": state.get("flowchart_mmd_path"),
            "timeline_mmd_path": state.get("timeline_mmd_path"),
            "conceptual_framework_png_path": state.get("conceptual_framework_png_path"),
            "flowchart_png_path": state.get("flowchart_png_path"),
            "gantt_png_path": state.get("gantt_png_path"),
            "milestones_png_path": state.get("milestones_png_path"),
            "prompt": (
                "Approve the Research Design ([A]pprove) to draft proposal_v1.md, "
                "or provide refinement feedback."
            ),
        }
    )

    approved, feedback, _ = _parse_approval_decision(
        resume_value,
        default_feedback="Please refine the research design, RQs/ROs, and methodology.",
    )
    edited_md = (
        resume_value.get("edited_markdown")
        if isinstance(resume_value, dict) and resume_value.get("edited_markdown")
        else None
    )

    if approved:
        feedback_entry = HumanFeedback(
            stage="hitl_approve_design",
            status="approved",
            comments="Research architecture and design approved.",
        )
        out_ok: dict[str, Any] = {
            "design_approved": True,
            "design_feedback": None,
            "current_stage": "proposal_drafting",
            "feedback_history": [feedback_entry],
        }
        if edited_md is not None:
            out_ok["research_design_md"] = edited_md
        return out_ok

    revision_count = int(state.get("revision_count") or 0) + 1
    feedback_entry = HumanFeedback(
        stage="hitl_approve_design",
        status="revision_requested",
        comments=feedback,
    )
    out_rev: dict[str, Any] = {
        "design_approved": False,
        "design_feedback": feedback,
        "current_stage": "design_refinement",
        "revision_count": revision_count,
        "feedback_history": [feedback_entry],
    }
    if edited_md is not None:
        out_rev["research_design_md"] = edited_md
    return out_rev


def hitl_approve_final_proposal_node(state: GraphState) -> dict[str, Any]:
    """Dedicated HITL gate node 4: displays 3-round scores & approves `proposal_final.md` for LaTeX export."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    history = state.get("review_history") or []
    score_progression = [
        {
            "round_number": item.get("round_number"),
            "overall_weighted_score": item.get("overall_weighted_score"),
            "panel_verdict": item.get("panel_verdict"),
        }
        for item in history
    ]

    resume_value = interrupt(
        {
            "checkpoint": "hitl_approve_final_proposal",
            "project_id": project_id,
            "score_progression": score_progression,
            "proposal_final_path": state.get("proposal_final_path"),
            "review_scorecard_path": state.get("review_scorecard_path"),
            "prompt": (
                "Approve proposal_final.md ([A]pprove) to export compilable proposal.tex, "
                "or provide manual polish instructions."
            ),
        }
    )

    approved, feedback, _ = _parse_approval_decision(
        resume_value,
        default_feedback="Please polish clarity, executive summary, and impact statements.",
    )
    edited_md = (
        resume_value.get("edited_markdown")
        if isinstance(resume_value, dict) and resume_value.get("edited_markdown")
        else None
    )

    if approved:
        feedback_entry = HumanFeedback(
            stage="hitl_approve_final_proposal",
            status="approved",
            comments="Final peer-reviewed proposal approved for LaTeX export.",
        )
        out_ok: dict[str, Any] = {
            "final_approved": True,
            "final_feedback": None,
            "current_stage": "latex_export",
            "feedback_history": [feedback_entry],
        }
        if edited_md is not None:
            out_ok["proposal_final_md"] = edited_md
            out_ok["current_proposal_md"] = edited_md
        return out_ok

    revision_count = int(state.get("revision_count") or 0) + 1
    feedback_entry = HumanFeedback(
        stage="hitl_approve_final_proposal",
        status="revision_requested",
        comments=feedback,
    )
    out_rev: dict[str, Any] = {
        "final_approved": False,
        "final_feedback": feedback,
        "current_stage": "final_proposal_polish",
        "revision_count": revision_count,
        "feedback_history": [feedback_entry],
    }
    if edited_md is not None:
        out_rev["proposal_final_md"] = edited_md
        out_rev["current_proposal_md"] = edited_md
    return out_rev


def hitl_approve_manuscript_node(state: GraphState) -> dict[str, Any]:
    """Dedicated HITL gate node 5 (Phase 4): pauses to approve or refine `manuscript_imrad.md`."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    ms_data = state.get("manuscript_data") or {}

    resume_value = interrupt(
        {
            "checkpoint": "hitl_approve_manuscript",
            "project_id": project_id,
            "manuscript_title": ms_data.get("manuscript_title", ""),
            "target_journal": state.get("target_journal", ""),
            "abstract": ms_data.get("abstract", ""),
            "keywords": ms_data.get("keywords", []),
            "results_findings": ms_data.get("results_findings", []),
            "manuscript_md_path": state.get("manuscript_md_path"),
            "manuscript_results_png_path": state.get("manuscript_results_png_path"),
            "prompt": (
                "Approve manuscript_imrad.md ([A]pprove) to export manuscript.tex & Overleaf ZIP, "
                "or provide manuscript revision feedback."
            ),
        }
    )

    approved, feedback, _ = _parse_approval_decision(
        resume_value,
        default_feedback="Please sharpen the Discussion implications and Results framing.",
    )
    edited_md = (
        resume_value.get("edited_markdown")
        if isinstance(resume_value, dict) and resume_value.get("edited_markdown")
        else None
    )

    if approved:
        feedback_entry = HumanFeedback(
            stage="hitl_approve_manuscript",
            status="approved",
            comments="IMRaD journal manuscript approved for LaTeX export.",
        )
        out_ok: dict[str, Any] = {
            "manuscript_approved": True,
            "manuscript_feedback": None,
            "current_stage": "manuscript_latex_export",
            "feedback_history": [feedback_entry],
        }
        if edited_md is not None:
            out_ok["manuscript_md"] = edited_md
        return out_ok

    revision_count = int(state.get("revision_count") or 0) + 1
    feedback_entry = HumanFeedback(
        stage="hitl_approve_manuscript",
        status="revision_requested",
        comments=feedback,
    )
    out_rev: dict[str, Any] = {
        "manuscript_approved": False,
        "manuscript_feedback": feedback,
        "current_stage": "manuscript_refinement",
        "revision_count": revision_count,
        "feedback_history": [feedback_entry],
    }
    if edited_md is not None:
        out_rev["manuscript_md"] = edited_md
    return out_rev


def _route_from_start_phase4(
    state: GraphState,
) -> Literal[
    "grant_analyst",
    "research_architect",
    "init_review_loop",
    "manuscript_converter",
]:
    """Route directly to Phase 4, 3, or 2 when hydrated from completed workspace state."""
    if state.get("current_stage") in {"phase_3_complete", "manuscript_conversion"} or (
        state.get("final_approved") and state.get("proposal_final_md")
    ):
        return "manuscript_converter"
    if state.get("current_stage") in {"phase_2_complete", "review_loop"} or (
        state.get("proposal_v1_md") and state.get("design_approved")
    ):
        return "init_review_loop"
    if state.get("gap_approved") or state.get("current_stage") in {
        "phase_1_complete",
        "research_architecture",
    }:
        return "research_architect"
    return "grant_analyst"


def _route_from_start_phase3(
    state: GraphState,
) -> Literal["grant_analyst", "research_architect", "init_review_loop"]:
    if state.get("current_stage") in {"phase_2_complete", "review_loop"} or (
        state.get("proposal_v1_md") and state.get("design_approved")
    ):
        return "init_review_loop"
    if state.get("gap_approved") or state.get("current_stage") in {
        "phase_1_complete",
        "research_architecture",
    }:
        return "research_architect"
    return "grant_analyst"


def _route_from_start_phase2(
    state: GraphState,
) -> Literal["grant_analyst", "research_architect"]:
    if state.get("gap_approved") or state.get("current_stage") in {
        "phase_1_complete",
        "research_architecture",
    }:
        return "research_architect"
    return "grant_analyst"


def _route_after_grant_analyst(
    state: GraphState,
) -> Literal["hitl_select_idea", "lit_search_and_rank"]:
    """Bypass `hitl_select_idea` in Mode B (`aim_mode == 'fast_track'`) when `selected_idea` is populated."""
    if (
        state.get("aim_mode") == "fast_track"
        and state.get("overarching_aim")
        and state.get("selected_idea") is not None
    ):
        return "lit_search_and_rank"
    return "hitl_select_idea"


def _route_after_gap_review_phase2(
    state: GraphState,
) -> Literal["research_architect", "refine_gap", "lit_search_and_rank"]:
    if state.get("gap_approved"):
        return "research_architect"
    if state.get("refetch_requested"):
        return "lit_search_and_rank"
    return "refine_gap"


def _route_after_gap_review_phase1_only(
    state: GraphState,
) -> Literal["end", "refine_gap", "lit_search_and_rank"]:
    if state.get("gap_approved"):
        return "end"
    if state.get("refetch_requested"):
        return "lit_search_and_rank"
    return "refine_gap"


def _route_after_design_review(
    state: GraphState,
) -> Literal["proposal_drafter", "refine_design"]:
    if state.get("design_approved"):
        return "proposal_drafter"
    return "refine_design"


def _route_after_revision_round(
    state: GraphState,
) -> Literal["review_committee", "hitl_approve_final_proposal"]:
    if state.get("review_loop_complete"):
        return "hitl_approve_final_proposal"
    history = state.get("review_history") or []
    round_num = int(state.get("review_round") or 1)
    if round_num >= 3 and state.get("proposal_final_md"):
        return "hitl_approve_final_proposal"
    if history:
        latest = history[-1]
        latest_score = float(latest.get("overall_weighted_score") or 0.0)
        rem_fixes = list(latest.get("required_fixes") or [])
        rem_flags = list(latest.get("citation_audit_flags") or [])
        if latest_score >= 90.0 and len(rem_fixes) == 0 and len(rem_flags) == 0:
            return "hitl_approve_final_proposal"
    return "review_committee"


def _route_after_final_approval(
    state: GraphState,
) -> Literal["latex_exporter", "polish_final_proposal"]:
    if state.get("final_approved"):
        return "latex_exporter"
    return "polish_final_proposal"


def _route_after_manuscript_approval(
    state: GraphState,
) -> Literal["manuscript_latex_exporter", "refine_manuscript"]:
    if state.get("manuscript_approved"):
        return "manuscript_latex_exporter"
    return "refine_manuscript"


def load_phase1_workspace_state(
    project_id: str,
    workspace_dir: Optional[str | Path] = None,
) -> GraphState:
    """Hydrate a Phase-1-complete `GraphState` from `workspace/<project_id>/` files on disk."""
    project_dir = get_project_workspace(project_id, workspace_dir=workspace_dir)
    required = [
        project_dir / "grant_rubric.json",
        project_dir / "selected_idea.json",
        project_dir / "lit_review.md",
        project_dir / "research_gap.md",
        project_dir / "references.bib",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Cannot start Phase 2 for '{project_id}'; missing Phase 1 workspace files: {missing}"
        )

    rubric = GrantRubric.model_validate_json(
        (project_dir / "grant_rubric.json").read_text(encoding="utf-8")
    )
    selected_idea = ProjectIdea.model_validate_json(
        (project_dir / "selected_idea.json").read_text(encoding="utf-8")
    )
    lit_review_md = (project_dir / "lit_review.md").read_text(encoding="utf-8")
    research_gap_md = (project_dir / "research_gap.md").read_text(encoding="utf-8")

    papers: list[PaperRecord] = []
    papers_raw_file = project_dir / "papers_raw.json"
    if papers_raw_file.exists():
        raw_items = json.loads(papers_raw_file.read_text(encoding="utf-8"))
        papers = [PaperRecord.model_validate(item) for item in raw_items]

    state: GraphState = {
        "project_id": project_id,
        "thread_id": project_id,
        "grant_rubric": rubric,
        "grant_rubric_path": str(project_dir / "grant_rubric.json"),
        "selected_idea": selected_idea,
        "selected_idea_path": str(project_dir / "selected_idea.json"),
        "retrieved_papers": papers,
        "lit_review_md": lit_review_md,
        "research_gap_md": research_gap_md,
        "papers_raw_path": str(papers_raw_file) if papers_raw_file.exists() else None,
        "references_bib_path": str(project_dir / "references.bib"),
        "lit_review_path": str(project_dir / "lit_review.md"),
        "research_gap_path": str(project_dir / "research_gap.md"),
        "gap_approved": True,
        "current_stage": "research_architecture",
    }
    if workspace_dir is not None:
        state["workspace_dir"] = str(workspace_dir)
    return state


def load_phase2_workspace_state(
    project_id: str,
    workspace_dir: Optional[str | Path] = None,
) -> GraphState:
    """Hydrate a Phase-2-complete `GraphState` from `workspace/<project_id>/` files on disk."""
    state = load_phase1_workspace_state(project_id, workspace_dir=workspace_dir)
    project_dir = get_project_workspace(project_id, workspace_dir=workspace_dir)

    required_p2 = [
        project_dir / "research_design.json",
        project_dir / "proposal_v1.md",
    ]
    missing = [p.name for p in required_p2 if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Cannot start Phase 3 for '{project_id}'; missing Phase 2 workspace files: {missing}"
        )

    research_design = json.loads(
        (project_dir / "research_design.json").read_text(encoding="utf-8")
    )
    proposal_v1_md = (project_dir / "proposal_v1.md").read_text(encoding="utf-8")
    flowchart_mmd = (
        (project_dir / "flowchart.mmd").read_text(encoding="utf-8")
        if (project_dir / "flowchart.mmd").exists()
        else research_design.get("flowchart_mermaid", "")
    )
    timeline_mmd = (
        (project_dir / "timeline.mmd").read_text(encoding="utf-8")
        if (project_dir / "timeline.mmd").exists()
        else research_design.get("gantt_mermaid", "")
    )

    state.update(
        {
            "research_design": research_design,
            "research_design_md": (
                (project_dir / "research_design.md").read_text(encoding="utf-8")
                if (project_dir / "research_design.md").exists()
                else ""
            ),
            "flowchart_mmd": flowchart_mmd,
            "timeline_mmd": timeline_mmd,
            "research_design_json_path": str(project_dir / "research_design.json"),
            "research_design_md_path": str(project_dir / "research_design.md"),
            "flowchart_mmd_path": str(project_dir / "flowchart.mmd"),
            "timeline_mmd_path": str(project_dir / "timeline.mmd"),
            "design_approved": True,
            "proposal_v1_md": proposal_v1_md,
            "proposal_v1_path": str(project_dir / "proposal_v1.md"),
            "current_stage": "review_loop",
        }
    )
    return state


def load_phase3_workspace_state(
    project_id: str,
    workspace_dir: Optional[str | Path] = None,
    *,
    target_journal: str = "",
    research_outputs_notes: str = "",
) -> GraphState:
    """Hydrate a Phase-3-complete (or Phase-2-complete) workspace for Phase 4 IMRaD conversion."""
    state = load_phase2_workspace_state(project_id, workspace_dir=workspace_dir)
    project_dir = get_project_workspace(project_id, workspace_dir=workspace_dir)

    final_file = project_dir / "proposal_final.md"
    source_proposal_md = (
        final_file.read_text(encoding="utf-8")
        if final_file.exists()
        else state["proposal_v1_md"]
    )

    state.update(
        {
            "proposal_final_md": source_proposal_md,
            "proposal_final_path": str(final_file)
            if final_file.exists()
            else state.get("proposal_v1_path"),
            "final_approved": True,
            "target_journal": target_journal.strip()
            or "Peer-Reviewed International Academic Journal",
            "research_outputs_notes": research_outputs_notes,
            "current_stage": "manuscript_conversion",
        }
    )
    return state


def _open_wal_sqlite_connection(db_path: Path) -> sqlite3.Connection:
    """Open a concurrency-safe SQLite connection with WAL mode and 30s busy timeout."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    return conn


def build_graph(
    checkpointer: Optional[Any] = None,
    *,
    db_path: Optional[str | Path] = None,
    llm: Optional[Any] = None,
    search_fn: Optional[Callable[[list[str], int], list[PaperRecord]]] = None,
    citation_search_fn: Optional[Callable[[str, int], list[PaperRecord]]] = None,
    max_phase: int = 3,
    stop_after_phase1: bool = False,
    compile_pdf: bool = True,
):
    """Compile and return the LangGraph `StateGraph` backed by `SqliteSaver`.

    `max_phase=3` (default): Grant Proposal pipeline (Phases 1 -> 2 -> 3 -> `proposal.tex`).
    `max_phase=4`: Full Grant Proposal + Phase 4 IMRaD Journal Manuscript Converter (`manuscript.tex`).
    `max_phase=2`: Phases 1 -> 2 (`proposal_v1.md`).
    `max_phase=1` (or `stop_after_phase1=True`): Phase 1 only.
    """
    effective_phase = 1 if stop_after_phase1 else max_phase

    if checkpointer is None:
        resolved_db = Path(db_path) if db_path is not None else get_checkpoint_db_path()
        conn = _open_wal_sqlite_connection(resolved_db)
        checkpointer = SqliteSaver(conn)
        checkpointer.setup()

    builder = StateGraph(GraphState)

    builder.add_node(
        "grant_analyst",
        lambda state: grant_analyst_node(state, llm=llm),
    )
    builder.add_node("hitl_select_idea", hitl_select_idea_node)
    builder.add_node(
        "lit_search_and_rank",
        lambda state: lit_search_and_rank_node(state, llm=llm, search_fn=search_fn),
    )
    builder.add_node("hitl_upload_fulltexts", hitl_upload_fulltexts_node)
    builder.add_node(
        "lit_synthesize_and_gap",
        lambda state: lit_synthesize_and_gap_node(state, llm=llm),
    )
    builder.add_node("hitl_approve_gap", hitl_approve_gap_node)
    builder.add_node(
        "refine_gap",
        lambda state: refine_gap_node(state, llm=llm),
    )

    if effective_phase == 1:
        builder.add_edge(START, "grant_analyst")
        builder.add_conditional_edges(
            "grant_analyst",
            _route_after_grant_analyst,
            {
                "hitl_select_idea": "hitl_select_idea",
                "lit_search_and_rank": "lit_search_and_rank",
            },
        )
        builder.add_edge("hitl_select_idea", "lit_search_and_rank")
        builder.add_edge("lit_search_and_rank", "hitl_upload_fulltexts")
        builder.add_edge("hitl_upload_fulltexts", "lit_synthesize_and_gap")
        builder.add_edge("lit_synthesize_and_gap", "hitl_approve_gap")
        builder.add_conditional_edges(
            "hitl_approve_gap",
            _route_after_gap_review_phase1_only,
            {
                "end": END,
                "refine_gap": "refine_gap",
                "lit_search_and_rank": "lit_search_and_rank",
            },
        )
        builder.add_edge("refine_gap", "hitl_approve_gap")
        return builder.compile(checkpointer=checkpointer)

    builder.add_node(
        "research_architect",
        lambda state: research_architect_node(state, llm=llm),
    )
    builder.add_node("hitl_approve_design", hitl_approve_design_node)
    builder.add_node(
        "refine_design",
        lambda state: refine_design_node(state, llm=llm),
    )
    builder.add_node(
        "proposal_drafter",
        lambda state: proposal_drafter_node(state, llm=llm),
    )

    builder.add_conditional_edges(
        "grant_analyst",
        _route_after_grant_analyst,
        {
            "hitl_select_idea": "hitl_select_idea",
            "lit_search_and_rank": "lit_search_and_rank",
        },
    )
    builder.add_edge("hitl_select_idea", "lit_search_and_rank")
    builder.add_edge("lit_search_and_rank", "hitl_upload_fulltexts")
    builder.add_edge("hitl_upload_fulltexts", "lit_synthesize_and_gap")
    builder.add_edge("lit_synthesize_and_gap", "hitl_approve_gap")
    builder.add_conditional_edges(
        "hitl_approve_gap",
        _route_after_gap_review_phase2,
        {
            "research_architect": "research_architect",
            "refine_gap": "refine_gap",
            "lit_search_and_rank": "lit_search_and_rank",
        },
    )
    builder.add_edge("refine_gap", "hitl_approve_gap")

    builder.add_edge("research_architect", "hitl_approve_design")
    builder.add_conditional_edges(
        "hitl_approve_design",
        _route_after_design_review,
        {
            "proposal_drafter": "proposal_drafter",
            "refine_design": "refine_design",
        },
    )
    builder.add_edge("refine_design", "hitl_approve_design")

    if effective_phase == 2:
        builder.add_conditional_edges(
            START,
            _route_from_start_phase2,
            {
                "grant_analyst": "grant_analyst",
                "research_architect": "research_architect",
            },
        )
        builder.add_edge("proposal_drafter", END)
        return builder.compile(checkpointer=checkpointer)

    # Phase 3 nodes
    builder.add_node("init_review_loop", init_review_loop_node)
    builder.add_node(
        "review_committee",
        lambda state: review_committee_node(state, llm=llm),
    )
    builder.add_node(
        "revise_proposal",
        lambda state: revise_proposal_node(
            state, llm=llm, citation_search_fn=citation_search_fn
        ),
    )
    builder.add_node("hitl_approve_final_proposal", hitl_approve_final_proposal_node)
    builder.add_node(
        "polish_final_proposal",
        lambda state: polish_final_proposal_node(state, llm=llm),
    )
    builder.add_node(
        "latex_exporter",
        lambda state: latex_exporter_node(state, compile_pdf=compile_pdf),
    )

    builder.add_edge("proposal_drafter", "init_review_loop")
    builder.add_edge("init_review_loop", "review_committee")
    builder.add_edge("review_committee", "revise_proposal")
    builder.add_conditional_edges(
        "revise_proposal",
        _route_after_revision_round,
        {
            "review_committee": "review_committee",
            "hitl_approve_final_proposal": "hitl_approve_final_proposal",
        },
    )
    builder.add_conditional_edges(
        "hitl_approve_final_proposal",
        _route_after_final_approval,
        {
            "latex_exporter": "latex_exporter",
            "polish_final_proposal": "polish_final_proposal",
        },
    )
    builder.add_edge("polish_final_proposal", "hitl_approve_final_proposal")

    if effective_phase == 3:
        builder.add_conditional_edges(
            START,
            _route_from_start_phase3,
            {
                "grant_analyst": "grant_analyst",
                "research_architect": "research_architect",
                "init_review_loop": "init_review_loop",
            },
        )
        builder.add_edge("latex_exporter", END)
        return builder.compile(checkpointer=checkpointer)

    # Phase 4 nodes (IMRaD Journal Manuscript Converter + HITL Gate 5 + Manuscript LaTeX Exporter)
    builder.add_node(
        "manuscript_converter",
        lambda state: manuscript_converter_node(state, llm=llm),
    )
    builder.add_node("hitl_approve_manuscript", hitl_approve_manuscript_node)
    builder.add_node(
        "refine_manuscript",
        lambda state: refine_manuscript_node(state, llm=llm),
    )
    builder.add_node(
        "manuscript_latex_exporter",
        lambda state: manuscript_latex_exporter_node(state, compile_pdf=compile_pdf),
    )

    builder.add_conditional_edges(
        START,
        _route_from_start_phase4,
        {
            "grant_analyst": "grant_analyst",
            "research_architect": "research_architect",
            "init_review_loop": "init_review_loop",
            "manuscript_converter": "manuscript_converter",
        },
    )
    builder.add_edge("latex_exporter", "manuscript_converter")
    builder.add_edge("manuscript_converter", "hitl_approve_manuscript")
    builder.add_conditional_edges(
        "hitl_approve_manuscript",
        _route_after_manuscript_approval,
        {
            "manuscript_latex_exporter": "manuscript_latex_exporter",
            "refine_manuscript": "refine_manuscript",
        },
    )
    builder.add_edge("refine_manuscript", "hitl_approve_manuscript")
    builder.add_edge("manuscript_latex_exporter", END)

    return builder.compile(checkpointer=checkpointer)


@contextmanager
def open_graph(
    *,
    db_path: Optional[str | Path] = None,
    llm: Optional[Any] = None,
    search_fn: Optional[Callable[[list[str], int], list[PaperRecord]]] = None,
    citation_search_fn: Optional[Callable[[str, int], list[PaperRecord]]] = None,
    max_phase: int = 3,
    stop_after_phase1: bool = False,
    compile_pdf: bool = True,
) -> Iterator[Any]:
    """Context manager opening `SqliteSaver` in WAL mode with 30s timeout for Phases 1-4."""
    resolved_db = Path(db_path) if db_path is not None else get_checkpoint_db_path()
    conn = _open_wal_sqlite_connection(resolved_db)
    try:
        saver = SqliteSaver(conn)
        saver.setup()
        yield build_graph(
            checkpointer=saver,
            llm=llm,
            search_fn=search_fn,
            citation_search_fn=citation_search_fn,
            max_phase=max_phase,
            stop_after_phase1=stop_after_phase1,
            compile_pdf=compile_pdf,
        )
    finally:
        conn.close()


def build_phase1_graph(
    checkpointer: Optional[Any] = None,
    *,
    db_path: Optional[str | Path] = None,
    llm: Optional[Any] = None,
    search_fn: Optional[Callable[[list[str], int], list[PaperRecord]]] = None,
):
    return build_graph(
        checkpointer=checkpointer,
        db_path=db_path,
        llm=llm,
        search_fn=search_fn,
        max_phase=1,
    )


@contextmanager
def open_phase1_graph(
    *,
    db_path: Optional[str | Path] = None,
    llm: Optional[Any] = None,
    search_fn: Optional[Callable[[list[str], int], list[PaperRecord]]] = None,
) -> Iterator[Any]:
    with open_graph(
        db_path=db_path,
        llm=llm,
        search_fn=search_fn,
        max_phase=1,
    ) as graph:
        yield graph


def build_phase2_graph(
    checkpointer: Optional[Any] = None,
    *,
    db_path: Optional[str | Path] = None,
    llm: Optional[Any] = None,
    search_fn: Optional[Callable[[list[str], int], list[PaperRecord]]] = None,
):
    return build_graph(
        checkpointer=checkpointer,
        db_path=db_path,
        llm=llm,
        search_fn=search_fn,
        max_phase=2,
    )


@contextmanager
def open_phase2_graph(
    *,
    db_path: Optional[str | Path] = None,
    llm: Optional[Any] = None,
    search_fn: Optional[Callable[[list[str], int], list[PaperRecord]]] = None,
) -> Iterator[Any]:
    with open_graph(
        db_path=db_path,
        llm=llm,
        search_fn=search_fn,
        max_phase=2,
    ) as graph:
        yield graph


def build_phase4_graph(
    checkpointer: Optional[Any] = None,
    *,
    db_path: Optional[str | Path] = None,
    llm: Optional[Any] = None,
    search_fn: Optional[Callable[[list[str], int], list[PaperRecord]]] = None,
    compile_pdf: bool = True,
):
    """Full Phases 1 -> 4 graph builder including IMRaD Journal Manuscript Converter."""
    return build_graph(
        checkpointer=checkpointer,
        db_path=db_path,
        llm=llm,
        search_fn=search_fn,
        max_phase=4,
        compile_pdf=compile_pdf,
    )


@contextmanager
def open_phase4_graph(
    *,
    db_path: Optional[str | Path] = None,
    llm: Optional[Any] = None,
    search_fn: Optional[Callable[[list[str], int], list[PaperRecord]]] = None,
    compile_pdf: bool = True,
) -> Iterator[Any]:
    """Full Phases 1 -> 4 context manager including IMRaD Journal Manuscript Converter."""
    with open_graph(
        db_path=db_path,
        llm=llm,
        search_fn=search_fn,
        max_phase=4,
        compile_pdf=compile_pdf,
    ) as graph:
        yield graph
