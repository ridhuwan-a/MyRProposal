"""Agent 1: Grant Analyst — extracts rubric, ingests seed PDFs, & handles Guided vs Fast-Track Aim Modes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_llm, get_project_workspace
from src.state import (
    AimMode,
    GrantAnalystOutput,
    GrantRubric,
    GraphState,
    HumanFeedback,
    ProjectIdea,
)
from src.tools.pdf_parser import extract_text_from_pdf
from src.tools.reference_ingestor import (
    format_seed_references_for_prompt,
    ingest_seed_references,
)

GRANT_ANALYST_SYSTEM_PROMPT = """You are the Grant Analyst (Agent 1) in an academic grant & publication multi-agent system.
Your job is two-fold:
1. Carefully analyze the provided grant call / guideline document and extract a complete, faithful `GrantRubric`.
   - Capture exact eligibility requirements, funding caps/ceilings, project duration, allowable and non-allowable budget items, thematic priorities/clusters, mandatory proposal sections, expected outputs/KPIs (publications, postgraduate talent, IP, prototypes, etc.), formatting/governance rules, and reviewer evaluation criteria (including weights/marks where stated).
   - Never fabricate deadlines, caps, or rules that do not appear in the text.
   - Write all fields in clear academic English while preserving official scheme names or vote codes where helpful.

2. Generate `ProjectIdea` candidates (`IDEA-1`, `IDEA-2`, `IDEA-3`) strictly aligned with the grant rubric, researcher constraints, and any relevant policy/statistical context in `SEED_REFERENCES`:
   - **Standard Mode (no `OVERARCHING_AIM`):** Propose 3 distinct flagship ideas tailored to the researcher's domain/topic and the grant's priority clusters.
   - **Mode A (`AIM_MODE = guided` with `OVERARCHING_AIM`):** Generate 3 distinct, high-scoring strategic variations/angles all faithfully anchored to `OVERARCHING_AIM`.
   - **Mode B (`AIM_MODE = fast_track` with `OVERARCHING_AIM`):** Make `IDEA-1` the sharpened, rubric-validated flagship formulation of `OVERARCHING_AIM` (optimizing title, priority-cluster fit, KPI alignment, and preliminary search keywords without altering the researcher's core intent), followed by 2 complementary comparison angles (`IDEA-2`, `IDEA-3`) for reference."""


def resolve_scholarly_context(state: GraphState) -> dict[str, Any]:
    """Merge optional `researcher_context` dict with dedicated top-level `GraphState` fields."""
    rc = dict(state.get("researcher_context") or {})

    overarching_aim = state.get("overarching_aim")
    if overarching_aim is None:
        overarching_aim = rc.get("overarching_aim")
    overarching_aim = (overarching_aim or "").strip() or None

    raw_mode = state.get("aim_mode") or rc.get("aim_mode") or "guided"
    aim_mode: AimMode = "fast_track" if str(raw_mode).strip() == "fast_track" else "guided"

    seed_refs_dir = state.get("seed_refs_dir") or rc.get("seed_refs_dir")
    seed_refs_dir = str(seed_refs_dir).strip() if seed_refs_dir else None

    paradigm = state.get("paradigm") or rc.get("paradigm")
    if paradigm not in {"positivism", "interpretivism", "pragmatism"}:
        paradigm = None

    theoretical_lens = state.get("theoretical_lens") or rc.get("theoretical_lens")
    theoretical_lens = str(theoretical_lens).strip() if theoretical_lens else None

    known_datasets = (
        state.get("known_datasets_or_sample") or rc.get("known_datasets_or_sample")
    )
    known_datasets = str(known_datasets).strip() if known_datasets else None

    grant_constraints = state.get("grant_constraints") or rc.get("grant_constraints")
    if not isinstance(grant_constraints, dict):
        grant_constraints = None

    return {
        "overarching_aim": overarching_aim,
        "aim_mode": aim_mode,
        "seed_refs_dir": seed_refs_dir,
        "paradigm": paradigm,
        "theoretical_lens": theoretical_lens,
        "known_datasets_or_sample": known_datasets,
        "grant_constraints": grant_constraints,
    }


def format_ideas_markdown(
    rubric: GrantRubric,
    ideas: list[ProjectIdea],
    research_topic: Optional[str] = None,
    overarching_aim: Optional[str] = None,
    aim_mode: AimMode = "guided",
) -> str:
    """Render proposed grant ideas and key rubric highlights as a clean Markdown document."""
    lines: list[str] = [
        f"# Proposed Grant Ideas — {rubric.grant_title}",
        "",
        f"**Funding Agency:** {rubric.funding_agency}  ",
    ]
    if rubric.program_or_call_id:
        lines.append(f"**Scheme / Program ID:** {rubric.program_or_call_id}  ")
    if rubric.budget_ceiling:
        lines.append(f"**Budget Ceiling:** {rubric.budget_ceiling}  ")
    if rubric.project_duration:
        lines.append(f"**Project Duration:** {rubric.project_duration}  ")
    if research_topic:
        lines.append(f"**Researcher Focus / Domain:** {research_topic}  ")
    if overarching_aim:
        lines.append(f"**Overarching Aim ({aim_mode}):** {overarching_aim}  ")

    lines.extend(
        [
            "",
            "## Grant Call Executive Summary",
            rubric.summary,
            "",
            "---",
            "",
            "## Candidate Project Ideas",
            "",
        ]
    )

    for idea in ideas:
        lines.extend(
            [
                f"### {idea.idea_id}: {idea.title}",
                f"- **Target Priority / Theme:** {idea.target_theme}",
            ]
        )
        if idea.estimated_duration_and_scope:
            lines.append(
                f"- **Estimated Duration & Scope:** {idea.estimated_duration_and_scope}"
            )
        lines.extend(
            [
                "",
                "#### Core Concept",
                idea.core_concept,
                "",
                "#### Rubric & KPI Alignment",
                idea.rubric_alignment,
                "",
                "#### Preliminary Literature Search Keywords",
                ", ".join(f"`{kw}`" for kw in idea.preliminary_keywords)
                if idea.preliminary_keywords
                else "_None_",
                "",
                "---",
                "",
            ]
        )

    return "\n".join(lines).strip() + "\n"


def _build_user_prompt(
    *,
    grant_text: str,
    research_topic: str = "",
    overarching_aim: Optional[str] = None,
    aim_mode: AimMode = "guided",
    theoretical_lens: Optional[str] = None,
    known_datasets: Optional[str] = None,
    grant_constraints: Optional[dict[str, Any]] = None,
    seed_refs: Optional[list[Any]] = None,
    human_feedback: str = "",
) -> str:
    """Construct the user prompt containing researcher context, seed PDFs, & extracted grant text."""
    context_blocks: list[str] = []
    if research_topic.strip():
        context_blocks.append(
            f"RESEARCHER DOMAIN / TOPIC INTEREST:\n{research_topic.strip()}"
        )
    else:
        context_blocks.append(
            "RESEARCHER DOMAIN / TOPIC INTEREST:\n"
            "Not specified — propose high-impact academic ideas aligned with the grant's flagship themes."
        )

    if overarching_aim:
        context_blocks.append(
            f"OVERARCHING_AIM (AIM_MODE = {aim_mode}):\n{overarching_aim}\n"
            + (
                "Instruction: Sharpen OVERARCHING_AIM into IDEA-1 as the direct fast-track selected concept."
                if aim_mode == "fast_track"
                else "Instruction: Generate 3 distinct proposal angles all anchored to OVERARCHING_AIM."
            )
        )

    if theoretical_lens:
        context_blocks.append(f"PREFERRED THEORETICAL LENS:\n{theoretical_lens}")
    if known_datasets:
        context_blocks.append(f"KNOWN DATASETS / SAMPLE FRAME:\n{known_datasets}")
    if grant_constraints:
        context_blocks.append(
            f"EXPLICIT GRANT CONSTRAINTS OVERRIDE:\n{json.dumps(grant_constraints, indent=2)}"
        )
    if seed_refs:
        seed_prompt = format_seed_references_for_prompt(seed_refs)
        if seed_prompt:
            context_blocks.append(seed_prompt)

    if human_feedback.strip():
        context_blocks.append(
            f"HUMAN REVIEWER REVISION FEEDBACK (incorporate carefully):\n{human_feedback.strip()}"
        )

    context_section = "\n\n".join(context_blocks)
    return (
        f"{context_section}\n\n"
        "=== BEGIN GRANT CALL / GUIDELINE TEXT ===\n"
        f"{grant_text}\n"
        "=== END GRANT CALL / GUIDELINE TEXT ==="
    )


def grant_analyst_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
) -> dict[str, Any]:
    """LangGraph node for Agent 1 (Grant Analyst).

    Supports:
      - Ingesting optional `seed_refs_dir` PDFs into `seed_references.json`.
      - Mode A (`aim_mode == 'guided'`): 3 variations -> `hitl_select_idea`.
      - Mode B (`aim_mode == 'fast_track'` with `overarching_aim`): sharpens aim, writes
        `selected_idea.json`, and populates `selected_idea` to bypass `hitl_select_idea`.
    """
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    workspace_dir = state.get("workspace_dir")
    project_dir: Path = get_project_workspace(project_id, workspace_dir=workspace_dir)

    raw_grant_text = (state.get("raw_grant_text") or "").strip()
    if not raw_grant_text:
        pdf_path = state.get("grant_pdf_path")
        if not pdf_path:
            raise ValueError(
                "GraphState must provide 'grant_pdf_path' (or pre-extracted 'raw_grant_text')."
            )
        raw_grant_text = extract_text_from_pdf(pdf_path)

    ctx = resolve_scholarly_context(state)
    research_topic = state.get("research_topic") or ""
    human_feedback = state.get("grant_human_feedback") or ""

    model = llm or get_llm()

    # Ingest optional seed PDF folder if configured and not already cached in state
    seed_records_raw = list(state.get("seed_references") or [])
    seed_refs_path: Optional[str] = state.get("seed_references_path")
    if not seed_records_raw and ctx["seed_refs_dir"]:
        ingested = ingest_seed_references(
            ctx["seed_refs_dir"],
            project_dir=project_dir,
            llm=model,
        )
        seed_records_raw = [r.model_dump() for r in ingested]
        if ingested:
            seed_refs_path = str(project_dir / "seed_references.json")

    structured_llm = model.with_structured_output(GrantAnalystOutput)
    messages = [
        SystemMessage(content=GRANT_ANALYST_SYSTEM_PROMPT),
        HumanMessage(
            content=_build_user_prompt(
                grant_text=raw_grant_text,
                research_topic=research_topic,
                overarching_aim=ctx["overarching_aim"],
                aim_mode=ctx["aim_mode"],
                theoretical_lens=ctx["theoretical_lens"],
                known_datasets=ctx["known_datasets_or_sample"],
                grant_constraints=ctx["grant_constraints"],
                seed_refs=seed_records_raw,
                human_feedback=human_feedback,
            )
        ),
    ]

    result: GrantAnalystOutput = structured_llm.invoke(messages)

    # Apply explicit grant_constraints overrides onto rubric if researcher supplied them
    rubric = result.grant_rubric
    gc = ctx["grant_constraints"]
    if gc:
        rubric_updates: dict[str, Any] = {}
        if gc.get("budget_ceiling") is not None:
            curr = gc.get("currency") or "RM"
            rubric_updates["budget_ceiling"] = f"{curr}{float(gc['budget_ceiling']):,.2f}"
        if gc.get("duration_months") is not None:
            rubric_updates["project_duration"] = f"{int(gc['duration_months'])} months"
        if gc.get("team_and_kpis"):
            existing_kpis = list(rubric.expected_outputs_kpis)
            existing_kpis.append(f"Team & KPI Target: {gc['team_and_kpis']}")
            rubric_updates["expected_outputs_kpis"] = existing_kpis
        if rubric_updates:
            rubric = rubric.model_copy(update=rubric_updates)

    rubric_path = project_dir / "grant_rubric.json"
    ideas_path = project_dir / "ideas.md"

    rubric_path.write_text(rubric.model_dump_json(indent=2), encoding="utf-8")
    ideas_md = format_ideas_markdown(
        rubric=rubric,
        ideas=result.proposed_ideas,
        research_topic=research_topic or None,
        overarching_aim=ctx["overarching_aim"],
        aim_mode=ctx["aim_mode"],
    )
    ideas_path.write_text(ideas_md, encoding="utf-8")

    updates: dict[str, Any] = {
        "project_id": project_id,
        "raw_grant_text": raw_grant_text,
        "overarching_aim": ctx["overarching_aim"],
        "aim_mode": ctx["aim_mode"],
        "seed_refs_dir": ctx["seed_refs_dir"],
        "seed_references": seed_records_raw,
        "seed_references_path": seed_refs_path,
        "paradigm": ctx["paradigm"],
        "theoretical_lens": ctx["theoretical_lens"],
        "known_datasets_or_sample": ctx["known_datasets_or_sample"],
        "grant_constraints": ctx["grant_constraints"],
        "grant_rubric": rubric,
        "proposed_ideas": result.proposed_ideas,
        "grant_rubric_path": str(rubric_path),
        "ideas_path": str(ideas_path),
    }

    # Mode B (`fast_track` with non-empty `overarching_aim`): auto-select sharpened IDEA-1 & bypass HITL 1!
    if ctx["overarching_aim"] and ctx["aim_mode"] == "fast_track":
        fast_idea = result.proposed_ideas[0]
        selected_idea_path = project_dir / "selected_idea.json"
        selected_idea_path.write_text(
            fast_idea.model_dump_json(indent=2),
            encoding="utf-8",
        )
        updates.update(
            {
                "selected_idea": fast_idea,
                "selected_idea_path": str(selected_idea_path),
                "grant_approval_status": "approved",
                "current_stage": "literature_review",
                "feedback_history": [
                    HumanFeedback(
                        stage="fast_track_aim",
                        status="approved",
                        comments=f"Fast-track overarching aim validated into {fast_idea.idea_id}.",
                        selected_idea_id=fast_idea.idea_id,
                    )
                ],
            }
        )
    else:
        updates.update(
            {
                "current_stage": "grant_review_hitl",
                "grant_approval_status": "pending",
            }
        )

    return updates
