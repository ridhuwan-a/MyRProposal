"""Agent 5: 3-Round Grant Review Committee, Iterative Proposal Reviser, & Final Polisher."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.proposal_drafter import verify_and_sanitize_proposal_citations
from src.agents.research_architect import parse_bib_keys_from_file
from src.config import get_llm, get_project_workspace
from src.state import (
    CriterionScore,
    GrantRubric,
    GraphState,
    ProposalRevisionOutput,
    ResearchDesign,
    ReviewPanelLLMOutput,
    ReviewRoundResult,
)

REVIEW_COMMITTEE_SYSTEM_PROMPT = """You are Agent 5 (3-Member Academic Grant Review Committee) evaluating a research grant proposal in Round {round_num} of 3.
Simulate three rigorous, independent panel members auditing `CURRENT_PROPOSAL_MD` across four mandatory scholarly quality pillars:

1. **Domain Specialist (Audits Pillars A & B):**
   - **(a) Policy & Statistical Problem Urgency:** Are problem urgency and national/disciplinary relevance anchored in concrete baseline statistics or policy mandates rather than vague generalities?
   - **(b) Theoretical & Conceptual Framework Depth:** Are the theoretical lens, construct/dimension roles (`IV`/`Mediator`/`Moderator`/`DV` or interpretive dimensions), and hypotheses/propositions rigorous and well-justified?
2. **Methodologist (Audits Pillar C):**
   - **(c) Paradigm–Methodology–Data Coherence:** Does the design maintain strict philosophical coherence (`positivism`: identification, power & endogeneity; `interpretivism`: purposive sampling, saturation & Lincoln-Guba trustworthiness; `pragmatism`: named `QUAN`/`QUAL` strand design & joint-display meta-inference) and respect `KNOWN_DATASETS_OR_SAMPLE` without inventing inaccessible datasets?
3. **Grant Officer (Audits Pillar D & Prose Quality):**
   - **(d) Budget, Timeline & KPI Realism:** Does the itemized budget strictly respect `budget_ceiling`, `duration_months`, and `team_and_kpis`? Flag any remaining AI-slop clichés (`delve`, `groundbreaking`, `paradigm-shifting`, `holistic`, `tapestry`, `testament to`, `shed light on`).

Scoring & Verdict Rules:
- Score every criterion from the `GRANT_RUBRIC` on a `0` to `100` scale with concrete justification.
- Provide surgical `required_fixes` that the Reviser can immediately implement without fabricating unverified citations."""


REVISE_PROPOSAL_SYSTEM_PROMPT = """You are the Principal Investigator Reviser in Agent 5 (Round {round_num} of 3).
Revise `CURRENT_PROPOSAL_MD` to thoroughly resolve EVERY item in `REQUIRED_FIXES` and the 3 reviewer critiques:
1. Strengthen policy/statistical problem urgency, theoretical construct precision, paradigm-methodology coherence (endogeneity/power or saturation/trustworthiness or mixed-methods meta-inference), and itemized budget/KPI realism.
2. STRICT ACADEMIC PROSE GUARDRAIL: NEVER use AI clichés (`delve`, `groundbreaking`, `paradigm-shifting`, `holistic`, `tapestry`, `testament to`, `shed light on`).
3. Preserve full proposal structure (`# Title`, numbered `## ` sections, tables, PNG figure links, and fenced ```mermaid diagrams).
4. STRICT CITATION GUARDRAIL: Cite ONLY `\\cite{{key}}` entries listed in `ALLOWED_BIBTEX_KEYS` (`references.bib`).
5. Provide a concise `revision_changelog` explaining how each required fix was addressed."""


POLISH_PROPOSAL_SYSTEM_PROMPT = """You are the Principal Investigator applying final Human-in-the-Loop polish instructions to `proposal_final.md` before LaTeX export.
Apply the researcher's `FINAL_FEEDBACK` cleanly while keeping all sections, tables, Mermaid blocks, and strictly verified `\\cite{key}` citations from `ALLOWED_BIBTEX_KEYS` intact."""


def parse_numeric_weight(raw_weight: Optional[str], default: float = 1.0) -> float:
    """Extract a positive numeric weight from strings like '40%', '25 marks', or '0.3'."""
    if not raw_weight:
        return default
    match = re.search(r"(\d+(?:\.\d+)?)", raw_weight)
    if not match:
        return default
    val = float(match.group(1))
    return val if val > 0 else default


def compute_weighted_score(criterion_scores: list[CriterionScore]) -> float:
    """Strictly calculate the 0-100 overall weighted score in Python from `criterion_scores`."""
    if not criterion_scores:
        return 0.0

    clamped_pairs = [
        (max(0.0, float(c.weight)), min(100.0, max(0.0, float(c.score_out_of_100))))
        for c in criterion_scores
    ]
    total_weight = sum(w for w, _ in clamped_pairs)
    if total_weight <= 0.0:
        mean_score = sum(s for _, s in clamped_pairs) / len(clamped_pairs)
        return round(mean_score, 2)

    weighted = sum(w * s for w, s in clamped_pairs) / total_weight
    return round(min(100.0, max(0.0, weighted)), 2)


def format_review_round_markdown(result: ReviewRoundResult) -> str:
    """Render `review_round_<N>.md` with criterion scores, persona critiques, and required fixes."""
    lines: list[str] = [
        f"# Grant Review Committee Report — Round {result.round_number}",
        "",
        f"**Overall Weighted Score:** `{result.overall_weighted_score:.2f} / 100.00`  ",
        f"**Panel Verdict:** **{result.panel_verdict}**  ",
        "",
        "## 1. Criterion-by-Criterion Scoring",
        "",
        "| Criterion | Weight | Score (/100) | Justification |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for cs in result.criterion_scores:
        just = cs.justification.replace("|", "\\|")
        lines.append(
            f"| **{cs.criterion_name.replace('|', '\\|')}** | {cs.weight:g} | "
            f"{cs.score_out_of_100:.1f} | {just} |"
        )

    lines.extend(["", "## 2. Domain Specialist Critique"])
    for item in result.domain_specialist_critique:
        lines.append(f"- {item}")

    lines.extend(["", "## 3. Methodologist Critique"])
    for item in result.methodologist_critique:
        lines.append(f"- {item}")

    lines.extend(["", "## 4. Grant Officer Critique"])
    for item in result.grant_officer_critique:
        lines.append(f"- {item}")

    lines.extend(["", "## 5. Required Actionable Fixes"])
    for idx, fix in enumerate(result.required_fixes, start=1):
        lines.append(f"{idx}. {fix}")

    if result.revision_changelog:
        lines.extend(["", "## 6. Applied Revision Changelog"])
        for entry in result.revision_changelog:
            lines.append(f"- {entry}")

    return "\n".join(lines).strip() + "\n"


def format_review_scorecard_markdown(review_history: list[dict[str, Any]]) -> str:
    """Render `review_scorecard.md` summarizing score progression across Rounds 1 -> 2 -> 3."""
    lines: list[str] = [
        "# 3-Round Grant Review Committee Scorecard",
        "",
        "## Overall Score Progression",
        "",
        "| Round | Overall Weighted Score (/100) | Delta | Panel Verdict | Target Draft Produced |",
        "| :---: | :---: | :---: | :--- | :--- |",
    ]

    prev_score: Optional[float] = None
    for item in review_history:
        r_num = int(item.get("round_number", 0))
        score = float(item.get("overall_weighted_score", 0.0))
        verdict = item.get("panel_verdict", "N/A")
        delta_str = "—" if prev_score is None else f"{score - prev_score:+.2f}"
        prev_score = score
        draft_file = (
            "proposal_v2.md"
            if r_num == 1
            else ("proposal_v3.md" if r_num == 2 else "proposal_final.md")
        )
        lines.append(
            f"| **Round {r_num}** | **{score:.2f}** | `{delta_str}` | {verdict} | `{draft_file}` |"
        )

    for item in review_history:
        r_num = int(item.get("round_number", 0))
        score = float(item.get("overall_weighted_score", 0.0))
        verdict = item.get("panel_verdict", "N/A")
        lines.extend(
            [
                "",
                "---",
                "",
                f"## Round {r_num} Breakdown (`{score:.2f}/100` — {verdict})",
                "",
                "| Criterion | Weight | Score (/100) |",
                "| :--- | :---: | :---: |",
            ]
        )
        for cs in item.get("criterion_scores") or []:
            lines.append(
                f"| {cs.get('criterion_name')} | {cs.get('weight')} | {float(cs.get('score_out_of_100', 0.0)):.1f} |"
            )

        changelog = item.get("revision_changelog") or []
        if changelog:
            lines.extend(["", f"### Applied Revisions After Round {r_num}"])
            for chg in changelog:
                lines.append(f"- {chg}")

    return "\n".join(lines).strip() + "\n"


def _ensure_mermaid_blocks_preserved(
    revised_md: str,
    flowchart_mmd: str,
    timeline_mmd: str,
) -> str:
    """Ensure revised Markdown retains embedded PNG figure links and Mermaid blocks if omitted."""
    output = revised_md
    if "figures/conceptual_framework.png" not in output:
        output = (
            output.rstrip()
            + "\n\n![Theoretical & Conceptual Framework](figures/conceptual_framework.png)\n"
        )
    if "figures/research_flowchart.png" not in output:
        output = (
            output.rstrip()
            + "\n\n![Detailed Research Methodology Flowchart](figures/research_flowchart.png)\n"
        )
    if flowchart_mmd.strip() and "flowchart TD" not in output:
        output = (
            output.rstrip()
            + "\n\n### Research Architecture & Operational Flowchart\n\n```mermaid\n"
            + flowchart_mmd.strip()
            + "\n```\n"
        )
    if "figures/gantt_chart.png" not in output:
        output = (
            output.rstrip()
            + "\n\n![Project Implementation Gantt Chart](figures/gantt_chart.png)\n"
        )
    if timeline_mmd.strip() and "\ngantt" not in output and not output.startswith("gantt"):
        output = (
            output.rstrip()
            + "\n\n### Implementation Timeline (Gantt Chart)\n\n```mermaid\n"
            + timeline_mmd.strip()
            + "\n```\n"
        )
    if "figures/milestones_roadmap.png" not in output:
        output = (
            output.rstrip()
            + "\n\n![Project Milestones & KPI Roadmap](figures/milestones_roadmap.png)\n"
        )
    return output


def _resolve_phase3_context(
    state: GraphState, project_dir: Path
) -> tuple[GrantRubric, dict[str, Any], str, str, set[str]]:
    """Load `grant_rubric`, `research_design`, `flowchart_mmd`, `timeline_mmd`, and `valid_bib_keys`."""
    rubric = state.get("grant_rubric")
    if rubric is None:
        rubric = GrantRubric.model_validate_json(
            (project_dir / "grant_rubric.json").read_text(encoding="utf-8")
        )

    research_design = state.get("research_design")
    if not research_design:
        rd_path = project_dir / "research_design.json"
        if rd_path.exists():
            research_design = json.loads(rd_path.read_text(encoding="utf-8"))
        else:
            research_design = {}

    flowchart_mmd = state.get("flowchart_mmd") or (
        (project_dir / "flowchart.mmd").read_text(encoding="utf-8")
        if (project_dir / "flowchart.mmd").exists()
        else research_design.get("flowchart_mermaid", "")
    )
    timeline_mmd = state.get("timeline_mmd") or (
        (project_dir / "timeline.mmd").read_text(encoding="utf-8")
        if (project_dir / "timeline.mmd").exists()
        else research_design.get("gantt_mermaid", "")
    )

    bib_file = (
        Path(state["references_bib_path"])
        if state.get("references_bib_path")
        else (project_dir / "references.bib")
    )
    valid_bib_keys = parse_bib_keys_from_file(bib_file)
    if not valid_bib_keys:
        for p in state.get("retrieved_papers") or []:
            if p.bibtex_key:
                valid_bib_keys.add(p.bibtex_key)

    return rubric, research_design, flowchart_mmd, timeline_mmd, valid_bib_keys


def init_review_loop_node(state: GraphState) -> dict[str, Any]:
    """Initialize Phase 3 3-round review loop from `proposal_v1_md`."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    proposal_v1 = (state.get("proposal_v1_md") or "").strip()
    if not proposal_v1:
        v1_file = project_dir / "proposal_v1.md"
        if v1_file.exists():
            proposal_v1 = v1_file.read_text(encoding="utf-8")
        else:
            raise ValueError("Cannot initialize Phase 3 review loop without 'proposal_v1_md'.")

    return {
        "project_id": project_id,
        "proposal_v1_md": proposal_v1,
        "current_proposal_md": proposal_v1,
        "review_round": 1,
        "review_loop_complete": False,
        "review_history": [],
        "final_approved": False,
        "current_stage": "review_loop",
    }


def review_committee_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
) -> dict[str, Any]:
    """Reviewer node (`review_committee`): scores `current_proposal_md` and writes `review_round_<N>.json/md`."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    round_num = int(state.get("review_round") or 1)
    current_md = (state.get("current_proposal_md") or state.get("proposal_v1_md") or "").strip()
    if not current_md:
        raise ValueError("Missing 'current_proposal_md' in review_committee_node.")

    rubric, research_design, _, _, valid_bib_keys = _resolve_phase3_context(state, project_dir)
    prior_history = list(state.get("review_history") or [])

    rubric_weights_hint = "\n".join(
        f"- {c.name} (numeric weight={parse_numeric_weight(c.weight, 20.0):g}): {c.description}"
        for c in rubric.evaluation_criteria
    ) or "- Scientific Merit (40), Methodology (30), Impact (30)"

    prior_summary = ""
    if prior_history:
        prior_lines = [
            f"Round {h['round_number']}: {h['overall_weighted_score']:.2f}/100 ({h['panel_verdict']})"
            for h in prior_history
        ]
        prior_summary = "PRIOR ROUND SCORES:\n" + "\n".join(prior_lines) + "\n\n"

    user_prompt = (
        f"REVIEW ROUND: {round_num} of 3\n"
        f"{prior_summary}"
        f"GRANT RUBRIC CRITERIA & WEIGHTS:\n{rubric_weights_hint}\n\n"
        f"GRANT SUMMARY & KPIs:\n{rubric.summary}\n"
        f"Expected KPIs: {', '.join(rubric.expected_outputs_kpis)}\n\n"
        f"ALLOWED_BIBTEX_KEYS:\n{', '.join(sorted(valid_bib_keys))}\n\n"
        f"APPROVED RESEARCH DESIGN (JSON SUMMARY):\n"
        f"{json.dumps(research_design, indent=2, ensure_ascii=False)}\n\n"
        f"=== CURRENT_PROPOSAL_MD (Round {round_num} Submission) ===\n{current_md}"
    )

    model = llm or get_llm()
    reviewer_llm = model.with_structured_output(ReviewPanelLLMOutput)
    panel_draft: ReviewPanelLLMOutput = reviewer_llm.invoke(
        [
            SystemMessage(
                content=REVIEW_COMMITTEE_SYSTEM_PROMPT.format(round_num=round_num)
            ),
            HumanMessage(content=user_prompt),
        ]
    )

    exact_score = compute_weighted_score(panel_draft.criterion_scores)
    round_result = ReviewRoundResult(
        round_number=round_num,
        criterion_scores=panel_draft.criterion_scores,
        overall_weighted_score=exact_score,
        panel_verdict=panel_draft.panel_verdict,
        domain_specialist_critique=panel_draft.domain_specialist_critique,
        methodologist_critique=panel_draft.methodologist_critique,
        grant_officer_critique=panel_draft.grant_officer_critique,
        required_fixes=panel_draft.required_fixes,
        revision_changelog=[],
    )

    print(
        f"[Review Committee — Round {round_num}/3] "
        f"Score: {exact_score:.2f}/100 | Verdict: {round_result.panel_verdict}"
    )

    json_path = project_dir / f"review_round_{round_num}.json"
    md_path = project_dir / f"review_round_{round_num}.md"
    json_path.write_text(round_result.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(format_review_round_markdown(round_result), encoding="utf-8")

    updated_history = prior_history + [round_result.model_dump()]
    return {
        "review_history": updated_history,
        "current_stage": "review_loop",
    }


def revise_proposal_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
) -> dict[str, Any]:
    """Reviser node (`revise_proposal`): applies `required_fixes`, enforces citation guardrail, & tracks rounds."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    round_num = int(state.get("review_round") or 1)
    history = [dict(item) for item in (state.get("review_history") or [])]
    if not history:
        raise ValueError("Cannot run revise_proposal without review_history.")

    latest_review = history[-1]
    current_md = (state.get("current_proposal_md") or "").strip()
    rubric, _, flowchart_mmd, timeline_mmd, valid_bib_keys = _resolve_phase3_context(
        state, project_dir
    )

    user_prompt = (
        f"REVISION AFTER REVIEW ROUND {round_num} of 3\n"
        f"GRANT TITLE: {rubric.grant_title} | CEILING: {rubric.budget_ceiling or 'See rubric'}\n"
        f"ALLOWED_BIBTEX_KEYS (cite ONLY from this exact list via \\cite{{key}}):\n"
        f"{', '.join(sorted(valid_bib_keys))}\n\n"
        f"DOMAIN SPECIALIST CRITIQUE:\n- "
        + "\n- ".join(latest_review.get("domain_specialist_critique") or [])
        + "\n\nMETHODOLOGIST CRITIQUE:\n- "
        + "\n- ".join(latest_review.get("methodologist_critique") or [])
        + "\n\nGRANT OFFICER CRITIQUE:\n- "
        + "\n- ".join(latest_review.get("grant_officer_critique") or [])
        + "\n\nREQUIRED_FIXES (resolve EVERY item):\n- "
        + "\n- ".join(latest_review.get("required_fixes") or [])
        + f"\n\n=== CURRENT_PROPOSAL_MD ===\n{current_md}"
    )

    model = llm or get_llm()
    reviser_llm = model.with_structured_output(ProposalRevisionOutput)
    revision: ProposalRevisionOutput = reviser_llm.invoke(
        [
            SystemMessage(
                content=REVISE_PROPOSAL_SYSTEM_PROMPT.format(round_num=round_num)
            ),
            HumanMessage(content=user_prompt),
        ]
    )

    with_diagrams = _ensure_mermaid_blocks_preserved(
        revision.revised_proposal_md, flowchart_mmd, timeline_mmd
    )
    sanitized_md = verify_and_sanitize_proposal_citations(with_diagrams, valid_bib_keys)

    # Record applied changelog into this round's review record & refresh round files + scorecard
    latest_review["revision_changelog"] = list(revision.revision_changelog)
    history[-1] = latest_review

    validated_round = ReviewRoundResult.model_validate(latest_review)
    (project_dir / f"review_round_{round_num}.json").write_text(
        validated_round.model_dump_json(indent=2), encoding="utf-8"
    )
    (project_dir / f"review_round_{round_num}.md").write_text(
        format_review_round_markdown(validated_round), encoding="utf-8"
    )

    if round_num == 1:
        draft_filename = "proposal_v2.md"
    elif round_num == 2:
        draft_filename = "proposal_v3.md"
    else:
        draft_filename = "proposal_final.md"

    draft_path = project_dir / draft_filename
    draft_path.write_text(sanitized_md, encoding="utf-8")

    scorecard_path = project_dir / "review_scorecard.md"
    scorecard_path.write_text(
        format_review_scorecard_markdown(history),
        encoding="utf-8",
    )

    print(
        f"[Proposal Reviser — Round {round_num}/3] Saved '{draft_filename}' "
        f"({len(revision.revision_changelog)} revision items applied)."
    )

    if round_num < 3:
        return {
            "current_proposal_md": sanitized_md,
            "review_round": round_num + 1,
            "review_loop_complete": False,
            "review_history": history,
            "review_scorecard_path": str(scorecard_path),
            "current_stage": "review_loop",
        }

    return {
        "current_proposal_md": sanitized_md,
        "proposal_final_md": sanitized_md,
        "proposal_final_path": str(draft_path),
        "review_round": 3,
        "review_loop_complete": True,
        "review_history": history,
        "review_scorecard_path": str(scorecard_path),
        "current_stage": "final_proposal_hitl",
    }


def polish_final_proposal_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
) -> dict[str, Any]:
    """HITL Checkpoint 4 manual polish node updating `proposal_final.md` before LaTeX export."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    feedback = (state.get("final_feedback") or "").strip()
    current_final = (
        state.get("proposal_final_md")
        or state.get("current_proposal_md")
        or (project_dir / "proposal_final.md").read_text(encoding="utf-8")
    )

    _, _, flowchart_mmd, timeline_mmd, valid_bib_keys = _resolve_phase3_context(
        state, project_dir
    )

    user_prompt = (
        f"ALLOWED_BIBTEX_KEYS (cite ONLY from this exact list via \\cite{{key}}):\n"
        f"{', '.join(sorted(valid_bib_keys))}\n\n"
        f"=== HUMAN RESEARCHER FINAL_FEEDBACK ===\n{feedback}\n\n"
        f"=== CURRENT PROPOSAL_FINAL.MD ===\n{current_final}"
    )

    model = llm or get_llm()
    polisher = model.with_structured_output(ProposalRevisionOutput)
    polished: ProposalRevisionOutput = polisher.invoke(
        [
            SystemMessage(content=POLISH_PROPOSAL_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )

    with_diagrams = _ensure_mermaid_blocks_preserved(
        polished.revised_proposal_md, flowchart_mmd, timeline_mmd
    )
    sanitized_md = verify_and_sanitize_proposal_citations(with_diagrams, valid_bib_keys)

    final_path = project_dir / "proposal_final.md"
    final_path.write_text(sanitized_md, encoding="utf-8")

    return {
        "current_proposal_md": sanitized_md,
        "proposal_final_md": sanitized_md,
        "proposal_final_path": str(final_path),
        "final_approved": False,
        "current_stage": "final_proposal_hitl",
    }
