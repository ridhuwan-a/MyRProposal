"""Interactive CLI runner for Phases 1, 2, 3, & 4 with SqliteSaver HITL pause & resume support."""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from langgraph.types import Command

from src.config import get_checkpoint_db_path, get_project_workspace
from src.graph import (
    load_phase1_workspace_state,
    load_phase2_workspace_state,
    load_phase3_workspace_state,
    open_graph,
    open_phase4_graph,
)
from src.state import GraphState
from src.tools.pdf_parser import extract_text_from_pdf

# Retained module-level aliases so Phase 1-3 CLI monkeypatches remain 100% compatible
open_phase1_graph = open_graph


def _slugify(text: str, fallback: str = "grant_project") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:32].rstrip("_") or fallback


def generate_project_id(domain: str, pdf_path: Optional[str]) -> str:
    """Auto-generate a clean slug + timestamp when `--project-id` is omitted."""
    base_source = domain.strip() or (Path(pdf_path).stem if pdf_path else "grant_project")
    slug = _slugify(base_source)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{slug}_{timestamp}"


def count_bibtex_entries(bib_path: Optional[str | Path]) -> int:
    """Count `@type{key,` entries in `references.bib`."""
    if not bib_path:
        return 0
    path = Path(bib_path)
    if not path.exists():
        return 0
    content = path.read_text(encoding="utf-8")
    return len(re.findall(r"^\s*@[A-Za-z]+\s*\{", content, flags=re.MULTILINE))


def _read_results_file(results_path_str: Optional[str]) -> str:
    """Load researcher findings/results from a `.md`, `.txt`, `.csv`, `.json`, or `.pdf` file."""
    if not results_path_str:
        return ""
    path = Path(results_path_str)
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path.resolve()}")
    if path.suffix.lower() == ".pdf":
        return extract_text_from_pdf(path, include_page_markers=False)
    return path.read_text(encoding="utf-8")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phases 1-4 (Grant Analyst, Literature Reviewer, Research Architect, "
            "Proposal Drafter, 3-Round Review Committee, LaTeX Exporter, & IMRaD Manuscript Converter)."
        )
    )
    parser.add_argument(
        "--pdf",
        default=None,
        help="Path to the grant call PDF (required for new runs; optional when resuming --project-id).",
    )
    parser.add_argument(
        "--domain",
        default="",
        help="Researcher domain or topic focus (e.g., 'entrepreneurial finance').",
    )
    parser.add_argument(
        "--project-id",
        default=None,
        help="Project ID (resumes paused run or advances a completed prior phase).",
    )
    parser.add_argument(
        "--start-phase2",
        action="store_true",
        help="Start Phase 2 directly using an existing Phase 1 workspace/<project-id>/ folder.",
    )
    parser.add_argument(
        "--start-phase3",
        action="store_true",
        help="Start Phase 3 directly using an existing Phase 2 workspace/<project-id>/ folder.",
    )
    parser.add_argument(
        "--start-phase4",
        action="store_true",
        help="Start Phase 4 (IMRaD Journal Manuscript Converter) on an existing Phase 2/3 project.",
    )
    parser.add_argument(
        "--with-manuscript",
        action="store_true",
        help="Include Phase 4 IMRaD Manuscript conversion automatically after Phase 3.",
    )
    parser.add_argument(
        "--target-journal",
        default="",
        help="Optional target academic journal name for Phase 4 IMRaD manuscript formatting.",
    )
    parser.add_argument(
        "--results-file",
        default=None,
        help="Optional path (.md/.txt/.csv/.pdf) containing research findings/results for Phase 4.",
    )
    # Academic Quality & Methodological Rigor optional CLI flags
    parser.add_argument(
        "--aim",
        default=None,
        help="Optional overarching research aim/objective statement.",
    )
    parser.add_argument(
        "--aim-mode",
        choices=["guided", "fast_track"],
        default="guided",
        help="Aim handling mode: 'guided' (3 variations at HITL 1) or 'fast_track' (auto-select & skip HITL 1).",
    )
    parser.add_argument(
        "--seed-refs-dir",
        default=None,
        help="Optional folder of seed PDFs (journal articles, policy blueprints, statistical reports).",
    )
    parser.add_argument(
        "--fulltext-dir",
        default=None,
        help="Optional folder of full-text PDFs to enrich shortlisted literature papers before synthesis.",
    )
    parser.add_argument(
        "--paradigm",
        choices=["positivism", "interpretivism", "pragmatism"],
        default=None,
        help="Optional philosophical paradigm ('positivism', 'interpretivism', or 'pragmatism').",
    )
    parser.add_argument(
        "--theory",
        default=None,
        help="Optional guiding theoretical lens (e.g., 'Signaling Theory and Institutional Theory').",
    )
    parser.add_argument(
        "--datasets",
        default=None,
        help="Optional known datasets or target sample frame (e.g., 'Crunchbase + SME survey N=300').",
    )
    parser.add_argument(
        "--budget-ceiling",
        type=float,
        default=None,
        help="Optional numeric budget ceiling override (e.g., 250000).",
    )
    parser.add_argument(
        "--duration-months",
        type=int,
        default=None,
        help="Optional project duration in months (e.g., 24 or 36).",
    )
    parser.add_argument(
        "--team-kpis",
        default=None,
        help="Optional team composition & KPI targets (e.g., '1 PI, 2 Co-Is, 1 PhD GRA, 2 Q1 journals').",
    )
    return parser.parse_args(argv)


def _extract_active_interrupt(snapshot: Any) -> Optional[dict[str, Any]]:
    """Extract the active `interrupt()` payload dictionary from a LangGraph StateSnapshot."""
    for task in getattr(snapshot, "tasks", ()) or ():
        interrupts = getattr(task, "interrupts", ()) or ()
        if interrupts:
            val = interrupts[0].value
            if isinstance(val, dict):
                return val
            return {"value": val}
    return None


def _prompt_idea_selection(payload: dict[str, Any]) -> Any:
    ideas = payload.get("proposed_ideas") or []
    shown_ideas = ideas[:3] if len(ideas) >= 3 else ideas

    print("\n" + "=" * 78)
    print("HITL CHECKPOINT 1: SELECT OR CUSTOMIZE A PROJECT IDEA")
    print("=" * 78)
    for idx, idea in enumerate(shown_ideas, start=1):
        print(f"\n[{idx}] {idea.get('idea_id', f'IDEA-{idx}')}: {idea.get('title', '')}")
        print(f"    Theme   : {idea.get('target_theme', 'N/A')}")
        concept = (idea.get("core_concept") or "").strip()
        preview = concept[:280] + "..." if len(concept) > 280 else concept
        print(f"    Concept : {preview}")
    if len(ideas) > 3:
        for idx, idea in enumerate(ideas[3:], start=4):
            print(f"\n[{idx}] {idea.get('idea_id', f'IDEA-{idx}')}: {idea.get('title', '')}")
            print(f"    Theme   : {idea.get('target_theme', 'N/A')}")

    if payload.get("ideas_path"):
        print(f"\nFull details saved at: {payload['ideas_path']}")

    max_idx = len(ideas)
    print("\nOptions:")
    print(f"  - Enter a number (1..{max_idx}) to select that idea as-is")
    print("  - Enter '<number>: <modifications>' (e.g., '1: focus on rural women MSMEs')")
    print("  - Or type a custom project idea description directly")

    while True:
        choice = input("\nYour selection > ").strip()
        if not choice:
            print("Please enter 1, 2, 3 (or custom idea text).")
            continue
        if choice.isdigit():
            num = int(choice)
            if 1 <= num <= max_idx:
                return num
            print(f"Please choose a valid index between 1 and {max_idx}.")
            continue
        return choice


def _prompt_fulltext_upload(
    payload: dict[str, Any],
    cli_fulltext_dir: Optional[str] = None,
) -> dict[str, Any]:
    shortlisted = payload.get("shortlisted_papers") or []
    print("\n" + "=" * 78)
    print("HITL CHECKPOINT 1B: OPTIONAL FULL-TEXT PDF ENRICHMENT")
    print("=" * 78)
    print(f"Shortlisted Top Papers ({len(shortlisted)}):")
    for idx, p in enumerate(shortlisted, start=1):
        status = p.get("fulltext_status") or "abstract_only"
        badge = "[OA Ready]" if status == "oa_fetched" else "[Abstract Only]"
        doi = p.get("doi")
        link = f"https://doi.org/{doi}" if doi else (p.get("url") or "N/A")
        print(
            f"  {idx:2d}. {badge:<15} [{p.get('bibtex_key')}] "
            f"{p.get('title', '')[:68]} ({p.get('year') or 'n.d.'})"
        )
        print(f"      Link: {link}")
    print("-" * 78)

    if cli_fulltext_dir and cli_fulltext_dir.strip():
        ft_path = Path(cli_fulltext_dir.strip())
        if ft_path.is_dir():
            pdfs = [str(f) for f in sorted(ft_path.glob("*.pdf"))]
            print(f"[CLI --fulltext-dir] Loaded {len(pdfs)} PDF(s) from {ft_path}")
            return {"uploaded_pdf_paths": pdfs, "skip": len(pdfs) == 0}
        if ft_path.is_file() and ft_path.suffix.lower() == ".pdf":
            print(f"[CLI --fulltext-dir] Loaded PDF {ft_path}")
            return {"uploaded_pdf_paths": [str(ft_path)], "skip": False}

    raw = input(
        "\nEnter a folder/PDF path containing full-text PDFs, or press [Enter] / [S]kip to synthesize now > "
    ).strip()
    if not raw or raw.lower() in {"s", "skip", "n", "no"}:
        return {"uploaded_pdf_paths": [], "skip": True}

    cand = Path(raw)
    if cand.is_dir():
        pdfs = [str(f) for f in sorted(cand.glob("*.pdf"))]
        return {"uploaded_pdf_paths": pdfs, "skip": len(pdfs) == 0}
    if cand.is_file() and cand.suffix.lower() == ".pdf":
        return {"uploaded_pdf_paths": [str(cand)], "skip": False}
    return {"uploaded_pdf_paths": [], "skip": True}


def _prompt_gap_approval(payload: dict[str, Any]) -> dict[str, Any]:
    gap_md = (payload.get("research_gap_md") or "").strip()
    bib_path = payload.get("references_bib_path")
    bib_count = count_bibtex_entries(bib_path) or int(payload.get("citation_count") or 0)

    print("\n" + "=" * 78)
    print("HITL CHECKPOINT 2: REVIEW RESEARCH GAPS & VERIFIED CITATIONS")
    print("=" * 78)
    print(f"Verified BibTeX Citations in references.bib: {bib_count}")
    if payload.get("lit_review_path"):
        print(f"Literature Review : {payload['lit_review_path']}")
    if payload.get("research_gap_path"):
        print(f"Research Gap File : {payload['research_gap_path']}")
    print("-" * 78)
    print(gap_md)
    print("-" * 78)

    response = input(
        "\nEnter [A]pprove to proceed to Phase 2 (Research Architect), or type refinement feedback > "
    ).strip()
    if not response or response.lower() in {"a", "approve", "approved", "yes", "y"}:
        return {"approved": True}
    return {"approved": False, "feedback": response}


def _prompt_design_approval(payload: dict[str, Any]) -> dict[str, Any]:
    design = payload.get("research_design") or {}
    problem = (design.get("problem_statement") or "").strip()
    rqs = design.get("research_questions") or []
    ros = design.get("research_objectives") or []
    matrix = design.get("alignment_matrix") or []
    milestones = design.get("milestones") or []

    print("\n" + "=" * 78)
    print("HITL CHECKPOINT 3: REVIEW RESEARCH ARCHITECTURE & DESIGN (PHASE 2)")
    print("=" * 78)
    if payload.get("research_design_md_path"):
        print(f"Research Design MD : {payload['research_design_md_path']}")
    if payload.get("conceptual_framework_png_path"):
        print(f"Conceptual PNG     : {payload['conceptual_framework_png_path']}")
    if payload.get("flowchart_png_path"):
        print(f"Flowchart PNG      : {payload['flowchart_png_path']}")
    if payload.get("gantt_png_path"):
        print(f"Gantt PNG          : {payload['gantt_png_path']}")
    if payload.get("milestones_png_path"):
        print(f"Milestones PNG     : {payload['milestones_png_path']}")

    pos = design.get("paradigm_positioning") or {}
    cf = design.get("conceptual_framework") or {}
    if pos:
        rec_note = " (auto-recommended)" if pos.get("was_auto_recommended") else ""
        print(f"\n--- Paradigm Positioning: {pos.get('selected_paradigm')}{rec_note} ---")
        print(f"  Rigor Protocol: {pos.get('strand_design_or_rigor_protocol', '')}")
    if cf:
        print(f"\n--- Theoretical & Conceptual Framework: {cf.get('theory_name')} ---")
        for c in (cf.get("core_constructs_or_variables") or [])[:5]:
            print(f"  [{c.get('role')}] {c.get('name')}: {c.get('operational_definition_or_indicator')}")

    print("\n--- Problem Statement ---")
    print(problem or "(See research_design.md)")

    print("\n--- Research Questions (RQs) ---")
    for rq in rqs:
        print(f"  {rq.get('rq_id', 'RQ')}: {rq.get('question', '')}")

    print("\n--- Research Objectives (ROs) ---")
    for ro in ros:
        print(
            f"  {ro.get('ro_id', 'RO')} (-> {ro.get('rq_id', 'RQ')}): {ro.get('objective', '')}"
        )

    print("\n--- Alignment Matrix Summary ---")
    for row in matrix:
        print(
            f"  [{row.get('rq_id')} <-> {row.get('ro_id')}] "
            f"Data: {row.get('data_source_or_sample')} | "
            f"Method: {row.get('method_and_analysis')} | "
            f"Output: {row.get('expected_output')}"
        )

    print(f"\n--- Milestones ({len(milestones)} total) ---")
    for ms in milestones:
        period = ms.get("target_period") or f"Month {ms.get('target_month')}"
        deliv = ms.get("deliverable") or ms.get("deliverables")
        print(f"  {ms.get('milestone_id')}: {ms.get('title')} ({period}) -> {deliv}")
    print("-" * 78)

    response = input(
        "\nEnter [A]pprove to draft proposal_v1.md & run 3-round review, or type design feedback > "
    ).strip()
    if not response or response.lower() in {"a", "approve", "approved", "yes", "y"}:
        return {"approved": True}
    return {"approved": False, "feedback": response}


def _prompt_final_proposal_approval(payload: dict[str, Any]) -> dict[str, Any]:
    progression = payload.get("score_progression") or []

    print("\n" + "=" * 78)
    print("HITL CHECKPOINT 4: 3-ROUND REVIEW SCORECARD & FINAL PROPOSAL APPROVAL")
    print("=" * 78)
    if progression:
        arrow_summary = " -> ".join(
            f"Round {item.get('round_number')}: {float(item.get('overall_weighted_score', 0.0)):.2f}/100 "
            f"({item.get('panel_verdict')})"
            for item in progression
        )
        print(f"Score Progression : {arrow_summary}")
    if payload.get("review_scorecard_path"):
        print(f"Review Scorecard  : {payload['review_scorecard_path']}")
    if payload.get("proposal_final_path"):
        print(f"Final Proposal MD : {payload['proposal_final_path']}")
    print("-" * 78)

    response = input(
        "\nEnter [A]pprove to export compilable proposal.tex (Agent 6a), or type manual polish instructions > "
    ).strip()
    if not response or response.lower() in {"a", "approve", "approved", "yes", "y"}:
        return {"approved": True}
    return {"approved": False, "feedback": response}


def _prompt_manuscript_approval(payload: dict[str, Any]) -> dict[str, Any]:
    """Display HITL Checkpoint 5 IMRaD journal manuscript summary & prompt approval/refinement."""
    title = payload.get("manuscript_title") or "IMRaD Journal Manuscript"
    journal = payload.get("target_journal") or "Target Journal"
    abstract = (payload.get("abstract") or "").strip()
    keywords = payload.get("keywords") or []
    findings = payload.get("results_findings") or []

    print("\n" + "=" * 78)
    print("HITL CHECKPOINT 5: REVIEW IMRAD JOURNAL MANUSCRIPT (PHASE 4)")
    print("=" * 78)
    print(f"Manuscript Title  : {title}")
    print(f"Target Journal    : {journal}")
    if keywords:
        print(f"Keywords          : {'; '.join(keywords)}")
    if payload.get("manuscript_md_path"):
        print(f"IMRaD Markdown    : {payload['manuscript_md_path']}")
    if payload.get("manuscript_results_png_path"):
        print(f"Findings PNG      : {payload['manuscript_results_png_path']}")

    print("\n--- Abstract ---")
    print(abstract or "(See manuscript_imrad.md)")

    print(f"\n--- Structured Findings ({len(findings)}) ---")
    for f in findings:
        print(
            f"  [{f.get('finding_id')}] ({f.get('linked_rq_ro')}): "
            f"{f.get('primary_result')}"
        )
    print("-" * 78)

    response = input(
        "\nEnter [A]pprove to export manuscript.tex & Overleaf ZIP, or type manuscript revision feedback > "
    ).strip()
    if not response or response.lower() in {"a", "approve", "approved", "yes", "y"}:
        return {"approved": True}
    return {"approved": False, "feedback": response}


def _print_final_summary(project_id: str, stage: Optional[str] = None) -> None:
    project_dir = get_project_workspace(project_id)
    files = sorted(p for p in project_dir.iterdir() if p.is_file())
    has_phase4 = (project_dir / "manuscript.tex").exists() or stage == "phase_4_complete"
    has_phase3 = (project_dir / "proposal.tex").exists() or stage == "phase_3_complete"
    has_phase2 = (project_dir / "proposal_v1.md").exists() or stage == "phase_2_complete"

    if has_phase4:
        banner_label = (
            f"PHASE 4 COMPLETE (MANUSCRIPT.TEX & OVERLEAF BUNDLE READY) — WORKSPACE SUMMARY ({project_id})"
        )
    elif has_phase3:
        banner_label = f"PHASE 3 COMPLETE (PROPOSAL.TEX READY) — WORKSPACE SUMMARY ({project_id})"
    elif has_phase2:
        banner_label = f"PHASE 2 COMPLETE (PHASE 1 & 2) — WORKSPACE SUMMARY ({project_id})"
    else:
        banner_label = f"PHASE 1 COMPLETE — WORKSPACE SUMMARY ({project_id})"

    print("\n" + "=" * 78)
    print(banner_label)
    print("=" * 78)
    print(f"Directory: {project_dir}")
    for f in files:
        size_kb = f.stat().st_size / 1024.0
        print(f"  - {f.name:<32} ({size_kb:6.1f} KB) -> {f}")
    figures_dir = project_dir / "figures"
    if figures_dir.exists():
        for fig_file in sorted(figures_dir.glob("*.png")):
            size_kb = fig_file.stat().st_size / 1024.0
            rel_name = f"figures/{fig_file.name}"
            print(f"  - {rel_name:<32} ({size_kb:6.1f} KB) -> {fig_file}")
    print("=" * 78)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    db_path = get_checkpoint_db_path()

    if (args.start_phase2 or args.start_phase3 or args.start_phase4) and not (
        args.project_id and args.project_id.strip()
    ):
        print(
            "[ERROR] --start-phase2, --start-phase3, and --start-phase4 require --project-id <existing_project_id>.",
            file=sys.stderr,
        )
        return 1

    try:
        results_notes = _read_results_file(args.results_file)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    use_phase4 = bool(args.start_phase4 or args.with_manuscript)

    project_id = (
        args.project_id.strip()
        if args.project_id and args.project_id.strip()
        else generate_project_id(args.domain, args.pdf)
    )
    config = {"configurable": {"thread_id": project_id}}

    opener = open_phase4_graph if use_phase4 else open_phase1_graph

    with opener(db_path=db_path) as graph:
        graph_nodes = getattr(graph, "nodes", {})
        has_architect_node = "research_architect" in graph_nodes
        has_review_node = "review_committee" in graph_nodes
        has_manuscript_node = "manuscript_converter" in graph_nodes

        snapshot = graph.get_state(config)
        has_existing_state = bool(snapshot and snapshot.values)

        if has_existing_state:
            if not snapshot.next:
                values = snapshot.values or {}
                stage = values.get("current_stage")
                phase4_done = bool(values.get("manuscript_tex_path")) or stage == "phase_4_complete"
                phase3_done = bool(values.get("proposal_tex_path")) or stage == "phase_3_complete"
                phase2_done = bool(values.get("proposal_v1_md")) or stage == "phase_2_complete"

                if phase4_done or (phase3_done and not has_manuscript_node) or (
                    phase2_done and not has_review_node and not has_manuscript_node
                ) or (
                    not phase2_done and not has_architect_node
                ):
                    print(
                        f"[INFO] Project '{project_id}' is already complete in {db_path}."
                    )
                    _print_final_summary(project_id, stage)
                    return 0

                if (phase3_done or args.start_phase4) and has_manuscript_node:
                    print(
                        f"[PHASE 4] Advancing project '{project_id}' "
                        "into Agent 6b (IMRaD Journal Manuscript Converter)..."
                    )
                    update_payload: dict[str, Any] = {
                        "final_approved": True,
                        "current_stage": "manuscript_conversion",
                    }
                    if args.target_journal.strip():
                        update_payload["target_journal"] = args.target_journal.strip()
                    if results_notes.strip():
                        update_payload["research_outputs_notes"] = results_notes
                    graph.update_state(
                        config,
                        update_payload,
                        as_node="latex_exporter",
                    )
                    graph.invoke(None, config=config)
                elif phase2_done and has_review_node:
                    print(
                        f"[PHASE 3] Advancing completed Phase 2 project '{project_id}' "
                        "into Agent 5 (3-Round Review Committee)..."
                    )
                    graph.update_state(
                        config,
                        {
                            "design_approved": True,
                            "current_stage": "review_loop",
                        },
                        as_node="proposal_drafter",
                    )
                    graph.invoke(None, config=config)
                elif has_architect_node:
                    print(
                        f"[PHASE 2] Advancing completed Phase 1 project '{project_id}' "
                        "into Agent 3 (Research Architect)..."
                    )
                    graph.update_state(
                        config,
                        {
                            "gap_approved": True,
                            "current_stage": "research_architecture",
                        },
                        as_node="hitl_approve_gap",
                    )
                    graph.invoke(None, config=config)
            else:
                print(
                    f"[RESUME] Resuming paused project '{project_id}' at node(s): "
                    f"{', '.join(snapshot.next)}"
                )
        elif args.start_phase4:
            try:
                phase3_state = load_phase3_workspace_state(
                    project_id,
                    target_journal=args.target_journal,
                    research_outputs_notes=results_notes,
                )
            except FileNotFoundError as exc:
                print(f"[ERROR] {exc}", file=sys.stderr)
                return 1

            print(
                f"[PHASE 4] Loaded workspace artifacts for '{project_id}'. "
                "Running Agent 6b (IMRaD Journal Manuscript Converter)..."
            )
            graph.invoke(phase3_state, config=config)
        elif args.start_phase3 or (
            args.project_id
            and not args.pdf
            and not args.start_phase2
            and (get_project_workspace(project_id) / "proposal_v1.md").exists()
        ):
            try:
                phase2_state = load_phase2_workspace_state(project_id)
            except FileNotFoundError as exc:
                print(f"[ERROR] {exc}", file=sys.stderr)
                return 1

            print(
                f"[PHASE 3] Loaded Phase 2 workspace artifacts for '{project_id}'. "
                "Starting Agent 5 (3-Round Review Committee)..."
            )
            graph.invoke(phase2_state, config=config)
        elif args.start_phase2 or (
            args.project_id
            and not args.pdf
            and (get_project_workspace(project_id) / "research_gap.md").exists()
        ):
            try:
                phase1_state = load_phase1_workspace_state(project_id)
            except FileNotFoundError as exc:
                print(f"[ERROR] {exc}", file=sys.stderr)
                return 1

            print(
                f"[PHASE 2] Loaded Phase 1 workspace artifacts for '{project_id}'. "
                "Running Agent 3 (Research Architect)..."
            )
            graph.invoke(phase1_state, config=config)
        else:
            if not args.pdf:
                print(
                    "[ERROR] --pdf is required when starting a new project run.",
                    file=sys.stderr,
                )
                return 1
            pdf_path = Path(args.pdf)
            if not pdf_path.exists():
                print(
                    f"[ERROR] Grant PDF not found: {pdf_path.resolve()}",
                    file=sys.stderr,
                )
                return 1

            print(f"[START] Project ID     : {project_id}")
            print(f"[START] Grant PDF      : {pdf_path.resolve()}")
            print(f"[START] Research Domain: {args.domain or '(general / rubric-driven)'}")
            print(f"[START] Checkpointer   : {db_path}")
            print("\nRunning Agent 1 (Grant Analyst)...")

            grant_constraints: Optional[dict[str, Any]] = None
            if any(
                v is not None
                for v in (args.budget_ceiling, args.duration_months, args.team_kpis)
            ):
                grant_constraints = {
                    "budget_ceiling": args.budget_ceiling,
                    "currency": "RM",
                    "duration_months": args.duration_months,
                    "team_and_kpis": args.team_kpis,
                }

            initial_state: GraphState = {
                "project_id": project_id,
                "thread_id": project_id,
                "grant_pdf_path": str(pdf_path),
                "research_topic": args.domain,
                "overarching_aim": args.aim,
                "aim_mode": args.aim_mode,
                "seed_refs_dir": args.seed_refs_dir,
                "paradigm": args.paradigm,
                "theoretical_lens": args.theory,
                "known_datasets_or_sample": args.datasets,
                "grant_constraints": grant_constraints,
                "target_journal": args.target_journal,
                "research_outputs_notes": results_notes,
                "current_stage": "initialized",
            }
            graph.invoke(initial_state, config=config)

        consumed_cli_fulltext = False
        # Drive HITL interrupt -> Command(resume=...) loop until END
        while True:
            snapshot = graph.get_state(config)
            if not snapshot.next:
                break

            payload = _extract_active_interrupt(snapshot)
            if payload is None:
                graph.invoke(None, config=config)
                continue

            checkpoint_name = payload.get("checkpoint")
            if checkpoint_name == "hitl_select_idea":
                resume_payload = _prompt_idea_selection(payload)
                print("\nRunning Agent 2A (Multi-Source Literature Search & Ranking)...")
                graph.invoke(Command(resume=resume_payload), config=config)
            elif checkpoint_name == "hitl_upload_fulltexts":
                ft_dir_arg = args.fulltext_dir if not consumed_cli_fulltext else None
                consumed_cli_fulltext = True
                ft_decision = _prompt_fulltext_upload(payload, cli_fulltext_dir=ft_dir_arg)
                if ft_decision.get("skip"):
                    print("\nSynthesizing Literature Review & Research Gaps (Agent 2B)...")
                else:
                    print(
                        f"\nExtracting Full-Text Evidence Cards ({len(ft_decision.get('uploaded_pdf_paths') or [])} PDFs) "
                        "& Synthesizing Literature Review..."
                    )
                graph.invoke(Command(resume=ft_decision), config=config)
            elif checkpoint_name == "hitl_approve_gap":
                decision = _prompt_gap_approval(payload)
                if decision.get("approved"):
                    if has_architect_node:
                        print("\nGap analysis approved! Running Agent 3 (Research Architect)...")
                    else:
                        print("\nFinalizing Phase 1 approval...")
                else:
                    print("\nRefining research_gap.md based on your feedback...")
                graph.invoke(Command(resume=decision), config=config)
            elif checkpoint_name == "hitl_approve_design":
                decision = _prompt_design_approval(payload)
                if decision.get("approved"):
                    if has_review_node:
                        print(
                            "\nResearch Design approved! Running Agent 4 (Proposal Drafter) "
                            "followed by Agent 5 (3-Round Review Committee)..."
                        )
                    else:
                        print("\nResearch Design approved! Running Agent 4 (Proposal Drafter)...")
                else:
                    print("\nRefining Research Design based on your feedback...")
                graph.invoke(Command(resume=decision), config=config)
            elif checkpoint_name == "hitl_approve_final_proposal":
                decision = _prompt_final_proposal_approval(payload)
                if decision.get("approved"):
                    if has_manuscript_node:
                        print(
                            "\nFinal proposal approved! Exporting proposal.tex (Agent 6a) "
                            "and converting to IMRaD Manuscript (Agent 6b)..."
                        )
                    else:
                        print("\nFinal proposal approved! Running Agent 6a (LaTeX Exporter)...")
                else:
                    print("\nApplying manual polish instructions to proposal_final.md...")
                graph.invoke(Command(resume=decision), config=config)
            elif checkpoint_name == "hitl_approve_manuscript":
                decision = _prompt_manuscript_approval(payload)
                if decision.get("approved"):
                    print("\nIMRaD Manuscript approved! Exporting manuscript.tex & Overleaf ZIP...")
                else:
                    print("\nRefining IMRaD Manuscript based on your feedback...")
                graph.invoke(Command(resume=decision), config=config)
            else:
                user_text = input(f"\nInterrupt ({checkpoint_name}) > ").strip()
                graph.invoke(Command(resume=user_text), config=config)

        final_snap = graph.get_state(config)
        final_stage = (final_snap.values or {}).get("current_stage") if final_snap else None

    _print_final_summary(project_id, final_stage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
