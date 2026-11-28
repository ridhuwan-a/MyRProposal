"""Quick standalone runner to test Agent 1 (Grant Analyst) on sample_grant.pdf."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.agents.grant_analyst import grant_analyst_node
from src.state import GraphState
from src.tools.pdf_parser import extract_text_from_pdf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test Agent 1 (Grant Analyst) directly on a grant call PDF."
    )
    parser.add_argument(
        "--pdf",
        default="sample_grant.pdf",
        help="Path to the grant call PDF (default: sample_grant.pdf).",
    )
    parser.add_argument(
        "--project-id",
        default="test_grant_run",
        help="Project ID folder created inside workspace/ (default: test_grant_run).",
    )
    parser.add_argument(
        "--topic",
        default="",
        help="Optional researcher domain or topic interest to tailor proposed ideas.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pdf_path = Path(args.pdf)

    if not pdf_path.exists():
        print(f"[ERROR] Grant PDF not found: {pdf_path.resolve()}", file=sys.stderr)
        return 1

    print(f"1. Extracting text from '{pdf_path}'...")
    extracted_text = extract_text_from_pdf(pdf_path)
    print(f"   Extracted {len(extracted_text):,} characters of cleaned text.")

    initial_state: GraphState = {
        "project_id": args.project_id,
        "grant_pdf_path": str(pdf_path),
        "research_topic": args.topic,
        "raw_grant_text": extracted_text,
        "current_stage": "initialized",
    }

    print(f"2. Running Agent 1 (Grant Analyst) for project '{args.project_id}'...")
    try:
        updated_state = grant_analyst_node(initial_state)
    except Exception as exc:
        print(f"[ERROR] Agent 1 execution failed: {exc}", file=sys.stderr)
        return 1

    rubric = updated_state["grant_rubric"]
    ideas = updated_state["proposed_ideas"]

    print("\n=== EXTRACTED GRANT RUBRIC SUMMARY ===")
    print(f"Title          : {rubric.grant_title}")
    print(f"Funding Agency : {rubric.funding_agency}")
    print(f"Program / ID   : {rubric.program_or_call_id or 'N/A'}")
    print(f"Budget Ceiling : {rubric.budget_ceiling or 'N/A'}")
    print(f"Duration       : {rubric.project_duration or 'N/A'}")
    print(f"Eval Criteria  : {len(rubric.evaluation_criteria)} criteria extracted")
    print(f"Expected KPIs  : {len(rubric.expected_outputs_kpis)} items extracted")

    print(f"\n=== PROPOSED IDEAS ({len(ideas)}) ===")
    for idea in ideas:
        print(f"- [{idea.idea_id}] {idea.title}")
        print(f"  Theme: {idea.target_theme}")

    print("\n=== SAVED WORKSPACE ARTIFACTS ===")
    print(f"- Rubric JSON : {updated_state['grant_rubric_path']}")
    print(f"- Ideas MD    : {updated_state['ideas_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
