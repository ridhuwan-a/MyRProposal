"""Agent 2: Literature & Gap Agent — queries literature APIs and synthesizes verified reviews & gaps."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agents.grant_analyst import resolve_scholarly_context
from src.config import get_llm, get_project_workspace
from src.state import (
    GrantRubric,
    GraphState,
    LiteratureSynthesis,
    PaperRecord,
    ProjectIdea,
    ResearchGap,
    SeedReferenceRecord,
)
from src.tools.literature_search import compute_source_stats, search_literature_batch
from src.tools.reference_ingestor import (
    format_seed_references_for_prompt,
    ingest_seed_references,
    merge_seed_and_api_bibtex,
)


class SearchQueryPlan(BaseModel):
    """Structured search query plan generated before calling academic graph APIs."""

    queries: list[str] = Field(
        ...,
        min_length=3,
        max_length=4,
        description=(
            "3 to 4 concise academic keyword queries (3 to 7 words each, plain words only, "
            "no Boolean AND/OR, quotes, or punctuation) covering complementary angles of the idea."
        ),
    )


class DraftedGap(BaseModel):
    """LLM-structured research gap strictly anchored to verified bibtex_key values."""

    gap_id: str = Field(..., description="Identifier such as GAP-1, GAP-2, GAP-3.")
    title: str = Field(..., description="Concise scholarly title of the research gap.")
    description: str = Field(
        ...,
        description=(
            "Detailed explanation of what prior work establishes and what remains unresolved, "
            "citing ONLY verified \\cite{bibtex_key} citations from the provided paper list."
        ),
    )
    supporting_bibtex_keys: list[str] = Field(
        ...,
        min_length=1,
        description="Exact bibtex_key strings from the provided paper catalog supporting this gap.",
    )
    alignment_with_grant: str = Field(
        ...,
        description="How solving this gap directly satisfies the grant call's priorities, rubric, and KPIs.",
    )
    novelty_rationale: str = Field(
        ...,
        description="Why addressing this gap represents an exploratory/transformative leap rather than incremental work.",
    )
    feasibility_notes: str = Field(
        ...,
        description="Practical data, scope, and methodological entry point within the grant duration/budget.",
    )


class LiteratureDraftOutput(BaseModel):
    """Structured synthesis returned by Agent 2's LLM synthesis step."""

    state_of_the_art_markdown: str = Field(
        ...,
        description=(
            "Multi-section academic literature review in Markdown (using ### subheadings) "
            "synthesizing theoretical foundations, empirical findings, and methodological debates. "
            "Every factual claim about prior literature MUST cite ONLY verified \\cite{bibtex_key} keys."
        ),
    )
    key_themes: list[str] = Field(
        ...,
        min_length=3,
        description="3 to 6 core thematic clusters identified across the retrieved papers.",
    )
    identified_gaps: list[DraftedGap] = Field(
        ...,
        min_length=3,
        description="3 to 4 rigorous, evidence-backed research gaps anchored to verified \\cite{bibtex_key} citations.",
    )
    recommended_focus: str = Field(
        ...,
        description=(
            "Clear recommendation on which gap(s) to prioritize in Phase 2, citing verified \\cite{bibtex_key} keys."
        ),
    )


class GapRefinementOutput(BaseModel):
    """Structured gap refinement output used by the lightweight `refine_gap` node."""

    identified_gaps: list[DraftedGap] = Field(
        ...,
        min_length=2,
        description="Refined research gaps incorporating the researcher's feedback using ONLY verified \\cite{bibtex_key} keys.",
    )
    recommended_focus: str = Field(
        ...,
        description="Updated strategic recommendation for Phase 2 citing ONLY verified \\cite{bibtex_key} keys.",
    )


QUERY_PLANNER_SYSTEM_PROMPT = """You are an Academic Search Strategist for Agent 2 (Literature & Gap Agent).
Given a grant rubric and a selected project idea, generate 3 to 4 distinct, high-signal academic search queries.
Rules:
- Each query should be 3 to 6 plain English keywords (no quotes, no Boolean operators like AND/OR/NOT, no parentheses, no hyphens).
- Cover complementary facets: (1) core theoretical mechanism, (2) empirical/domain application, (3) methodology/instrument, and optionally (4) emerging/regional or policy context."""


SYNTHESIS_SYSTEM_PROMPT = """You are Agent 2 (Literature & Gap Agent) in an academic grant & publication system.
You are given:
1. The official Grant Rubric (priorities, evaluation criteria, budget/duration constraints, expected KPIs).
2. The Researcher's Selected Project Idea.
3. A catalog of VERIFIED peer-reviewed/academic papers retrieved from Semantic Scholar and/or OpenAlex, each with a unique `bibtex_key`.

STRICT CITATION INTEGRITY RULES (ZERO HALLUCINATION POLICY):
- You may ONLY cite keys present in the `ALLOWED_BIBTEX_KEYS` whitelist provided in the prompt.
- Format inline citations using LaTeX `\\cite{key}` syntax, e.g., `\\cite{smith2023crowdfunding}` or `\\cite{smith2023crowdfunding, lee2024fintech}`.
- NEVER invent, guess, or extrapolate external author-year citations or BibTeX keys not in `ALLOWED_BIBTEX_KEYS`.
- Anchor every thematic synthesis subsection and every research gap (`GAP-1`, `GAP-2`, ...) in specific papers from the catalog."""


REFINE_GAP_SYSTEM_PROMPT = """You are Agent 2 (Literature & Gap Agent) refining `research_gap.md` based on Human-in-the-Loop feedback.
Revise the research gaps and recommended focus to directly address the researcher's feedback while keeping strict alignment with the Grant Rubric and Selected Idea.
STRICT CITATION INTEGRITY RULES:
- Cite ONLY verified keys listed in `ALLOWED_BIBTEX_KEYS` using `\\cite{key}` or `\\cite{key1, key2}`.
- NEVER fabricate or introduce any citation key outside `ALLOWED_BIBTEX_KEYS`."""


def sanitize_verified_citations(text: str, valid_keys: set[str]) -> str:
    """Normalize inline citations to `\\cite{key}` and strip any unverified keys.

    Guarantees that every `\\cite{...}` key in `lit_review.md` and `research_gap.md`
    exists in `references.bib`.
    """
    if not text:
        return ""

    # 1. Filter \cite{...} / \citep{...} / \citet{...} into canonical \cite{k1, k2}
    def _filter_latex_cite(match: re.Match[str]) -> str:
        raw_inner = match.group(1)
        candidates = [
            c.strip().lstrip("@")
            for c in re.split(r"[,;]", raw_inner)
            if c.strip()
        ]
        kept = list(dict.fromkeys(k for k in candidates if k in valid_keys))
        return f"\\cite{{{', '.join(kept)}}}" if kept else ""

    cleaned = re.sub(r"\\cite[a-zA-Z]*\{([^}]*)\}", _filter_latex_cite, text)

    # 2. Convert bracketed Pandoc citations [@key1; @key2] into \cite{key1, key2}
    def _convert_bracket_cites(match: re.Match[str]) -> str:
        inner = match.group(1)
        if "@" not in inner:
            return match.group(0)
        found_keys = re.findall(r"@([A-Za-z0-9_:-]+)", inner)
        if not found_keys:
            return match.group(0)
        kept = list(dict.fromkeys(k for k in found_keys if k in valid_keys))
        return f"\\cite{{{', '.join(kept)}}}" if kept else ""

    cleaned = re.sub(r"\[([^\[\]]*@[^\[\]]*)\]", _convert_bracket_cites, cleaned)

    # 3. Convert bare @key (if verified) to \cite{key}, or strip if unverified
    def _filter_bare_at(match: re.Match[str]) -> str:
        prefix = match.group(1)
        key = match.group(2)
        if key in valid_keys:
            return f"{prefix}\\cite{{{key}}}"
        return prefix

    cleaned = re.sub(r"(^|[\s(])@([A-Za-z][A-Za-z0-9_:-]{2,})\b", _filter_bare_at, cleaned)

    # Clean up extra spaces left before punctuation after removing invalid citations
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def extract_cite_keys(markdown_text: str) -> list[str]:
    """Extract all citation keys referenced via `\\cite{...}` in a Markdown/LaTeX string."""
    keys: list[str] = []
    for raw_group in re.findall(r"\\cite[a-zA-Z]*\{([^}]*)\}", markdown_text):
        for token in re.split(r"[,;]", raw_group):
            cleaned = token.strip().lstrip("@")
            if cleaned:
                keys.append(cleaned)
    return keys


def format_bibtex_database(papers: list[PaperRecord]) -> str:
    """Combine verified BibTeX entries into `references.bib` content."""
    entries = [p.bibtex.strip() for p in papers if p.bibtex.strip()]
    return ("\n\n".join(entries) + "\n") if entries else ""


def format_lit_review_markdown(
    *,
    idea: ProjectIdea,
    rubric: GrantRubric,
    queries: list[str],
    papers: list[PaperRecord],
    state_of_the_art_md: str,
    key_themes: list[str],
) -> str:
    """Render `lit_review.md` with source attribution and verified citation index."""
    source_counts = Counter(p.source_api for p in papers)
    s2_count = source_counts.get("semantic_scholar", 0)
    oa_count = source_counts.get("openalex", 0)

    lines: list[str] = [
        f"# Literature Review — {idea.title}",
        "",
        f"**Project Idea ID:** `{idea.idea_id}`  ",
        f"**Grant Scheme:** {rubric.grant_title} ({rubric.funding_agency})  ",
        f"**Verified Papers Retrieved:** {len(papers)} "
        f"(Semantic Scholar: {s2_count}, OpenAlex: {oa_count})  ",
        "",
        "## Executed Literature Search Queries",
    ]
    for idx, q in enumerate(queries, start=1):
        lines.append(f"{idx}. `{q}`")

    lines.extend(["", "## Key Research Themes"])
    for theme in key_themes:
        lines.append(f"- {theme}")

    lines.extend(
        [
            "",
            "---",
            "",
            "## Thematic State-of-the-Art Synthesis",
            "",
            state_of_the_art_md,
            "",
            "---",
            "",
            "## Verified Reference Catalog (`references.bib` Keys)",
            "",
            "| BibTeX Key | Year | Source API | Citations | Title & Venue |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ]
    )

    for p in papers:
        venue_str = f" — *{p.venue}*" if p.venue else ""
        safe_title = p.title.replace("|", "\\|")
        lines.append(
            f"| `{p.bibtex_key}` | {p.year or 'n.d.'} | `{p.source_api}` | "
            f"{p.citation_count} | {safe_title}{venue_str} |"
        )

    return "\n".join(lines).strip() + "\n"


def format_research_gap_markdown(
    *,
    idea: ProjectIdea,
    rubric: GrantRubric,
    gaps: list[ResearchGap],
    recommended_focus: str,
) -> str:
    """Render `research_gap.md` detailing evidence-backed gaps and grant alignment."""
    lines: list[str] = [
        f"# Research Gap Analysis — {idea.title}",
        "",
        f"**Target Grant:** {rubric.grant_title}  ",
        f"**Target Priority / Theme:** {idea.target_theme}  ",
        "",
        "---",
        "",
        "## Identified Evidence-Backed Research Gaps",
        "",
    ]

    for gap in gaps:
        cite_badges = (
            f"\\cite{{{', '.join(gap.supporting_bibtex_keys)}}}"
            if gap.supporting_bibtex_keys
            else "_Verified corpus_"
        )
        lines.extend(
            [
                f"### {gap.gap_id}: {gap.title}",
                f"**Supporting Verified Citations:** {cite_badges}",
                "",
                "#### Literature Limitation & Unresolved Problem",
                gap.description,
                "",
                "#### Alignment with Grant Rubric & Priorities",
                gap.alignment_with_grant,
                "",
                "#### Novelty & Transformative Potential",
                gap.novelty_rationale,
            ]
        )
        if gap.feasibility_notes:
            lines.extend(
                [
                    "",
                    "#### Feasibility & Methodological Scope",
                    gap.feasibility_notes,
                ]
            )
        lines.extend(["", "---", ""])

    lines.extend(
        [
            "## Recommended Strategic Focus for Phase 2",
            "",
            recommended_focus,
            "",
        ]
    )

    return "\n".join(lines).strip() + "\n"


def _resolve_inputs(
    state: GraphState, project_dir: Path
) -> tuple[GrantRubric, ProjectIdea]:
    """Retrieve `grant_rubric` and `selected_idea` from state (or workspace fallback)."""
    rubric = state.get("grant_rubric")
    if rubric is None:
        rubric_file = project_dir / "grant_rubric.json"
        if rubric_file.exists():
            rubric = GrantRubric.model_validate_json(
                rubric_file.read_text(encoding="utf-8")
            )
        else:
            raise ValueError(
                "GraphState is missing 'grant_rubric' and no grant_rubric.json was found in workspace."
            )

    selected_idea = state.get("selected_idea")
    if selected_idea is None:
        selected_file = project_dir / "selected_idea.json"
        if selected_file.exists():
            selected_idea = ProjectIdea.model_validate_json(
                selected_file.read_text(encoding="utf-8")
            )
        else:
            proposed = state.get("proposed_ideas") or []
            if proposed:
                selected_idea = proposed[0]
            else:
                raise ValueError(
                    "GraphState must provide 'selected_idea' (or non-empty 'proposed_ideas')."
                )

    return rubric, selected_idea


def _sanitize_drafted_gaps(
    drafted_gaps: list[DraftedGap],
    valid_key_map: dict[str, PaperRecord],
) -> list[ResearchGap]:
    """Convert `DraftedGap` list into verified `ResearchGap` models."""
    valid_keys = set(valid_key_map.keys())
    verified_gaps: list[ResearchGap] = []

    for g in drafted_gaps:
        clean_desc = sanitize_verified_citations(g.description, valid_keys)
        clean_align = sanitize_verified_citations(g.alignment_with_grant, valid_keys)
        clean_novelty = sanitize_verified_citations(g.novelty_rationale, valid_keys)
        clean_feas = (
            sanitize_verified_citations(g.feasibility_notes, valid_keys)
            if g.feasibility_notes
            else None
        )

        kept_keys = [
            k.lstrip("@").strip()
            for k in g.supporting_bibtex_keys
            if k.lstrip("@").strip() in valid_keys
        ]
        if not kept_keys:
            kept_keys = [k for k in extract_cite_keys(clean_desc) if k in valid_keys]

        kept_keys = list(dict.fromkeys(kept_keys))
        paper_ids = [valid_key_map[k].paper_id for k in kept_keys]

        verified_gaps.append(
            ResearchGap(
                gap_id=g.gap_id,
                title=g.title,
                description=clean_desc,
                supporting_bibtex_keys=kept_keys,
                supporting_paper_ids=paper_ids,
                alignment_with_grant=clean_align,
                novelty_rationale=clean_novelty,
                feasibility_notes=clean_feas,
            )
        )

    return verified_gaps


def _build_synthesis_prompt(
    rubric: GrantRubric,
    idea: ProjectIdea,
    papers: list[PaperRecord],
    seed_refs: Optional[list[SeedReferenceRecord]] = None,
    theoretical_lens: Optional[str] = None,
    paradigm: Optional[str] = None,
    known_datasets: Optional[str] = None,
    human_feedback: str = "",
) -> str:
    """Format rubric, selected idea, optional seed references, allowed keys, & abstracts."""
    seed_list = list(seed_refs or [])
    allowed_keys = [s.bibtex_key for s in seed_list] + [p.bibtex_key for p in papers]
    criteria_lines = [
        f"- {c.name} ({c.weight or 'unweighted'}): {c.description}"
        for c in rubric.evaluation_criteria
    ]

    paper_blocks: list[str] = []
    for idx, p in enumerate(papers, start=1):
        authors_str = ", ".join(p.authors[:4]) + (" et al." if len(p.authors) > 4 else "")
        paper_blocks.append(
            f"[{idx}] bibtex_key: {p.bibtex_key}\n"
            f"    source_api: {p.source_api} | paper_id: {p.paper_id}\n"
            f"    title: {p.title}\n"
            f"    authors: {authors_str or 'Unknown'} ({p.year or 'n.d.'})\n"
            f"    venue: {p.venue or 'N/A'} | citations: {p.citation_count}\n"
            f"    abstract: {p.abstract}"
        )

    rigor_lines: list[str] = []
    if theoretical_lens:
        rigor_lines.append(f"THEORETICAL LENS TO ANCHOR: {theoretical_lens}")
    if paradigm:
        rigor_lines.append(f"RESEARCH PARADIGM: {paradigm}")
    if known_datasets:
        rigor_lines.append(f"KNOWN DATASETS / SAMPLE: {known_datasets}")
    rigor_block = ("\n".join(rigor_lines) + "\n") if rigor_lines else ""

    seed_block = (
        "\n" + format_seed_references_for_prompt(seed_list) + "\n"
        if seed_list
        else ""
    )

    feedback_block = (
        f"\nHUMAN REVIEWER FEEDBACK TO INCORPORATE:\n{human_feedback.strip()}\n"
        if human_feedback.strip()
        else ""
    )

    return (
        f"GRANT TITLE: {rubric.grant_title} ({rubric.funding_agency})\n"
        f"BUDGET CEILING: {rubric.budget_ceiling or 'N/A'} | DURATION: {rubric.project_duration or 'N/A'}\n"
        f"GRANT SUMMARY: {rubric.summary}\n"
        f"EVALUATION CRITERIA:\n" + ("\n".join(criteria_lines) or "- Standard academic merit") + "\n\n"
        f"SELECTED PROJECT IDEA ({idea.idea_id}): {idea.title}\n"
        f"TARGET THEME: {idea.target_theme}\n"
        f"CORE CONCEPT: {idea.core_concept}\n"
        f"RUBRIC ALIGNMENT: {idea.rubric_alignment}\n"
        f"{rigor_block}"
        f"{seed_block}"
        f"{feedback_block}\n"
        f"ALLOWED_BIBTEX_KEYS (cite ONLY from this exact list using \\cite{{key}}; seed refs are OPTIONAL — cite only if genuinely relevant):\n"
        f"{', '.join(allowed_keys)}\n\n"
        f"=== RETRIEVED VERIFIED PAPERS ({len(papers)}) ===\n"
        + "\n\n".join(paper_blocks)
    )


def lit_reviewer_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
    search_fn: Optional[Callable[[list[str], int], list[PaperRecord]]] = None,
    limit_per_query: int = 10,
) -> dict[str, Any]:
    """LangGraph node for Agent 2 (Literature & Gap Agent).

    1. Generates 3-4 targeted search queries from `selected_idea`, `grant_rubric`, and optional `gap_feedback`.
    2. Retrieves & deduplicates papers via `literature_search.py` (with 2-strike S2 -> OpenAlex fallback).
    3. Saves `papers_raw.json` (preserving `source_api`) and `references.bib`.
    4. Synthesizes `lit_review.md` and `research_gap.md` using strictly verified `\\cite{bibtex_key}` citations.
    """
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    rubric, selected_idea = _resolve_inputs(state, project_dir)
    ctx = resolve_scholarly_context(state)
    human_feedback = (state.get("gap_feedback") or state.get("lit_human_feedback") or "").strip()

    model = llm or get_llm()

    # Load or ingest optional seed references if present
    raw_seed_list = list(state.get("seed_references") or [])
    if not raw_seed_list and (project_dir / "seed_references.json").exists():
        raw_seed_list = json.loads(
            (project_dir / "seed_references.json").read_text(encoding="utf-8")
        )
    elif not raw_seed_list and ctx["seed_refs_dir"]:
        ingested = ingest_seed_references(
            ctx["seed_refs_dir"], project_dir=project_dir, llm=model
        )
        raw_seed_list = [r.model_dump() for r in ingested]

    # Step 1: Generate 3-4 targeted search queries
    query_planner = model.with_structured_output(SearchQueryPlan)
    seed_kw = ", ".join(selected_idea.preliminary_keywords) or "None"
    query_prompt = (
        f"Grant Scheme: {rubric.grant_title}\n"
        f"Selected Idea Title: {selected_idea.title}\n"
        f"Target Theme: {selected_idea.target_theme}\n"
        f"Core Concept: {selected_idea.core_concept}\n"
        f"Seed Keywords: {seed_kw}\n"
        + (f"Theoretical Lens: {ctx['theoretical_lens']}\n" if ctx["theoretical_lens"] else "")
        + (f"Refinement Feedback: {human_feedback}\n" if human_feedback else "")
    )
    plan: SearchQueryPlan = query_planner.invoke(
        [
            SystemMessage(content=QUERY_PLANNER_SYSTEM_PROMPT),
            HumanMessage(content=query_prompt),
        ]
    )
    queries = [q.strip() for q in plan.queries if q.strip()][:4]

    # Step 2: Execute searches via unified router (Semantic Scholar -> OpenAlex fallback)
    batch_runner = search_fn or (
        lambda qs, lim: search_literature_batch(qs, limit_per_query=lim)
    )
    papers = batch_runner(queries, limit_per_query)
    if not papers:
        raise RuntimeError(
            f"No valid papers with abstracts were retrieved across queries: {queries}"
        )

    # Step 3: Merge optional seed references + API papers into references.bib & save papers_raw.json
    combined_bib, final_seeds, papers = merge_seed_and_api_bibtex(raw_seed_list, papers)
    source_stats = compute_source_stats(papers, seed_refs=final_seeds)

    papers_raw_path = project_dir / "papers_raw.json"
    source_stats_path = project_dir / "source_stats.json"
    references_bib_path = project_dir / "references.bib"

    papers_raw_payload = [p.model_dump() for p in papers]
    papers_raw_path.write_text(
        json.dumps(papers_raw_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    source_stats_path.write_text(
        json.dumps(source_stats, indent=2),
        encoding="utf-8",
    )
    references_bib_path.write_text(
        combined_bib if combined_bib else format_bibtex_database(papers),
        encoding="utf-8",
    )

    # Step 4: Synthesize literature review and gaps with strict bibtex_key enforcement
    valid_key_map: dict[str, PaperRecord] = {
        s.bibtex_key: PaperRecord(
            paper_id=f"SEED:{s.file_name}",
            source_api="semantic_scholar",
            title=s.title,
            abstract="; ".join(s.key_statistics_or_mandates + s.core_claims),
            year=s.year,
            authors=s.authors_or_institution,
            venue=s.venue_or_publisher,
            bibtex_key=s.bibtex_key,
            bibtex=s.bibtex,
        )
        for s in final_seeds
    }
    for p in papers:
        valid_key_map[p.bibtex_key] = p
    valid_keys: set[str] = set(valid_key_map.keys())

    synthesizer = model.with_structured_output(LiteratureDraftOutput)
    draft: LiteratureDraftOutput = synthesizer.invoke(
        [
            SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
            HumanMessage(
                content=_build_synthesis_prompt(
                    rubric=rubric,
                    idea=selected_idea,
                    papers=papers,
                    seed_refs=final_seeds,
                    theoretical_lens=ctx["theoretical_lens"],
                    paradigm=ctx["paradigm"],
                    known_datasets=ctx["known_datasets_or_sample"],
                    human_feedback=human_feedback,
                )
            ),
        ]
    )

    clean_sota_md = sanitize_verified_citations(draft.state_of_the_art_markdown, valid_keys)
    clean_recommended = sanitize_verified_citations(draft.recommended_focus, valid_keys)
    verified_gaps = _sanitize_drafted_gaps(draft.identified_gaps, valid_key_map)

    synthesis = LiteratureSynthesis(
        search_queries=queries,
        total_papers_retrieved=len(papers),
        selected_papers=papers,
        state_of_the_art_summary=clean_sota_md,
        key_themes=draft.key_themes,
        identified_gaps=verified_gaps,
        recommended_focus=clean_recommended,
        source_stats=source_stats,
    )

    lit_review_path = project_dir / "lit_review.md"
    research_gap_path = project_dir / "research_gap.md"

    lit_review_md = format_lit_review_markdown(
        idea=selected_idea,
        rubric=rubric,
        queries=queries,
        papers=papers,
        state_of_the_art_md=clean_sota_md,
        key_themes=draft.key_themes,
    )
    research_gap_md = format_research_gap_markdown(
        idea=selected_idea,
        rubric=rubric,
        gaps=verified_gaps,
        recommended_focus=clean_recommended,
    )

    lit_review_path.write_text(lit_review_md, encoding="utf-8")
    research_gap_path.write_text(research_gap_md, encoding="utf-8")

    return {
        "project_id": project_id,
        "selected_idea": selected_idea,
        "seed_references": [s.model_dump() for s in final_seeds],
        "search_queries": queries,
        "retrieved_papers": papers,
        "literature_synthesis": synthesis,
        "lit_review_md": lit_review_md,
        "research_gap_md": research_gap_md,
        "papers_raw_path": str(papers_raw_path),
        "references_bib_path": str(references_bib_path),
        "lit_review_path": str(lit_review_path),
        "research_gap_path": str(research_gap_path),
        "current_stage": "literature_review_hitl",
        "lit_approval_status": "pending",
        "gap_approved": False,
        "refetch_requested": False,
    }


def refine_gap_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
) -> dict[str, Any]:
    """Lightweight gap refinement node using already-retrieved papers without re-fetching APIs."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    rubric, selected_idea = _resolve_inputs(state, project_dir)
    papers = list(state.get("retrieved_papers") or [])
    if not papers:
        raw_file = project_dir / "papers_raw.json"
        if raw_file.exists():
            raw_list = json.loads(raw_file.read_text(encoding="utf-8"))
            papers = [PaperRecord.model_validate(item) for item in raw_list]
    if not papers:
        raise ValueError("Cannot refine gaps without retrieved_papers in state or workspace.")

    feedback = (state.get("gap_feedback") or state.get("lit_human_feedback") or "").strip()
    previous_gap_md = state.get("research_gap_md") or ""

    valid_key_map: dict[str, PaperRecord] = {p.bibtex_key: p for p in papers}
    bib_on_disk = project_dir / "references.bib"
    if bib_on_disk.exists():
        for extra_k in re.findall(
            r"^\s*@[A-Za-z]+\s*\{\s*([^,\s]+)\s*,",
            bib_on_disk.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        ):
            if extra_k not in valid_key_map:
                valid_key_map[extra_k] = PaperRecord(
                    paper_id=f"SEED:{extra_k}",
                    title=extra_k,
                    abstract="Seed reference",
                    bibtex_key=extra_k,
                )
    valid_keys: set[str] = set(valid_key_map.keys())

    model = llm or get_llm()
    refiner = model.with_structured_output(GapRefinementOutput)

    prompt = (
        _build_synthesis_prompt(
            rubric=rubric,
            idea=selected_idea,
            papers=papers,
            human_feedback=feedback,
        )
        + "\n\n=== PREVIOUS RESEARCH_GAP.MD DRAFT ===\n"
        + previous_gap_md
    )

    refined: GapRefinementOutput = refiner.invoke(
        [
            SystemMessage(content=REFINE_GAP_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    verified_gaps = _sanitize_drafted_gaps(refined.identified_gaps, valid_key_map)
    clean_recommended = sanitize_verified_citations(refined.recommended_focus, valid_keys)

    research_gap_md = format_research_gap_markdown(
        idea=selected_idea,
        rubric=rubric,
        gaps=verified_gaps,
        recommended_focus=clean_recommended,
    )
    research_gap_path = project_dir / "research_gap.md"
    research_gap_path.write_text(research_gap_md, encoding="utf-8")

    existing_synthesis = state.get("literature_synthesis")
    if existing_synthesis is not None:
        updated_synthesis = existing_synthesis.model_copy(
            update={
                "identified_gaps": verified_gaps,
                "recommended_focus": clean_recommended,
            }
        )
    else:
        updated_synthesis = LiteratureSynthesis(
            search_queries=state.get("search_queries") or [],
            total_papers_retrieved=len(papers),
            selected_papers=papers,
            state_of_the_art_summary="",
            key_themes=[],
            identified_gaps=verified_gaps,
            recommended_focus=clean_recommended,
        )

    return {
        "literature_synthesis": updated_synthesis,
        "research_gap_md": research_gap_md,
        "research_gap_path": str(research_gap_path),
        "current_stage": "literature_review_hitl",
        "lit_approval_status": "pending",
        "gap_approved": False,
    }
