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
from src.tools.fulltext_extractor import (
    extract_evidence_card,
    match_uploaded_pdfs_to_papers,
    rank_and_shortlist_papers,
    try_fetch_oa_pdfs,
)
from src.tools.literature_search import compute_source_stats, search_literature_batch
from src.tools.llm_limiter import respect_llm_rate_limit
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
3. A catalog of VERIFIED peer-reviewed/academic papers retrieved from Semantic Scholar, OpenAlex, Scopus, Crossref, and arXiv, each with a unique `bibtex_key`.
4. Optional `DEEP FULL-TEXT EVIDENCE CARDS` extracted from Open-Access and Researcher-Uploaded full-text PDFs (containing exact theoretical frameworks, samples/contexts, methodologies/instruments, empirical findings, and author-stated limitations/future gaps).

SYNTHESIS & STRICT CITATION INTEGRITY RULES (ZERO HALLUCINATION POLICY):
- Prioritize `DEEP FULL-TEXT EVIDENCE CARDS` (when present) to ground methodological critiques, boundary conditions, and author-stated limitations, while integrating abstracts from the broader corpus for field coverage.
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

    # Clean up empty citation parentheses and extra spaces before punctuation
    if "\\cite" in text or "@" in text:
        cleaned = re.sub(r"\(\s*[,;]*\s*\)", "", cleaned)
    cleaned_lines: list[str] = []
    for line in cleaned.splitlines():
        line_clean = re.sub(r"\s+([.,;:!?])", r"\1", line)
        line_clean = re.sub(r"[ \t]{2,}", " ", line_clean).strip()
        cleaned_lines.append(line_clean)
    return "\n".join(cleaned_lines).strip()


def summarize_abstract_one_sentence(abstract: str, max_chars: int = 240) -> str:
    """Distill a paper abstract or key claim into a single crisp sentence for citation-relevance grounding."""
    if not abstract:
        return "No abstract summary available; verify domain fit from title before citing."
    flat = re.sub(r"\s+", " ", abstract).strip()
    if not flat:
        return "No abstract summary available; verify domain fit from title before citing."

    # Split on sentence-ending punctuation while avoiding common scholarly abbreviations
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", flat)
        if len(s.strip()) >= 25
    ]
    chosen = sentences[0] if sentences else flat
    # If there's a second sentence that explicitly states findings/results and first is very short, prefer informative sentence
    if len(sentences) > 1 and len(chosen) < 65:
        chosen = f"{chosen} {sentences[1]}".strip()

    if len(chosen) <= max_chars:
        return chosen if chosen.endswith((".", "!", "?")) else f"{chosen}."

    truncated = chosen[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:")
    return f"{truncated}."


def build_annotated_reference_catalog(
    project_dir: Path,
    state: Optional[Any] = None,
    valid_bib_keys: Optional[set[str]] = None,
) -> str:
    """Build an annotated catalog (`bibtex_key`, `title`, `year`, and 1-sentence abstract summary) for Agents 4 & 5."""
    state_dict = state if isinstance(state, dict) else {}
    catalog_by_key: dict[str, str] = {}

    # 1. Load retrieved scholarly papers from state or workspace/papers_raw.json
    raw_papers: list[dict[str, Any]] = []
    for p in state_dict.get("retrieved_papers") or []:
        if hasattr(p, "model_dump"):
            raw_papers.append(p.model_dump())
        elif isinstance(p, dict):
            raw_papers.append(p)

    papers_raw_path = project_dir / "papers_raw.json"
    if not raw_papers and papers_raw_path.exists():
        try:
            loaded = json.loads(papers_raw_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw_papers = list(loaded.get("papers") or [])
            elif isinstance(loaded, list):
                raw_papers = loaded
        except Exception:
            raw_papers = []

    for item in raw_papers:
        key = str(item.get("bibtex_key") or "").strip()
        if not key or (valid_bib_keys is not None and key not in valid_bib_keys):
            continue
        title = re.sub(r"\s+", " ", str(item.get("title") or key)).strip()
        year = item.get("year") or "n.d."
        venue = re.sub(r"\s+", " ", str(item.get("venue") or item.get("source_api") or "Scholarly Venue")).strip()
        summary_1s = summarize_abstract_one_sentence(str(item.get("abstract") or ""))
        catalog_by_key[key] = (
            f"- `\\cite{{{key}}}` | **{title}** ({year}, *{venue}*) — {summary_1s}"
        )

    # 2. Load optional seed/policy references from state or workspace/seed_references.json
    seed_refs: list[dict[str, Any]] = list(state_dict.get("seed_references") or [])
    seed_path = project_dir / "seed_references.json"
    if not seed_refs and seed_path.exists():
        try:
            loaded_seeds = json.loads(seed_path.read_text(encoding="utf-8"))
            if isinstance(loaded_seeds, list):
                seed_refs = loaded_seeds
        except Exception:
            seed_refs = []

    for sref in seed_refs:
        if not isinstance(sref, dict):
            continue
        key = str(sref.get("bibtex_key") or "").strip()
        if not key or key in catalog_by_key or (valid_bib_keys is not None and key not in valid_bib_keys):
            continue
        title = re.sub(r"\s+", " ", str(sref.get("title") or key)).strip()
        year = sref.get("year") or "n.d."
        doc_type = str(sref.get("doc_type") or "seed_reference").replace("_", " ")
        claims = sref.get("key_claims_or_stats") or []
        claim_text = "; ".join(str(c) for c in claims[:2]) if isinstance(claims, list) and claims else str(sref.get("summary") or "")
        summary_1s = summarize_abstract_one_sentence(claim_text)
        catalog_by_key[key] = (
            f"- `\\cite{{{key}}}` | **{title}** ({year}, *Seed {doc_type}*) — {summary_1s}"
        )

    # 3. Fallback to references.bib metadata for any valid_bib_keys not in JSON files
    bib_path = (
        Path(state_dict["references_bib_path"])
        if state_dict.get("references_bib_path")
        else (project_dir / "references.bib")
    )
    if bib_path.exists():
        bib_text = bib_path.read_text(encoding="utf-8")
        for block in re.split(r"(?=^\s*@[A-Za-z]+\s*\{)", bib_text, flags=re.MULTILINE):
            m_key = re.match(r"^\s*@[A-Za-z]+\s*\{\s*([^,\s]+)\s*,", block)
            if not m_key:
                continue
            key = m_key.group(1).strip()
            if key in catalog_by_key or (valid_bib_keys is not None and key not in valid_bib_keys):
                continue
            m_title = re.search(r"title\s*=\s*[\{\"](.+?)[\}\"],?\s*$", block, flags=re.IGNORECASE | re.MULTILINE)
            m_year = re.search(r"year\s*=\s*[\{\"]?([0-9]{4}|n\.d\.)[\}\"]?", block, flags=re.IGNORECASE)
            title = re.sub(r"[{}]", "", m_title.group(1)).strip() if m_title else key
            year = m_year.group(1) if m_year else "n.d."
            catalog_by_key[key] = (
                f"- `\\cite{{{key}}}` | **{title}** ({year}) — Cite strictly for claims directly matching this work's title and scope."
            )

    if not catalog_by_key:
        return "None (do NOT emit any `\\cite{...}` commands)."

    ordered_keys = sorted(catalog_by_key.keys())
    return "\n".join(catalog_by_key[k] for k in ordered_keys)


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
    fulltext_evidence_cards: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Render `lit_review.md` with source attribution, full-text enrichment summary, and verified citation index."""
    source_counts = Counter(p.source_api for p in papers)
    s2_count = source_counts.get("semantic_scholar", 0)
    oa_count = source_counts.get("openalex", 0)
    ft_cards = list(fulltext_evidence_cards or [])

    lines: list[str] = [
        f"# Literature Review — {idea.title}",
        "",
        f"**Project Idea ID:** `{idea.idea_id}`  ",
        f"**Grant Scheme:** {rubric.grant_title} ({rubric.funding_agency})  ",
        f"**Verified Papers Retrieved:** {len(papers)} "
        f"(Semantic Scholar: {s2_count}, OpenAlex: {oa_count})  ",
        f"**Full-Text PDF Evidence Cards Analyzed:** {len(ft_cards)}  ",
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


def _format_evidence_cards_for_prompt(cards: Optional[list[dict[str, Any]]]) -> str:
    if not cards:
        return ""
    blocks: list[str] = [
        f"=== DEEP FULL-TEXT EVIDENCE CARDS ({len(cards)} PAPERS — PRIORITIZE FOR METHODOLOGICAL & LIMITATION GAPS) ==="
    ]
    for idx, c in enumerate(cards, start=1):
        lims = "; ".join(str(x) for x in (c.get("author_stated_limitations_and_future_gaps") or []))
        blocks.append(
            f"[FT-{idx}] bibtex_key: {c.get('bibtex_key')} | {c.get('title')} ({c.get('year') or 'n.d.'})\n"
            f"    Theoretical Framework : {c.get('theoretical_framework_used')}\n"
            f"    Sample & Context      : {c.get('sample_and_context')}\n"
            f"    Methods & Instruments : {c.get('methodology_and_instruments')}\n"
            f"    Key Empirical Findings: {c.get('key_empirical_findings')}\n"
            f"    Stated Limitations/Gaps: {lims}"
        )
    return "\n\n".join(blocks) + "\n\n"


def _build_synthesis_prompt(
    rubric: GrantRubric,
    idea: ProjectIdea,
    papers: list[PaperRecord],
    seed_refs: Optional[list[SeedReferenceRecord]] = None,
    fulltext_evidence_cards: Optional[list[dict[str, Any]]] = None,
    theoretical_lens: Optional[str] = None,
    paradigm: Optional[str] = None,
    known_datasets: Optional[str] = None,
    human_feedback: str = "",
) -> str:
    """Format rubric, selected idea, optional seed references, full-text evidence cards, allowed keys, & abstracts."""
    seed_list = list(seed_refs or [])
    allowed_keys = list(
        dict.fromkeys([s.bibtex_key for s in seed_list] + [p.bibtex_key for p in papers])
    )
    criteria_lines = [
        f"- {c.name} ({c.weight or 'unweighted'}): {c.description}"
        for c in rubric.evaluation_criteria
    ]

    paper_blocks: list[str] = []
    for idx, p in enumerate(papers, start=1):
        authors_str = ", ".join(p.authors[:4]) + (" et al." if len(p.authors) > 4 else "")
        paper_blocks.append(
            f"[{idx}] bibtex_key: {p.bibtex_key}\n"
            f"    source_api: {p.source_api} | paper_id: {p.paper_id} | fulltext_status: {p.fulltext_status}\n"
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
    fulltext_block = _format_evidence_cards_for_prompt(fulltext_evidence_cards)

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
        f"{fulltext_block}"
        f"=== RETRIEVED VERIFIED PAPERS ({len(papers)}) ===\n"
        + "\n\n".join(paper_blocks)
    )


def lit_search_and_rank_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
    search_fn: Optional[Callable[[list[str], int], list[PaperRecord]]] = None,
    limit_per_query: int = 10,
    max_oa_downloads: int = 4,
) -> dict[str, Any]:
    """Node 2A (`lit_search_and_rank`):
    1. Generates 3-4 targeted search queries.
    2. Retrieves, deduplicates, & verifies DOIs across Semantic Scholar -> OpenAlex -> Crossref + Scopus + arXiv.
    3. Saves `papers_raw.json`, `source_stats.json`, and `references.bib`.
    4. Ranks top 8-10 most relevant papers into `shortlisted_papers` and runs `try_fetch_oa_pdfs(...)`.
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
    respect_llm_rate_limit(model)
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

    # Step 2: Execute multi-source search
    batch_runner = search_fn or (
        lambda qs, lim: search_literature_batch(qs, limit_per_query=lim)
    )
    papers = batch_runner(queries, limit_per_query)
    if not papers:
        raise RuntimeError(
            f"No valid papers with abstracts were retrieved across queries: {queries}"
        )

    # Step 3: Merge optional seed references + API papers into references.bib
    combined_bib, final_seeds, papers = merge_seed_and_api_bibtex(raw_seed_list, papers)

    # Step 4: Rank top 8-10 highest-relevance papers & best-effort fetch Open-Access PDFs
    shortlisted = rank_and_shortlist_papers(
        papers, idea=selected_idea, rubric=rubric, top_k=10
    )
    shortlisted = try_fetch_oa_pdfs(
        shortlisted, project_dir, max_downloads=max_oa_downloads
    )

    status_by_key = {
        str(item.get("bibtex_key")): (
            item.get("fulltext_status", "abstract_only"),
            item.get("local_pdf_path"),
        )
        for item in shortlisted
        if item.get("bibtex_key")
    }
    updated_papers: list[PaperRecord] = []
    for p in papers:
        if p.bibtex_key in status_by_key:
            ft_st, loc_pdf = status_by_key[p.bibtex_key]
            p = p.model_copy(
                update={"fulltext_status": ft_st, "local_pdf_path": loc_pdf}
            )
        updated_papers.append(p)
    papers = updated_papers

    source_stats = compute_source_stats(papers, seed_refs=final_seeds)
    papers_raw_path = project_dir / "papers_raw.json"
    source_stats_path = project_dir / "source_stats.json"
    references_bib_path = project_dir / "references.bib"
    shortlist_path = project_dir / "shortlisted_papers.json"

    papers_raw_path.write_text(
        json.dumps([p.model_dump() for p in papers], indent=2, ensure_ascii=False),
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
    shortlist_path.write_text(
        json.dumps(shortlisted, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "project_id": project_id,
        "selected_idea": selected_idea,
        "seed_references": [s.model_dump() for s in final_seeds],
        "search_queries": queries,
        "retrieved_papers": papers,
        "shortlisted_papers": shortlisted,
        "fulltext_evidence_cards": [],
        "fulltext_step_completed": False,
        "uploaded_fulltext_pdf_paths": [],
        "papers_raw_path": str(papers_raw_path),
        "references_bib_path": str(references_bib_path),
        "current_stage": "fulltext_upload_hitl",
        "refetch_requested": False,
    }


def _load_papers_from_state_or_disk(state: GraphState, project_dir: Path) -> list[PaperRecord]:
    raw_state_papers = list(state.get("retrieved_papers") or [])
    if raw_state_papers:
        return [
            p if isinstance(p, PaperRecord) else PaperRecord.model_validate(p)
            for p in raw_state_papers
        ]
    raw_file = project_dir / "papers_raw.json"
    if raw_file.exists():
        loaded = json.loads(raw_file.read_text(encoding="utf-8"))
        items = loaded.get("papers", []) if isinstance(loaded, dict) else loaded
        return [PaperRecord.model_validate(item) for item in items]
    return []


def lit_synthesize_and_gap_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
) -> dict[str, Any]:
    """Node 2B (`lit_synthesize_and_gap`):
    1. Matches any user-uploaded full-text PDFs to `shortlisted_papers` (or adds new papers to `references.bib`).
    2. Extracts structured `FullTextEvidenceCard` records from all OA + uploaded PDFs -> `fulltext_evidence.json`.
    3. Synthesizes `lit_review.md` and `research_gap.md` from BOTH deep full-text cards AND broader abstracts.
    """
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    rubric, selected_idea = _resolve_inputs(state, project_dir)
    ctx = resolve_scholarly_context(state)
    human_feedback = (state.get("gap_feedback") or state.get("lit_human_feedback") or "").strip()
    model = llm or get_llm()

    papers = _load_papers_from_state_or_disk(state, project_dir)
    if not papers:
        raise ValueError("Cannot run lit_synthesize_and_gap without retrieved_papers.")

    shortlisted = [dict(x) for x in (state.get("shortlisted_papers") or [])]
    shortlist_path = project_dir / "shortlisted_papers.json"
    if not shortlisted and shortlist_path.exists():
        shortlisted = json.loads(shortlist_path.read_text(encoding="utf-8"))
    if not shortlisted:
        shortlisted = rank_and_shortlist_papers(papers, idea=selected_idea, rubric=rubric, top_k=10)

    raw_seed_list = list(state.get("seed_references") or [])
    if not raw_seed_list and (project_dir / "seed_references.json").exists():
        raw_seed_list = json.loads(
            (project_dir / "seed_references.json").read_text(encoding="utf-8")
        )
    final_seeds = [
        s if isinstance(s, SeedReferenceRecord) else SeedReferenceRecord.model_validate(s)
        for s in raw_seed_list
    ]

    references_bib_path = (
        Path(state["references_bib_path"])
        if state.get("references_bib_path")
        else (project_dir / "references.bib")
    )

    uploaded_pdf_paths = [
        p for p in (state.get("uploaded_fulltext_pdf_paths") or []) if p and str(p).strip()
    ]
    if uploaded_pdf_paths:
        match_res = match_uploaded_pdfs_to_papers(
            uploaded_pdf_paths,
            shortlisted,
            workspace_dir=project_dir,
            references_bib_path=references_bib_path,
            existing_papers=papers,
            llm=model,
        )
        shortlisted = match_res["shortlisted_papers"]
        if match_res["new_papers"]:
            papers.extend(match_res["new_papers"])

        # Sync fulltext_status back onto retrieved_papers & persist updated JSONs
        status_by_key = {
            str(item.get("bibtex_key")): (
                item.get("fulltext_status", "abstract_only"),
                item.get("local_pdf_path"),
            )
            for item in shortlisted
            if item.get("bibtex_key")
        }
        papers = [
            p.model_copy(
                update={
                    "fulltext_status": status_by_key[p.bibtex_key][0],
                    "local_pdf_path": status_by_key[p.bibtex_key][1],
                }
            )
            if p.bibtex_key in status_by_key
            else p
            for p in papers
        ]
        (project_dir / "papers_raw.json").write_text(
            json.dumps([p.model_dump() for p in papers], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        shortlist_path.write_text(
            json.dumps(shortlisted, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # Extract full-text evidence cards for all OA + user-uploaded PDFs
    evidence_cards: list[dict[str, Any]] = []
    seen_card_keys: set[str] = set()
    for item in shortlisted:
        bkey = str(item.get("bibtex_key") or "").strip()
        ft_status = item.get("fulltext_status")
        loc_path_str = item.get("local_pdf_path")
        if (
            not bkey
            or bkey in seen_card_keys
            or ft_status not in {"oa_fetched", "user_uploaded"}
            or not loc_path_str
        ):
            continue
        loc_path = Path(loc_path_str)
        if not loc_path.exists() or not loc_path.is_file():
            continue
        try:
            card_dict = extract_evidence_card(loc_path, item, llm=model)
            evidence_cards.append(card_dict)
            seen_card_keys.add(bkey)
        except Exception:
            continue

    fulltext_evidence_path = project_dir / "fulltext_evidence.json"
    fulltext_evidence_path.write_text(
        json.dumps(evidence_cards, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Build verified citation key map across seed references + retrieved (+ newly uploaded) papers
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

    queries = list(state.get("search_queries") or [])
    source_stats = compute_source_stats(papers, seed_refs=final_seeds)

    respect_llm_rate_limit(model)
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
                    fulltext_evidence_cards=evidence_cards,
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
        fulltext_evidence_cards=evidence_cards,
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
        "shortlisted_papers": shortlisted,
        "fulltext_evidence_cards": evidence_cards,
        "fulltext_evidence_path": str(fulltext_evidence_path),
        "fulltext_step_completed": True,
        "literature_synthesis": synthesis,
        "lit_review_md": lit_review_md,
        "research_gap_md": research_gap_md,
        "papers_raw_path": str(project_dir / "papers_raw.json"),
        "references_bib_path": str(references_bib_path),
        "lit_review_path": str(lit_review_path),
        "research_gap_path": str(research_gap_path),
        "current_stage": "literature_review_hitl",
        "lit_approval_status": "pending",
        "gap_approved": False,
        "refetch_requested": False,
    }


def lit_reviewer_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
    search_fn: Optional[Callable[[list[str], int], list[PaperRecord]]] = None,
    limit_per_query: int = 10,
) -> dict[str, Any]:
    """Backward-compatible single-call Agent 2 runner executing Node 2A + Node 2B sequentially."""
    step_a = lit_search_and_rank_node(
        state,
        llm=llm,
        search_fn=search_fn,
        limit_per_query=limit_per_query,
    )
    merged_state: GraphState = {**state, **step_a}  # type: ignore[misc]
    step_b = lit_synthesize_and_gap_node(merged_state, llm=llm)
    return {**step_a, **step_b}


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

    ft_cards = list(state.get("fulltext_evidence_cards") or [])
    if not ft_cards and (project_dir / "fulltext_evidence.json").exists():
        try:
            ft_cards = json.loads(
                (project_dir / "fulltext_evidence.json").read_text(encoding="utf-8")
            )
        except Exception:
            ft_cards = []

    model = llm or get_llm()
    respect_llm_rate_limit(model)
    refiner = model.with_structured_output(GapRefinementOutput)

    prompt = (
        _build_synthesis_prompt(
            rubric=rubric,
            idea=selected_idea,
            papers=papers,
            fulltext_evidence_cards=ft_cards,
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
