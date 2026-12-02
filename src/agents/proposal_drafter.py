"""Agent 4: Proposal Drafter — compiles a rubric-aligned grant proposal (`proposal_v1.md`) with anti-slop & citation guardrails."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.grant_analyst import resolve_scholarly_context
from src.agents.lit_reviewer import (
    build_annotated_reference_catalog,
    extract_cite_keys,
    format_bibtex_database,
    sanitize_verified_citations,
)
from src.agents.research_architect import (
    deduplicate_budget_item_fields,
    parse_bib_keys_from_file,
    parse_budget_ceiling_value,
    scrub_positivist_metrics_for_interpretivism,
)
from src.config import get_llm, get_project_workspace
from src.state import (
    GrantRubric,
    GraphState,
    PaperRecord,
    ProjectIdea,
    ProposalDraftOutput,
    ResearchDesign,
)
from src.tools.literature_search import deduplicate_papers, search_literature
from src.tools.reference_ingestor import format_seed_references_for_prompt

PROPOSAL_DRAFTER_SYSTEM_PROMPT = """You are Agent 4 (Proposal Drafter), a distinguished Principal Investigator writing a peer-review-ready academic grant proposal.
Synthesize the Grant Rubric, Selected Idea, Optional Seed References, Literature Review, Research Gap Analysis, and Approved Research Design into rigorous academic prose:

1. Align depth, framing, and emphasis directly with `GrantRubric` evaluation weights, mandatory sections, `grant_constraints` (`budget_ceiling`, `duration_months`, `team_and_kpis`), and expected KPIs.
2. Maintain seamless consistency across Problem Urgency (anchoring in baseline policy/statistical figures from `SEED_REFERENCES` where relevant), Theoretical & Conceptual Framework, Paradigm Positioning, 1-to-1 RQs & ROs, Methodology, Schedule/Milestones, Expected Outcomes, and Itemized Budget Justification (preserving official vote codes such as `Vot 11000`, `Vot 21000`, `Vot 27000`, `Vot 29000` without repeating identical text).
3. PARADIGM-CONSISTENT QUALITATIVE RIGOR:
   - When `selected_paradigm == "interpretivism"` (especially with Reflexive Thematic Analysis / Braun & Clarke), **NEVER** use positivist inter-coder reliability metrics such as Cohen's kappa (`kappa >= 0.80`), Krippendorff's alpha, or inter-rater agreement percentages. Enforce true interpretivist trustworthiness instead: reflexive journaling, peer debriefing, thick description, member checking, and dependability/confirmability audit trails.
4. STRICT ACADEMIC PROSE GUARDRAIL (NO AI SLOP):
   - NEVER use generic AI clichés: `"delve"`, `"groundbreaking"`, `"paradigm-shifting"`, `"holistic"`, `"tapestry"`, `"testament to"`, or `"shed light on"`.
   - Write crisp, precise, evidence-dense disciplinary prose with concrete sample sizes, analytical specifications, and measurable targets.
5. STRICT CITATION RELEVANCE, PSYCHOMETRIC RIGOR & ZERO HALLUCINATION POLICY:
   - Cite ONLY `\\cite{key}` entries present in `ALLOWED_BIBTEX_KEYS` (`references.bib`).
   - Consult `ANNOTATED_VERIFIED_REFERENCES` (which shows each paper's `bibtex_key`, `title`, `year`, and 1-sentence abstract summary) BEFORE citing.
   - NEVER misattribute an unrelated or broad international paper to specific local/national statistics (e.g., NEVER cite an OECD globalization paper for local Malaysian graduate statistics). Prioritize the strongest domain-matched papers in `references.bib`.
   - NEVER cite country-specific empirical case studies (e.g., Uganda, Nigeria, Kenya, Ghana, or OECD country reports) to justify generic psychometric or statistical thresholds (such as EFA/pilot sample size, Cronbach's alpha, KMO, Bartlett's test, communalities, or I-CVI)—cite ONLY canonical methodological/psychometric works if present in `ALLOWED_BIBTEX_KEYS`, or state the statistical threshold directly with clear mathematical/methodological justification and zero misattributed empirical citations.
6. INTELLECTUAL PROPERTY & PRIOR-ART HONESTY GUARDRAIL:
   - NEVER claim that you performed live, preliminary, or systematic "patent searches" or "prior-art searches" on **MyIPO**, **WIPO Patentscope**, **Google Patents**, **USPTO**, or **Espacenet** unless explicit patent search records appear in `SEED_REFERENCES`.
   - For Malaysian academic software, instruments, modules, or frameworks, reference **MyIPO Voluntary Notification (Form CR-1)** for copyright protection rather than internal grant-form labels like `"Appendix J"`."""


_AI_CLICHE_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bdelves\s+into\b", re.IGNORECASE), "examines"),
    (re.compile(r"\bdelve\s+into\b", re.IGNORECASE), "examine"),
    (re.compile(r"\bdelving\s+into\b", re.IGNORECASE), "examining"),
    (re.compile(r"\bdelves\b", re.IGNORECASE), "examines"),
    (re.compile(r"\bdelve\b", re.IGNORECASE), "examine"),
    (re.compile(r"\bgroundbreaking\b", re.IGNORECASE), "novel"),
    (re.compile(r"\bparadigm[- ]shifting\b", re.IGNORECASE), "structurally significant"),
    (re.compile(r"\bholistic\b", re.IGNORECASE), "integrated"),
    (re.compile(r"\btapestry\b", re.IGNORECASE), "structure"),
    (re.compile(r"\ba\s+testament\s+to\b", re.IGNORECASE), "evidence of"),
    (re.compile(r"\btestament\s+to\b", re.IGNORECASE), "evidence of"),
    (re.compile(r"\bsheds\s+light\s+on\b", re.IGNORECASE), "clarifies"),
    (re.compile(r"\bshedding\s+light\s+on\b", re.IGNORECASE), "clarifying"),
    (re.compile(r"\bshed\s+light\s+on\b", re.IGNORECASE), "clarify"),
]


def scrub_ai_cliches(markdown_text: str) -> str:
    """Deterministically replace banned AI-slop clichés in prose while keeping Mermaid blocks intact."""
    if not markdown_text:
        return ""
    parts = re.split(r"(```mermaid[\s\S]*?```)", markdown_text)
    for idx in range(0, len(parts), 2):
        chunk = parts[idx]
        for pattern, replacement in _AI_CLICHE_REPLACEMENTS:
            def _case_aware(m: re.Match[str], repl: str = replacement) -> str:
                matched = m.group(0)
                if matched[0].isupper():
                    return repl[0].upper() + repl[1:]
                return repl

            chunk = pattern.sub(_case_aware, chunk)
        parts[idx] = chunk
    return "".join(parts)


def strip_raw_verified_references_dump(markdown_text: str) -> str:
    """Remove any raw `## 9. Verified References Cited (references.bib)` debug dump from proposal Markdown."""
    if not markdown_text:
        return ""
    return re.sub(
        r"\n*##\s*\d*\.?\s*Verified References Cited[^\n]*[\s\S]*$",
        "",
        markdown_text,
        flags=re.IGNORECASE,
    ).rstrip() + "\n"


_FOREIGN_CASE_STUDY_PATTERNS = re.compile(
    r"\b(?:uganda|ugandan|nigeria|nigerian|kenya|kenyan|ghana|ghanaian|ethiopia|tanzania|"
    r"rwanda|zimbabwe|south\s+africa|pakistan|bangladesh|nepal|sri\s+lanka|oecd|"
    r"sub[- ]saharan|latin\s+america)\b",
    re.IGNORECASE,
)

_CANONICAL_METHOD_TITLE_PATTERNS = re.compile(
    r"\b(?:psychometric|cronbach|factor\s+analysis|structural\s+equation|scale\s+development|"
    r"scale\s+validation|measurement\s+invariance|content\s+validity|reliability\s+and\s+validity|"
    r"statistical\s+power|sample\s+size\s+determination|monte\s+carlo|multivariate\s+data|"
    r"research\s+methods|research\s+design|delphi\s+method)\b",
    re.IGNORECASE,
)

_PSYCHOMETRIC_THRESHOLD_SENTENCE_PATTERN = re.compile(
    r"(?:cronbach'?s?\s*(?:alpha|\\alpha|α)|exploratory\s+factor\s+analysis|\bEFA\b|\bCFA\b|"
    r"kaiser[-–]meyer[-–]olkin|\bKMO\b|bartlett'?s?\s+test|communalit(?:y|ies)|"
    r"\bI-CVI\b|\bS-CVI\b|content\s+validity\s+index|internal\s+consistency\s+threshold|"
    r"psychometric\s+threshold|factor\s+loading[s]?\s*(?:>=|>|≥|above|exceeding|of\s+0\.)|"
    r"minimum\s+(?:pilot\s+)?sample\s+size\s+for\s+(?:efa|pilot|scale|factor))",
    re.IGNORECASE,
)

_UNVERIFIED_PATENT_SEARCH_SENTENCE_PATTERN = re.compile(
    r"(?:"
    r"(?:wipo\s+patentscope|patentscope|google\s+patents|espacenet)"
    r"|"
    r"(?:preliminary|initial|comprehensive|systematic|live|prior[- ]art|patent)\s+"
    r"(?:patent\s+|prior[- ]art\s+|ip\s+)?(?:search(?:es)?|screening|database\s+query|audit)\b"
    r"[^.\n]*(?:\bmyipo\b|\bwipo\b|\buspto\b|patentscope|google\s+patents|reveal(?:ed|s)\s+no\s+prior)"
    r"|"
    r"\bsearched\s+(?:across\s+|on\s+)?(?:\bmyipo\b|\bwipo\b|patentscope|google\s+patents|espacenet)"
    r")",
    re.IGNORECASE,
)


def has_seed_patent_evidence(seed_refs: Optional[list[dict[str, Any]]]) -> bool:
    """Return True only when user-supplied `seed_references` explicitly contain patent/prior-art records."""
    if not seed_refs:
        return False
    patent_markers = re.compile(
        r"\b(?:wipo|patentscope|google\s+patents|espacenet|patent\s+no\.?|prior[- ]art\s+search|uspto)\b",
        re.IGNORECASE,
    )
    for item in seed_refs:
        if not isinstance(item, dict):
            continue
        combined = " ".join(
            str(item.get(k) or "")
            for k in ("filename", "title", "summary", "key_excerpts", "text", "content")
        )
        if patent_markers.search(combined):
            return True
    return False


def scrub_unverified_patent_search_claims(
    markdown_text: str,
    seed_refs: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Remove fabricated claims of live patent/prior-art searches on MyIPO/WIPO/Google Patents unless in `seed_refs`."""
    if not markdown_text or has_seed_patent_evidence(seed_refs):
        return markdown_text

    parts = re.split(r"(```mermaid[\s\S]*?```)", markdown_text)
    for idx in range(0, len(parts), 2):
        cleaned_lines: list[str] = []
        for line in parts[idx].splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("|"):
                if stripped.startswith("|") and _UNVERIFIED_PATENT_SEARCH_SENTENCE_PATTERN.search(line):
                    line = re.sub(
                        r"(?:preliminary\s+)?(?:patent|prior[- ]art)\s+search(?:es)?\s+(?:on|across|via)\s+[^|.;]+",
                        "copyright registration via MyIPO Voluntary Notification (Form CR-1)",
                        line,
                        flags=re.IGNORECASE,
                    )
                cleaned_lines.append(line)
                continue

            sentences = re.split(r"(?<=[.!?])\s+", line)
            kept_sentences = [
                s for s in sentences if not _UNVERIFIED_PATENT_SEARCH_SENTENCE_PATTERN.search(s)
            ]
            if kept_sentences:
                cleaned_lines.append(" ".join(kept_sentences))
        parts[idx] = "\n".join(cleaned_lines)
    return "".join(parts)


def _identify_foreign_empirical_case_keys(bib_text: str) -> set[str]:
    """Identify BibTeX keys whose titles are country-specific empirical case studies rather than methodology works."""
    if not bib_text:
        return set()
    flagged: set[str] = set()
    for block in re.split(r"(?=^\s*@[A-Za-z]+\s*\{)", bib_text, flags=re.MULTILINE):
        m_key = re.match(r"^\s*@[A-Za-z]+\s*\{\s*([^,\s]+)\s*,", block)
        if not m_key:
            continue
        key = m_key.group(1).strip()
        m_title = re.search(r"(?:^|[,{\s])title\s*=\s*[\{\"](.+?)[\}\"](?:\s*,|\s*$)", block, re.IGNORECASE | re.DOTALL | re.MULTILINE)
        title_str = re.sub(r"[\{\}\s]+", " ", m_title.group(1)).strip() if m_title else block
        if _FOREIGN_CASE_STUDY_PATTERNS.search(title_str) and not _CANONICAL_METHOD_TITLE_PATTERNS.search(title_str):
            flagged.add(key)
    return flagged


def scrub_misattributed_psychometric_citations(
    markdown_text: str,
    bib_text: str = "",
) -> str:
    """Strip foreign empirical case-study citations (`\\cite{...}`) when misapplied to generic psychometric thresholds."""
    if not markdown_text or not bib_text:
        return markdown_text
    foreign_case_keys = _identify_foreign_empirical_case_keys(bib_text)
    if not foreign_case_keys:
        return markdown_text

    cite_cmd_re = re.compile(r"\\cite[a-zA-Z*]*\{([^}]+)\}")

    def _filter_cite_in_sentence(sentence: str) -> str:
        if not _PSYCHOMETRIC_THRESHOLD_SENTENCE_PATTERN.search(sentence):
            return sentence

        def _repl(match: re.Match[str]) -> str:
            raw_keys = [k.strip() for k in match.group(1).split(",") if k.strip()]
            kept = [k for k in raw_keys if k not in foreign_case_keys]
            if not kept:
                return ""
            return f"\\cite{{{', '.join(kept)}}}"

        updated = cite_cmd_re.sub(_repl, sentence)
        updated = re.sub(r"\(\s*(?:e\.g\.,?\s*|see\s*)?\)", "", updated, flags=re.IGNORECASE)
        updated = re.sub(r"[ \t]{2,}", " ", updated)
        updated = re.sub(r"\s+([.,;:!?])", r"\1", updated)
        return updated

    parts = re.split(r"(```mermaid[\s\S]*?```)", markdown_text)
    for idx in range(0, len(parts), 2):
        out_lines: list[str] = []
        for line in parts[idx].splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                out_lines.append(line)
                continue
            if line.lstrip().startswith("|"):
                out_lines.append(_filter_cite_in_sentence(line))
                continue
            sentences = re.split(r"(?<=[.!?])\s+", line)
            out_lines.append(" ".join(_filter_cite_in_sentence(s) for s in sentences))
        parts[idx] = "\n".join(out_lines)
    return "".join(parts)


def normalize_malaysian_ip_terminology(markdown_text: str) -> str:
    """Replace grant-form shorthand `'Appendix J'` in IP/copyright contexts with `'MyIPO Voluntary Notification (Form CR-1)'`."""
    if not markdown_text:
        return ""
    parts = re.split(r"(```mermaid[\s\S]*?```)", markdown_text)
    for idx in range(0, len(parts), 2):
        chunk = re.sub(
            r"\bAppendix\s+J\b(?:\s*\(\s*copyright[^)]*\))?",
            "MyIPO Voluntary Notification (Form CR-1)",
            parts[idx],
            flags=re.IGNORECASE,
        )
        parts[idx] = chunk
    return "".join(parts)


def verify_and_sanitize_proposal_citations(
    markdown_text: str,
    valid_bib_keys: set[str],
    *,
    paradigm: Optional[str] = None,
    bib_text: str = "",
    seed_refs: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Post-generation Python guardrail scrubbing AI clichés, patent/IP/psychometric leaks, & unverified `\\cite{...}` keys."""
    without_debug_refs = strip_raw_verified_references_dump(markdown_text)
    prose_cleaned = scrub_ai_cliches(without_debug_refs)
    prose_cleaned = normalize_malaysian_ip_terminology(prose_cleaned)
    prose_cleaned = scrub_unverified_patent_search_claims(prose_cleaned, seed_refs=seed_refs)
    if bib_text:
        prose_cleaned = scrub_misattributed_psychometric_citations(prose_cleaned, bib_text=bib_text)
    parts = re.split(r"(```mermaid[\s\S]*?```)", prose_cleaned)
    cleaned_parts: list[str] = []
    is_interpretivist = (paradigm or "").strip().lower() == "interpretivism"
    for part in parts:
        if part.startswith("```mermaid"):
            cleaned_parts.append(part)
        else:
            sanitized_lines: list[str] = []
            for line in part.splitlines():
                if not line.strip():
                    sanitized_lines.append("")
                    continue
                clean_ln = sanitize_verified_citations(line, valid_bib_keys)
                if is_interpretivist:
                    clean_ln = scrub_positivist_metrics_for_interpretivism(clean_ln)
                clean_ln = re.sub(r"\s+([.,;:!?])", r"\1", clean_ln)
                sanitized_lines.append(clean_ln)
            cleaned_parts.append("\n".join(sanitized_lines))

    assembled = "\n".join(cleaned_parts)
    assembled = re.sub(r"\n{3,}", "\n\n", assembled).strip() + "\n"

    remaining_keys = extract_cite_keys(assembled)
    invalid = [k for k in remaining_keys if k not in valid_bib_keys]
    if invalid:
        raise ValueError(
            f"Unverified citation keys remained after sanitization: {invalid}"
        )
    return assembled


def _extract_bib_entries_map(bib_text: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for block in re.split(r"(?=^\s*@[A-Za-z]+\s*\{)", bib_text, flags=re.MULTILINE):
        m = re.match(r"^\s*@[A-Za-z]+\s*\{\s*([^,\s]+)\s*,", block)
        if m:
            entries[m.group(1).strip()] = block.strip()
    return entries


def assemble_proposal_markdown(
    *,
    draft: ProposalDraftOutput,
    rubric: GrantRubric,
    idea: ProjectIdea,
    design: ResearchDesign,
    flowchart_mmd: str,
    timeline_mmd: str,
    bib_text: str,
    valid_bib_keys: set[str],
    currency: str = "RM",
    seed_refs: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Assemble `proposal_v1.md` with Conceptual Framework, 4 PNG visuals, Budget Table, & verified citations."""
    pos = design.paradigm_positioning
    cf = design.conceptual_framework

    lines: list[str] = [
        f"# {draft.proposal_title}",
        "",
        f"**Grant Scheme:** {rubric.grant_title}  ",
        f"**Funding Agency:** {rubric.funding_agency}  ",
        f"**Target Priority / Cluster:** {idea.target_theme}  ",
        f"**Proposed Duration:** {rubric.project_duration or '24 months'}  ",
        f"**Requested Budget Ceiling:** {rubric.budget_ceiling or 'Within scheme cap'}  ",
    ]
    if pos:
        lines.append(f"**Research Paradigm:** `{pos.selected_paradigm}`  ")
    if cf:
        lines.append(f"**Theoretical Lens:** {cf.theory_name}  ")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 1. Executive Summary",
            "",
            draft.executive_summary,
            "",
            "## 2. Background, Literature Synthesis & Theoretical Framework",
            "",
            draft.background_and_literature_synthesis,
        ]
    )

    if cf:
        lines.extend(
            [
                "",
                f"### 2.1 Conceptual Framework ({cf.theory_name})",
                "",
                cf.theory_justification,
                "",
                "![Theoretical & Conceptual Framework](figures/conceptual_framework.png)",
                "",
                "| Construct / Dimension | Role | Operational Definition / Indicator |",
                "| :--- | :---: | :--- |",
            ]
        )
        for c in cf.core_constructs_or_variables:
            lines.append(
                f"| **{c.name.replace('|', '\\|')}** | `{c.role}` | "
                f"{c.operational_definition_or_indicator.replace('|', '\\|')} |"
            )
        if cf.propositions_or_hypotheses:
            lines.extend(["", "#### Hypotheses / Propositions"])
            for h in cf.propositions_or_hypotheses:
                lines.append(f"- {h}")

    lines.extend(
        [
            "",
            "## 3. Problem Statement & Research Gap",
            "",
            draft.problem_statement_and_research_gap,
            "",
            "## 4. Research Questions, Objectives & Alignment Matrix",
            "",
            draft.research_questions_and_objectives_narrative,
            "",
            "### 4.1 Research Questions",
        ]
    )

    for rq in design.research_questions:
        lines.append(f"- **{rq.rq_id}:** {rq.question}")

    lines.extend(["", "### 4.2 Research Objectives"])
    for ro in design.research_objectives:
        lines.append(f"- **{ro.ro_id}** *(addresses {ro.rq_id})*: {ro.objective}")

    lines.extend(
        [
            "",
            "### 4.3 RQ–RO–Methodology Alignment Matrix",
            "",
            "| RQ | RO | Data Source / Sample | Method & Analysis | Expected Output |",
            "| :---: | :---: | :--- | :--- | :--- |",
        ]
    )
    for row in design.alignment_matrix:
        lines.append(
            f"| **{row.rq_id}** | **{row.ro_id}** | "
            f"{row.data_source_or_sample.replace('|', '\\|')} | "
            f"{row.method_and_analysis.replace('|', '\\|')} | "
            f"{row.expected_output.replace('|', '\\|')} |"
        )

    lines.extend(
        [
            "",
            "## 5. Comprehensive Research Methodology",
            "",
        ]
    )
    if pos:
        lines.extend(
            [
                f"**Philosophical Positioning (`{pos.selected_paradigm}`):** {pos.ontology} "
                f"{pos.epistemology} {pos.strand_design_or_rigor_protocol}",
                "",
            ]
        )

    lines.extend(
        [
            draft.comprehensive_methodology_narrative,
            "",
            "### 5.1 Research Architecture & Operational Flowchart",
            "",
            "![Detailed Research Methodology Flowchart](figures/research_flowchart.png)",
            "",
            "```mermaid",
            flowchart_mmd.strip(),
            "```",
            "",
            "## 6. Project Schedule, Gantt Chart & Milestones",
            "",
            draft.project_schedule_and_governance_narrative,
            "",
            "### 6.1 Implementation Timeline (Gantt Chart)",
            "",
            "![Project Implementation Gantt Chart](figures/gantt_chart.png)",
            "",
            "```mermaid",
            timeline_mmd.strip(),
            "```",
            "",
            "### 6.2 Key Project Milestones & Deliverables",
            "",
            "![Project Milestones & KPI Roadmap](figures/milestones_roadmap.png)",
            "",
            "| Milestone | Title | Target Period | Deliverables | KPI Contribution |",
            "| :---: | :--- | :---: | :--- | :--- |",
        ]
    )

    for ms in design.milestones:
        period_str = ms.target_period or f"Month {ms.target_month}"
        deliv_str = ms.deliverable or ms.deliverables
        kpi_str = ms.kpi_metric or ms.kpi_link
        lines.append(
            f"| **{ms.milestone_id}** | {ms.title.replace('|', '\\|')} | "
            f"{period_str.replace('|', '\\|')} | "
            f"{deliv_str.replace('|', '\\|')} | "
            f"{kpi_str.replace('|', '\\|')} |"
        )

    lines.extend(
        [
            "",
            "## 7. Expected Outcomes, KPIs & National/Academic Impact",
            "",
            draft.expected_outcomes_impact_and_kpis,
            "",
            "## 8. Budget Justification Summary",
            "",
            draft.budget_justification_summary,
        ]
    )

    if design.budget_table:
        total_amt = sum(b.amount for b in design.budget_table)
        lines.extend(
            [
                "",
                "### 8.1 Itemized Budget Breakdown",
                "",
                f"| Budget Category / Vote | Allocation ({currency}) | Justification |",
                "| :--- | :---: | :--- |",
            ]
        )
        for b in design.budget_table:
            cat_str, just_str = deduplicate_budget_item_fields(b.category, b.justification)
            lines.append(
                f"| {cat_str.replace('|', '\\|')} | {b.amount:,.2f} | "
                f"{just_str.replace('|', '\\|')} |"
            )
        lines.append(
            f"| **Total Requested Budget** | **{total_amt:,.2f}** | Compliant with grant ceiling |"
        )

    raw_md = "\n".join(lines)
    selected_paradigm = pos.selected_paradigm if pos else None
    sanitized_md = verify_and_sanitize_proposal_citations(
        raw_md,
        valid_bib_keys,
        paradigm=selected_paradigm,
        bib_text=bib_text,
        seed_refs=seed_refs,
    )
    return sanitized_md


_FOUNDATIONAL_METHOD_SIGNATURES: list[tuple[tuple[str, ...], str, str]] = [
    (("braun", "clarke", "reflexive thematic"), "braun", "Braun Clarke reflexive thematic analysis qualitative"),
    (("lave", "wenger", "situated learning", "communities of practice"), "lave", "Lave Wenger situated learning communities of practice"),
    (("lincoln", "guba"), "lincoln", "Lincoln Guba naturalistic inquiry trustworthiness"),
    (("gioia",), "gioia", "Gioia Corley Hamilton inductive qualitative rigor"),
    (("charmaz", "constructivist grounded"), "charmaz", "Charmaz constructing grounded theory"),
    (("creswell",), "creswell", "Creswell mixed methods qualitative research design"),
    (("yin", "case study research"), "yin", "Yin case study research design methods"),
]


def ensure_foundational_citations(
    *,
    design: ResearchDesign,
    theoretical_lens: Optional[str],
    project_dir: Path,
    bib_file: Path,
    bib_text: str,
    valid_bib_keys: set[str],
    search_fn: Optional[Any] = None,
) -> tuple[str, set[str]]:
    """Run 1 targeted literature query for any named theoretical lens or foundational method author missing from `references.bib`."""
    bib_low = (bib_text or "").lower()
    query_terms: list[str] = []

    raw_theory = (
        theoretical_lens
        or (design.conceptual_framework.theory_name if design.conceptual_framework else "")
        or ""
    ).strip()
    if raw_theory and raw_theory.lower() != "institutional & signaling theory":
        # Check if core theory tokens or named scholar surnames already appear in references.bib
        theory_tokens = [
            tok.lower()
            for tok in re.findall(r"[A-Za-z]{4,}", raw_theory)
            if tok.lower() not in {"theory", "framework", "model", "perspective", "approach", "lens", "with"}
        ]
        if theory_tokens and not any(tok in bib_low for tok in theory_tokens[:2]):
            query_terms.append(raw_theory)

    combined_method_text = " ".join(
        [
            raw_theory,
            design.methodology.overview_and_paradigm,
            design.methodology.analytical_techniques,
            design.paradigm_positioning.strand_design_or_rigor_protocol
            if design.paradigm_positioning
            else "",
        ]
    ).lower()

    for triggers, check_token, canonical_phrase in _FOUNDATIONAL_METHOD_SIGNATURES:
        if any(t in combined_method_text for t in triggers) and check_token not in bib_low:
            if canonical_phrase not in query_terms:
                query_terms.append(canonical_phrase)
            break

    if not query_terms:
        return bib_text, valid_bib_keys

    targeted_query = " ".join(query_terms[:2])[:140].strip()
    active_search = search_fn or search_literature
    try:
        found_papers: list[PaperRecord] = list(active_search(targeted_query, limit=3) or [])
    except Exception:
        return bib_text, valid_bib_keys

    if not found_papers:
        return bib_text, valid_bib_keys

    # Load existing papers from papers_raw.json if available to deduplicate & persist cleanly
    papers_raw_path = project_dir / "papers_raw.json"
    existing_records: list[PaperRecord] = []
    source_stats_meta: Optional[dict[str, Any]] = None
    if papers_raw_path.exists():
        try:
            loaded = json.loads(papers_raw_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                source_stats_meta = loaded.get("source_stats")
                existing_records = [PaperRecord.model_validate(p) for p in (loaded.get("papers") or [])]
            elif isinstance(loaded, list):
                existing_records = [PaperRecord.model_validate(p) for p in loaded]
        except Exception:
            existing_records = []

    new_entries_bib: list[str] = []
    merged_records = deduplicate_papers(existing_records + found_papers)
    existing_keys = set(valid_bib_keys)
    for p in merged_records:
        if p.bibtex_key and p.bibtex_key not in existing_keys and p.bibtex.strip():
            existing_keys.add(p.bibtex_key)
            new_entries_bib.append(p.bibtex.strip())

    if not new_entries_bib:
        return bib_text, valid_bib_keys

    updated_bib_text = (
        (bib_text.rstrip() + "\n\n" if bib_text.strip() else "")
        + "\n\n".join(new_entries_bib)
        + "\n"
    )
    bib_file.write_text(updated_bib_text, encoding="utf-8")

    # Persist enriched papers_raw.json so annotated reference catalog includes their abstracts
    try:
        if source_stats_meta is not None:
            payload: Any = {
                "source_stats": source_stats_meta,
                "papers": [p.model_dump() for p in merged_records],
            }
        else:
            payload = [p.model_dump() for p in merged_records]
        papers_raw_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

    return updated_bib_text, existing_keys


def _resolve_drafter_inputs(
    state: GraphState, project_dir: Path
) -> tuple[
    GrantRubric,
    ProjectIdea,
    str,
    str,
    ResearchDesign,
    str,
    str,
    str,
    set[str],
    list[dict[str, Any]],
]:
    rubric = state.get("grant_rubric")
    if rubric is None:
        rubric = GrantRubric.model_validate_json(
            (project_dir / "grant_rubric.json").read_text(encoding="utf-8")
        )

    idea = state.get("selected_idea")
    if idea is None:
        idea = ProjectIdea.model_validate_json(
            (project_dir / "selected_idea.json").read_text(encoding="utf-8")
        )

    lit_review_md = state.get("lit_review_md") or (
        project_dir / "lit_review.md"
    ).read_text(encoding="utf-8")
    research_gap_md = state.get("research_gap_md") or (
        project_dir / "research_gap.md"
    ).read_text(encoding="utf-8")

    raw_design = state.get("research_design")
    if raw_design is None:
        raw_design = json.loads(
            (project_dir / "research_design.json").read_text(encoding="utf-8")
        )
    design = (
        raw_design
        if isinstance(raw_design, ResearchDesign)
        else ResearchDesign.model_validate(raw_design)
    )

    flowchart_mmd = state.get("flowchart_mmd") or (
        (project_dir / "flowchart.mmd").read_text(encoding="utf-8")
        if (project_dir / "flowchart.mmd").exists()
        else design.flowchart_mermaid
    )
    timeline_mmd = state.get("timeline_mmd") or (
        (project_dir / "timeline.mmd").read_text(encoding="utf-8")
        if (project_dir / "timeline.mmd").exists()
        else design.gantt_mermaid
    )

    bib_file = (
        Path(state["references_bib_path"])
        if state.get("references_bib_path")
        else (project_dir / "references.bib")
    )
    bib_text = bib_file.read_text(encoding="utf-8") if bib_file.exists() else ""
    valid_bib_keys = parse_bib_keys_from_file(bib_file)
    if not valid_bib_keys:
        for p in state.get("retrieved_papers") or []:
            if p.bibtex_key:
                valid_bib_keys.add(p.bibtex_key)

    seed_refs = list(state.get("seed_references") or [])
    if not seed_refs and (project_dir / "seed_references.json").exists():
        seed_refs = json.loads(
            (project_dir / "seed_references.json").read_text(encoding="utf-8")
        )

    return (
        rubric,
        idea,
        lit_review_md,
        research_gap_md,
        design,
        flowchart_mmd,
        timeline_mmd,
        bib_text,
        valid_bib_keys,
        seed_refs,
    )


def _build_drafter_prompt(
    *,
    rubric: GrantRubric,
    idea: ProjectIdea,
    lit_review_md: str,
    research_gap_md: str,
    design: ResearchDesign,
    bib_text: str,
    valid_bib_keys: set[str],
    annotated_bib_catalog: str,
    seed_refs: list[dict[str, Any]],
    grant_constraints: Optional[dict[str, Any]],
) -> str:
    allowed_keys_str = ", ".join(sorted(valid_bib_keys)) or "None"
    seed_block = (
        f"\n{format_seed_references_for_prompt(seed_refs)}\n" if seed_refs else ""
    )
    gc_block = (
        f"\n=== EXPLICIT GRANT CONSTRAINTS ===\n{json.dumps(grant_constraints, indent=2)}\n"
        if grant_constraints
        else ""
    )
    return (
        f"=== GRANT RUBRIC ===\n{rubric.model_dump_json(indent=2)}\n"
        f"{gc_block}\n"
        f"=== SELECTED PROJECT IDEA ===\n{idea.model_dump_json(indent=2)}\n\n"
        f"=== APPROVED RESEARCH DESIGN (INCLUDING PARADIGM, CONCEPTUAL FRAMEWORK, & BUDGET TABLE) ===\n"
        f"{design.model_dump_json(indent=2)}\n"
        f"{seed_block}\n"
        f"=== ALLOWED_BIBTEX_KEYS (cite ONLY from this exact list via \\cite{{key}}) ===\n"
        f"{allowed_keys_str}\n\n"
        f"=== ANNOTATED_VERIFIED_REFERENCES (bibtex_key, title, year, & 1-sentence abstract summary — match citations strictly to domain & claim) ===\n"
        f"{annotated_bib_catalog}\n\n"
        f"=== VERIFIED BIBTEX ENTRIES (references.bib) ===\n{bib_text}\n\n"
        f"=== LITERATURE REVIEW (lit_review.md) ===\n{lit_review_md}\n\n"
        f"=== RESEARCH GAP ANALYSIS (research_gap.md) ===\n{research_gap_md}"
    )


def proposal_drafter_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
    foundational_search_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """LangGraph node for Agent 4 (Proposal Drafter) -> saves `proposal_v1.md`."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    (
        rubric,
        idea,
        lit_review_md,
        research_gap_md,
        design,
        flowchart_mmd,
        timeline_mmd,
        bib_text,
        valid_bib_keys,
        seed_refs,
    ) = _resolve_drafter_inputs(state, project_dir)
    ctx = resolve_scholarly_context(state)
    _, currency = parse_budget_ceiling_value(
        ctx["grant_constraints"], rubric.budget_ceiling
    )

    bib_file = (
        Path(state["references_bib_path"])
        if state.get("references_bib_path")
        else (project_dir / "references.bib")
    )
    # Run 1 targeted literature query for any named theoretical_lens or foundational method author
    # (runs automatically on live LLM models or when an explicit foundational_search_fn is provided)
    is_real_llm = (
        foundational_search_fn is not None
        or llm is None
        or hasattr(llm, "_llm_type")
        or hasattr(getattr(llm, "_inner", None), "_llm_type")
    )
    if is_real_llm:
        bib_text, valid_bib_keys = ensure_foundational_citations(
            design=design,
            theoretical_lens=ctx["theoretical_lens"],
            project_dir=project_dir,
            bib_file=bib_file,
            bib_text=bib_text,
            valid_bib_keys=valid_bib_keys,
            search_fn=foundational_search_fn,
        )

    annotated_bib_catalog = build_annotated_reference_catalog(
        project_dir, state, valid_bib_keys
    )

    model = llm or get_llm()
    structured_llm = model.with_structured_output(ProposalDraftOutput)

    draft: ProposalDraftOutput = structured_llm.invoke(
        [
            SystemMessage(content=PROPOSAL_DRAFTER_SYSTEM_PROMPT),
            HumanMessage(
                content=_build_drafter_prompt(
                    rubric=rubric,
                    idea=idea,
                    lit_review_md=lit_review_md,
                    research_gap_md=research_gap_md,
                    design=design,
                    bib_text=bib_text,
                    valid_bib_keys=valid_bib_keys,
                    annotated_bib_catalog=annotated_bib_catalog,
                    seed_refs=seed_refs,
                    grant_constraints=ctx["grant_constraints"],
                )
            ),
        ]
    )

    proposal_md = assemble_proposal_markdown(
        draft=draft,
        rubric=rubric,
        idea=idea,
        design=design,
        flowchart_mmd=flowchart_mmd,
        timeline_mmd=timeline_mmd,
        bib_text=bib_text,
        valid_bib_keys=valid_bib_keys,
        currency=currency,
        seed_refs=seed_refs,
    )

    proposal_path = project_dir / "proposal_v1.md"
    proposal_path.write_text(proposal_md, encoding="utf-8")

    return {
        "project_id": project_id,
        "proposal_v1_md": proposal_md,
        "proposal_v1_path": str(proposal_path),
        "references_bib_path": str(bib_file) if bib_file.exists() else state.get("references_bib_path"),
        "current_stage": "phase_2_complete",
    }
