"""Agent 5: 3-Round Grant Review Committee, Iterative Proposal Reviser, & Final Polisher."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.lit_reviewer import build_annotated_reference_catalog
from src.agents.proposal_drafter import verify_and_sanitize_proposal_citations
from src.agents.research_architect import (
    parse_bib_keys_from_file,
    parse_budget_ceiling_value,
    scrub_positivist_metrics_for_interpretivism,
)
from src.config import get_llm, get_project_workspace
from src.state import (
    CitationAuditFlag,
    CriterionScore,
    GrantRubric,
    GraphState,
    PaperRecord,
    ProposalRevisionOutput,
    ResearchDesign,
    ReviewPanelLLMOutput,
    ReviewRoundResult,
)
from src.tools.literature_search import (
    _normalize_title_key,
    search_literature,
)
from src.tools.llm_limiter import respect_llm_rate_limit
from src.tools.semantic_scholar import normalize_doi, rewrite_bibtex_key

REVIEW_COMMITTEE_SYSTEM_PROMPT = """You are Agent 5 (3-Member Academic Grant Review Committee) evaluating a research grant proposal in Round {round_num} of 3.
Simulate three rigorous, independent panel members auditing `CURRENT_PROPOSAL_MD` across four mandatory scholarly quality pillars:

1. **Domain Specialist (Audits Pillars A, B, Citation Relevance & Prior-Art Honesty):**
   - **(a) Policy & Statistical Problem Urgency & Citation Fit:** Are problem urgency and national/disciplinary relevance anchored in accurate baseline statistics or policy mandates? Cross-check inline `\\cite{{key}}` citations against `ANNOTATED_VERIFIED_REFERENCES` (`bibtex_key`, `title`, `year`, 1-sentence abstract summary): flag ANY misattributed citation (e.g., citing a broad OECD/globalization paper for local national statistics, or citing Uganda/Nigeria/country-specific empirical case studies to justify generic psychometric thresholds like Cronbach's alpha or EFA sample size). Forbid any unverified claims of live patent/prior-art searches on MyIPO, WIPO Patentscope, or Google Patents unless provided in `SEED_REFERENCES`.
   - **(b) Theoretical & Conceptual Framework Depth:** Are the theoretical lens, construct/dimension roles (`IV`/`Mediator`/`Moderator`/`DV` or interpretive/exploratory dimensions), and hypotheses/propositions rigorous, free of raw `[bibtex_key]` diagram leaks, and aligned with Section 5 (exploratory pilot `N <= 100` EFA/Delphi studies must frame exploratory propositions rather than causal moderation/mediation tests)?
2. **Methodologist (Audits Pillar C):**
   - **(c) Paradigm–Methodology–Data Coherence:** Does the design maintain strict philosophical coherence (`positivism`: identification, power & endogeneity; `interpretivism`: purposive sampling, thematic saturation & true interpretivist trustworthiness via reflexive journaling, peer debriefing, thick description, member checking, and audit trails — **STRICTLY FORBIDDING** positivist inter-coder reliability metrics like Cohen's kappa `kappa >= 0.80` when Reflexive Thematic Analysis / Braun & Clarke is used; `pragmatism`: named `QUAN`/`QUAL` strand design & joint-display meta-inference) and respect `KNOWN_DATASETS_OR_SAMPLE` without inventing inaccessible datasets?
3. **Grant Officer (Audits Pillar D, Malaysian Grant Terminology, Timeline Logic & Prose Quality):**
   - **(d) Budget, Timeline, IP Terminology & KPI Realism:**
     1. **Milestone vs. Empirical Timeline Ordering:** Verify that milestone dates for journal submissions occur *after* (or at completion of) the empirical data collection/analysis stage for that objective — flag any premature journal submission scheduled before its empirical data collection/analysis finishes.
     2. **Malaysian IP Copyright Terminology:** Ensure Malaysian IP copyright filings reference **MyIPO Voluntary Notification (Form CR-1)** rather than internal grant-form labels like `"Appendix J"`.
     3. **Proportionate Open-Access APC Budget (`Vot 29000`):** Verify that Open-Access APC allocations under `Vot 29000` stay proportionate (`<= 10%` of total grant ceiling) while preserving official vote codes (`Vot 11000`, `Vot 21000`, `Vot 27000`, `Vot 29000`) without duplicate text and strictly respecting `budget_ceiling`, `duration_months`, and `team_and_kpis`.
     4. Flag any remaining AI-slop clichés (`delve`, `groundbreaking`, `paradigm-shifting`, `holistic`, `tapestry`, `testament to`, `shed light on`).

Scoring & Verdict Rules:
- Score every criterion from the `GRANT_RUBRIC` on a `0` to `100` scale with concrete justification.
- Provide surgical `required_fixes` that the Reviser can immediately implement without fabricating unverified citations.
- Populate `citation_audit_flags` whenever you detect a `missing_citation`, `misattributed_source`, or `outdated_evidence` claim, supplying a crisp 4–7 word `suggested_search_query` so the Reviser can run a bounded lookup.
- If the proposal achieves `>= 90/100` with zero remaining issues, leave `required_fixes` and `citation_audit_flags` empty (`[]`)."""


REVISE_PROPOSAL_SYSTEM_PROMPT = """You are the Principal Investigator Reviser in Agent 5 (Round {round_num} of 3).
Revise `CURRENT_PROPOSAL_MD` to thoroughly resolve EVERY item in `REQUIRED_FIXES`, `CITATION_AUDIT_FLAGS`, and the 3 reviewer critiques:
1. Strengthen policy/statistical problem urgency, theoretical construct precision, paradigm-methodology coherence (for `interpretivism` / Reflexive Thematic Analysis: NEVER use Cohen's kappa or positivist inter-coder reliability; use reflexive journaling, peer debriefing, thick description, member checking, and audit trails), timeline ordering (journal submission milestones MUST occur *after* empirical data collection/analysis finishes for that objective), Malaysian IP terminology (reference **MyIPO Voluntary Notification (Form CR-1)**, NEVER `"Appendix J"`, and NEVER claim unverified live patent/prior-art searches on MyIPO/WIPO Patentscope/Google Patents), and itemized budget/KPI realism (keeping `Vot 29000` Open-Access APCs `<= 10%` of total grant ceiling and preserving `Vot` codes cleanly without duplicate text).
2. STRICT ACADEMIC PROSE GUARDRAIL: NEVER use AI clichés (`delve`, `groundbreaking`, `paradigm-shifting`, `holistic`, `tapestry`, `testament to`, `shed light on`), and NEVER cite foreign country empirical case studies (e.g., Uganda/Nigeria/OECD) to justify generic psychometric thresholds (Cronbach's alpha, EFA sample size, KMO, I-CVI).
3. Preserve full proposal structure (`# Title`, numbered `## 1` through `## 8` sections, subheadings `### 2.1`, `### 5.1`, `### 6.1`, `### 6.2`, `### 8.1`, tables, PNG figure links in their exact subheadings, and fenced ```mermaid diagrams). Do NOT add a raw `## 9. Verified References Cited` debug section.
4. STRICT CITATION RELEVANCE & SURGICAL REPLACEMENT GUARDRAIL:
   - Cite ONLY `\\cite{{key}}` entries listed in `ALLOWED_BIBTEX_KEYS` (`references.bib`), matching each citation strictly to its title, year, and 1-sentence abstract takeaway in `ANNOTATED_VERIFIED_REFERENCES`.
   - Replace every flagged `misattributed_source`, `missing_citation`, or `outdated_evidence` using the newly retrieved verified keys (or remove the unsupported statistical claim if no credible source was found — NEVER force an unrelated paper).
   - Preserve all other valid `\\cite{{key}}` citations intact.
5. Provide a concise `revision_changelog` explaining how each required fix and citation audit flag was addressed."""


POLISH_PROPOSAL_SYSTEM_PROMPT = """You are the Principal Investigator applying final Human-in-the-Loop polish instructions to `proposal_final.md` before export.
Apply the researcher's `FINAL_FEEDBACK` cleanly while keeping all sections (`## 1`–`## 8`), subheadings, tables, Mermaid blocks, paradigm-consistent rigor, and domain-accurate `\\cite{key}` citations from `ANNOTATED_VERIFIED_REFERENCES` intact. Do NOT append a `## 9. Verified References Cited` debug dump."""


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
    if result.required_fixes:
        for idx, fix in enumerate(result.required_fixes, start=1):
            lines.append(f"{idx}. {fix}")
    else:
        lines.append("- None (0 remaining required fixes).")

    if result.citation_audit_flags:
        lines.extend(["", "## 5b. Citation Audit Flags"])
        for idx, flag in enumerate(result.citation_audit_flags, start=1):
            cur_key = f"`{flag.current_cited_key}`" if flag.current_cited_key else "None"
            lines.append(
                f"{idx}. **[{flag.issue_type}]** {flag.claim_or_location} "
                f"(Current: {cur_key} | Query: `{flag.suggested_search_query}`)"
            )

    if result.revision_changelog:
        lines.extend(["", "## 6. Applied Revision Changelog"])
        for entry in result.revision_changelog:
            lines.append(f"- {entry}")

    return "\n".join(lines).strip() + "\n"


def _is_early_stop_round(item: dict[str, Any]) -> bool:
    r_num = int(item.get("round_number", 0))
    score = float(item.get("overall_weighted_score", 0.0))
    fixes = list(item.get("required_fixes") or [])
    flags = list(item.get("citation_audit_flags") or [])
    return r_num < 3 and score >= 90.0 and len(fixes) == 0 and len(flags) == 0


def format_review_scorecard_markdown(review_history: list[dict[str, Any]]) -> str:
    """Render `review_scorecard.md` summarizing score progression across Rounds 1 -> 2 -> 3 (or early stop)."""
    lines: list[str] = [
        "# 3-Round Grant Review Committee Scorecard",
        "",
        "## Overall Score Progression",
        "",
        "| Round | Overall Weighted Score (/100) | Delta | Panel Verdict | Target Draft Produced |",
        "| :---: | :---: | :---: | :--- | :--- |",
    ]

    prev_score: Optional[float] = None
    early_stop_msg: Optional[str] = None
    for idx_pos, item in enumerate(review_history):
        r_num = int(item.get("round_number", 0))
        score = float(item.get("overall_weighted_score", 0.0))
        verdict = item.get("panel_verdict", "N/A")
        delta_str = "—" if prev_score is None else f"{score - prev_score:+.2f}"
        prev_score = score
        is_last = idx_pos == len(review_history) - 1
        if is_last and _is_early_stop_round(item):
            early_stop_msg = (
                f"Early stopping triggered at Round {r_num} — proposal achieved "
                f"{score:.2f}/100 (>= 90/100) with zero remaining fixes."
            )
            draft_file = "proposal_final.md"
        else:
            draft_file = (
                "proposal_v2.md"
                if r_num == 1
                else ("proposal_v3.md" if r_num == 2 else "proposal_final.md")
            )
        lines.append(
            f"| **Round {r_num}** | **{score:.2f}** | `{delta_str}` | {verdict} | `{draft_file}` |"
        )

    if early_stop_msg:
        lines.extend(["", f"> **Adaptive Early Stopping:** {early_stop_msg}"])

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
        "mid_review_citations_added": [],
        "final_approved": False,
        "current_stage": "review_loop",
    }


def audit_malaysian_grant_and_timeline_compliance(
    proposal_md: str,
    research_design: Any,
    rubric: Optional[GrantRubric] = None,
    *,
    max_apc_share: float = 0.10,
) -> list[str]:
    """Deterministic Grant Officer audit for (a) milestone-after-data timeline, (b) MyIPO CR-1 vs Appendix J, & (c) Vot 29000 APC <= 10%."""
    violations: list[str] = []
    md_text = proposal_md or ""

    rd_dict: dict[str, Any] = (
        research_design.model_dump()
        if isinstance(research_design, ResearchDesign)
        else (dict(research_design) if isinstance(research_design, dict) else {})
    )
    tasks = list(rd_dict.get("gantt_tasks") or [])
    milestones = list(rd_dict.get("milestones") or [])
    budget_rows = list(rd_dict.get("budget_table") or rd_dict.get("budget_breakdown") or [])

    # (a) Milestone dates for journal submissions MUST occur after empirical data collection/analysis finishes
    empirical_kw = re.compile(
        r"\b(?:data|survey|interview|delphi|pilot|fieldwork|collection|experiment|sampling|"
        r"efa|thematic|estimation|modeling|analysis|validation|extraction|cleaning)\b",
        re.IGNORECASE,
    )
    pure_dissem_kw = re.compile(
        r"\b(?:dissemination|journal\s+submission|whitepaper|closure|final\s+report)\b",
        re.IGNORECASE,
    )
    ro_empirical_end: dict[str, int] = {}
    all_empirical_ends: list[int] = []

    for t in tasks:
        if not isinstance(t, dict):
            continue
        t_label = f"{t.get('phase_name', '')} {t.get('task_name', '')}"
        if not empirical_kw.search(t_label) or pure_dissem_kw.search(t_label):
            continue
        try:
            end_m = int(t.get("end_month") or 0)
        except (TypeError, ValueError):
            end_m = 0
        if end_m <= 0:
            continue
        all_empirical_ends.append(end_m)
        linked_str = str(t.get("linked_ro") or "")
        ro_matches = re.findall(r"\bRO\d+\b", linked_str.upper())
        # Record single-RO completion month (multi-RO ranges like RO1-RO2 span multiple objectives)
        if len(ro_matches) == 1 and "-" not in linked_str and "–" not in linked_str:
            ro_id = ro_matches[0]
            ro_empirical_end[ro_id] = max(ro_empirical_end.get(ro_id, 0), end_m)

    journal_sub_kw = re.compile(
        r"(?:\b(?:journal|scopus|wos|q1|q2|manuscript)\b[^|\n]*\b(?:submi\w+|publication)\b|"
        r"\bsubmi\w+\s+to\s+[^|\n]*\b(?:journal|scopus|q1|q2)\b)",
        re.IGNORECASE,
    )
    min_empirical_end = min(all_empirical_ends) if all_empirical_ends else 0

    for ms in milestones:
        if not isinstance(ms, dict):
            continue
        ms_id = str(ms.get("milestone_id") or "Milestone")
        ms_text = " ".join(
            str(ms.get(k) or "")
            for k in ("title", "deliverable", "deliverables", "kpi_metric", "kpi_link")
        )
        if not journal_sub_kw.search(ms_text):
            continue
        tm_raw = ms.get("target_month")
        if tm_raw is None:
            m_per = re.search(r"month\s*(\d+)", str(ms.get("target_period") or ""), re.IGNORECASE)
            tm = int(m_per.group(1)) if m_per else 0
        else:
            try:
                tm = int(tm_raw)
            except (TypeError, ValueError):
                tm = 0
        if tm <= 0:
            continue

        ms_ros = re.findall(r"\bRO\d+\b", ms_text.upper())
        flagged_ms = False
        for ro_id in ms_ros:
            if ro_id in ro_empirical_end and tm < ro_empirical_end[ro_id]:
                violations.append(
                    f"Timeline contradiction in {ms_id} (Month {tm}): journal submission is scheduled "
                    f"before empirical data collection/analysis for {ro_id} finishes at Month {ro_empirical_end[ro_id]}."
                )
                flagged_ms = True
                break
        if not flagged_ms and not ms_ros and min_empirical_end > 0 and tm < min_empirical_end:
            violations.append(
                f"Timeline contradiction in {ms_id} (Month {tm}): journal submission is scheduled "
                f"before initial empirical data collection/analysis finishes at Month {min_empirical_end}."
            )

    # (b) Malaysian IP copyright filings must reference MyIPO Voluntary Notification (Form CR-1), NOT 'Appendix J'
    combined_ip_scan = md_text + "\n" + json.dumps(milestones, ensure_ascii=False)
    if re.search(r"\bAppendix\s+J\b", combined_ip_scan, flags=re.IGNORECASE):
        violations.append(
            "Malaysian IP terminology mismatch: replace internal grant-form label 'Appendix J' "
            "with 'MyIPO Voluntary Notification (Form CR-1)' for copyright registration."
        )

    # (c) Open-access APC budgets under Vot 29000 must stay proportionate (<= 10% of total grant ceiling)
    ceiling_val, _ = parse_budget_ceiling_value(
        None, rubric.budget_ceiling if rubric else None
    )
    if (ceiling_val is None or ceiling_val <= 0) and budget_rows:
        ceiling_val = sum(
            float(b.get("amount") or 0.0) for b in budget_rows if isinstance(b, dict)
        )

    apc_kw = re.compile(
        r"\b(?:apc|apcs|open[- ]access|article\s+processing|publication\s+fee)",
        re.IGNORECASE,
    )
    vot29_kw = re.compile(r"\bvot(?:e)?\s*29000\b", re.IGNORECASE)

    if ceiling_val and ceiling_val > 0:
        checked_vot29_amounts: list[float] = []
        for b in budget_rows:
            if not isinstance(b, dict):
                continue
            cat_just = f"{b.get('category', '')} {b.get('justification', '')}"
            if vot29_kw.search(cat_just) and apc_kw.search(cat_just):
                try:
                    checked_vot29_amounts.append(float(b.get("amount") or 0.0))
                except (TypeError, ValueError):
                    pass

        if not checked_vot29_amounts and md_text:
            for line in md_text.splitlines():
                if line.strip().startswith("|") and vot29_kw.search(line) and apc_kw.search(line):
                    cells = [c.strip() for c in line.strip().strip("|").split("|")]
                    if len(cells) >= 2:
                        num_m = re.search(r"(\d[\d,]*(?:\.\d+)?)", cells[1])
                        if num_m:
                            try:
                                checked_vot29_amounts.append(
                                    float(num_m.group(1).replace(",", ""))
                                )
                            except ValueError:
                                pass

        if checked_vot29_amounts:
            total_apc_vot29 = sum(checked_vot29_amounts)
            max_allowed_apc = ceiling_val * max_apc_share
            if total_apc_vot29 > max_allowed_apc + 1e-6:
                share_pct = (total_apc_vot29 / ceiling_val) * 100.0
                violations.append(
                    f"Disproportionate Open-Access APC budget under Vot 29000 ({total_apc_vot29:,.2f}, "
                    f"{share_pct:.1f}% of grant ceiling {ceiling_val:,.2f}): cap Vot 29000 APC allocation "
                    f"at <= {max_apc_share * 100:.0f}% ({max_allowed_apc:,.2f})."
                )

    return violations


def _extract_selected_paradigm(research_design: Any) -> Optional[str]:
    if isinstance(research_design, ResearchDesign):
        return (
            research_design.paradigm_positioning.selected_paradigm
            if research_design.paradigm_positioning
            else None
        )
    if isinstance(research_design, dict):
        pos = research_design.get("paradigm_positioning") or {}
        if isinstance(pos, dict):
            return pos.get("selected_paradigm")
    return None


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
    annotated_refs = build_annotated_reference_catalog(project_dir, state, valid_bib_keys)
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
        f"ANNOTATED_VERIFIED_REFERENCES (bibtex_key, title, year, & 1-sentence abstract summary):\n"
        f"{annotated_refs}\n\n"
        f"APPROVED RESEARCH DESIGN (JSON SUMMARY):\n"
        f"{json.dumps(research_design, indent=2, ensure_ascii=False)}\n\n"
        f"=== CURRENT_PROPOSAL_MD (Round {round_num} Submission) ===\n{current_md}"
    )

    model = llm or get_llm()
    respect_llm_rate_limit(model)
    reviewer_llm = model.with_structured_output(ReviewPanelLLMOutput)
    panel_draft: ReviewPanelLLMOutput = reviewer_llm.invoke(
        [
            SystemMessage(
                content=REVIEW_COMMITTEE_SYSTEM_PROMPT.format(round_num=round_num)
            ),
            HumanMessage(content=user_prompt),
        ]
    )

    deterministic_violations = audit_malaysian_grant_and_timeline_compliance(
        current_md, research_design, rubric
    )
    grant_critiques = list(panel_draft.grant_officer_critique or [])
    req_fixes = list(panel_draft.required_fixes or [])
    verdict = panel_draft.panel_verdict
    for v_msg in deterministic_violations:
        if v_msg not in grant_critiques:
            grant_critiques.append(v_msg)
        if v_msg not in req_fixes:
            req_fixes.append(v_msg)
    if deterministic_violations and verdict == "Fundable as is":
        verdict = "Minor Revisions"

    exact_score = compute_weighted_score(panel_draft.criterion_scores)
    round_result = ReviewRoundResult(
        round_number=round_num,
        criterion_scores=panel_draft.criterion_scores,
        overall_weighted_score=exact_score,
        panel_verdict=verdict,
        domain_specialist_critique=panel_draft.domain_specialist_critique,
        methodologist_critique=panel_draft.methodologist_critique,
        grant_officer_critique=grant_critiques,
        required_fixes=req_fixes,
        citation_audit_flags=list(panel_draft.citation_audit_flags or []),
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


def _run_bounded_surgical_citation_lookup(
    *,
    project_dir: Path,
    round_num: int,
    audit_flags: list[dict[str, Any]],
    valid_bib_keys: set[str],
    citation_search_fn: Optional[Callable[[str, int], list[PaperRecord]]] = None,
    max_queries: int = 2,
) -> tuple[set[str], list[dict[str, Any]], list[str]]:
    """Run at most `max_queries` (2) targeted searches for flagged citations and persist new verified papers."""
    if not audit_flags:
        return valid_bib_keys, [], []

    active_search = citation_search_fn or (
        lambda q, lim: search_literature(q, limit=lim, include_arxiv=False, verify_dois=True)
    )

    # Load existing papers_raw.json to deduplicate by normalized DOI and title
    papers_raw_path = project_dir / "papers_raw.json"
    existing_papers: list[PaperRecord] = []
    source_stats_meta: Optional[dict[str, Any]] = None
    if papers_raw_path.exists():
        try:
            loaded = json.loads(papers_raw_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                source_stats_meta = loaded.get("source_stats")
                existing_papers = [
                    PaperRecord.model_validate(p) for p in (loaded.get("papers") or [])
                ]
            elif isinstance(loaded, list):
                existing_papers = [PaperRecord.model_validate(p) for p in loaded]
        except Exception:
            existing_papers = []

    seen_dois: set[str] = set()
    seen_titles: set[str] = set()
    for p in existing_papers:
        nd = normalize_doi(p.doi)
        if nd:
            seen_dois.add(nd.lower())
        nt = _normalize_title_key(p.title)
        if nt:
            seen_titles.add(nt)

    bib_file = project_dir / "references.bib"
    existing_bib_text = bib_file.read_text(encoding="utf-8") if bib_file.exists() else ""
    if existing_bib_text:
        for block in re.split(r"(?=^\s*@[A-Za-z]+\s*\{)", existing_bib_text, flags=re.MULTILINE):
            m_doi = re.search(r"doi\s*=\s*[\{\"]([^\}\"\n]+)[\}\"]", block, flags=re.I)
            if m_doi:
                nd = normalize_doi(m_doi.group(1))
                if nd:
                    seen_dois.add(nd.lower())
            m_title = re.search(r"title\s*=\s*\{+([^}\n]+)\}+", block, flags=re.I)
            if m_title:
                nt = _normalize_title_key(m_title.group(1))
                if nt:
                    seen_titles.add(nt)

    updated_keys = set(valid_bib_keys)
    new_papers: list[PaperRecord] = []
    added_records: list[dict[str, Any]] = []
    changelog_notes: list[str] = []

    for flag in audit_flags[:max_queries]:
        query = str(flag.get("suggested_search_query") or "").strip()
        if not query:
            continue
        claim_loc = str(flag.get("claim_or_location") or "").strip()
        try:
            hits = list(active_search(query, 5) or [])
        except Exception:
            hits = []

        for p in hits:
            nd = normalize_doi(p.doi)
            nt = _normalize_title_key(p.title)
            if not nt or (nd and nd.lower() in seen_dois) or nt in seen_titles:
                continue

            base_key = p.bibtex_key or "refndpaper"
            final_key = base_key
            suffix_idx = 0
            while final_key in updated_keys:
                suffix_idx += 1
                suffix = (
                    chr(ord("a") + suffix_idx - 1) if suffix_idx <= 26 else str(suffix_idx)
                )
                final_key = f"{base_key}{suffix}"

            updated_keys.add(final_key)
            if nd:
                seen_dois.add(nd.lower())
            seen_titles.add(nt)

            updated_bib = (
                rewrite_bibtex_key(p.bibtex, final_key)
                if p.bibtex and final_key != p.bibtex_key
                else p.bibtex
            )
            clean_paper = p.model_copy(
                update={
                    "doi": nd,
                    "bibtex_key": final_key,
                    "bibtex": updated_bib,
                }
            )
            new_papers.append(clean_paper)
            added_records.append(
                {
                    "round_number": round_num,
                    "triggered_by_claim": claim_loc,
                    "bibtex_key": final_key,
                    "title": clean_paper.title,
                    "year": clean_paper.year,
                    "source_api": clean_paper.source_api,
                    "doi": nd,
                }
            )
            changelog_notes.append(
                f"Surgical lookup ({query}) added verified source \\cite{{{final_key}}} "
                f"for '{claim_loc[:70]}'."
            )

    if new_papers:
        merged_papers = existing_papers + new_papers
        payload: Any = (
            {
                "source_stats": source_stats_meta,
                "papers": [p.model_dump() for p in merged_papers],
            }
            if source_stats_meta is not None
            else [p.model_dump() for p in merged_papers]
        )
        papers_raw_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        new_bib_blocks = "\n\n".join(p.bibtex.strip() for p in new_papers if p.bibtex.strip())
        if new_bib_blocks:
            combined_bib = (
                (existing_bib_text.rstrip() + "\n\n" if existing_bib_text.strip() else "")
                + new_bib_blocks
                + "\n"
            )
            bib_file.write_text(combined_bib, encoding="utf-8")

    return updated_keys, added_records, changelog_notes


def revise_proposal_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
    citation_search_fn: Optional[Callable[[str, int], list[PaperRecord]]] = None,
) -> dict[str, Any]:
    """Reviser node (`revise_proposal`): runs bounded surgical citation lookup, applies fixes, & handles early stop."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    round_num = int(state.get("review_round") or 1)
    history = [dict(item) for item in (state.get("review_history") or [])]
    if not history:
        raise ValueError("Cannot run revise_proposal without review_history.")

    latest_review = history[-1]
    current_md = (state.get("current_proposal_md") or "").strip()
    rubric, research_design, flowchart_mmd, timeline_mmd, valid_bib_keys = _resolve_phase3_context(
        state, project_dir
    )
    selected_paradigm = _extract_selected_paradigm(research_design)

    # Bounded surgical literature lookup (<= 2 queries per round) when citation_audit_flags are raised
    audit_flags = list(latest_review.get("citation_audit_flags") or [])
    valid_bib_keys, new_mid_citations, surgical_notes = _run_bounded_surgical_citation_lookup(
        project_dir=project_dir,
        round_num=round_num,
        audit_flags=audit_flags,
        valid_bib_keys=valid_bib_keys,
        citation_search_fn=citation_search_fn,
        max_queries=2,
    )

    existing_mid_citations = list(state.get("mid_review_citations_added") or [])
    mid_cit_file = project_dir / "mid_review_citations.json"
    if not existing_mid_citations and mid_cit_file.exists():
        try:
            existing_mid_citations = json.loads(mid_cit_file.read_text(encoding="utf-8"))
        except Exception:
            existing_mid_citations = []
    updated_mid_citations = existing_mid_citations + new_mid_citations
    if updated_mid_citations:
        mid_cit_file.write_text(
            json.dumps(updated_mid_citations, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    annotated_refs = build_annotated_reference_catalog(project_dir, state, valid_bib_keys)

    flags_block = ""
    if audit_flags:
        flag_lines = [
            f"- [{f.get('issue_type')}] {f.get('claim_or_location')} "
            f"(current_key={f.get('current_cited_key') or 'None'}, query='{f.get('suggested_search_query')}')"
            for f in audit_flags
        ]
        flags_block = (
            "\n\nCITATION_AUDIT_FLAGS (replace flagged misattributed/missing citations using newly retrieved "
            "verified keys below, OR remove unsupported claims if no credible source exists):\n"
            + "\n".join(flag_lines)
        )

    latest_score = float(latest_review.get("overall_weighted_score") or 0.0)
    remaining_fixes = list(latest_review.get("required_fixes") or [])
    early_stop = (
        round_num < 3
        and latest_score >= 90.0
        and len(remaining_fixes) == 0
        and len(audit_flags) == 0
    )

    bib_file_for_sanitize = project_dir / "references.bib"
    active_bib_text = (
        bib_file_for_sanitize.read_text(encoding="utf-8")
        if bib_file_for_sanitize.exists()
        else ""
    )
    seed_refs = list(state.get("seed_references") or [])
    if not seed_refs and (project_dir / "seed_references.json").exists():
        try:
            seed_refs = json.loads((project_dir / "seed_references.json").read_text(encoding="utf-8"))
        except Exception:
            seed_refs = []

    if early_stop:
        # Already >= 90/100 with zero remaining fixes/flags — keep sanitized current_md without burning an extra LLM call
        sanitized_md = verify_and_sanitize_proposal_citations(
            _ensure_mermaid_blocks_preserved(current_md, flowchart_mmd, timeline_mmd),
            valid_bib_keys,
            paradigm=selected_paradigm,
            bib_text=active_bib_text,
            seed_refs=seed_refs,
        )
        early_note = (
            f"Early stopping triggered at Round {round_num} — proposal achieved "
            f"{latest_score:.2f}/100 (>= 90/100) with zero remaining fixes."
        )
        print(f"[Proposal Reviser — Round {round_num}/3] {early_note}")
        applied_changelog = surgical_notes + [early_note]
    else:
        user_prompt = (
            f"REVISION AFTER REVIEW ROUND {round_num} of 3\n"
            f"GRANT TITLE: {rubric.grant_title} | CEILING: {rubric.budget_ceiling or 'See rubric'}\n"
            f"SELECTED_PARADIGM: {selected_paradigm or 'auto'}\n"
            f"ALLOWED_BIBTEX_KEYS (cite ONLY from this exact list via \\cite{{key}}):\n"
            f"{', '.join(sorted(valid_bib_keys))}\n\n"
            f"ANNOTATED_VERIFIED_REFERENCES (match every citation strictly to its domain, geography, & claim):\n"
            f"{annotated_refs}\n\n"
            f"DOMAIN SPECIALIST CRITIQUE:\n- "
            + "\n- ".join(latest_review.get("domain_specialist_critique") or [])
            + "\n\nMETHODOLOGIST CRITIQUE:\n- "
            + "\n- ".join(latest_review.get("methodologist_critique") or [])
            + "\n\nGRANT OFFICER CRITIQUE:\n- "
            + "\n- ".join(latest_review.get("grant_officer_critique") or [])
            + "\n\nREQUIRED_FIXES (resolve EVERY item):\n- "
            + ("\n- ".join(remaining_fixes) if remaining_fixes else "None")
            + flags_block
            + f"\n\n=== CURRENT_PROPOSAL_MD ===\n{current_md}"
        )

        model = llm or get_llm()
        respect_llm_rate_limit(model)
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
        sanitized_md = verify_and_sanitize_proposal_citations(
            with_diagrams,
            valid_bib_keys,
            paradigm=selected_paradigm,
            bib_text=active_bib_text,
            seed_refs=seed_refs,
        )
        applied_changelog = surgical_notes + list(revision.revision_changelog)

    # Record applied changelog into this round's review record & refresh round files + scorecard
    latest_review["revision_changelog"] = applied_changelog
    history[-1] = latest_review

    validated_round = ReviewRoundResult.model_validate(latest_review)
    (project_dir / f"review_round_{round_num}.json").write_text(
        validated_round.model_dump_json(indent=2), encoding="utf-8"
    )
    (project_dir / f"review_round_{round_num}.md").write_text(
        format_review_round_markdown(validated_round), encoding="utf-8"
    )

    is_loop_done = (round_num >= 3) or early_stop
    if is_loop_done:
        draft_filename = "proposal_final.md"
    elif round_num == 1:
        draft_filename = "proposal_v2.md"
    else:
        draft_filename = "proposal_v3.md"

    draft_path = project_dir / draft_filename
    draft_path.write_text(sanitized_md, encoding="utf-8")

    scorecard_path = project_dir / "review_scorecard.md"
    scorecard_path.write_text(
        format_review_scorecard_markdown(history),
        encoding="utf-8",
    )

    print(
        f"[Proposal Reviser — Round {round_num}/3] Saved '{draft_filename}' "
        f"({len(applied_changelog)} revision items applied)."
    )

    if not is_loop_done:
        return {
            "current_proposal_md": sanitized_md,
            "review_round": round_num + 1,
            "review_loop_complete": False,
            "review_history": history,
            "mid_review_citations_added": updated_mid_citations,
            "review_scorecard_path": str(scorecard_path),
            "current_stage": "review_loop",
        }

    return {
        "current_proposal_md": sanitized_md,
        "proposal_final_md": sanitized_md,
        "proposal_final_path": str(draft_path),
        "review_round": round_num,
        "review_loop_complete": True,
        "review_history": history,
        "mid_review_citations_added": updated_mid_citations,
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

    _, research_design, flowchart_mmd, timeline_mmd, valid_bib_keys = _resolve_phase3_context(
        state, project_dir
    )
    selected_paradigm = _extract_selected_paradigm(research_design)
    annotated_refs = build_annotated_reference_catalog(project_dir, state, valid_bib_keys)

    user_prompt = (
        f"SELECTED_PARADIGM: {selected_paradigm or 'auto'}\n"
        f"ALLOWED_BIBTEX_KEYS (cite ONLY from this exact list via \\cite{{key}}):\n"
        f"{', '.join(sorted(valid_bib_keys))}\n\n"
        f"ANNOTATED_VERIFIED_REFERENCES (bibtex_key, title, year, & 1-sentence abstract summary):\n"
        f"{annotated_refs}\n\n"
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

    bib_file_for_polish = project_dir / "references.bib"
    polish_bib_text = (
        bib_file_for_polish.read_text(encoding="utf-8")
        if bib_file_for_polish.exists()
        else ""
    )
    polish_seed_refs = list(state.get("seed_references") or [])
    if not polish_seed_refs and (project_dir / "seed_references.json").exists():
        try:
            polish_seed_refs = json.loads(
                (project_dir / "seed_references.json").read_text(encoding="utf-8")
            )
        except Exception:
            polish_seed_refs = []

    with_diagrams = _ensure_mermaid_blocks_preserved(
        polished.revised_proposal_md, flowchart_mmd, timeline_mmd
    )
    sanitized_md = verify_and_sanitize_proposal_citations(
        with_diagrams,
        valid_bib_keys,
        paradigm=selected_paradigm,
        bib_text=polish_bib_text,
        seed_refs=polish_seed_refs,
    )

    final_path = project_dir / "proposal_final.md"
    final_path.write_text(sanitized_md, encoding="utf-8")

    return {
        "current_proposal_md": sanitized_md,
        "proposal_final_md": sanitized_md,
        "proposal_final_path": str(final_path),
        "final_approved": False,
        "current_stage": "final_proposal_hitl",
    }
