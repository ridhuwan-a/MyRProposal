"""Agent 3: Research Architect — Paradigm Enforcement, Conceptual Framework, Budget Table, & 4 300-DPI Figures."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.grant_analyst import resolve_scholarly_context
from src.agents.lit_reviewer import sanitize_verified_citations
from src.config import get_llm, get_project_workspace
from src.state import (
    AlignmentMapping,
    BudgetLineItem,
    ConceptualFramework,
    ConstructOrDimension,
    FlowchartStage,
    GanttTask,
    GrantRubric,
    GraphState,
    MethodologyDesign,
    MilestoneItem,
    ParadigmPositioning,
    ProjectIdea,
    ResearchDesign,
    ResearchObjective,
    ResearchParadigm,
    ResearchQuestion,
)
from src.tools.figure_generator import generate_all_project_figures, parse_total_months
from src.tools.power_analysis import compute_design_power_benchmark
from src.tools.reference_ingestor import format_seed_references_for_prompt

RESEARCH_ARCHITECT_SYSTEM_PROMPT = """You are Agent 3 (Research Architect) in an academic grant & publication multi-agent system.
Design a methodologically rigorous research architecture satisfying strict academic grant standards:

1. **Problem Statement (`problem_statement`):** Crisp, evidence-backed problem statement anchored to `research_gap.md` and concrete baseline figures from `SEED_REFERENCES` (where relevant), citing ONLY verified `\\cite{key}` entries from `ALLOWED_BIBTEX_KEYS`.
2. **1-to-1 RQs, ROs & Alignment Matrix:**
   - 3 to 4 sharp, answerable `research_questions` (`RQ1`..`RQn`).
   - 3 to 4 measurable `research_objectives` (`RO1`..`ROn`) starting with `"To "` + strong action verb, mapped **1-to-1** with `RQ1`..`RQn`.
   - 1-to-1 `alignment_matrix` linking each `RQ_i` & `RO_i` to `data_source_or_sample`, `method_and_analysis`, and `expected_output`.
3. **Paradigm Enforcement (`paradigm_positioning`):**
   - If `REQUESTED_PARADIGM` is provided (`positivism`, `interpretivism`, or `pragmatism`), enforce it strictly (`was_auto_recommended=False`). If `None`, recommend the best-fitting paradigm (`was_auto_recommended=True`) with explicit `ontology`, `epistemology`, and `methodological_fit_justification`.
   - **Positivism:** Enforce testable hypotheses (`H1..Hn`), variable operationalization (`IV`, `Mediator`, `Moderator`, `DV`), power/sample adequacy, and econometric/statistical identification (including endogeneity/robustness checks).
   - **Interpretivism:** Enforce purposive/theoretical sampling, thematic saturation (or information power) justification, semi-structured interview/observation protocol, reflexive/inductive thematic analysis (e.g., Braun & Clarke), and true interpretivist trustworthiness: **reflexive journaling, peer debriefing, thick description, member checking, and dependability/confirmability audit trails**. **STRICTLY FORBID** positivist coding reliability metrics under `interpretivism` — NEVER include Cohen's kappa (`kappa >= 0.80`), Krippendorff's alpha, intraclass correlation, or positivist inter-coder/inter-rater reliability percentages.
   - **Pragmatism:** Enforce a named Mixed-Methods design (e.g., Explanatory Sequential `QUAN -> qual` or Exploratory Sequential `QUAL -> quan`), strand weighting, and explicit joint-display / meta-inference integration point.
4. **Theoretical & Conceptual Framework (`conceptual_framework`):**
   - Use `THEORETICAL_LENS` if provided (or propose & justify the strongest scholarly theory if `None`).
   - Specify `core_constructs_or_variables` with explicit `role` (`IV`, `Mediator`, `Moderator`, `DV` or `Theoretical Lens`, `Core Dimension`, `Phenomenon`) and clean plain-prose `operational_definition_or_indicator` (NEVER embed raw `[bibtex_key]` or `\\cite{...}` tokens inside `operational_definition_or_indicator`), plus `propositions_or_hypotheses`.
   - If the quantitative strand is an exploratory pilot or scale-validation study (`N <= 100`, EFA/Delphi), frame relationships as exploratory conceptual linkages / propositions (`P1..Pn`) rather than confirmatory causal moderation/mediation tests.
5. **Data, Timeline, IP & Budget Realism (`methodology`, `gantt_tasks`, `milestones`, `budget_table`):**
   - If `KNOWN_DATASETS_OR_SAMPLE` is specified, anchor all sampling and empirical tasks strictly to those datasets/samples — NEVER invent inaccessible proprietary databases.
   - Respect `GRANT_CONSTRAINTS` (`duration_months`, `budget_ceiling`, `team_and_kpis`) across 6-10 `gantt_tasks`, chronological `milestones` (ensuring journal submission milestone target months occur *after* empirical data collection/analysis for that objective completes), Malaysian IP copyright deliverables referencing **MyIPO Voluntary Notification (Form CR-1)** (never `"Appendix J"`), and an itemized `budget_table` preserving official grant vote codes where applicable (e.g., `Vot 11000`, `Vot 21000`, `Vot 27000`, `Vot 29000`) with Open-Access APCs under `Vot 29000` kept proportionate (`<= 10%` of `budget_ceiling`) and total sum strictly `<= budget_ceiling`.
6. **Detailed Visuals:** Populate 3-5 `detailed_flowchart_stages`, plus standalone `flowchart_mermaid` (double-quoted labels `["..."]`) and `gantt_mermaid`."""


REFINE_DESIGN_SYSTEM_PROMPT = """You are Agent 3 (Research Architect) revising the Research Design based on Human-in-the-Loop feedback (`DESIGN_FEEDBACK`).
Incorporate every requested change while preserving:
- Strict 1-to-1 `RQ1..RQn` <-> `RO1..ROn` <-> `alignment_matrix`.
- Paradigm coherence (`positivism`, `interpretivism`, or `pragmatism`), `conceptual_framework`, data realism (`KNOWN_DATASETS_OR_SAMPLE`), and `budget_table` strictly `<= budget_ceiling` (preserving official `Vot` codes without duplicate text).
- Under `interpretivism` (especially Reflexive Thematic Analysis / Braun & Clarke), NEVER use positivist inter-coder reliability metrics such as Cohen's kappa (`kappa >= 0.80`); enforce reflexive journaling, peer debriefing, thick description, member checking, and audit trails.
- Strict citation hygiene: ONLY cite `\\cite{key}` entries present in `ALLOWED_BIBTEX_KEYS`."""


_POSITIVIST_CODING_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(?:inter[- ]?(?:coder|rater)\s+(?:reliability|agreement)\s*(?:\([^)]*\))?(?:\s*(?:with|via|using|targeting|of|at)\s*cohen['’]?s\s+kappa[^.,;)]*)?)",
            re.IGNORECASE,
        ),
        "interpretivist trustworthiness via reflexive journaling, peer debriefing, and audit trails",
    ),
    (
        re.compile(
            r"\bcohen['’]?s\s+kappa\s*(?:\([^)]*\)|(?:>=|≥|>|=|of|above)\s*0?\.\d+)?",
            re.IGNORECASE,
        ),
        "reflexive peer debriefing and dependability audit trail",
    ),
    (
        re.compile(
            r"(?:\(\s*)?(?:kappa|κ)\s*(?:>=|≥|>|=)\s*0?\.\d+(?:\s*\))?",
            re.IGNORECASE,
        ),
        "documented reflexive audit trail",
    ),
    (
        re.compile(
            r"\bkrippendorff['’]?s\s+alpha\s*(?:\([^)]*\)|(?:>=|≥|>|=)\s*0?\.\d+)?",
            re.IGNORECASE,
        ),
        "collaborative reflexive sense-checking and audit trail",
    ),
]


def scrub_positivist_metrics_for_interpretivism(text: str) -> str:
    """Remove positivist inter-coder reliability metrics (e.g., Cohen's kappa) from interpretivist text."""
    if not text:
        return ""
    cleaned = text
    for pattern, repl in _POSITIVIST_CODING_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def deduplicate_budget_item_fields(category: str, justification: str) -> tuple[str, str]:
    """Preserve official grant budget codes (e.g. Vot 11000) while removing duplicate repeated phrases."""
    cat = re.sub(r"\s+", " ", (category or "").strip())
    just = re.sub(r"\s+", " ", (justification or "").strip())

    # Collapse repeated Vote/Vot tags within category itself (e.g., "Vot 11000 - Salary (Vot 11000)")
    vot_matches = list(re.finditer(r"\bVot(?:e)?\s*(\d{5})\b", cat, flags=re.IGNORECASE))
    if vot_matches:
        seen_codes: list[str] = []
        for m in vot_matches:
            code = m.group(1)
            if code not in seen_codes:
                seen_codes.append(code)
        # Normalize "Vote 11000" -> "Vot 11000" while keeping single canonical occurrence
        cat = re.sub(r"\bVote\s+(\d{5})\b", r"Vot \1", cat, flags=re.IGNORECASE)
        for code in seen_codes:
            dup_paren = re.compile(rf"\s*[\(\[-]\s*Vot\s*{code}\s*[\)\]]?", flags=re.IGNORECASE)
            if len(re.findall(rf"\bVot\s*{code}\b", cat, flags=re.IGNORECASE)) > 1:
                # Remove trailing duplicate parenthetical Vot tag
                cat = dup_paren.sub("", cat, count=1).strip(" -–—:")

    just = re.sub(r"\bVote\s+(\d{5})\b", r"Vot \1", just, flags=re.IGNORECASE)

    # If justification repeats the exact category prefix, strip the redundant prefix
    if cat and just:
        cat_norm = cat.lower().rstrip(".:;-–— ")
        if just.lower().startswith(cat_norm):
            remainder = just[len(cat_norm) :].lstrip(" .:;-–—")
            if len(remainder) >= 12:
                just = remainder[0].upper() + remainder[1:]
        # Also collapse accidental duplicated halves "X. X." or "X — X"
        half_match = re.match(r"^(.{12,}?)(?:\s*[-–—|.;]\s*)\1\.?$", just, flags=re.IGNORECASE)
        if half_match:
            just = half_match.group(1).strip()
            if not just.endswith("."):
                just += "."
        # Strip leading duplicate Vot code in justification if already shown in category
        for m in re.finditer(r"\b(Vot\s*\d{5})\b", cat, flags=re.IGNORECASE):
            vcode = re.sub(r"\s+", " ", m.group(1))
            just = re.sub(
                rf"^\s*{re.escape(vcode)}\s*[:\-–—]?\s*",
                "",
                just,
                flags=re.IGNORECASE,
            ).strip()
            if just:
                just = just[0].upper() + just[1:]

    return cat, just


def parse_bib_keys_from_file(bib_path: Optional[Path]) -> set[str]:
    """Extract all verified `@type{key,` citation keys from `references.bib`."""
    if not bib_path or not bib_path.exists():
        return set()
    content = bib_path.read_text(encoding="utf-8")
    return set(
        re.findall(r"^\s*@[A-Za-z]+\s*\{\s*([^,\s]+)\s*,", content, flags=re.MULTILINE)
    )


def parse_budget_ceiling_value(
    grant_constraints: Optional[dict[str, Any]],
    rubric_ceiling_str: Optional[str],
) -> tuple[Optional[float], str]:
    """Resolve numeric `(budget_ceiling, currency)` from `grant_constraints` or `rubric.budget_ceiling`."""
    if grant_constraints and grant_constraints.get("budget_ceiling") is not None:
        curr = str(grant_constraints.get("currency") or "RM").strip()
        return float(grant_constraints["budget_ceiling"]), curr

    if not rubric_ceiling_str:
        return None, "RM"

    curr_match = re.search(r"(RM|MYR|USD|US\$|EUR|GBP|SGD|AUD|\$)", rubric_ceiling_str)
    currency = curr_match.group(1) if curr_match else "RM"

    num_match = re.search(r"(\d[\d,]*(?:\.\d+)?)", rubric_ceiling_str)
    if not num_match:
        return None, currency

    numeric = float(num_match.group(1).replace(",", ""))
    if "million" in rubric_ceiling_str.lower() and numeric < 1_000:
        numeric *= 1_000_000.0
    return (numeric if numeric > 0 else None), currency


def _strip_mermaid_fences(code: str) -> str:
    text = code.strip()
    text = re.sub(r"^```(?:mermaid)?\s*\n?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def sanitize_flowchart_mermaid(raw_mermaid: str) -> str:
    """Ensure valid standalone `flowchart TD` with double-quoted node labels `["..."]`."""
    cleaned = _strip_mermaid_fences(raw_mermaid)
    lines = [ln.rstrip() for ln in cleaned.splitlines() if ln.strip()]

    if not lines:
        return 'flowchart TD\n    A["Phase 1: Foundation"] --> B["Phase 2: Execution & Validation"]\n'

    first = lines[0].strip()
    if re.match(r"^(graph|flowchart)\s+(TD|TB|LR|RL|BT)\b", first, flags=re.IGNORECASE):
        lines[0] = re.sub(
            r"^(graph|flowchart)\s+\w+",
            "flowchart TD",
            first,
            count=1,
            flags=re.IGNORECASE,
        )
    else:
        lines.insert(0, "flowchart TD")

    def _quote_rect_node(match: re.Match[str]) -> str:
        node_id = match.group(1)
        inner = match.group(2).strip()
        if inner.startswith('"') and inner.endswith('"') and inner.count('"') == 2:
            return f"{node_id}[{inner}]"
        unwrapped = inner.strip('"').replace('"', "'")
        unwrapped = re.sub(r"<[^>]+>", " ", unwrapped)
        unwrapped = re.sub(r"\s+", " ", unwrapped).strip()
        return f'{node_id}["{unwrapped}"]'

    def _quote_round_or_rhombus(
        text_line: str,
        open_ch: str,
        close_ch: str,
        norm_open: str = '["',
        norm_close: str = '"]',
    ) -> str:
        esc_open = re.escape(open_ch)
        esc_close = re.escape(close_ch)
        pattern = (
            rf"\b([A-Za-z_][A-Za-z0-9_]*){esc_open}([^{esc_open}{esc_close}\n]+){esc_close}"
        )

        def _repl(m: re.Match[str]) -> str:
            nid = m.group(1)
            if nid.lower() in {
                "subgraph",
                "direction",
                "style",
                "classdef",
                "class",
                "click",
            }:
                return m.group(0)
            raw_lbl = m.group(2).strip()
            if raw_lbl.startswith('"') and raw_lbl.endswith('"') and raw_lbl.count('"') == 2:
                return f"{nid}{open_ch}{raw_lbl}{close_ch}"
            safe_lbl = raw_lbl.strip('"').replace('"', "'")
            safe_lbl = re.sub(r"<[^>]+>", " ", safe_lbl)
            safe_lbl = re.sub(r"\s+", " ", safe_lbl).strip()
            return f"{nid}{norm_open}{safe_lbl}{norm_close}"

        segments = re.split(r'("[^"]*")', text_line)
        for idx in range(0, len(segments), 2):
            segments[idx] = re.sub(pattern, _repl, segments[idx])
        return "".join(segments)

    sanitized_lines: list[str] = [lines[0]]
    for line in lines[1:]:
        stripped = line.strip()
        sub_match = re.match(
            r"^(\s*subgraph\s+)([A-Za-z0-9_]+)\s*\[([^\]]+)\]\s*$", line
        )
        if sub_match:
            prefix, sg_id, sg_title = sub_match.groups()
            safe_title = sg_title.strip().strip('"').replace('"', "'")
            sanitized_lines.append(f'{prefix}{sg_id}["{safe_title}"]')
            continue

        if stripped.lower().startswith(
            ("subgraph ", "end", "direction ", "classdef ", "class ", "style ")
        ):
            if (
                stripped.lower().startswith("subgraph ")
                and "[" not in stripped
                and '"' not in stripped
            ):
                parts = stripped.split(None, 1)
                if len(parts) == 2 and re.search(r"[^A-Za-z0-9_]", parts[1]):
                    safe_sg = parts[1].strip().replace('"', "'")
                    sg_slug = re.sub(r"[^A-Za-z0-9_]", "_", safe_sg).strip("_") or "SG"
                    sanitized_lines.append(f'    subgraph {sg_slug}["{safe_sg}"]')
                    continue
            sanitized_lines.append(line)
            continue

        updated = re.sub(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\[([^\[\]\n]+)\]",
            _quote_rect_node,
            line,
        )
        updated = _quote_round_or_rhombus(updated, "(", ")", '(["', '"])')
        updated = _quote_round_or_rhombus(updated, "{", "}", '{"', '"}')
        sanitized_lines.append(updated)

    return "\n".join(sanitized_lines).strip() + "\n"


def sanitize_gantt_mermaid(raw_mermaid: str) -> str:
    """Ensure valid standalone Mermaid `gantt` chart without markdown fences or extra title colons."""
    cleaned = _strip_mermaid_fences(raw_mermaid)
    lines = [ln.rstrip() for ln in cleaned.splitlines() if ln.strip()]

    if not lines:
        return (
            "gantt\n"
            "    title Project Implementation Schedule\n"
            "    dateFormat YYYY-MM-DD\n"
            "    section Phase 1\n"
            "    Foundation & Design :m1, 2027-01-01, 180d\n"
        )

    if not lines[0].strip().lower().startswith("gantt"):
        lines.insert(0, "gantt")
    else:
        lines[0] = "gantt"

    has_date_format = any(
        ln.strip().lower().startswith("dateformat ") for ln in lines[1:]
    )
    if not has_date_format:
        lines.insert(1, "    dateFormat YYYY-MM-DD")

    sanitized_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        low = stripped.lower()
        if low == "gantt" or low.startswith(
            (
                "title ",
                "dateformat ",
                "axisformat ",
                "tickinterval ",
                "excludes ",
                "section ",
                "%%",
            )
        ):
            if low.startswith(("title ", "section ")):
                kw, rest = stripped.split(None, 1)
                indent = line[: len(line) - len(line.lstrip())]
                sanitized_lines.append(f"{indent}{kw} {rest.replace(':', ' -')}")
            else:
                sanitized_lines.append(line)
            continue

        if ":" in line:
            before_colon, after_colon = line.rsplit(":", 1)
            safe_task_name = before_colon.replace(":", " -")
            sanitized_lines.append(f"{safe_task_name}:{after_colon}")
        else:
            sanitized_lines.append(line)

    return "\n".join(sanitized_lines).strip() + "\n"


def _synthesize_fallback_gantt_tasks(
    alignment_matrix: list[AlignmentMapping],
    total_months: int,
) -> list[GanttTask]:
    n = max(1, len(alignment_matrix))
    tasks: list[GanttTask] = [
        GanttTask(
            task_id="T1",
            phase_name="Phase 1: Ethics, Instrument & Data Setup",
            task_name="IRB Clearance, Sampling Frame & Dataset Assembly",
            start_month=1,
            end_month=max(4, total_months // 4),
            linked_ro="RO1",
        )
    ]

    span = max(4, (total_months - 3) // n)
    for idx, row in enumerate(alignment_matrix, start=1):
        s_m = min(total_months - 2, max(2, 2 + (idx - 1) * (span - 1)))
        e_m = min(total_months, max(s_m + 3, s_m + span))
        tasks.append(
            GanttTask(
                task_id=f"T{idx + 1}",
                phase_name=f"Phase {idx + 1}: {row.ro_id} Core Execution",
                task_name=row.method_and_analysis[:75],
                start_month=s_m,
                end_month=e_m,
                linked_ro=row.ro_id,
            )
        )

    tasks.append(
        GanttTask(
            task_id=f"T{len(tasks) + 1}",
            phase_name=f"Phase {len(alignment_matrix) + 2}: Validation & Dissemination",
            task_name="Robustness Checks, Policy Toolkit & Q1 Manuscripts",
            start_month=max(1, total_months - 5),
            end_month=total_months,
            linked_ro="All ROs",
        )
    )
    return tasks


def _synthesize_fallback_flowchart_stages(
    alignment_matrix: list[AlignmentMapping],
    methodology: MethodologyDesign,
) -> list[FlowchartStage]:
    stages: list[FlowchartStage] = []
    for idx, row in enumerate(alignment_matrix, start=1):
        validation_text = (
            methodology.ethical_considerations
            if idx == 1
            else methodology.risk_mitigation
        )
        stages.append(
            FlowchartStage(
                stage_number=idx,
                phase_title=f"Work Package {idx}: {row.ro_id} Investigation",
                linked_rqs_ros=f"{row.rq_id} / {row.ro_id}",
                inputs_and_data=row.data_source_or_sample,
                methods_and_models=row.method_and_analysis,
                validation_or_robustness=validation_text,
                key_outputs=row.expected_output,
            )
        )
    return stages


def _normalize_paradigm_positioning(
    raw_pos: Optional[ParadigmPositioning],
    requested_paradigm: Optional[ResearchParadigm],
    methodology: MethodologyDesign,
    valid_bib_keys: set[str],
) -> ParadigmPositioning:
    """Enforce `requested_paradigm` (or auto-recommend when `None`) with paradigm-specific rigor checks."""
    if requested_paradigm is not None:
        chosen: ResearchParadigm = requested_paradigm
        auto_rec = False
    elif raw_pos is not None:
        chosen = raw_pos.selected_paradigm
        auto_rec = True
    else:
        meth_low = (
            f"{methodology.overview_and_paradigm} {methodology.analytical_techniques}"
        ).lower()
        if "mixed" in meth_low or ("interview" in meth_low and "regression" in meth_low):
            chosen = "pragmatism"
        elif any(k in meth_low for k in ("interpretiv", "thematic", "ethnograph", "phenomenol")):
            chosen = "interpretivism"
        else:
            chosen = "positivism"
        auto_rec = True

    defaults: dict[ResearchParadigm, tuple[str, str, str, str]] = {
        "positivism": (
            "Objective, measurable empirical regularities govern organizational and market behavior.",
            "Deductive hypothesis testing via observable indicators, econometric identification, and falsifiable statistical inference.",
            "Aligns with estimating causal and structural relationships across panel and experimental samples.",
            "Testable hypotheses (H1..Hn), operationalized IV/Mediator/Moderator/DV table, statistical power calculation, and endogeneity/2SLS robustness checks.",
        ),
        "interpretivism": (
            "Socially constructed, context-bound realities shaped through actor meaning-making and institutional practices.",
            "Inductive and abductive co-construction of situated knowledge via rich qualitative inquiry.",
            "Captures nuanced stakeholder lived experiences and institutional sense-making inaccessible to purely numeric proxies.",
            "Purposive/theoretical sampling until thematic saturation, semi-structured interview & observation protocol, reflexive thematic analysis, and interpretivist trustworthiness (reflexive journaling, peer debriefing, thick description, member checking, and audit trails).",
        ),
        "pragmatism": (
            "Pluralistic, problem-centered reality integrating objective structural patterns with contextual actor perspectives.",
            "Methodological pluralism combining quantitative causal estimation and qualitative mechanism explanation.",
            "Addresses both macro-level effect magnitudes and micro-level behavioral/institutional mechanisms.",
            "Explanatory Sequential Mixed-Methods design (QUAN -> qual), explicit strand weighting, and joint-display meta-inference integration.",
        ),
    }
    def_ont, def_epi, def_fit, def_rigor = defaults[chosen]

    if raw_pos is None or (requested_paradigm and raw_pos.selected_paradigm != requested_paradigm):
        return ParadigmPositioning(
            selected_paradigm=chosen,
            was_auto_recommended=auto_rec,
            ontology=def_ont,
            epistemology=def_epi,
            methodological_fit_justification=def_fit,
            strand_design_or_rigor_protocol=def_rigor,
        )

    rigor_text = sanitize_verified_citations(
        raw_pos.strand_design_or_rigor_protocol, valid_bib_keys
    )
    if chosen == "interpretivism":
        rigor_text = scrub_positivist_metrics_for_interpretivism(rigor_text)
    # Guarantee paradigm-specific methodological markers are always explicitly articulated
    if chosen == "interpretivism" and (
        "saturation" not in rigor_text.lower()
        or not any(
            k in rigor_text.lower()
            for k in ("reflexiv", "debrief", "member check", "thick description", "audit")
        )
    ):
        rigor_text = (
            f"{rigor_text} Enforces purposive sampling, saturation justification, reflexive journaling, "
            "peer debriefing, thick description, member checking, and dependability/confirmability audit trails."
        ).strip()
    elif chosen == "pragmatism" and not any(
        k in rigor_text.lower() for k in ("quan", "qual", "sequential", "convergent", "joint")
    ):
        rigor_text = f"{rigor_text} Uses Explanatory Sequential (QUAN -> qual) design with joint-display meta-inference."
    elif chosen == "positivism" and not any(
        k in rigor_text.lower() for k in ("hypothes", "power", "endogen", "robust", "identif")
    ):
        rigor_text = f"{rigor_text} Enforces testable hypotheses, power adequacy, and endogeneity/robustness identification."

    return ParadigmPositioning(
        selected_paradigm=chosen,
        was_auto_recommended=auto_rec,
        ontology=sanitize_verified_citations(raw_pos.ontology or def_ont, valid_bib_keys),
        epistemology=sanitize_verified_citations(raw_pos.epistemology or def_epi, valid_bib_keys),
        methodological_fit_justification=sanitize_verified_citations(
            raw_pos.methodological_fit_justification or def_fit, valid_bib_keys
        ),
        strand_design_or_rigor_protocol=rigor_text,
    )


def _normalize_conceptual_framework(
    raw_cf: Optional[ConceptualFramework],
    paradigm: ResearchParadigm,
    theoretical_lens: Optional[str],
    rqs: list[ResearchQuestion],
    valid_bib_keys: set[str],
) -> ConceptualFramework:
    """Validate or synthesize `ConceptualFramework` aligned with `theoretical_lens` and `paradigm`."""
    theory_name = (
        theoretical_lens
        or (raw_cf.theory_name.strip() if raw_cf and raw_cf.theory_name.strip() else "")
        or "Institutional & Signaling Theory"
    )
    justification = (
        sanitize_verified_citations(raw_cf.theory_justification, valid_bib_keys)
        if raw_cf and raw_cf.theory_justification.strip()
        else f"{theory_name} provides a coherent analytical foundation linking structural mechanisms to outcomes across RQ1–RQ{len(rqs)}."
    )

    if raw_cf and raw_cf.core_constructs_or_variables:
        constructs = [
            ConstructOrDimension(
                name=sanitize_verified_citations(c.name, valid_bib_keys),
                role=c.role.strip() or ("Core Dimension" if paradigm == "interpretivism" else "IV"),
                operational_definition_or_indicator=sanitize_verified_citations(
                    c.operational_definition_or_indicator, valid_bib_keys
                ),
            )
            for c in raw_cf.core_constructs_or_variables
        ]
    elif paradigm == "interpretivism":
        constructs = [
            ConstructOrDimension(
                name=theory_name,
                role="Theoretical Lens",
                operational_definition_or_indicator="Sensitizing interpretive analytical lens",
            ),
            ConstructOrDimension(
                name="Institutional & Actor Practices",
                role="Core Dimension",
                operational_definition_or_indicator="Multi-stage inductive & axial thematic codes",
            ),
            ConstructOrDimension(
                name="Situated Meaning-Making & Governance",
                role="Phenomenon",
                operational_definition_or_indicator="Thick description & transferable analytical insights",
            ),
        ]
    else:
        constructs = [
            ConstructOrDimension(
                name="Primary Structural / Strategic Predictor",
                role="IV",
                operational_definition_or_indicator="Validated multi-indicator empirical index",
            ),
            ConstructOrDimension(
                name="Governance / Behavioral Transmission Mechanism",
                role="Mediator",
                operational_definition_or_indicator="Observed intermediate mechanism metric",
            ),
            ConstructOrDimension(
                name="Institutional / Ecosystem Contingency",
                role="Moderator",
                operational_definition_or_indicator="Contextual regime / firm-size moderator",
            ),
            ConstructOrDimension(
                name="Target Performance & Resilience Outcome",
                role="DV",
                operational_definition_or_indicator="Longitudinal survival / performance outcome",
            ),
        ]

    if raw_cf and raw_cf.propositions_or_hypotheses:
        hyps = [
            sanitize_verified_citations(h, valid_bib_keys)
            for h in raw_cf.propositions_or_hypotheses
            if h.strip()
        ]
    else:
        prefix = "P" if paradigm == "interpretivism" else "H"
        hyps = [
            f"{prefix}{idx} (addresses {rq.rq_id}): {rq.question.rstrip('?')}."
            for idx, rq in enumerate(rqs, start=1)
        ]

    return ConceptualFramework(
        theory_name=theory_name,
        theory_justification=justification,
        core_constructs_or_variables=constructs,
        propositions_or_hypotheses=hyps,
    )


def _normalize_and_cap_budget_table(
    raw_budget: list[BudgetLineItem],
    budget_ceiling: Optional[float],
    currency: str,
    team_and_kpis: Optional[str],
    valid_bib_keys: set[str],
) -> list[BudgetLineItem]:
    """Ensure itemized `budget_table` is non-empty and strictly `sum(amount) <= budget_ceiling`."""
    effective_cap = budget_ceiling if (budget_ceiling and budget_ceiling > 0) else 250_000.0
    team_note = f" ({team_and_kpis})" if team_and_kpis else ""

    if not raw_budget:
        target_total = round(effective_cap * 0.98, 2)
        shares = [
            ("Vot 11000 — Talent & Postgraduate GRA Stipend", 0.55, f"Postgraduate GRA monthly stipend and dedicated research assistance{team_note}."),
            ("Vot 21000 — Domestic Fieldwork & Conference Travel", 0.18, "Multi-site fieldwork travel, accommodation, and academic conference dissemination."),
            ("Vot 27000 — Research Supplies & Data Materials", 0.18, "Survey instruments, archival data materials, software consumables, and fieldwork supplies."),
            ("Vot 29000 — Open-Access Publication Fees (APCs) & Proofreading", 0.09, f"Proportionate indexed Q1 open-access APCs and professional manuscript editing{team_note}."),
        ]
        items = [
            BudgetLineItem(
                category=cat,
                amount=round(target_total * ratio, 2),
                justification=just,
            )
            for cat, ratio, just in shares
        ]
    else:
        items = []
        for b in raw_budget:
            cat_clean = sanitize_verified_citations(b.category, valid_bib_keys)
            just_clean = sanitize_verified_citations(b.justification, valid_bib_keys)
            cat_dedup, just_dedup = deduplicate_budget_item_fields(cat_clean, just_clean)
            items.append(
                BudgetLineItem(
                    category=cat_dedup,
                    amount=round(max(0.0, float(b.amount)), 2),
                    justification=just_dedup,
                )
            )

    if budget_ceiling is not None and budget_ceiling > 0:
        current_sum = sum(i.amount for i in items)
        if current_sum > budget_ceiling and current_sum > 0:
            # Deterministically scale down items proportionally with floor rounding so sum <= budget_ceiling
            scale = (budget_ceiling * 0.995) / current_sum
            items = [
                b.model_copy(update={"amount": float(int(b.amount * scale))})
                for b in items
            ]

    return items


def validate_and_normalize_research_design(
    design: ResearchDesign,
    valid_bib_keys: set[str],
    *,
    project_duration: Optional[str] = None,
    requested_paradigm: Optional[ResearchParadigm] = None,
    theoretical_lens: Optional[str] = None,
    known_datasets_or_sample: Optional[str] = None,
    grant_constraints: Optional[dict[str, Any]] = None,
    rubric_budget_ceiling: Optional[str] = None,
) -> ResearchDesign:
    """Validate 1-to-1 RQ-RO-Matrix, Paradigm rigor, Conceptual Framework, Budget ceiling, & Mermaid."""
    rqs = list(design.research_questions)
    ros = list(design.research_objectives)
    matrix = list(design.alignment_matrix)

    if not (3 <= len(rqs) <= 4):
        raise ValueError(f"Expected 3 to 4 Research Questions, got {len(rqs)}.")
    if len(ros) != len(rqs):
        raise ValueError(
            f"RQ-RO 1-to-1 alignment failed: {len(rqs)} RQs vs {len(ros)} ROs."
        )
    if len(matrix) != len(rqs):
        raise ValueError(
            f"Alignment Matrix 1-to-1 mapping failed: {len(rqs)} RQs vs {len(matrix)} matrix rows."
        )

    norm_rqs: list[ResearchQuestion] = []
    norm_ros: list[ResearchObjective] = []
    norm_matrix: list[AlignmentMapping] = []

    for idx, (rq, ro, row) in enumerate(zip(rqs, ros, matrix), start=1):
        canonical_rq_id = f"RQ{idx}"
        canonical_ro_id = f"RO{idx}"

        if ro.rq_id.strip().upper() not in {rq.rq_id.strip().upper(), canonical_rq_id}:
            raise ValueError(
                f"RO '{ro.ro_id}' references '{ro.rq_id}', expected 1-to-1 match with '{rq.rq_id}'."
            )
        if row.rq_id.strip().upper() not in {rq.rq_id.strip().upper(), canonical_rq_id}:
            raise ValueError(
                f"Alignment matrix row {idx} references '{row.rq_id}', expected '{rq.rq_id}'."
            )
        if row.ro_id.strip().upper() not in {ro.ro_id.strip().upper(), canonical_ro_id}:
            raise ValueError(
                f"Alignment matrix row {idx} references '{row.ro_id}', expected '{row.ro_id}'."
            )

        q_text = sanitize_verified_citations(rq.question.strip(), valid_bib_keys)
        if not q_text.endswith("?"):
            q_text = q_text.rstrip(".") + "?"

        obj_text = sanitize_verified_citations(ro.objective.strip(), valid_bib_keys)
        if not obj_text.lower().startswith("to "):
            obj_text = (
                f"To {obj_text[0].lower()}{obj_text[1:]}"
                if obj_text
                else "To investigate the research question."
            )
        else:
            obj_text = "To " + obj_text[3:].lstrip()

        norm_rqs.append(ResearchQuestion(rq_id=canonical_rq_id, question=q_text))
        norm_ros.append(
            ResearchObjective(
                ro_id=canonical_ro_id,
                rq_id=canonical_rq_id,
                objective=obj_text,
            )
        )
        norm_matrix.append(
            AlignmentMapping(
                rq_id=canonical_rq_id,
                ro_id=canonical_ro_id,
                data_source_or_sample=sanitize_verified_citations(
                    row.data_source_or_sample, valid_bib_keys
                ),
                method_and_analysis=sanitize_verified_citations(
                    row.method_and_analysis, valid_bib_keys
                ),
                expected_output=sanitize_verified_citations(
                    row.expected_output, valid_bib_keys
                ),
            )
        )

    m = design.methodology
    sampling_clean = sanitize_verified_citations(
        m.sampling_and_data_collection, valid_bib_keys
    )
    if known_datasets_or_sample and known_datasets_or_sample.lower()[:20] not in sampling_clean.lower():
        sampling_clean = (
            f"Anchored to Specified Data/Sample ({known_datasets_or_sample}): {sampling_clean}"
        )

    clean_methodology = MethodologyDesign(
        overview_and_paradigm=sanitize_verified_citations(
            m.overview_and_paradigm, valid_bib_keys
        ),
        sampling_and_data_collection=sampling_clean,
        instruments_variables_or_architecture=sanitize_verified_citations(
            m.instruments_variables_or_architecture, valid_bib_keys
        ),
        analytical_techniques=sanitize_verified_citations(
            m.analytical_techniques, valid_bib_keys
        ),
        ethical_considerations=sanitize_verified_citations(
            m.ethical_considerations, valid_bib_keys
        ),
        risk_mitigation=sanitize_verified_citations(
            m.risk_mitigation, valid_bib_keys
        ),
    )

    paradigm_pos = _normalize_paradigm_positioning(
        design.paradigm_positioning,
        requested_paradigm,
        clean_methodology,
        valid_bib_keys,
    )
    if paradigm_pos.selected_paradigm == "interpretivism":
        clean_methodology = MethodologyDesign(
            overview_and_paradigm=scrub_positivist_metrics_for_interpretivism(
                clean_methodology.overview_and_paradigm
            ),
            sampling_and_data_collection=scrub_positivist_metrics_for_interpretivism(
                clean_methodology.sampling_and_data_collection
            ),
            instruments_variables_or_architecture=scrub_positivist_metrics_for_interpretivism(
                clean_methodology.instruments_variables_or_architecture
            ),
            analytical_techniques=scrub_positivist_metrics_for_interpretivism(
                clean_methodology.analytical_techniques
            ),
            ethical_considerations=clean_methodology.ethical_considerations,
            risk_mitigation=clean_methodology.risk_mitigation,
        )
        norm_matrix = [
            row.model_copy(
                update={
                    "method_and_analysis": scrub_positivist_metrics_for_interpretivism(
                        row.method_and_analysis
                    )
                }
            )
            for row in norm_matrix
        ]

    conceptual_fw = _normalize_conceptual_framework(
        design.conceptual_framework,
        paradigm_pos.selected_paradigm,
        theoretical_lens,
        norm_rqs,
        valid_bib_keys,
    )

    explicit_dur = (
        f"{int(grant_constraints['duration_months'])} months"
        if grant_constraints and grant_constraints.get("duration_months")
        else project_duration
    )
    total_months = parse_total_months(
        explicit_dur, design.gantt_tasks, design.milestones
    )
    if grant_constraints and grant_constraints.get("duration_months"):
        total_months = int(grant_constraints["duration_months"])

    ceiling_val, currency = parse_budget_ceiling_value(
        grant_constraints, rubric_budget_ceiling
    )
    team_kpis = (grant_constraints or {}).get("team_and_kpis")
    budget_items = _normalize_and_cap_budget_table(
        design.budget_table, ceiling_val, currency, team_kpis, valid_bib_keys
    )

    def _norm_ip_label(txt: str) -> str:
        return re.sub(
            r"\bAppendix\s+J\b(?:\s*\(\s*copyright[^)]*\))?",
            "MyIPO Voluntary Notification (Form CR-1)",
            txt,
            flags=re.IGNORECASE,
        )

    norm_milestones: list[MilestoneItem] = []
    for idx, ms in enumerate(design.milestones, start=1):
        tm = min(max(1, int(ms.target_month)), total_months)
        quarter = (tm - 1) // 3 + 1
        deliv_clean = _norm_ip_label(
            sanitize_verified_citations(ms.deliverable or ms.deliverables, valid_bib_keys)
        )
        kpi_clean = _norm_ip_label(
            sanitize_verified_citations(ms.kpi_metric or ms.kpi_link, valid_bib_keys)
        )
        norm_milestones.append(
            MilestoneItem(
                milestone_id=ms.milestone_id.strip() or f"M{idx}",
                title=_norm_ip_label(sanitize_verified_citations(ms.title, valid_bib_keys)),
                target_month=tm,
                deliverable=deliv_clean,
                kpi_metric=kpi_clean,
                target_period=f"Month {tm} (Q{quarter})",
                deliverables=deliv_clean,
                kpi_link=kpi_clean,
            )
        )

    raw_tasks = list(design.gantt_tasks)
    if raw_tasks:
        norm_tasks: list[GanttTask] = []
        for idx, t in enumerate(raw_tasks, start=1):
            s_m = min(max(1, int(t.start_month)), total_months)
            e_m = min(max(s_m, int(t.end_month)), total_months)
            norm_tasks.append(
                GanttTask(
                    task_id=t.task_id.strip() or f"T{idx}",
                    phase_name=sanitize_verified_citations(t.phase_name, valid_bib_keys),
                    task_name=sanitize_verified_citations(t.task_name, valid_bib_keys),
                    start_month=s_m,
                    end_month=e_m,
                    linked_ro=t.linked_ro.strip() or "RO1",
                )
            )
    else:
        norm_tasks = _synthesize_fallback_gantt_tasks(norm_matrix, total_months)

    raw_stages = list(design.detailed_flowchart_stages)
    if raw_stages:
        norm_stages: list[FlowchartStage] = []
        for idx, st in enumerate(raw_stages, start=1):
            norm_stages.append(
                FlowchartStage(
                    stage_number=idx,
                    phase_title=sanitize_verified_citations(
                        st.phase_title, valid_bib_keys
                    ),
                    linked_rqs_ros=st.linked_rqs_ros.strip()
                    or f"RQ{min(idx, len(norm_rqs))} / RO{min(idx, len(norm_ros))}",
                    inputs_and_data=sanitize_verified_citations(
                        st.inputs_and_data, valid_bib_keys
                    ),
                    methods_and_models=sanitize_verified_citations(
                        st.methods_and_models, valid_bib_keys
                    ),
                    validation_or_robustness=sanitize_verified_citations(
                        st.validation_or_robustness, valid_bib_keys
                    ),
                    key_outputs=sanitize_verified_citations(
                        st.key_outputs, valid_bib_keys
                    ),
                )
            )
    else:
        norm_stages = _synthesize_fallback_flowchart_stages(
            norm_matrix, clean_methodology
        )

    clean_problem = sanitize_verified_citations(design.problem_statement, valid_bib_keys)
    clean_flowchart = sanitize_flowchart_mermaid(design.flowchart_mermaid)
    clean_gantt = sanitize_gantt_mermaid(design.gantt_mermaid)

    return ResearchDesign(
        problem_statement=clean_problem,
        research_questions=norm_rqs,
        research_objectives=norm_ros,
        alignment_matrix=norm_matrix,
        methodology=clean_methodology,
        paradigm_positioning=paradigm_pos,
        conceptual_framework=conceptual_fw,
        budget_table=budget_items,
        gantt_tasks=norm_tasks,
        milestones=norm_milestones,
        detailed_flowchart_stages=norm_stages,
        flowchart_mermaid=clean_flowchart,
        gantt_mermaid=clean_gantt,
    )


def format_research_design_markdown(
    *,
    design: ResearchDesign,
    idea: ProjectIdea,
    rubric: GrantRubric,
    currency: str = "RM",
) -> str:
    """Render `research_design.md` with Conceptual Framework, Paradigm, 4 300-DPI PNGs, & Budget Table."""
    pos = design.paradigm_positioning
    cf = design.conceptual_framework

    lines: list[str] = [
        f"# Research Architecture & Design — {idea.title}",
        "",
        f"**Grant Scheme:** {rubric.grant_title} ({rubric.funding_agency})  ",
        f"**Project Duration:** {rubric.project_duration or '24 months'}  ",
        f"**Budget Ceiling:** {rubric.budget_ceiling or 'As per call guideline'}  ",
    ]
    if pos:
        rec_tag = " *(Auto-Recommended)*" if pos.was_auto_recommended else " *(Researcher-Specified)*"
        lines.append(f"**Research Paradigm:** `{pos.selected_paradigm}`{rec_tag}  ")
    if cf:
        lines.append(f"**Theoretical Lens:** {cf.theory_name}  ")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 1. Problem Statement",
            "",
            design.problem_statement,
            "",
            "## 2. Theoretical & Conceptual Framework",
            "",
        ]
    )
    if cf:
        lines.extend(
            [
                f"**Anchor Theory:** {cf.theory_name}",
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
            lines.extend(["", "### Hypotheses / Research Propositions"])
            for h in cf.propositions_or_hypotheses:
                lines.append(f"- {h}")

    lines.extend(["", "## 3. Research Questions (RQs)", ""])
    for rq in design.research_questions:
        lines.append(f"- **{rq.rq_id}:** {rq.question}")

    lines.extend(["", "## 4. Research Objectives (ROs)", ""])
    for ro in design.research_objectives:
        lines.append(f"- **{ro.ro_id}** *(maps to {ro.rq_id})*: {ro.objective}")

    lines.extend(
        [
            "",
            "## 5. RQ–RO–Method Alignment Matrix",
            "",
            "| RQ | RO | Data Source / Sample | Method & Analysis | Expected Output |",
            "| :---: | :---: | :--- | :--- | :--- |",
        ]
    )
    for row in design.alignment_matrix:
        d_src = row.data_source_or_sample.replace("|", "\\|")
        meth = row.method_and_analysis.replace("|", "\\|")
        out = row.expected_output.replace("|", "\\|")
        lines.append(f"| **{row.rq_id}** | **{row.ro_id}** | {d_src} | {meth} | {out} |")

    meth = design.methodology
    lines.extend(["", "## 6. Research Paradigm & Methodology", ""])
    if pos:
        lines.extend(
            [
                f"### 6.0 Philosophical Positioning (`{pos.selected_paradigm}`)",
                f"- **Ontology:** {pos.ontology}",
                f"- **Epistemology:** {pos.epistemology}",
                f"- **Methodological Fit:** {pos.methodological_fit_justification}",
                f"- **Rigor & Strand Protocol:** {pos.strand_design_or_rigor_protocol}",
                "",
            ]
        )

    lines.extend(
        [
            "### 6.1 Overview & Operational Logic",
            meth.overview_and_paradigm,
            "",
            "### 6.2 Sampling & Data Collection",
            meth.sampling_and_data_collection,
            "",
            "### 6.3 Instruments, Variables & System Architecture",
            meth.instruments_variables_or_architecture,
            "",
            "### 6.4 Analytical, Econometric & Qualitative Techniques",
            meth.analytical_techniques,
            "",
            "### 6.5 Ethical & Governance Considerations",
            meth.ethical_considerations,
            "",
            "### 6.6 Risk Assessment & Mitigation",
            meth.risk_mitigation,
            "",
            "## 7. Detailed Multi-Stage Research Flowchart",
            "",
            "![Detailed Research Methodology Flowchart](figures/research_flowchart.png)",
            "",
            "| Stage | Phase & Linked RQ/RO | Inputs & Data | Methods & Models | Validation & Robustness | Key Outputs |",
            "| :---: | :--- | :--- | :--- | :--- | :--- |",
        ]
    )

    for st in design.detailed_flowchart_stages:
        lines.append(
            f"| **Stage {st.stage_number}** | {st.phase_title.replace('|', '\\|')} (`{st.linked_rqs_ros}`) | "
            f"{st.inputs_and_data.replace('|', '\\|')} | "
            f"{st.methods_and_models.replace('|', '\\|')} | "
            f"{st.validation_or_robustness.replace('|', '\\|')} | "
            f"{st.key_outputs.replace('|', '\\|')} |"
        )

    lines.extend(
        [
            "",
            "```mermaid",
            design.flowchart_mermaid.strip(),
            "```",
            "",
            "## 8. Project Schedule, Gantt Timeline & Milestones Roadmap",
            "",
            "![Project Implementation Gantt Chart](figures/gantt_chart.png)",
            "",
            "```mermaid",
            design.gantt_mermaid.strip(),
            "```",
            "",
            "### Milestones & KPI Roadmap",
            "",
            "![Project Milestones & KPI Roadmap](figures/milestones_roadmap.png)",
            "",
            "| Milestone | Title | Target Month | Deliverable | KPI Metric |",
            "| :---: | :--- | :---: | :--- | :--- |",
        ]
    )

    for ms in design.milestones:
        t_clean = ms.title.replace("|", "\\|")
        deliv = (ms.deliverable or ms.deliverables).replace("|", "\\|")
        kpi = (ms.kpi_metric or ms.kpi_link).replace("|", "\\|")
        lines.append(
            f"| **{ms.milestone_id}** | {t_clean} | Month {ms.target_month} | {deliv} | {kpi} |"
        )

    if design.budget_table:
        total_amt = sum(b.amount for b in design.budget_table)
        lines.extend(
            [
                "",
                "## 9. Itemized Budget Allocation & Justification",
                "",
                f"| Budget Category / Vote | Allocation ({currency}) | Justification |",
                "| :--- | :---: | :--- |",
            ]
        )
        for b in design.budget_table:
            lines.append(
                f"| {b.category.replace('|', '\\|')} | {b.amount:,.2f} | "
                f"{b.justification.replace('|', '\\|')} |"
            )
        lines.append(f"| **Total Requested Budget** | **{total_amt:,.2f}** | Within scheme budget ceiling |")

    return "\n".join(lines).strip() + "\n"


def _resolve_architect_inputs(
    state: GraphState, project_dir: Path
) -> tuple[GrantRubric, ProjectIdea, str, str, set[str], list[dict[str, Any]]]:
    """Load Phase 1 artifacts & optional seed references from `GraphState` or `workspace/<project_id>/`."""
    rubric = state.get("grant_rubric")
    if rubric is None:
        rubric_path = project_dir / "grant_rubric.json"
        if rubric_path.exists():
            rubric = GrantRubric.model_validate_json(
                rubric_path.read_text(encoding="utf-8")
            )
        else:
            raise ValueError("Missing 'grant_rubric' in GraphState and workspace.")

    idea = state.get("selected_idea")
    if idea is None:
        idea_path = project_dir / "selected_idea.json"
        if idea_path.exists():
            idea = ProjectIdea.model_validate_json(idea_path.read_text(encoding="utf-8"))
        else:
            proposed = state.get("proposed_ideas") or []
            if proposed:
                idea = proposed[0]
            else:
                raise ValueError("Missing 'selected_idea' in GraphState and workspace.")

    lit_review_md = (state.get("lit_review_md") or "").strip()
    if not lit_review_md and (project_dir / "lit_review.md").exists():
        lit_review_md = (project_dir / "lit_review.md").read_text(encoding="utf-8")

    research_gap_md = (state.get("research_gap_md") or "").strip()
    if not research_gap_md and (project_dir / "research_gap.md").exists():
        research_gap_md = (project_dir / "research_gap.md").read_text(encoding="utf-8")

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

    seed_refs = list(state.get("seed_references") or [])
    if not seed_refs and (project_dir / "seed_references.json").exists():
        seed_refs = json.loads(
            (project_dir / "seed_references.json").read_text(encoding="utf-8")
        )

    return rubric, idea, lit_review_md, research_gap_md, valid_bib_keys, seed_refs


def _write_design_artifacts(
    project_dir: Path,
    design: ResearchDesign,
    idea: ProjectIdea,
    rubric: GrantRubric,
    currency: str = "RM",
) -> dict[str, Any]:
    """Persist JSON, Markdown, `.mmd` sources, and all 4 300-DPI PNG figures."""
    json_path = project_dir / "research_design.json"
    md_path = project_dir / "research_design.md"
    flowchart_path = project_dir / "flowchart.mmd"
    timeline_path = project_dir / "timeline.mmd"

    chosen_paradigm = (
        design.paradigm_positioning.selected_paradigm
        if design.paradigm_positioning
        else "positivism"
    )

    fig_paths = generate_all_project_figures(
        gantt_tasks=design.gantt_tasks,
        milestones=design.milestones,
        detailed_flowchart_stages=design.detailed_flowchart_stages,
        project_duration=rubric.project_duration,
        project_dir=project_dir,
        conceptual_framework=design.conceptual_framework,
        paradigm=chosen_paradigm,
        methodology=design.methodology,
        alignment_matrix=design.alignment_matrix,
    )

    design_dict = design.model_dump()
    design_md = format_research_design_markdown(
        design=design, idea=idea, rubric=rubric, currency=currency
    )

    json_path.write_text(
        json.dumps(design_dict, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(design_md, encoding="utf-8")
    flowchart_path.write_text(design.flowchart_mermaid, encoding="utf-8")
    timeline_path.write_text(design.gantt_mermaid, encoding="utf-8")

    return {
        "research_design": design_dict,
        "research_design_md": design_md,
        "flowchart_mmd": design.flowchart_mermaid,
        "timeline_mmd": design.gantt_mermaid,
        "research_design_json_path": str(json_path),
        "research_design_md_path": str(md_path),
        "flowchart_mmd_path": str(flowchart_path),
        "timeline_mmd_path": str(timeline_path),
        "conceptual_framework_png_path": str(fig_paths["conceptual_framework_png_path"]),
        "flowchart_png_path": str(fig_paths["flowchart_png_path"]),
        "gantt_png_path": str(fig_paths["gantt_png_path"]),
        "milestones_png_path": str(fig_paths["milestones_png_path"]),
        "design_approved": False,
        "current_stage": "design_review_hitl",
    }


def _build_architect_prompt(
    *,
    rubric: GrantRubric,
    idea: ProjectIdea,
    lit_review_md: str,
    research_gap_md: str,
    valid_bib_keys: set[str],
    seed_refs: list[dict[str, Any]],
    ctx: dict[str, Any],
    design_feedback: Optional[str] = None,
    previous_design: Optional[dict[str, Any]] = None,
) -> str:
    gc = ctx.get("grant_constraints") or {}
    duration = (
        f"{gc['duration_months']} months"
        if gc.get("duration_months")
        else (rubric.project_duration or "24 months")
    )
    ceiling_val, currency = parse_budget_ceiling_value(gc, rubric.budget_ceiling)
    ceiling_str = f"{currency}{ceiling_val:,.2f}" if ceiling_val else (rubric.budget_ceiling or "See guideline")
    kpis = (
        gc.get("team_and_kpis")
        or ", ".join(rubric.expected_outputs_kpis)
        or "Peer-reviewed publications and postgraduate talent"
    )
    criteria = "\n".join(
        f"- {c.name} ({c.weight or 'unweighted'}): {c.description}"
        for c in rubric.evaluation_criteria
    )
    allowed_keys_str = ", ".join(sorted(valid_bib_keys)) or "None"

    power_bench = compute_design_power_benchmark(
        paradigm=ctx.get("paradigm"),
        num_constructs=4,
        methodology_text=f"{idea.core_concept} {ctx.get('known_datasets_or_sample') or ''}",
    )

    blocks = [
        f"GRANT TITLE: {rubric.grant_title} ({rubric.funding_agency})",
        f"PROJECT DURATION: {duration} | BUDGET CEILING: {ceiling_str}",
        f"TEAM & EXPECTED KPIs: {kpis}",
        f"REQUESTED_PARADIGM: {ctx.get('paradigm') or 'None (auto-recommend the strongest paradigm with explicit justification)'}",
        f"THEORETICAL_LENS: {ctx.get('theoretical_lens') or 'None (propose & justify the strongest scholarly theory)'}",
        f"KNOWN_DATASETS_OR_SAMPLE: {ctx.get('known_datasets_or_sample') or 'Design realistic accessible datasets/sampling frame'}",
        *(
            [
                f"DETERMINISTIC POWER BENCHMARK (statsmodels): {power_bench['methodological_summary']}"
            ]
            if power_bench
            else []
        ),
        f"EVALUATION RUBRIC:\n{criteria or '- Scientific merit, novelty, and impact'}",
        "",
        f"SELECTED IDEA ({idea.idea_id}): {idea.title}",
        f"TARGET THEME: {idea.target_theme}",
        f"CORE CONCEPT: {idea.core_concept}",
        "",
        f"ALLOWED_BIBTEX_KEYS (cite ONLY from this list using \\cite{{key}}):\n{allowed_keys_str}",
    ]

    if seed_refs:
        blocks.extend(["", format_seed_references_for_prompt(seed_refs)])

    blocks.extend(
        [
            "",
            "=== APPROVED RESEARCH GAP ANALYSIS (research_gap.md) ===",
            research_gap_md,
            "",
            "=== VERIFIED LITERATURE SYNTHESIS (lit_review.md) ===",
            lit_review_md,
        ]
    )

    if previous_design is not None:
        blocks.extend(
            [
                "",
                "=== PREVIOUS RESEARCH DESIGN JSON ===",
                json.dumps(previous_design, indent=2, ensure_ascii=False),
            ]
        )

    if design_feedback and design_feedback.strip():
        blocks.extend(
            [
                "",
                "=== HUMAN REVIEWER DESIGN_FEEDBACK (incorporate thoroughly) ===",
                design_feedback.strip(),
            ]
        )

    return "\n".join(blocks)


def research_architect_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
) -> dict[str, Any]:
    """LangGraph node for Agent 3 (Research Architect)."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    (
        rubric,
        idea,
        lit_review_md,
        research_gap_md,
        valid_bib_keys,
        seed_refs,
    ) = _resolve_architect_inputs(state, project_dir)
    ctx = resolve_scholarly_context(state)
    feedback = state.get("design_feedback")

    model = llm or get_llm()
    structured_llm = model.with_structured_output(ResearchDesign)

    raw_design: ResearchDesign = structured_llm.invoke(
        [
            SystemMessage(content=RESEARCH_ARCHITECT_SYSTEM_PROMPT),
            HumanMessage(
                content=_build_architect_prompt(
                    rubric=rubric,
                    idea=idea,
                    lit_review_md=lit_review_md,
                    research_gap_md=research_gap_md,
                    valid_bib_keys=valid_bib_keys,
                    seed_refs=seed_refs,
                    ctx=ctx,
                    design_feedback=feedback,
                )
            ),
        ]
    )

    _, currency = parse_budget_ceiling_value(
        ctx["grant_constraints"], rubric.budget_ceiling
    )
    validated = validate_and_normalize_research_design(
        raw_design,
        valid_bib_keys,
        project_duration=rubric.project_duration,
        requested_paradigm=ctx["paradigm"],
        theoretical_lens=ctx["theoretical_lens"],
        known_datasets_or_sample=ctx["known_datasets_or_sample"],
        grant_constraints=ctx["grant_constraints"],
        rubric_budget_ceiling=rubric.budget_ceiling,
    )
    updates = _write_design_artifacts(
        project_dir, validated, idea, rubric, currency=currency
    )
    updates["project_id"] = project_id
    updates["grant_rubric"] = rubric
    updates["selected_idea"] = idea
    return updates


def refine_design_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
) -> dict[str, Any]:
    """Lightweight HITL Checkpoint 3 refinement node updating `research_design` & all 4 300-DPI PNGs."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    (
        rubric,
        idea,
        lit_review_md,
        research_gap_md,
        valid_bib_keys,
        seed_refs,
    ) = _resolve_architect_inputs(state, project_dir)
    ctx = resolve_scholarly_context(state)
    feedback = (state.get("design_feedback") or "").strip()

    previous_design = state.get("research_design")
    if previous_design is None and (project_dir / "research_design.json").exists():
        previous_design = json.loads(
            (project_dir / "research_design.json").read_text(encoding="utf-8")
        )

    model = llm or get_llm()
    structured_llm = model.with_structured_output(ResearchDesign)

    raw_design: ResearchDesign = structured_llm.invoke(
        [
            SystemMessage(content=REFINE_DESIGN_SYSTEM_PROMPT),
            HumanMessage(
                content=_build_architect_prompt(
                    rubric=rubric,
                    idea=idea,
                    lit_review_md=lit_review_md,
                    research_gap_md=research_gap_md,
                    valid_bib_keys=valid_bib_keys,
                    seed_refs=seed_refs,
                    ctx=ctx,
                    design_feedback=feedback,
                    previous_design=previous_design,
                )
            ),
        ]
    )

    _, currency = parse_budget_ceiling_value(
        ctx["grant_constraints"], rubric.budget_ceiling
    )
    validated = validate_and_normalize_research_design(
        raw_design,
        valid_bib_keys,
        project_duration=rubric.project_duration,
        requested_paradigm=ctx["paradigm"],
        theoretical_lens=ctx["theoretical_lens"],
        known_datasets_or_sample=ctx["known_datasets_or_sample"],
        grant_constraints=ctx["grant_constraints"],
        rubric_budget_ceiling=rubric.budget_ceiling,
    )
    return _write_design_artifacts(
        project_dir, validated, idea, rubric, currency=currency
    )
