"""Agent 6a: Compilable Overleaf-Ready LaTeX Proposal Exporter (`proposal.tex`, 300-DPI PNGs, & Overleaf ZIP)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Optional

from src.agents.lit_reviewer import extract_cite_keys
from src.agents.research_architect import (
    parse_bib_keys_from_file,
    validate_and_normalize_research_design,
)
from src.config import PROJECT_ROOT, get_project_workspace
from src.state import GrantRubric, GraphState, ProjectIdea, ResearchDesign
from src.tools.document_exporter import export_proposal_docx_and_pdf
from src.tools.figure_generator import generate_all_project_figures

TEMPLATE_PATH = PROJECT_ROOT / "src" / "templates" / "proposal_template.tex"

REQUIRED_FIGURE_FILES = (
    "conceptual_framework.png",
    "research_flowchart.png",
    "gantt_chart.png",
    "milestones_roadmap.png",
)


def escape_latex(text: str, *, valid_bib_keys: Optional[set[str]] = None) -> str:
    """Escape LaTeX special characters (`%`, `&`, `$`, `#`, `_`, `{`, `}`, `~`, `^`, `\\`) in plain text.

    Preserves intentional LaTeX commands (`\\cite{...}`, `\\ref{...}`, `\\label{...}`,
    `\\textbf{...}`, `\\emph{...}`, `\\textit{...}`, `\\texttt{...}`), Markdown bold/italic/code,
    and genuine math environments (`\\(...\\)`, `\\[...\\]`, and `$math$`).
    """
    if not text:
        return ""

    placeholders: list[str] = []

    def _stash(latex_fragment: str) -> str:
        idx = len(placeholders)
        placeholders.append(latex_fragment)
        return f"\x00LTXPH{idx}END\x00"

    working = text

    # 1. Protect display/inline LaTeX math environments \(...\), \[...\]
    working = re.sub(
        r"(\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\])",
        lambda m: _stash(m.group(1)),
        working,
    )

    # 2. Escape currency amounts like $100, US$55,000 FIRST so a single currency $
    #    never pairs up with an opening $ of a genuine inline math expression later on the same line!
    working = re.sub(
        r"\$(?=\s*\d)",
        lambda _: _stash("\\$"),
        working,
    )

    # 3. Protect genuine inline math $...$
    def _protect_dollar_math(m: re.Match[str]) -> str:
        inner = m.group(1)
        if any(
            tok in inner for tok in ("=", "<", ">", "\\", "^", "_", "+", "-")
        ) or re.match(r"^[A-Za-z]\s*$", inner):
            return _stash(f"${inner}$")
        return m.group(0)

    working = re.sub(r"\$([^$\n]{1,120})\$", _protect_dollar_math, working)

    # 4. Protect \ref{...} and \label{...}
    working = re.sub(
        r"\\(ref|label)\{([A-Za-z0-9_:-]+)\}",
        lambda m: _stash(f"\\{m.group(1)}{{{m.group(2)}}}"),
        working,
    )

    # 5. Protect \cite{...} (filtering to valid_bib_keys if provided)
    def _protect_cite(m: re.Match[str]) -> str:
        raw_keys = [
            k.strip().lstrip("@")
            for k in re.split(r"[,;]", m.group(1))
            if k.strip()
        ]
        if valid_bib_keys is not None:
            raw_keys = [k for k in raw_keys if k in valid_bib_keys]
        if not raw_keys:
            return ""
        return _stash(f"\\cite{{{', '.join(dict.fromkeys(raw_keys))}}}")

    working = re.sub(r"\\cite[a-zA-Z]*\{([^}]*)\}", _protect_cite, working)

    # 6. Protect explicit \textbf{...}, \emph{...}, \textit{...}, \texttt{...} while escaping inner text
    def _protect_formatted_cmd(m: re.Match[str]) -> str:
        cmd = m.group(1)
        inner_escaped = escape_latex(m.group(2), valid_bib_keys=valid_bib_keys)
        return _stash(f"\\{cmd}{{{inner_escaped}}}")

    working = re.sub(
        r"\\(textbf|emph|textit|texttt)\{([^{}]*)\}",
        _protect_formatted_cmd,
        working,
    )

    # 7. Convert inline Markdown `code`, **bold**, and *italic* into protected LaTeX commands
    working = re.sub(
        r"`([^`\n]+)`",
        lambda m: _stash(
            f"\\texttt{{{escape_latex(m.group(1), valid_bib_keys=valid_bib_keys)}}}"
        ),
        working,
    )
    working = re.sub(
        r"\*\*([^*\n]+)\*\*",
        lambda m: _stash(
            f"\\textbf{{{escape_latex(m.group(1), valid_bib_keys=valid_bib_keys)}}}"
        ),
        working,
    )
    working = re.sub(
        r"(?<!\*)\*([^*\n]+)\*(?!\*)",
        lambda m: _stash(
            f"\\emph{{{escape_latex(m.group(1), valid_bib_keys=valid_bib_keys)}}}"
        ),
        working,
    )

    # 8. Escape plain-text LaTeX special characters
    bs_token = "\x00LTXBS\x00"
    working = working.replace("\\", bs_token)
    working = working.replace("{", "\\{").replace("}", "\\}")
    working = working.replace("&", "\\&")
    working = working.replace("%", "\\%")
    working = working.replace("$", "\\$")
    working = working.replace("#", "\\#")
    working = working.replace("_", "\\_")
    working = working.replace("~", "\\textasciitilde{}")
    working = working.replace("^", "\\textasciicircum{}")
    working = working.replace(bs_token, "\\textbackslash{}")

    # 9. Restore protected LaTeX tokens
    for idx, fragment in enumerate(placeholders):
        working = working.replace(f"\x00LTXPH{idx}END\x00", fragment)

    return working


def check_balanced_latex_environments(tex_content: str) -> tuple[bool, str]:
    """Verify every `\\begin{env}` has a properly nested matching `\\end{env}`."""
    stack: list[str] = []
    for match in re.finditer(r"\\(begin|end)\{([A-Za-z0-9*]+)\}", tex_content):
        kind, env_name = match.group(1), match.group(2)
        if kind == "begin":
            stack.append(env_name)
        else:
            if not stack:
                return False, f"Unmatched \\end{{{env_name}}} with empty stack."
            top = stack.pop()
            if top != env_name:
                return (
                    False,
                    f"Mismatched environment: \\begin{{{top}}} closed by \\end{{{env_name}}}.",
                )
    if stack:
        return False, f"Unclosed LaTeX environment(s): {stack}"
    return True, "OK"


def render_figure_environment(
    *,
    rel_image_path: str,
    caption: str,
    label: str,
    valid_bib_keys: set[str],
) -> str:
    """Render an academic LaTeX `figure` environment with `\\includegraphics`, `\\caption`, & `\\label`."""
    escaped_caption = escape_latex(caption, valid_bib_keys=valid_bib_keys)
    return (
        "\\begin{figure}[htbp]\n"
        "  \\centering\n"
        f"  \\includegraphics[width=\\textwidth]{{{rel_image_path}}}\n"
        f"  \\caption{{{escaped_caption}}}\n"
        f"  \\label{{{label}}}\n"
        "\\end{figure}"
    )


def render_alignment_matrix_latex(
    alignment_matrix: list[dict[str, Any]],
    valid_bib_keys: set[str],
) -> str:
    """Render the RQ-RO-Method Alignment Matrix as a publication-grade `longtable` + `booktabs` table."""
    if not alignment_matrix:
        return ""

    lines = [
        "\\begin{longtable}{p{0.08\\textwidth}p{0.08\\textwidth}p{0.24\\textwidth}p{0.26\\textwidth}p{0.22\\textwidth}}",
        "\\caption{Research Question, Objective, and Methodology Alignment Matrix} \\\\",
        "\\toprule",
        "\\textbf{RQ} & \\textbf{RO} & \\textbf{Data / Sample} & \\textbf{Method \\& Analysis} & \\textbf{Expected Output} \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "\\textbf{RQ} & \\textbf{RO} & \\textbf{Data / Sample} & \\textbf{Method \\& Analysis} & \\textbf{Expected Output} \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endfoot",
    ]
    for row in alignment_matrix:
        rq = escape_latex(str(row.get("rq_id", "")), valid_bib_keys=valid_bib_keys)
        ro = escape_latex(str(row.get("ro_id", "")), valid_bib_keys=valid_bib_keys)
        data = escape_latex(
            str(row.get("data_source_or_sample", "")), valid_bib_keys=valid_bib_keys
        )
        meth = escape_latex(
            str(row.get("method_and_analysis", "")), valid_bib_keys=valid_bib_keys
        )
        out = escape_latex(
            str(row.get("expected_output", "")), valid_bib_keys=valid_bib_keys
        )
        lines.append(f"\\textbf{{{rq}}} & \\textbf{{{ro}}} & {data} & {meth} & {out} \\\\")
    lines.append("\\end{longtable}")
    return "\n".join(lines)


def render_milestones_latex(
    milestones: list[dict[str, Any]],
    valid_bib_keys: set[str],
) -> str:
    """Render project milestones as a `longtable` + `booktabs` LaTeX table."""
    if not milestones:
        return ""

    lines = [
        "\\begin{longtable}{p{0.08\\textwidth}p{0.22\\textwidth}p{0.14\\textwidth}p{0.24\\textwidth}p{0.20\\textwidth}}",
        "\\caption{Project Milestones, Deliverables, and KPI Mapping} \\\\",
        "\\toprule",
        "\\textbf{ID} & \\textbf{Milestone} & \\textbf{Target} & \\textbf{Deliverables} & \\textbf{Grant KPI Link} \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "\\textbf{ID} & \\textbf{Milestone} & \\textbf{Target} & \\textbf{Deliverables} & \\textbf{Grant KPI Link} \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endfoot",
    ]
    for ms in milestones:
        mid = escape_latex(
            str(ms.get("milestone_id", "")), valid_bib_keys=valid_bib_keys
        )
        title = escape_latex(str(ms.get("title", "")), valid_bib_keys=valid_bib_keys)
        raw_target = ms.get("target_period") or (
            f"Month {ms['target_month']}" if ms.get("target_month") else ""
        )
        period = escape_latex(str(raw_target), valid_bib_keys=valid_bib_keys)
        raw_deliv = ms.get("deliverable") or ms.get("deliverables") or ""
        deliv = escape_latex(str(raw_deliv), valid_bib_keys=valid_bib_keys)
        raw_kpi = ms.get("kpi_metric") or ms.get("kpi_link") or ""
        kpi = escape_latex(str(raw_kpi), valid_bib_keys=valid_bib_keys)
        lines.append(f"\\textbf{{{mid}}} & {title} & {period} & {deliv} & {kpi} \\\\")
    lines.append("\\end{longtable}")
    return "\n".join(lines)


def render_gantt_schedule_latex(
    timeline_mmd: str,
    valid_bib_keys: set[str],
) -> str:
    """Convert Mermaid `gantt` code into a clean `booktabs` `longtable` Project Schedule."""
    current_section = "General"
    rows: list[tuple[str, str, str]] = []

    for raw_line in timeline_mmd.splitlines():
        stripped = raw_line.strip()
        low = stripped.lower()
        if not stripped or low.startswith(
            ("gantt", "title ", "dateformat ", "axisformat ", "excludes ", "%%")
        ):
            continue
        if low.startswith("section "):
            current_section = stripped[8:].strip()
            continue
        if ":" in stripped:
            task_name, spec = stripped.split(":", 1)
            spec_clean = ", ".join(tok.strip() for tok in spec.split(",") if tok.strip())
            rows.append((current_section, task_name.strip(), spec_clean))

    if not rows:
        return ""

    lines = [
        "\\begin{longtable}{p{0.26\\textwidth}p{0.38\\textwidth}p{0.28\\textwidth}}",
        "\\caption{Project Implementation Schedule (Gantt Work Packages)} \\\\",
        "\\toprule",
        "\\textbf{Work Package / Phase} & \\textbf{Activity / Task} & \\textbf{Schedule Specification} \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "\\textbf{Work Package / Phase} & \\textbf{Activity / Task} & \\textbf{Schedule Specification} \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endfoot",
    ]
    for sec, task, spec in rows:
        lines.append(
            f"{escape_latex(sec, valid_bib_keys=valid_bib_keys)} & "
            f"{escape_latex(task, valid_bib_keys=valid_bib_keys)} & "
            f"\\texttt{{{escape_latex(spec, valid_bib_keys=valid_bib_keys)}}} \\\\"
        )
    lines.append("\\end{longtable}")
    return "\n".join(lines)


def _render_markdown_pipe_table(
    table_lines: list[str],
    valid_bib_keys: set[str],
) -> str:
    """Fallback converter turning a Markdown pipe table into a `booktabs` `longtable`."""
    parsed_rows: list[list[str]] = []
    for ln in table_lines:
        stripped = ln.strip().strip("|")
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", stripped)]
        if all(re.match(r"^:?-{2,}:?$", c) for c in cells if c):
            continue
        if cells:
            parsed_rows.append([c.replace("\\|", "|") for c in cells])

    if len(parsed_rows) < 2:
        return ""

    col_count = max(len(r) for r in parsed_rows)
    col_width = round(0.88 / max(1, col_count), 2)
    col_spec = "".join(f"p{{{col_width}\\textwidth}}" for _ in range(col_count))

    header = parsed_rows[0] + [""] * (col_count - len(parsed_rows[0]))
    header_tex = " & ".join(
        f"\\textbf{{{escape_latex(h, valid_bib_keys=valid_bib_keys)}}}" for h in header
    )

    lines = [
        f"\\begin{{longtable}}{{{col_spec}}}",
        "\\toprule",
        f"{header_tex} \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endfoot",
    ]
    for r in parsed_rows[1:]:
        padded = r + [""] * (col_count - len(r))
        row_tex = " & ".join(
            escape_latex(c, valid_bib_keys=valid_bib_keys) for c in padded
        )
        lines.append(f"{row_tex} \\\\")
    lines.append("\\end{longtable}")
    return "\n".join(lines)


def convert_proposal_markdown_to_latex_body(
    *,
    proposal_md: str,
    research_design: dict[str, Any],
    flowchart_mmd: str,
    timeline_mmd: str,
    valid_bib_keys: set[str],
) -> str:
    """Convert `proposal_final.md` + `research_design` into LaTeX sections with embedded 300-DPI PNG figures."""
    lines = proposal_md.splitlines()
    out: list[str] = []

    in_mermaid = False
    mermaid_buf: list[str] = []
    in_itemize = False
    in_enumerate = False
    table_buf: list[str] = []
    skip_metadata_header = True
    skip_verified_refs_section = False

    rendered_alignment = False
    rendered_milestones_table = False
    rendered_budget_table = False
    embedded_conceptual_fig = False
    embedded_flowchart_fig = False
    embedded_gantt_fig = False
    embedded_milestones_fig = False

    conceptual_fig_block = (
        "The theoretical lens, core constructs, and hypothesized structural relationships "
        "are depicted in Figure~\\ref{fig:conceptual}.\n\n"
        + render_figure_environment(
            rel_image_path="figures/conceptual_framework.png",
            caption="Theoretical and Conceptual Framework Linking Core Constructs and Propositions.",
            label="fig:conceptual",
            valid_bib_keys=valid_bib_keys,
        )
    )

    flowchart_fig_block = (
        "As illustrated in Figure~\\ref{fig:flowchart}, the multi-stage research architecture "
        "connects each Research Question and Objective to its sampling frame, analytical models, "
        "robustness checks, and scholarly deliverables.\n\n"
        + render_figure_environment(
            rel_image_path="figures/research_flowchart.png",
            caption="Multi-Stage Research Methodology, Analytical Models, and Validation Architecture.",
            label="fig:flowchart",
            valid_bib_keys=valid_bib_keys,
        )
    )

    gantt_fig_block = (
        "The phased work-package implementation schedule is presented in Figure~\\ref{fig:gantt}.\n\n"
        + render_figure_environment(
            rel_image_path="figures/gantt_chart.png",
            caption="Project Implementation Schedule and Work-Package Gantt Chart.",
            label="fig:gantt",
            valid_bib_keys=valid_bib_keys,
        )
    )

    milestones_fig_block = (
        "Key chronological project milestones, verification deliverables, and grant KPI targets "
        "are mapped across the timeline in Figure~\\ref{fig:milestones}.\n\n"
        + render_figure_environment(
            rel_image_path="figures/milestones_roadmap.png",
            caption="Project Milestones, Deliverables, and Grant KPI Roadmap.",
            label="fig:milestones",
            valid_bib_keys=valid_bib_keys,
        )
    )

    def _close_lists() -> None:
        nonlocal in_itemize, in_enumerate
        if in_itemize:
            out.append("\\end{itemize}")
            in_itemize = False
        if in_enumerate:
            out.append("\\end{enumerate}")
            in_enumerate = False

    def _flush_table() -> None:
        nonlocal table_buf, rendered_alignment, rendered_milestones_table, embedded_milestones_fig, rendered_budget_table
        if not table_buf:
            return
        joined_header = " ".join(table_buf[:2]).lower()
        if "data source" in joined_header and research_design.get("alignment_matrix"):
            out.append(
                render_alignment_matrix_latex(
                    research_design["alignment_matrix"], valid_bib_keys
                )
            )
            rendered_alignment = True
        elif "milestone" in joined_header and research_design.get("milestones"):
            if not embedded_milestones_fig:
                out.append(milestones_fig_block)
                embedded_milestones_fig = True
            out.append(
                render_milestones_latex(research_design["milestones"], valid_bib_keys)
            )
            rendered_milestones_table = True
        else:
            if "budget category" in joined_header:
                rendered_budget_table = True
            out.append(_render_markdown_pipe_table(table_buf, valid_bib_keys))
        table_buf = []

    for raw_line in lines:
        stripped = raw_line.strip()

        # Handle fenced ```mermaid blocks
        if stripped.startswith("```mermaid"):
            _close_lists()
            _flush_table()
            in_mermaid = True
            mermaid_buf = []
            continue
        if in_mermaid:
            if stripped.startswith("```"):
                in_mermaid = False
                mmd_code = "\n".join(mermaid_buf).strip()
                if mmd_code.lower().startswith("gantt"):
                    if not embedded_gantt_fig:
                        out.append(gantt_fig_block)
                        embedded_gantt_fig = True
                    out.append(
                        render_gantt_schedule_latex(
                            timeline_mmd or mmd_code, valid_bib_keys
                        )
                    )
                else:
                    if not embedded_flowchart_fig:
                        out.append(flowchart_fig_block)
                        embedded_flowchart_fig = True
            else:
                mermaid_buf.append(raw_line)
            continue

        if stripped.startswith("```"):
            continue

        if skip_metadata_header:
            if stripped.startswith("## "):
                skip_metadata_header = False
            else:
                continue

        # Handle Markdown image lines `![...](figures/...)` -> embed proper LaTeX figure once
        img_match = re.match(r"^!\[[^\]]*\]\(([^)]+)\)\s*$", stripped)
        if img_match:
            _close_lists()
            _flush_table()
            img_target = img_match.group(1).strip()
            if "conceptual_framework.png" in img_target and not embedded_conceptual_fig:
                out.append(conceptual_fig_block)
                embedded_conceptual_fig = True
            elif "research_flowchart.png" in img_target and not embedded_flowchart_fig:
                out.append(flowchart_fig_block)
                embedded_flowchart_fig = True
            elif "gantt_chart.png" in img_target and not embedded_gantt_fig:
                out.append(gantt_fig_block)
                embedded_gantt_fig = True
            elif "milestones_roadmap.png" in img_target and not embedded_milestones_fig:
                out.append(milestones_fig_block)
                embedded_milestones_fig = True
            continue

        if stripped.startswith("## "):
            _close_lists()
            _flush_table()
            sec_title = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", stripped[3:].strip())
            if "verified references cited" in sec_title.lower():
                skip_verified_refs_section = True
                continue
            skip_verified_refs_section = False
            out.append(
                f"\n\\section{{{escape_latex(sec_title, valid_bib_keys=valid_bib_keys)}}}"
            )
            continue

        if skip_verified_refs_section:
            continue

        if stripped.startswith("### "):
            _close_lists()
            _flush_table()
            sub_title = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", stripped[4:].strip())
            out.append(
                f"\n\\subsection{{{escape_latex(sub_title, valid_bib_keys=valid_bib_keys)}}}"
            )
            continue

        if stripped.startswith("#### "):
            _close_lists()
            _flush_table()
            subsub = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", stripped[5:].strip())
            out.append(
                f"\n\\subsubsection{{{escape_latex(subsub, valid_bib_keys=valid_bib_keys)}}}"
            )
            continue

        if re.match(r"^-{3,}$", stripped):
            _close_lists()
            _flush_table()
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            _close_lists()
            table_buf.append(stripped)
            continue
        else:
            _flush_table()

        if not stripped:
            _close_lists()
            out.append("")
            continue

        bullet_match = re.match(r"^[-*]\s+(.+)$", stripped)
        if bullet_match:
            if in_enumerate:
                out.append("\\end{enumerate}")
                in_enumerate = False
            if not in_itemize:
                out.append("\\begin{itemize}")
                in_itemize = True
            out.append(
                f"  \\item {escape_latex(bullet_match.group(1), valid_bib_keys=valid_bib_keys)}"
            )
            continue

        num_match = re.match(r"^\d+\.\s+(.+)$", stripped)
        if num_match:
            if in_itemize:
                out.append("\\end{itemize}")
                in_itemize = False
            if not in_enumerate:
                out.append("\\begin{enumerate}")
                in_enumerate = True
            out.append(
                f"  \\item {escape_latex(num_match.group(1), valid_bib_keys=valid_bib_keys)}"
            )
            continue

        _close_lists()
        out.append(escape_latex(stripped, valid_bib_keys=valid_bib_keys))

    _close_lists()
    _flush_table()

    # Guarantee all 4 figures + structured tables are embedded even if Markdown omitted any marker
    if not embedded_conceptual_fig:
        out.append("\n\\subsection{Theoretical \\& Conceptual Framework}")
        out.append(conceptual_fig_block)
    if not rendered_alignment and research_design.get("alignment_matrix"):
        out.append("\n\\subsection{RQ--RO--Methodology Alignment Matrix}")
        out.append(
            render_alignment_matrix_latex(
                research_design["alignment_matrix"], valid_bib_keys
            )
        )
    if not embedded_flowchart_fig:
        out.append("\n\\subsection{Research Architecture \\& Operational Flowchart}")
        out.append(flowchart_fig_block)
    if not embedded_gantt_fig:
        out.append("\n\\subsection{Project Implementation Gantt Schedule}")
        out.append(gantt_fig_block)
    if not embedded_milestones_fig:
        out.append("\n\\subsection{Project Milestones \\& KPI Roadmap}")
        out.append(milestones_fig_block)
    if not rendered_milestones_table and research_design.get("milestones"):
        out.append(
            render_milestones_latex(research_design["milestones"], valid_bib_keys)
        )
    if not rendered_budget_table and research_design.get("budget_table"):
        b_rows = [
            "| Category | Allocation | Justification |",
            "| :--- | :---: | :--- |",
        ] + [
            f"| {b.get('category', '')} | {float(b.get('amount', 0.0)):,.2f} | {b.get('justification', '')} |"
            for b in research_design["budget_table"]
        ]
        out.append("\n\\subsection{Itemized Budget Allocation}")
        out.append(_render_markdown_pipe_table(b_rows, valid_bib_keys))

    body = "\n".join(out)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return body


def _ensure_figures_present_on_disk(
    project_dir: Path,
    research_design: dict[str, Any],
    rubric: GrantRubric,
    valid_bib_keys: set[str],
) -> None:
    """Ensure all 3 300-DPI PNG files exist in `<project_dir>/figures/`, generating if missing."""
    figures_dir = project_dir / "figures"
    if all((figures_dir / fname).exists() for fname in REQUIRED_FIGURE_FILES):
        return

    if research_design:
        parsed_design = validate_and_normalize_research_design(
            ResearchDesign.model_validate(research_design),
            valid_bib_keys,
            project_duration=rubric.project_duration,
            rubric_budget_ceiling=rubric.budget_ceiling,
        )
        chosen_paradigm = (
            parsed_design.paradigm_positioning.selected_paradigm
            if parsed_design.paradigm_positioning
            else "positivism"
        )
        generate_all_project_figures(
            gantt_tasks=parsed_design.gantt_tasks,
            milestones=parsed_design.milestones,
            detailed_flowchart_stages=parsed_design.detailed_flowchart_stages,
            project_duration=rubric.project_duration,
            project_dir=project_dir,
            conceptual_framework=parsed_design.conceptual_framework,
            paradigm=chosen_paradigm,
            methodology=parsed_design.methodology,
            alignment_matrix=parsed_design.alignment_matrix,
        )
    else:
        generate_all_project_figures(
            gantt_tasks=[],
            milestones=[],
            detailed_flowchart_stages=[],
            project_duration=rubric.project_duration,
            project_dir=project_dir,
        )


def create_overleaf_bundle_zip(project_dir: Path) -> Path:
    """Create `proposal_overleaf_bundle.zip` containing `proposal.tex`, `references.bib`, & `figures/*.png`."""
    zip_path = project_dir / "proposal_overleaf_bundle.zip"
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        tex_file = project_dir / "proposal.tex"
        if tex_file.exists():
            zf.write(tex_file, arcname="proposal.tex")

        bib_file = project_dir / "references.bib"
        if bib_file.exists():
            zf.write(bib_file, arcname="references.bib")

        figures_dir = project_dir / "figures"
        if figures_dir.exists():
            for png_file in sorted(figures_dir.glob("*.png")):
                zf.write(png_file, arcname=f"figures/{png_file.name}")

    return zip_path


def build_readme_latex(project_id: str, pdf_compiled: bool) -> str:
    """Create `README_LATEX.md` explaining 1-click Overleaf ZIP upload & manual folder structure."""
    pdf_note = (
        "`proposal.pdf` was also automatically compiled locally via `pdflatex`."
        if pdf_compiled
        else "Local `pdflatex` compilation was skipped or unavailable — upload directly to Overleaf below."
    )
    return (
        f"# Overleaf & LaTeX Compilation Guide (`{project_id}`)\n\n"
        f"{pdf_note}\n\n"
        "## Option A: 1-Click Overleaf ZIP Upload (Recommended)\n"
        "1. Open [Overleaf](https://www.overleaf.com/) and click **New Project -> Upload Project**.\n"
        "2. Select `proposal_overleaf_bundle.zip` from this workspace folder.\n"
        "3. Overleaf will automatically unpack `proposal.tex`, `references.bib`, and all three "
        "300-DPI figures inside `figures/` and compile your PDF.\n\n"
        "## Option B: Manual File Upload to Overleaf\n"
        "Upload the following into an Overleaf project preserving the `figures/` subfolder:\n"
        "- `proposal.tex` (main document)\n"
        "- `references.bib` (verified BibTeX database)\n"
        "- `figures/conceptual_framework.png` (300-DPI theoretical & conceptual framework)\n"
        "- `figures/research_flowchart.png` (300-DPI multi-stage methodology architecture)\n"
        "- `figures/gantt_chart.png` (300-DPI phased Gantt schedule)\n"
        "- `figures/milestones_roadmap.png` (300-DPI milestone & KPI roadmap)\n\n"
        "## Local CLI Compilation (TeX Live / MiKTeX)\n"
        "```bash\n"
        "pdflatex -interaction=nonstopmode proposal.tex\n"
        "bibtex proposal\n"
        "pdflatex -interaction=nonstopmode proposal.tex\n"
        "pdflatex -interaction=nonstopmode proposal.tex\n"
        "```\n"
    )


def _try_compile_pdf(project_dir: Path) -> Optional[Path]:
    """Attempt local `pdflatex` (+ `bibtex`) compilation if installed; fail gracefully on error."""
    pdflatex_bin = shutil.which("pdflatex")
    if not pdflatex_bin:
        print("[LaTeX Exporter] 'pdflatex' not found on PATH — skipping local PDF compilation.")
        return None

    bibtex_bin = shutil.which("bibtex")
    try:
        subprocess.run(
            [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", "proposal.tex"],
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        if bibtex_bin and (project_dir / "references.bib").exists():
            subprocess.run(
                [bibtex_bin, "proposal"],
                cwd=str(project_dir),
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            for _ in range(2):
                subprocess.run(
                    [
                        pdflatex_bin,
                        "-interaction=nonstopmode",
                        "-halt-on-error",
                        "proposal.tex",
                    ],
                    cwd=str(project_dir),
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
        pdf_path = project_dir / "proposal.pdf"
        if pdf_path.exists():
            print(f"[LaTeX Exporter] Compiled PDF successfully: {pdf_path}")
            return pdf_path
    except Exception as exc:
        print(
            f"[LaTeX Exporter] Skipping local PDF build ({type(exc).__name__}); "
            "proposal.tex & proposal_overleaf_bundle.zip are ready for Overleaf."
        )
    return None


def latex_exporter_node(
    state: GraphState,
    *,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    """LangGraph node for Agent 6a: exports `proposal.tex`, `figures/*.png`, `proposal_overleaf_bundle.zip`, & `README_LATEX.md`."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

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

    proposal_md = (
        state.get("proposal_final_md")
        or state.get("current_proposal_md")
        or (
            (project_dir / "proposal_final.md").read_text(encoding="utf-8")
            if (project_dir / "proposal_final.md").exists()
            else (project_dir / "proposal_v1.md").read_text(encoding="utf-8")
        )
    )

    research_design = state.get("research_design")
    if not research_design:
        rd_file = project_dir / "research_design.json"
        research_design = (
            json.loads(rd_file.read_text(encoding="utf-8")) if rd_file.exists() else {}
        )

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

    bib_file = project_dir / "references.bib"
    valid_bib_keys = parse_bib_keys_from_file(bib_file)

    # Guarantee all 3 300-DPI PNG figures exist inside workspace/<project_id>/figures/
    _ensure_figures_present_on_disk(project_dir, research_design, rubric, valid_bib_keys)

    title_match = re.search(r"^#\s+(.+)$", proposal_md, flags=re.MULTILINE)
    raw_title = title_match.group(1).strip() if title_match else idea.title

    body_latex = convert_proposal_markdown_to_latex_body(
        proposal_md=proposal_md,
        research_design=research_design,
        flowchart_mmd=flowchart_mmd,
        timeline_mmd=timeline_mmd,
        valid_bib_keys=valid_bib_keys,
    )

    cited_keys = extract_cite_keys(body_latex)
    bib_block = (
        "\\bibliographystyle{unsrtnat}\n\\bibliography{references}"
        if (bib_file.exists() and cited_keys)
        else ""
    )

    template_tex = TEMPLATE_PATH.read_text(encoding="utf-8")
    rendered_tex = (
        template_tex.replace(
            "%%PROPOSAL_TITLE%%",
            escape_latex(raw_title, valid_bib_keys=valid_bib_keys),
        )
        .replace(
            "%%GRANT_SCHEME%%",
            escape_latex(rubric.grant_title, valid_bib_keys=valid_bib_keys),
        )
        .replace(
            "%%FUNDING_AGENCY%%",
            escape_latex(rubric.funding_agency, valid_bib_keys=valid_bib_keys),
        )
        .replace(
            "%%TARGET_THEME%%",
            escape_latex(idea.target_theme, valid_bib_keys=valid_bib_keys),
        )
        .replace(
            "%%PROJECT_DURATION%%",
            escape_latex(
                rubric.project_duration or "24 months", valid_bib_keys=valid_bib_keys
            ),
        )
        .replace(
            "%%BUDGET_CEILING%%",
            escape_latex(
                rubric.budget_ceiling or "Within scheme cap",
                valid_bib_keys=valid_bib_keys,
            ),
        )
        .replace("%%PROPOSAL_BODY%%", body_latex)
        .replace("%%BIBLIOGRAPHY_BLOCK%%", bib_block)
    )

    balanced, msg = check_balanced_latex_environments(rendered_tex)
    if not balanced:
        raise ValueError(f"Generated proposal.tex has unbalanced environments: {msg}")

    tex_path = project_dir / "proposal.tex"
    tex_path.write_text(rendered_tex, encoding="utf-8")

    bundle_zip_path = create_overleaf_bundle_zip(project_dir)
    latex_pdf_path = _try_compile_pdf(project_dir) if compile_pdf else None

    docx_path, direct_pdf_path = export_proposal_docx_and_pdf(
        project_dir,
        rubric=rubric,
        idea=idea,
        proposal_md=proposal_md,
        research_design=research_design,
        overwrite_pdf=(latex_pdf_path is None),
    )
    final_pdf_path = latex_pdf_path or direct_pdf_path

    readme_path = project_dir / "README_LATEX.md"
    readme_path.write_text(
        build_readme_latex(project_id, pdf_compiled=final_pdf_path is not None),
        encoding="utf-8",
    )

    return {
        "project_id": project_id,
        "proposal_tex_path": str(tex_path),
        "proposal_docx_path": str(docx_path),
        "proposal_pdf_path": str(final_pdf_path),
        "readme_latex_path": str(readme_path),
        "overleaf_bundle_zip_path": str(bundle_zip_path),
        "current_stage": "phase_3_complete",
    }
