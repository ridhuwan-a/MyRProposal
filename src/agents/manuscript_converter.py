"""Agent 6b (Phase 4): IMRaD Journal Manuscript Converter & Overleaf-Ready Manuscript LaTeX Exporter."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.latex_exporter import (
     _ensure_figures_present_on_disk,
    _render_markdown_pipe_table,
    check_balanced_latex_environments,
    escape_latex,
    render_alignment_matrix_latex,
    render_figure_environment,
)
from src.agents.lit_reviewer import extract_cite_keys, sanitize_verified_citations
from src.agents.proposal_drafter import verify_and_sanitize_proposal_citations
from src.agents.research_architect import parse_bib_keys_from_file
from src.config import PROJECT_ROOT, get_llm, get_project_workspace
from src.tools.document_exporter import export_manuscript_docx_and_pdf
from src.state import (
    GrantRubric,
    GraphState,
    IMRaDManuscriptOutput,
    ProjectIdea,
    ResultFinding,
)
from src.tools.figure_generator import generate_manuscript_findings_png

MANUSCRIPT_TEMPLATE_PATH = PROJECT_ROOT / "src" / "templates" / "manuscript_template.tex"

MANUSCRIPT_CONVERTER_SYSTEM_PROMPT = """You are Agent 6b (IMRaD Journal Manuscript Converter), a senior journal editor and Principal Investigator converting a funded research project and its outputs into a peer-review-ready academic journal manuscript following strict **IMRaD** structure:

1. **Genre & Tense Shift (Grant Proposal -> Journal Article):**
   - Transform prospective grant-proposal prose into rigorous present/past-tense journal scholarship (**Abstract, 1. Introduction, 2. Data and Methodology, 3. Results, 4. Discussion, 5. Conclusion, Declarations**).
   - Strip grant-administrative material: do NOT include grant Budget Justification tables, Gantt charts, or administrative milestone checklists inside the manuscript body (credit the grant solely inside `declarations_md` under Funding Acknowledgment).

2. **Scientific Integrity on Empirical Results (`RESEARCH_OUTPUTS_NOTES`):**
   - If the researcher provided empirical findings in `RESEARCH_OUTPUTS_NOTES`, ground `results_findings`, `results_md`, and `discussion_md` faithfully in those reported numbers, estimates, and outcomes.
   - If `RESEARCH_OUTPUTS_NOTES` is empty (e.g., Stage-1 Registered Report or pre-completion manuscript shell), structure expected findings clearly and tag uncollected numerical values with `[EMPIRICAL PLACEHOLDER]` — NEVER fabricate fake empirical data or p-values as completed facts.

3. **STRICT CITATION GUARDRAIL (ZERO HALLUCINATION POLICY):**
   - You may ONLY cite `\\cite{key}` entries present in `ALLOWED_BIBTEX_KEYS` (`references.bib`).
   - Do NOT include `\\cite{}` commands inside `abstract`.
   - Anchor `introduction_md`, `methods_md`, and `discussion_md` thoroughly in verified `\\cite{key}` literature."""


REFINE_MANUSCRIPT_SYSTEM_PROMPT = """You are Agent 6b revising an IMRaD journal manuscript based on Human-in-the-Loop feedback (`MANUSCRIPT_FEEDBACK`).
Incorporate every requested change thoroughly across the IMRaD sections and `results_findings` while maintaining:
- Strict journal IMRaD structure (no grant budget or Gantt schedule sections).
- Strict citation hygiene: ONLY cite `\\cite{key}` entries in `ALLOWED_BIBTEX_KEYS` (and zero citations inside `abstract`).
- Honest distinction between researcher-supplied empirical findings and `[EMPIRICAL PLACEHOLDER]` items."""


def _strip_all_cites_from_abstract(abstract_text: str) -> str:
    """Ensure journal `abstract` contains zero `\\cite{...}` or `[@...]` tags."""
    cleaned = re.sub(r"\\cite[a-zA-Z]*\{[^}]*\}", "", abstract_text)
    cleaned = re.sub(r"\[[^\[\]]*@[^\[\]]*\]", "", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _sanitize_imrad_output(
    raw: IMRaDManuscriptOutput,
    valid_bib_keys: set[str],
) -> IMRaDManuscriptOutput:
    """Enforce citation guardrails across every field of `IMRaDManuscriptOutput`."""
    clean_abstract = _strip_all_cites_from_abstract(raw.abstract)
    clean_intro = verify_and_sanitize_proposal_citations(
        raw.introduction_md, valid_bib_keys
    ).strip()
    clean_methods = verify_and_sanitize_proposal_citations(
        raw.methods_md, valid_bib_keys
    ).strip()
    clean_results = verify_and_sanitize_proposal_citations(
        raw.results_md, valid_bib_keys
    ).strip()
    clean_discussion = verify_and_sanitize_proposal_citations(
        raw.discussion_md, valid_bib_keys
    ).strip()
    clean_conclusion = verify_and_sanitize_proposal_citations(
        raw.conclusion_md, valid_bib_keys
    ).strip()
    clean_decl = verify_and_sanitize_proposal_citations(
        raw.declarations_md, valid_bib_keys
    ).strip()

    clean_findings = [
        ResultFinding(
            finding_id=f.finding_id.strip() or f"F{idx}",
            linked_rq_ro=f.linked_rq_ro.strip(),
            hypothesis_or_focus=sanitize_verified_citations(
                f.hypothesis_or_focus, valid_bib_keys
            ),
            primary_result=sanitize_verified_citations(
                f.primary_result, valid_bib_keys
            ),
            validation_and_robustness=sanitize_verified_citations(
                f.validation_and_robustness, valid_bib_keys
            ),
        )
        for idx, f in enumerate(raw.results_findings, start=1)
    ]

    return IMRaDManuscriptOutput(
        manuscript_title=sanitize_verified_citations(
            raw.manuscript_title, valid_bib_keys
        ),
        running_head=raw.running_head.strip()[:55],
        abstract=clean_abstract,
        keywords=[kw.strip() for kw in raw.keywords if kw.strip()][:6]
        or ["academic research", "methodology", "empirical analysis", "policy"],
        introduction_md=clean_intro,
        methods_md=clean_methods,
        results_findings=clean_findings,
        results_md=clean_results,
        discussion_md=clean_discussion,
        conclusion_md=clean_conclusion,
        declarations_md=clean_decl,
    )


def format_imrad_markdown(
    manuscript: IMRaDManuscriptOutput,
    target_journal: str,
    valid_bib_keys: set[str],
) -> str:
    """Assemble `manuscript_imrad.md` with IMRaD sections, findings table, & 300-DPI figures."""
    kw_str = "; ".join(manuscript.keywords)
    lines: list[str] = [
        f"# {manuscript.manuscript_title}",
        "",
        f"**Target Journal:** *{target_journal}*  ",
        f"**Running Head:** `{manuscript.running_head}`  ",
        "",
        "---",
        "",
        "## Abstract",
        "",
        manuscript.abstract,
        "",
        f"**Keywords:** {kw_str}",
        "",
        "---",
        "",
        "## 1. Introduction",
        "",
        manuscript.introduction_md,
        "",
        "## 2. Data and Methodology",
        "",
        manuscript.methods_md,
        "",
        "![Multi-Stage Study Architecture](figures/research_flowchart.png)",
        "",
        "## 3. Results",
        "",
        manuscript.results_md,
        "",
        "![Summary of Findings & Robustness Evidence](figures/manuscript_results_summary.png)",
        "",
        "### Summary of Empirical & Analytical Findings",
        "",
        "| ID | Linked RQ/RO | Hypothesis / Focus | Primary Result | Validation & Robustness |",
        "| :---: | :---: | :--- | :--- | :--- |",
    ]

    for f in manuscript.results_findings:
        lines.append(
            f"| **{f.finding_id}** | {f.linked_rq_ro.replace('|', '\\|')} | "
            f"{f.hypothesis_or_focus.replace('|', '\\|')} | "
            f"{f.primary_result.replace('|', '\\|')} | "
            f"{f.validation_and_robustness.replace('|', '\\|')} |"
        )

    lines.extend(
        [
            "",
            "## 4. Discussion",
            "",
            manuscript.discussion_md,
            "",
            "## 5. Conclusion",
            "",
            manuscript.conclusion_md,
            "",
            "## Declarations & Acknowledgments",
            "",
            manuscript.declarations_md,
        ]
    )

    assembled = "\n".join(lines).strip() + "\n"
    return verify_and_sanitize_proposal_citations(assembled, valid_bib_keys)


def _resolve_phase4_inputs(
    state: GraphState, project_dir: Path
) -> tuple[GrantRubric, ProjectIdea, dict[str, Any], str, str, set[str]]:
    """Resolve Phase 1-3 artifacts from `GraphState` or `workspace/<project_id>/`."""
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

    research_design = state.get("research_design")
    if not research_design:
        rd_file = project_dir / "research_design.json"
        research_design = (
            json.loads(rd_file.read_text(encoding="utf-8")) if rd_file.exists() else {}
        )

    lit_review_md = state.get("lit_review_md") or (
        (project_dir / "lit_review.md").read_text(encoding="utf-8")
        if (project_dir / "lit_review.md").exists()
        else ""
    )

    proposal_source_md = (
        state.get("proposal_final_md")
        or state.get("current_proposal_md")
        or state.get("proposal_v1_md")
        or (
            (project_dir / "proposal_final.md").read_text(encoding="utf-8")
            if (project_dir / "proposal_final.md").exists()
            else (project_dir / "proposal_v1.md").read_text(encoding="utf-8")
        )
    )

    bib_file = project_dir / "references.bib"
    valid_bib_keys = parse_bib_keys_from_file(bib_file)

    return (
        rubric,
        idea,
        research_design,
        lit_review_md,
        proposal_source_md,
        valid_bib_keys,
    )


def _build_manuscript_prompt(
    *,
    rubric: GrantRubric,
    idea: ProjectIdea,
    research_design: dict[str, Any],
    lit_review_md: str,
    proposal_source_md: str,
    target_journal: str,
    research_outputs_notes: str,
    valid_bib_keys: set[str],
    manuscript_feedback: Optional[str] = None,
    previous_manuscript: Optional[dict[str, Any]] = None,
) -> str:
    outputs_section = (
        research_outputs_notes.strip()
        if research_outputs_notes.strip()
        else (
            "NO EMPIRICAL RESULTS SUPPLIED YET — generate a Stage-1 Registered-Report / "
            "pre-completion IMRaD manuscript marking uncollected numerical estimates with "
            "'[EMPIRICAL PLACEHOLDER]'."
        )
    )

    blocks = [
        f"TARGET JOURNAL: {target_journal}",
        f"FUNDING ACKNOWLEDGMENT SOURCE: {rubric.grant_title} ({rubric.funding_agency}, {rubric.program_or_call_id or 'Grant Scheme'})",
        f"CORE RESEARCH TOPIC: {idea.title}",
        "",
        f"ALLOWED_BIBTEX_KEYS (cite ONLY from this exact list via \\cite{{key}}; NO citations in abstract):\n"
        f"{', '.join(sorted(valid_bib_keys)) or 'None'}",
        "",
        "=== RESEARCH_OUTPUTS_NOTES (Empirical / Analytical Findings from Researcher) ===",
        outputs_section,
        "",
        "=== APPROVED RESEARCH DESIGN JSON ===",
        json.dumps(research_design, indent=2, ensure_ascii=False),
        "",
        "=== PEER-REVIEWED GRANT PROPOSAL SOURCE ===",
        proposal_source_md,
        "",
        "=== VERIFIED LITERATURE SYNTHESIS ===",
        lit_review_md,
    ]

    if previous_manuscript is not None:
        blocks.extend(
            [
                "",
                "=== PREVIOUS IMRAD MANUSCRIPT JSON ===",
                json.dumps(previous_manuscript, indent=2, ensure_ascii=False),
            ]
        )

    if manuscript_feedback and manuscript_feedback.strip():
        blocks.extend(
            [
                "",
                "=== HUMAN RESEARCHER MANUSCRIPT_FEEDBACK (incorporate thoroughly) ===",
                manuscript_feedback.strip(),
            ]
        )

    return "\n".join(blocks)


def _persist_manuscript_artifacts(
    project_dir: Path,
    manuscript: IMRaDManuscriptOutput,
    target_journal: str,
    valid_bib_keys: set[str],
) -> dict[str, Any]:
    """Write `manuscript_imrad.json`, `manuscript_imrad.md`, & 300-DPI `figures/manuscript_results_summary.png`."""
    results_png_path = generate_manuscript_findings_png(
        manuscript.results_findings,
        project_dir / "figures" / "manuscript_results_summary.png",
    )

    manuscript_dict = manuscript.model_dump()
    manuscript_md = format_imrad_markdown(manuscript, target_journal, valid_bib_keys)

    json_path = project_dir / "manuscript_imrad.json"
    md_path = project_dir / "manuscript_imrad.md"

    json_path.write_text(
        json.dumps(manuscript_dict, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(manuscript_md, encoding="utf-8")

    return {
        "target_journal": target_journal,
        "manuscript_data": manuscript_dict,
        "manuscript_md": manuscript_md,
        "manuscript_json_path": str(json_path),
        "manuscript_md_path": str(md_path),
        "manuscript_results_png_path": str(results_png_path),
        "manuscript_approved": False,
        "current_stage": "manuscript_review_hitl",
    }


def manuscript_converter_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
) -> dict[str, Any]:
    """Agent 6b node: converts grant proposal + research outputs into an IMRaD journal manuscript."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    (
        rubric,
        idea,
        research_design,
        lit_review_md,
        proposal_source_md,
        valid_bib_keys,
    ) = _resolve_phase4_inputs(state, project_dir)

    target_journal = (
        (state.get("target_journal") or "").strip()
        or "Peer-Reviewed International Academic Journal"
    )
    outputs_notes = state.get("research_outputs_notes") or ""

    # Ensure `figures/research_flowchart.png` exists for Methodology inclusion
    _ensure_figures_present_on_disk(project_dir, research_design, rubric, valid_bib_keys)

    model = llm or get_llm()
    structured_llm = model.with_structured_output(IMRaDManuscriptOutput)

    raw_ms: IMRaDManuscriptOutput = structured_llm.invoke(
        [
            SystemMessage(content=MANUSCRIPT_CONVERTER_SYSTEM_PROMPT),
            HumanMessage(
                content=_build_manuscript_prompt(
                    rubric=rubric,
                    idea=idea,
                    research_design=research_design,
                    lit_review_md=lit_review_md,
                    proposal_source_md=proposal_source_md,
                    target_journal=target_journal,
                    research_outputs_notes=outputs_notes,
                    valid_bib_keys=valid_bib_keys,
                )
            ),
        ]
    )

    clean_ms = _sanitize_imrad_output(raw_ms, valid_bib_keys)
    updates = _persist_manuscript_artifacts(
        project_dir, clean_ms, target_journal, valid_bib_keys
    )
    updates["project_id"] = project_id
    return updates


def refine_manuscript_node(
    state: GraphState,
    *,
    llm: Optional[Any] = None,
) -> dict[str, Any]:
    """HITL Checkpoint 5 refinement node updating `manuscript_imrad.md` & findings PNG."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    (
        rubric,
        idea,
        research_design,
        lit_review_md,
        proposal_source_md,
        valid_bib_keys,
    ) = _resolve_phase4_inputs(state, project_dir)

    target_journal = (
        (state.get("target_journal") or "").strip()
        or "Peer-Reviewed International Academic Journal"
    )
    outputs_notes = state.get("research_outputs_notes") or ""
    feedback = (state.get("manuscript_feedback") or "").strip()

    prev_ms = state.get("manuscript_data")
    if prev_ms is None and (project_dir / "manuscript_imrad.json").exists():
        prev_ms = json.loads(
            (project_dir / "manuscript_imrad.json").read_text(encoding="utf-8")
        )

    model = llm or get_llm()
    structured_llm = model.with_structured_output(IMRaDManuscriptOutput)

    raw_ms: IMRaDManuscriptOutput = structured_llm.invoke(
        [
            SystemMessage(content=REFINE_MANUSCRIPT_SYSTEM_PROMPT),
            HumanMessage(
                content=_build_manuscript_prompt(
                    rubric=rubric,
                    idea=idea,
                    research_design=research_design,
                    lit_review_md=lit_review_md,
                    proposal_source_md=proposal_source_md,
                    target_journal=target_journal,
                    research_outputs_notes=outputs_notes,
                    valid_bib_keys=valid_bib_keys,
                    manuscript_feedback=feedback,
                    previous_manuscript=prev_ms,
                )
            ),
        ]
    )

    clean_ms = _sanitize_imrad_output(raw_ms, valid_bib_keys)
    return _persist_manuscript_artifacts(
        project_dir, clean_ms, target_journal, valid_bib_keys
    )


def _render_findings_latex_table(
    findings: list[dict[str, Any]],
    valid_bib_keys: set[str],
) -> str:
    """Render `results_findings` as a publication-grade `booktabs` `longtable`."""
    if not findings:
        return ""
    lines = [
        "\\begin{longtable}{p{0.07\\textwidth}p{0.12\\textwidth}p{0.23\\textwidth}p{0.26\\textwidth}p{0.20\\textwidth}}",
        "\\caption{Summary of IMRaD Empirical and Analytical Findings} \\\\",
        "\\toprule",
        "\\textbf{ID} & \\textbf{RQ/RO} & \\textbf{Hypothesis / Inquiry} & \\textbf{Primary Result} & \\textbf{Robustness / Validation} \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "\\textbf{ID} & \\textbf{RQ/RO} & \\textbf{Hypothesis / Inquiry} & \\textbf{Primary Result} & \\textbf{Robustness / Validation} \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endfoot",
    ]
    for f in findings:
        fid = escape_latex(str(f.get("finding_id", "")), valid_bib_keys=valid_bib_keys)
        rqro = escape_latex(str(f.get("linked_rq_ro", "")), valid_bib_keys=valid_bib_keys)
        hyp = escape_latex(
            str(f.get("hypothesis_or_focus", "")), valid_bib_keys=valid_bib_keys
        )
        res = escape_latex(
            str(f.get("primary_result", "")), valid_bib_keys=valid_bib_keys
        )
        rob = escape_latex(
            str(f.get("validation_and_robustness", "")), valid_bib_keys=valid_bib_keys
        )
        lines.append(f"\\textbf{{{fid}}} & {rqro} & {hyp} & {res} & {rob} \\\\")
    lines.append("\\end{longtable}")
    return "\n".join(lines)


def _convert_markdown_block_to_latex(
    md_block: str,
    valid_bib_keys: set[str],
) -> str:
    """Convert an individual IMRaD section's Markdown prose/lists/subheadings into LaTeX."""
    out: list[str] = []
    in_itemize = False
    in_enumerate = False
    table_buf: list[str] = []

    def _close_lists() -> None:
        nonlocal in_itemize, in_enumerate
        if in_itemize:
            out.append("\\end{itemize}")
            in_itemize = False
        if in_enumerate:
            out.append("\\end{enumerate}")
            in_enumerate = False

    def _flush_tbl() -> None:
        nonlocal table_buf
        if table_buf:
            out.append(_render_markdown_pipe_table(table_buf, valid_bib_keys))
            table_buf = []

    for raw_line in md_block.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```") or re.match(r"^!\[[^\]]*\]\([^)]+\)\s*$", stripped):
            continue
        if stripped.startswith("### "):
            _close_lists()
            _flush_tbl()
            sub = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", stripped[4:].strip())
            out.append(
                f"\n\\subsection{{{escape_latex(sub, valid_bib_keys=valid_bib_keys)}}}"
            )
            continue
        if stripped.startswith("#### "):
            _close_lists()
            _flush_tbl()
            subsub = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", stripped[5:].strip())
            out.append(
                f"\n\\subsubsection{{{escape_latex(subsub, valid_bib_keys=valid_bib_keys)}}}"
            )
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            _close_lists()
            table_buf.append(stripped)
            continue
        else:
            _flush_tbl()

        if not stripped:
            _close_lists()
            out.append("")
            continue

        b_match = re.match(r"^[-*]\s+(.+)$", stripped)
        if b_match:
            if in_enumerate:
                out.append("\\end{enumerate}")
                in_enumerate = False
            if not in_itemize:
                out.append("\\begin{itemize}")
                in_itemize = True
            out.append(
                f"  \\item {escape_latex(b_match.group(1), valid_bib_keys=valid_bib_keys)}"
            )
            continue

        n_match = re.match(r"^\d+\.\s+(.+)$", stripped)
        if n_match:
            if in_itemize:
                out.append("\\end{itemize}")
                in_itemize = False
            if not in_enumerate:
                out.append("\\begin{enumerate}")
                in_enumerate = True
            out.append(
                f"  \\item {escape_latex(n_match.group(1), valid_bib_keys=valid_bib_keys)}"
            )
            continue

        _close_lists()
        out.append(escape_latex(stripped, valid_bib_keys=valid_bib_keys))

    _close_lists()
    _flush_tbl()
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def create_manuscript_overleaf_zip(project_dir: Path) -> Path:
    """Create `manuscript_overleaf_bundle.zip` (`manuscript.tex`, `references.bib`, & manuscript PNGs)."""
    zip_path = project_dir / "manuscript_overleaf_bundle.zip"
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        ms_tex = project_dir / "manuscript.tex"
        if ms_tex.exists():
            zf.write(ms_tex, arcname="manuscript.tex")

        bib_file = project_dir / "references.bib"
        if bib_file.exists():
            zf.write(bib_file, arcname="references.bib")

        for fig_name in ("research_flowchart.png", "manuscript_results_summary.png"):
            fig_path = project_dir / "figures" / fig_name
            if fig_path.exists():
                zf.write(fig_path, arcname=f"figures/{fig_name}")

    return zip_path


def _try_compile_manuscript_pdf(project_dir: Path) -> Optional[Path]:
    pdflatex_bin = shutil.which("pdflatex")
    if not pdflatex_bin:
        return None
    bibtex_bin = shutil.which("bibtex")
    try:
        subprocess.run(
            [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", "manuscript.tex"],
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        if bibtex_bin and (project_dir / "references.bib").exists():
            subprocess.run(
                [bibtex_bin, "manuscript"],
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
                        "manuscript.tex",
                    ],
                    cwd=str(project_dir),
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
        pdf_path = project_dir / "manuscript.pdf"
        if pdf_path.exists():
            return pdf_path
    except Exception:
        pass
    return None


def manuscript_latex_exporter_node(
    state: GraphState,
    *,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    """Export approved IMRaD journal manuscript to `manuscript.tex` & `manuscript_overleaf_bundle.zip`."""
    project_id = state.get("project_id") or state.get("thread_id") or "default_project"
    project_dir = get_project_workspace(project_id, workspace_dir=state.get("workspace_dir"))

    rubric, _, research_design, _, _, valid_bib_keys = _resolve_phase4_inputs(
        state, project_dir
    )

    ms_raw = state.get("manuscript_data")
    if not ms_raw:
        ms_raw = json.loads(
            (project_dir / "manuscript_imrad.json").read_text(encoding="utf-8")
        )
    ms = IMRaDManuscriptOutput.model_validate(ms_raw)

    target_journal = (
        (state.get("target_journal") or "").strip()
        or "Peer-Reviewed International Academic Journal"
    )

    # Guarantee both manuscript PNG figures exist on disk
    _ensure_figures_present_on_disk(project_dir, research_design, rubric, valid_bib_keys)
    results_png = project_dir / "figures" / "manuscript_results_summary.png"
    if not results_png.exists():
        generate_manuscript_findings_png(ms.results_findings, results_png)

    body_sections: list[str] = [
        "\\section{Introduction}",
        _convert_markdown_block_to_latex(ms.introduction_md, valid_bib_keys),
        "",
        "\\section{Data and Methodology}",
        _convert_markdown_block_to_latex(ms.methods_md, valid_bib_keys),
        "",
        "The multi-stage empirical and analytical study architecture is depicted in Figure~\\ref{fig:ms_flowchart}.",
        "",
        render_figure_environment(
            rel_image_path="figures/research_flowchart.png",
            caption="Multi-Stage Study Design, Empirical Identification, and Validation Architecture.",
            label="fig:ms_flowchart",
            valid_bib_keys=valid_bib_keys,
        ),
    ]

    if research_design.get("alignment_matrix"):
        body_sections.extend(
            [
                "",
                render_alignment_matrix_latex(
                    research_design["alignment_matrix"], valid_bib_keys
                ),
            ]
        )

    body_sections.extend(
        [
            "",
            "\\section{Results}",
            _convert_markdown_block_to_latex(ms.results_md, valid_bib_keys),
            "",
            "Figure~\\ref{fig:ms_results} and the accompanying summary table synthesize the primary findings and robustness checks across all research questions.",
            "",
            render_figure_environment(
                rel_image_path="figures/manuscript_results_summary.png",
                caption="Summary of IMRaD Empirical Findings, Effect Estimates, and Robustness Checks.",
                label="fig:ms_results",
                valid_bib_keys=valid_bib_keys,
            ),
            "",
            _render_findings_latex_table(
                [f.model_dump() for f in ms.results_findings], valid_bib_keys
            ),
            "",
            "\\section{Discussion}",
            _convert_markdown_block_to_latex(ms.discussion_md, valid_bib_keys),
            "",
            "\\section{Conclusion}",
            _convert_markdown_block_to_latex(ms.conclusion_md, valid_bib_keys),
            "",
            "\\section*{Declarations and Funding Acknowledgment}",
            _convert_markdown_block_to_latex(ms.declarations_md, valid_bib_keys),
        ]
    )

    body_latex = "\n".join(body_sections).strip()
    cited_keys = extract_cite_keys(body_latex)
    bib_file = project_dir / "references.bib"
    bib_block = (
        "\\bibliographystyle{unsrtnat}\n\\bibliography{references}"
        if (bib_file.exists() and cited_keys)
        else ""
    )

    template_tex = MANUSCRIPT_TEMPLATE_PATH.read_text(encoding="utf-8")
    rendered_tex = (
        template_tex.replace(
            "%%MANUSCRIPT_TITLE%%",
            escape_latex(ms.manuscript_title, valid_bib_keys=valid_bib_keys),
        )
        .replace(
            "%%TARGET_JOURNAL%%",
            escape_latex(target_journal, valid_bib_keys=valid_bib_keys),
        )
        .replace(
            "%%RUNNING_HEAD%%",
            escape_latex(ms.running_head, valid_bib_keys=valid_bib_keys),
        )
        .replace(
            "%%ABSTRACT_TEXT%%",
            escape_latex(ms.abstract, valid_bib_keys=valid_bib_keys),
        )
        .replace(
            "%%KEYWORDS_LINE%%",
            escape_latex("; ".join(ms.keywords), valid_bib_keys=valid_bib_keys),
        )
        .replace("%%MANUSCRIPT_BODY%%", body_latex)
        .replace("%%BIBLIOGRAPHY_BLOCK%%", bib_block)
    )

    balanced, msg = check_balanced_latex_environments(rendered_tex)
    if not balanced:
        raise ValueError(f"Generated manuscript.tex has unbalanced environments: {msg}")

    tex_path = project_dir / "manuscript.tex"
    tex_path.write_text(rendered_tex, encoding="utf-8")

    zip_path = create_manuscript_overleaf_zip(project_dir)
    latex_pdf_path = _try_compile_manuscript_pdf(project_dir) if compile_pdf else None

    docx_path, direct_pdf_path = export_manuscript_docx_and_pdf(
        project_dir,
        manuscript=ms,
        target_journal=target_journal,
        research_design=research_design,
        overwrite_pdf=(latex_pdf_path is None),
    )
    final_pdf_path = latex_pdf_path or direct_pdf_path

    readme_path = project_dir / "README_MANUSCRIPT_LATEX.md"
    readme_path.write_text(
        f"# IMRaD Journal Manuscript Overleaf Guide (`{project_id}`)\n\n"
        "## 1-Click Upload to Overleaf\n"
        "1. Open [Overleaf](https://www.overleaf.com/) -> **New Project -> Upload Project**.\n"
        "2. Select `manuscript_overleaf_bundle.zip` (includes `manuscript.tex`, `references.bib`, "
        "`figures/research_flowchart.png`, and `figures/manuscript_results_summary.png`).\n"
        "3. Set `manuscript.tex` as the main document and click **Recompile** (`pdfLaTeX`).\n",
        encoding="utf-8",
    )

    return {
        "project_id": project_id,
        "manuscript_tex_path": str(tex_path),
        "manuscript_docx_path": str(docx_path),
        "manuscript_pdf_path": str(final_pdf_path),
        "readme_manuscript_path": str(readme_path),
        "manuscript_overleaf_zip_path": str(zip_path),
        "current_stage": "phase_4_complete",
    }
