"""Tests for direct Microsoft Word (`.docx` / Google Docs) and pure-Python PDF (`.pdf`) exports."""

from __future__ import annotations

from pathlib import Path

from docx import Document

from src.state import IMRaDManuscriptOutput, ResultFinding
from src.tools.document_exporter import (
    clean_academic_text_and_citations,
    export_manuscript_docx_and_pdf,
    export_proposal_docx_and_pdf,
    parse_bibtex_file,
)
from src.tools.pdf_parser import extract_text_from_pdf
from tests.test_phase3 import _seed_phase2_workspace


def test_bibtex_apa_citation_formatting_and_hallucination_stripping(tmp_path: Path) -> None:
    proj_dir = _seed_phase2_workspace(tmp_path / "ws", "cite_proj")
    bib_map = parse_bibtex_file(proj_dir / "references.bib")
    assert set(bib_map.keys()) == {"rostova_2023", "ibrahim2024smart"}

    cited: list[str] = []
    sample = (
        "Prior evidence \\cite{rostova_2023, ibrahim2024smart, hallucinated_9999} "
        "shows $\\beta_1 = 0.34, p \\le 0.01$ with 42\\% lower hazard."
    )
    cleaned = clean_academic_text_and_citations(sample, bib_map, cited)

    assert "Rostova" in cleaned and "2023" in cleaned
    assert "Ibrahim" in cleaned and "2024" in cleaned
    assert "hallucinated_9999" not in cleaned
    assert "β_1 = 0.34, p ≤ 0.01" in cleaned
    assert "42%" in cleaned
    assert cited == ["rostova_2023", "ibrahim2024smart"]


def test_export_proposal_and_manuscript_docx_and_direct_pdf(tmp_path: Path) -> None:
    proj_dir = _seed_phase2_workspace(tmp_path / "ws", "doc_export_proj")
    (proj_dir / "proposal_final.md").write_text(
        "# Smart Blended Equity Crowdfunding Architecture\n\n"
        "## 1. Executive Summary\n\n"
        "This proposal addresses ASEAN MSME capital gaps \\cite{rostova_2023, ibrahim2024smart}.\n\n"
        "## 2. Background & Theoretical Framework\n\n"
        "Grounded in **Signaling Theory** and *Mudarabah* risk-sharing ($\\beta = 0.28$).\n\n"
        "## 4. Research Questions, Objectives & Alignment Matrix\n\n"
        "- **RQ1:** How do syndicate signals reduce adverse selection?\n\n"
        "## 5. Comprehensive Research Methodology\n\n"
        "2SLS panel econometrics & incentivized lab-in-the-field experiment.\n\n"
        "## 6. Project Schedule, Gantt Chart & Milestones\n\n"
        "24-month work-package timeline.\n",
        encoding="utf-8",
    )

    # Ensure 300-DPI figures exist via latex_exporter helper so embedded images are tested too
    from src.agents.latex_exporter import latex_exporter_node

    out_p3 = latex_exporter_node(
        {"project_id": "doc_export_proj", "workspace_dir": str(tmp_path / "ws")},
        compile_pdf=False,
    )
    docx_path = Path(out_p3["proposal_docx_path"])
    pdf_path = Path(out_p3["proposal_pdf_path"])
    assert docx_path.exists() and docx_path.stat().st_size > 10_000
    assert pdf_path.exists() and pdf_path.stat().st_size > 5_000

    # Inspect Word (.docx) structure: headings, APA inline citations, tables, embedded figures, & References
    doc = Document(str(docx_path))
    full_docx_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Smart Blended Equity Crowdfunding Architecture" in full_docx_text
    assert "Rostova" in full_docx_text and "2023" in full_docx_text
    assert "References" in full_docx_text
    assert len(doc.tables) >= 2  # Metadata table + Alignment Matrix table
    assert len(doc.inline_shapes) >= 2  # Embedded 300-DPI PNG figures!

    # Inspect Direct PDF (.pdf) text via PyMuPDF
    pdf_text = extract_text_from_pdf(pdf_path, include_page_markers=False)
    assert "Smart Blended Equity Crowdfunding Architecture" in pdf_text
    assert "References" in pdf_text

    # Test Phase 4 IMRaD Manuscript Word & Direct PDF export
    ms = IMRaDManuscriptOutput(
        manuscript_title="Syndicate Signaling in ASEAN Equity Crowdfunding",
        running_head="Signaling in ASEAN Crowdfunding",
        abstract="Empirical analysis of 500 ASEAN equity crowdfunding offerings.",
        keywords=["crowdfunding", "signaling", "Islamic finance", "MSMEs"],
        introduction_md="Builds on \\cite{rostova_2023}.",
        methods_md="Panel 2SLS design \\cite{ibrahim2024smart}.",
        results_findings=[
            ResultFinding(
                finding_id="F1",
                linked_rq_ro="RQ1 / RO1",
                hypothesis_or_focus="Co-investment lifts completion",
                primary_result="+26.5% (p < 0.01)",
                validation_and_robustness="2SLS F = 34.2",
            ),
            ResultFinding(
                finding_id="F2",
                linked_rq_ro="RQ2 / RO2",
                hypothesis_or_focus="Mudarabah sharing lowers hazard",
                primary_result="HR = 0.71 (p < 0.01)",
                validation_and_robustness="Pre-trend p = 0.68",
            ),
            ResultFinding(
                finding_id="F3",
                linked_rq_ro="RQ3 / RO3",
                hypothesis_or_focus="Milestone escrow reduces moral hazard",
                primary_result="+18.2% productivity",
                validation_and_robustness="p = 0.005",
            ),
        ],
        results_md="Primary hypothesis supported.",
        discussion_md="Extends \\cite{rostova_2023, ibrahim2024smart}.",
        conclusion_md="Policy implications for ASEAN regulators.",
        declarations_md="Funded by KPT GET Grant.",
    )
    ms_docx, ms_pdf = export_manuscript_docx_and_pdf(
        proj_dir,
        manuscript=ms,
        target_journal="Journal of Business Venturing",
    )
    assert ms_docx.exists() and ms_docx.stat().st_size > 8_000
    assert ms_pdf.exists() and ms_pdf.stat().st_size > 4_000

    ms_doc_obj = Document(str(ms_docx))
    ms_docx_text = "\n".join(p.text for p in ms_doc_obj.paragraphs)
    assert "Syndicate Signaling in ASEAN Equity Crowdfunding" in ms_docx_text
    assert "Abstract" in ms_docx_text
    assert "References" in ms_docx_text
