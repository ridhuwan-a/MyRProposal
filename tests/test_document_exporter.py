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


def test_targeted_quality_and_polish_pass_end_to_end(tmp_path: Path) -> None:
    """Verify citation catalog/foundational enrichment, punctuation cleanup, interpretivist kappa ban,
    merged metadata table, exact subheading figure placement (5.1 & 6.1), backtick stripping, Vot deduplication,
    100% inline-matched APA References, and non-clipping 300-DPI figures."""
    import json

    from src.agents.lit_reviewer import (
        build_annotated_reference_catalog,
        sanitize_verified_citations,
    )
    from src.agents.proposal_drafter import (
        assemble_proposal_markdown,
        ensure_foundational_citations,
    )
    from src.agents.research_architect import validate_and_normalize_research_design
    from src.state import (
        BudgetLineItem,
        ConceptualFramework,
        ConstructOrDimension,
        GrantRubric,
        MilestoneItem,
        PaperRecord,
        ParadigmPositioning,
        ProjectIdea,
        ProposalDraftOutput,
        ResearchDesign,
    )
    from src.tools.document_exporter import _build_proposal_blocks
    from src.tools.figure_generator import (
        generate_all_project_figures,
        generate_conceptual_framework_png,
        generate_milestones_png,
    )

    proj_dir = _seed_phase2_workspace(tmp_path / "ws_polish", "polish_proj")
    (proj_dir / "papers_raw.json").write_text(
        json.dumps(
            [
                {
                    "paper_id": "p1",
                    "title": "Asymmetric Signaling in Malaysian Graduate Ventures",
                    "authors": ["Elena Rostova"],
                    "year": 2023,
                    "venue": "Journal of Business Venturing",
                    "abstract": "Examines 410 Malaysian graduate micro-enterprises and finds mentorship lowers early exit by 31%. Provides national baseline evidence.",
                    "source_api": "semantic_scholar",
                    "bibtex_key": "rostova_2023",
                    "bibtex": "@article{rostova_2023,\n  title={Asymmetric Signaling in Malaysian Graduate Ventures},\n  author={Rostova, Elena},\n  year={2023},\n  journal={Journal of Business Venturing}\n}",
                },
                {
                    "paper_id": "p2",
                    "title": "OECD Global Trade Macro Trends",
                    "authors": ["Tariq Ibrahim"],
                    "year": 2024,
                    "venue": "World Economy Review",
                    "abstract": "Analyzes aggregate G7 tariff elasticities across multinational manufacturing supply chains.",
                    "source_api": "openalex",
                    "bibtex_key": "ibrahim2024smart",
                    "bibtex": "@article{ibrahim2024smart,\n  title={OECD Global Trade Macro Trends},\n  author={Ibrahim, Tariq},\n  year={2024},\n  journal={World Economy Review}\n}",
                },
            ]
        ),
        encoding="utf-8",
    )

    # 1. Punctuation cleanup when unverified citation is stripped
    valid_keys = {"rostova_2023", "ibrahim2024smart"}
    raw_sentence = "Malaysian graduate employability shifted in 2024 \\cite{unverified_ghost_2025} ."
    sanitized_sentence = sanitize_verified_citations(raw_sentence, valid_keys)
    assert " ." not in sanitized_sentence
    assert sanitized_sentence.endswith("2024.")

    bib_map = parse_bibtex_file(proj_dir / "references.bib")
    doc_clean = clean_academic_text_and_citations(
        "Using `interpretivism` and `Vot 11000` \\cite{fake_key_99} .", bib_map
    )
    assert "`" not in doc_clean
    assert " ." not in doc_clean
    assert doc_clean == "Using interpretivism and Vot 11000."

    # 2. Interpretivist paradigm ban on Cohen's kappa + Vot deduplication
    base_design = ResearchDesign.model_validate_json(
        (proj_dir / "research_design.json").read_text(encoding="utf-8")
    )
    interp_input = base_design.model_copy(
        update={
            "paradigm_positioning": ParadigmPositioning(
                selected_paradigm="interpretivism",
                was_auto_recommended=False,
                ontology="Socially constructed reality.",
                epistemology="Co-constructed situated knowledge.",
                methodological_fit_justification="Captures lived apprentice meaning-making.",
                strand_design_or_rigor_protocol="Purposive sampling until thematic saturation with inter-coder reliability via Cohen's kappa (kappa >= 0.80).",
            ),
            "conceptual_framework": ConceptualFramework(
                theory_name="Situated Learning Theory & Legitimate Peripheral Participation (Lave & Wenger)",
                theory_justification="Explains apprentice identity formation across communities of practice.",
                core_constructs_or_variables=[
                    ConstructOrDimension(
                        name="Legitimate Peripheral Participation in Industry Labs",
                        role="Theoretical Lens",
                        operational_definition_or_indicator="Longitudinal observational fieldnotes and apprentice reflective diaries across 12 months",
                    ),
                    ConstructOrDimension(
                        name="Mentor-Apprentice Reflexive Sense-Making Practices",
                        role="Core Dimension",
                        operational_definition_or_indicator="Iterative reflexive thematic codes capturing situated workplace problem-solving",
                    ),
                    ConstructOrDimension(
                        name="Professional Identity & Work-Readiness Transformation",
                        role="Phenomenon",
                        operational_definition_or_indicator="Thick description and member-checked trajectory portfolios",
                    ),
                ],
                propositions_or_hypotheses=[
                    "P1: Peripheral participation in authentic industry tasks scaffolds professional identity formation."
                ],
            ),
            "methodology": base_design.methodology.model_copy(
                update={
                    "analytical_techniques": "Reflexive Thematic Analysis (Braun & Clarke) with Cohen's kappa >= 0.80 and Krippendorff's alpha.",
                }
            ),
            "budget_table": [
                BudgetLineItem(
                    category="Vot 11000 — Graduate Research Assistant (Vot 11000)",
                    amount=48000.0,
                    justification="Vot 11000: Monthly stipend for 1 PhD GRA conducting fieldwork transcription.",
                ),
                BudgetLineItem(
                    category="Vote 21000 — Domestic Fieldwork Travel",
                    amount=15000.0,
                    justification="Vote 21000 — Domestic Fieldwork Travel — Multi-state interview travel across Malaysia.",
                ),
                BudgetLineItem(
                    category="Vot 27000 — Qualitative Recording Supplies",
                    amount=8000.0,
                    justification="Encrypted audio recorders and archival transcription consumables.",
                ),
                BudgetLineItem(
                    category="Vot 29000 — Open-Access Publication & Services",
                    amount=19000.0,
                    justification="Indexed Q1 open-access APCs and professional proofreading.",
                ),
            ],
        }
    )
    norm_design = validate_and_normalize_research_design(
        interp_input,
        valid_keys,
        requested_paradigm="interpretivism",
        theoretical_lens="Situated Learning Theory (Lave & Wenger)",
    )
    assert "kappa" not in norm_design.methodology.analytical_techniques.lower()
    assert "krippendorff" not in norm_design.methodology.analytical_techniques.lower()
    assert "kappa" not in norm_design.paradigm_positioning.strand_design_or_rigor_protocol.lower()
    assert "reflexive" in norm_design.paradigm_positioning.strand_design_or_rigor_protocol.lower()
    assert norm_design.budget_table[0].category.count("11000") == 1
    assert "Vot 11000" in norm_design.budget_table[0].category
    assert not norm_design.budget_table[0].justification.lower().startswith("vot 11000")
    assert "Vot 21000" in norm_design.budget_table[1].category

    # 3. Targeted foundational citation enrichment + Annotated Reference Catalog
    queried: list[str] = []

    def _fake_foundational_search(q: str, limit: int = 3) -> list[PaperRecord]:
        queried.append(q)
        return [
            PaperRecord(
                paper_id="fw1",
                title="Using Thematic Analysis in Psychology",
                authors=["Virginia Braun", "Victoria Clarke"],
                year=2006,
                venue="Qualitative Research in Psychology",
                abstract="Foundational methodological guide establishing six-phase reflexive thematic analysis without positivist coding consensus.",
                source_api="crossref",
                bibtex_key="braun2006thematic",
                bibtex="@article{braun2006thematic,\n  title={Using Thematic Analysis in Psychology},\n  author={Braun, Virginia and Clarke, Victoria},\n  year={2006},\n  journal={Qualitative Research in Psychology}\n}",
            )
        ]

    bib_file = proj_dir / "references.bib"
    bib_text, enriched_keys = ensure_foundational_citations(
        design=norm_design,
        theoretical_lens="Situated Learning Theory (Lave & Wenger)",
        project_dir=proj_dir,
        bib_file=bib_file,
        bib_text=bib_file.read_text(encoding="utf-8"),
        valid_bib_keys=valid_keys,
        search_fn=_fake_foundational_search,
    )
    assert len(queried) == 1
    assert "braun2006thematic" in enriched_keys
    catalog_txt = build_annotated_reference_catalog(proj_dir, {}, enriched_keys)
    assert "rostova_2023" in catalog_txt and "410 Malaysian graduate" in catalog_txt
    assert "braun2006thematic" in catalog_txt and "reflexive thematic analysis" in catalog_txt

    # 4. Generate all 4 figures (testing long conceptual header + M3/M6/M9/M12 milestone badges)
    fig_dir = proj_dir / "figures"
    generate_all_project_figures(
        gantt_tasks=norm_design.gantt_tasks,
        milestones=norm_design.milestones,
        detailed_flowchart_stages=norm_design.detailed_flowchart_stages,
        project_duration="12 months",
        project_dir=proj_dir,
        conceptual_framework=norm_design.conceptual_framework,
        paradigm="interpretivism",
    )
    cf_out = generate_conceptual_framework_png(
        norm_design.conceptual_framework,
        "interpretivism",
        fig_dir / "conceptual_framework.png",
    )
    ms_out = generate_milestones_png(
        [
            MilestoneItem(milestone_id="M1", title="Ethics & Protocol", target_month=3, deliverable="IRB clearance", kpi_metric="Approved protocol"),
            MilestoneItem(milestone_id="M2", title="Cohort 1 Interviews", target_month=6, deliverable="20 transcripts", kpi_metric="Working paper"),
            MilestoneItem(milestone_id="M3", title="Reflexive Theme Synthesis", target_month=9, deliverable="Member-checked themes", kpi_metric="Scopus submission"),
            MilestoneItem(milestone_id="M4", title="Policy Blueprint & Closure", target_month=12, deliverable="Final report", kpi_metric="Q1 Journal article"),
        ],
        total_months=12,
        output_path=fig_dir / "milestones_roadmap.png",
    )
    assert cf_out.exists() and cf_out.stat().st_size > 20_000
    assert ms_out.exists() and ms_out.stat().st_size > 20_000

    # 5. Assemble proposal_v1.md (cites ONLY rostova_2023 & braun2006thematic, NOT ibrahim2024smart)
    rubric = GrantRubric.model_validate_json((proj_dir / "grant_rubric.json").read_text(encoding="utf-8"))
    idea = ProjectIdea.model_validate_json((proj_dir / "selected_idea.json").read_text(encoding="utf-8"))
    draft_obj = ProposalDraftOutput(
        proposal_title="Situated Apprenticeship & Malaysian Graduate Work-Readiness",
        executive_summary="Addresses graduate transition gaps \\cite{rostova_2023} using `interpretivism` \\cite{ghost_999} .",
        background_and_literature_synthesis="Builds on situated learning \\cite{rostova_2023}.",
        problem_statement_and_research_gap="Local evidence confirms persistent skill mismatch \\cite{rostova_2023}.",
        research_questions_and_objectives_narrative="Three interpretive RQs guide inquiry.",
        comprehensive_methodology_narrative="Uses Reflexive Thematic Analysis \\cite{braun2006thematic} with Cohen's kappa >= 0.80.",
        project_schedule_and_governance_narrative="12-month phased qualitative execution.",
        expected_outcomes_impact_and_kpis="Produces 2 Q1 publications and national toolkit.",
        budget_justification_summary="Allocates `Vot 11000` and `Vot 21000` within ceiling.",
    )
    assembled_md = assemble_proposal_markdown(
        draft=draft_obj,
        rubric=rubric,
        idea=idea,
        design=norm_design,
        flowchart_mmd=norm_design.flowchart_mermaid,
        timeline_mmd=norm_design.gantt_mermaid,
        bib_text=bib_text,
        valid_bib_keys=enriched_keys,
        currency="RM",
    )
    assert "Verified References Cited" not in assembled_md
    assert " ." not in assembled_md
    assert "kappa" not in assembled_md.lower()

    (proj_dir / "proposal_final.md").write_text(assembled_md, encoding="utf-8")
    (proj_dir / "research_design.json").write_text(norm_design.model_dump_json(indent=2), encoding="utf-8")

    # Verify exact block ordering: Figure 2 right under 5.1, Figures 3 & 4 right under 6.1, & 100% matched References
    updated_bib_map = parse_bibtex_file(bib_file)
    blocks, refs = _build_proposal_blocks(
        project_dir=proj_dir,
        proposal_md=assembled_md,
        research_design=norm_design.model_dump(),
        bib_map=updated_bib_map,
    )
    idx_51 = next(i for i, b in enumerate(blocks) if b.kind == "h3" and "5.1" in b.text)
    assert blocks[idx_51 + 1].kind == "figure" and "Figure 2" in blocks[idx_51 + 1].caption

    idx_61 = next(i for i, b in enumerate(blocks) if b.kind == "h3" and "6.1" in b.text)
    assert blocks[idx_61 + 1].kind == "figure" and "Figure 3" in blocks[idx_61 + 1].caption
    assert blocks[idx_61 + 2].kind == "figure" and "Figure 4" in blocks[idx_61 + 2].caption

    # Uncited ibrahim2024smart must NOT appear in APA References!
    ref_keys = {r.key for r in refs}
    assert ref_keys == {"rostova_2023", "braun2006thematic"}

    # Export .docx & .pdf and verify merged top metadata table + zero backticks + zero duplicate metadata paragraph
    docx_out, pdf_out = export_proposal_docx_and_pdf(proj_dir)
    doc = Document(str(docx_out))
    meta_table_text = "\n".join(
        f"{row.cells[0].text}: {row.cells[1].text}" for row in doc.tables[0].rows
    )
    assert "Research Paradigm" in meta_table_text
    assert "Theoretical Lens" in meta_table_text

    body_paras = "\n".join(p.text for p in doc.paragraphs)
    assert "`" not in body_paras
    assert "Grant Scheme:" not in body_paras
    assert "Verified References Cited" not in body_paras
    assert "Ibrahim" not in body_paras  # Uncited paper excluded from References!

    pdf_extracted = extract_text_from_pdf(pdf_out, include_page_markers=False)
    assert "`" not in pdf_extracted
    assert "Research Paradigm" in pdf_extracted
