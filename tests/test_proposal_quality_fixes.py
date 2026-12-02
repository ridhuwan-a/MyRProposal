"""Regression unit tests for GET proposal quality fixes (DOI integrity, clean figures, Unicode math, & Malaysian grant compliance)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from docx import Document

from src.agents.proposal_drafter import (
    normalize_malaysian_ip_terminology,
    scrub_misattributed_psychometric_citations,
    scrub_unverified_patent_search_claims,
    verify_and_sanitize_proposal_citations,
)
from src.agents.research_architect import validate_and_normalize_research_design
from src.agents.review_committee import (
    audit_malaysian_grant_and_timeline_compliance,
    review_committee_node,
)
from src.state import (
    AlignmentMapping,
    BudgetLineItem,
    ConceptualFramework,
    ConstructOrDimension,
    CriterionScore,
    FlowchartStage,
    GanttTask,
    GrantRubric,
    MethodologyDesign,
    MilestoneItem,
    PaperRecord,
    ReviewPanelLLMOutput,
)
from src.tools.crossref import compute_title_similarity, verify_and_enrich_doi
from src.tools.document_exporter import (
    clean_math_for_prose,
    export_proposal_docx_and_pdf,
)
from src.tools.figure_generator import (
    EXPLORATORY_PILOT_ARROW_LABEL,
    generate_conceptual_framework_png,
    generate_flowchart_png,
    generate_gantt_png,
    is_exploratory_pilot_study,
    prepare_conceptual_framework_render_spec,
    prepare_flowchart_render_spec,
    prepare_gantt_render_spec,
    strip_citations_for_figure,
)
from src.tools.literature_search import (
    deduplicate_papers,
    merge_external_doi_if_verified,
)
from src.tools.pdf_parser import extract_text_from_pdf
from tests.test_phase2 import _make_sample_research_design
from tests.test_phase3 import _seed_phase2_workspace

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_clean_math_for_prose_and_exporter_sanitization(tmp_path: Path) -> None:
    """Verify `$N=25$`, `$>=75\\%$`, `$\\alpha>=0.70$`, `$h^2 > 0.60$`, & `|-CV|` convert cleanly with zero raw `$`."""
    assert clean_math_for_prose("$N=25$") == "N = 25"
    assert clean_math_for_prose("$>=75\\%$") == "≥ 75%"
    assert clean_math_for_prose("$\\alpha>=0.70$") == "α ≥ 0.70"
    assert clean_math_for_prose("$h^2 > 0.60$") == "h² > 0.60"
    assert clean_math_for_prose("Item validity (|-CV| >= 0.78 and I-CV| >= 0.80)") == (
        "Item validity (I-CVI ≥ 0.78 and I-CVI ≥ 0.80)"
    )

    mixed_sentence = (
        "Delphi consensus ($N=25$, $>=75\\%$) and pilot EFA ($\\alpha>=0.70$, $h^2 > 0.60$, |-CV| >= 0.78)."
    )
    cleaned = clean_math_for_prose(mixed_sentence)
    assert "$" not in cleaned
    assert "|-CV|" not in cleaned
    assert "N = 25" in cleaned
    assert "≥ 75%" in cleaned
    assert "α ≥ 0.70" in cleaned
    assert "h² > 0.60" in cleaned
    assert "I-CVI ≥ 0.78" in cleaned

    # End-to-end .docx and direct .pdf export verification (paragraphs + pipe tables)
    proj_dir = _seed_phase2_workspace(tmp_path / "ws_math", "math_proj")
    (proj_dir / "proposal_final.md").write_text(
        "# Malaysian Graduate Employability Scale Validation\n\n"
        "## 1. Executive Summary\n\n"
        "Expert Delphi ($N=25$) requires consensus $>=75\\%$ and |-CV| >= 0.78 \\cite{rostova_2023}.\n\n"
        "## 5. Comprehensive Research Methodology\n\n"
        "Pilot reliability targets $\\alpha>=0.70$ with communalities $h^2 > 0.60$.\n\n"
        "| Psychometric Metric | Threshold Criterion |\n"
        "| :--- | :--- |\n"
        "| Expert Content Validity | |-CV| >= 0.78 ($N=25$, $>=75\\%$) |\n"
        "| Internal Consistency & Communality | $\\alpha>=0.70$, $h^2 > 0.60$ |\n",
        encoding="utf-8",
    )

    docx_path, pdf_path = export_proposal_docx_and_pdf(proj_dir)
    doc = Document(str(docx_path))
    docx_all_text = "\n".join(p.text for p in doc.paragraphs) + "\n" + "\n".join(
        cell.text for tbl in doc.tables for row in tbl.rows for cell in row.cells
    )
    assert "$" not in docx_all_text
    assert "|-CV|" not in docx_all_text
    assert "N = 25" in docx_all_text
    assert "≥ 75%" in docx_all_text
    assert "α ≥ 0.70" in docx_all_text
    assert "h² > 0.60" in docx_all_text
    assert "I-CVI" in docx_all_text

    pdf_text = extract_text_from_pdf(pdf_path, include_page_markers=False)
    assert "$" not in pdf_text
    assert "|-CV|" not in pdf_text
    assert "N = 25" in pdf_text
    assert "≥ 75%" in pdf_text
    assert "α ≥ 0.70" in pdf_text
    assert "h² > 0.60" in pdf_text
    assert "I-CVI" in pdf_text


def test_doi_title_similarity_rejection_and_deduplication_integrity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject external DOI merges/BibTeX overwrites when title similarity < 0.85; allow >= 0.85."""
    base_paper = PaperRecord(
        paper_id="S2_LOCAL_1",
        source_api="semantic_scholar",
        title="Malaysian Graduate Employability Scale Development in TVET",
        abstract="Develops a graduate work-readiness instrument across Malaysian polytechnics.",
        year=2024,
        authors=["Nurul Aisyah", "Ahmad Faiz"],
        venue="Journal of Technical Education and Training",
        doi=None,
        bibtex_key="aisyah2024malaysian",
        bibtex=(
            "@article{aisyah2024malaysian,\n"
            "  author = {Nurul Aisyah and Ahmad Faiz},\n"
            "  title = {{Malaysian Graduate Employability Scale Development in TVET}},\n"
            "  journal = {Journal of Technical Education and Training},\n"
            "  year = {2024}\n"
            "}"
        ),
    )
    unrelated_oecd_title = "OECD Global Macroeconomic Employment Outlook in Europe"
    assert compute_title_similarity(base_paper.title, unrelated_oecd_title) < 0.85

    # 1. Direct merge helper must reject mismatched external DOI (< 0.85)
    rejected_merge = merge_external_doi_if_verified(
        base_paper, "10.1787/oecd-macro-2024", unrelated_oecd_title
    )
    assert rejected_merge.doi is None
    assert "10.1787" not in rejected_merge.bibtex
    assert rejected_merge.venue == "Journal of Technical Education and Training"

    # 2. Near-identical title (>= 0.85) safely attaches DOI without overwriting title or venue
    matching_title = "Malaysian Graduate Employability Scale Development in TVET Institutions"
    assert compute_title_similarity(base_paper.title, matching_title) >= 0.85
    accepted_merge = merge_external_doi_if_verified(
        base_paper, "10.30880/jtet.2024.16.01.005", matching_title
    )
    assert accepted_merge.doi == "10.30880/jtet.2024.16.01.005"
    assert accepted_merge.title == base_paper.title
    assert accepted_merge.venue == base_paper.venue

    # 3. deduplicate_papers must never hybridize unrelated papers
    unrelated_paper = PaperRecord(
        paper_id="OA_OECD_9",
        source_api="openalex",
        title=unrelated_oecd_title,
        abstract="Macroeconomic labor trends in OECD economies.",
        year=2024,
        authors=["Jean Dupont"],
        venue="OECD Economic Studies",
        doi="10.1787/oecd-macro-2024",
        bibtex_key="dupont2024oecd",
        bibtex="@article{dupont2024oecd,\n  title={OECD Global Macroeconomic Employment Outlook in Europe}\n}",
    )
    deduped = deduplicate_papers([base_paper, unrelated_paper])
    assert len(deduped) == 2
    by_key = {p.bibtex_key: p for p in deduped}
    assert by_key["aisyah2024malaysian"].doi is None
    assert by_key["dupont2024oecd"].doi == "10.1787/oecd-macro-2024"

    # 4. verify_and_enrich_doi must reject BibTeX from doi.org if resolved title similarity < 0.85
    contaminated_paper = base_paper.model_copy(
        update={"doi": "10.1787/wrong-external-doi-999"}
    )

    class _MismatchedDoiClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_MismatchedDoiClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str) -> httpx.Response:
            return httpx.Response(
                200,
                request=httpx.Request("GET", url),
                text=(
                    "@article{OECD_Wrong_2024,\n"
                    "  author = {Dupont, Jean},\n"
                    "  title = {Agricultural Cocoa Supply Chains in Rural Uganda},\n"
                    "  journal = {African Agribusiness Review},\n"
                    "  year = {2024}\n"
                    "}"
                ),
            )

    monkeypatch.setattr("src.tools.crossref.httpx.Client", _MismatchedDoiClient)
    cleaned_verified = verify_and_enrich_doi(contaminated_paper)
    assert cleaned_verified.doi is None
    assert cleaned_verified.doi_verified is False
    assert "Agricultural Cocoa" not in cleaned_verified.bibtex
    assert "Malaysian Graduate Employability Scale Development" in cleaned_verified.bibtex


def test_psychometric_case_study_citation_ban_and_patent_search_guardrail() -> None:
    """Ban foreign country case studies on generic psychometric thresholds & scrub unverified patent search claims."""
    bib_db = (
        "@article{okello2023uganda,\n"
        "  author = {Moses Okello},\n"
        "  title = {{Youth Micro-Enterprise Credit Access in Kampala, Uganda}},\n"
        "  journal = {Journal of African Economies},\n"
        "  year = {2023}\n"
        "}\n\n"
        "@book{hair2019multivariate,\n"
        "  author = {Joseph Hair and William Black},\n"
        "  title = {{Multivariate Data Analysis and Factor Analysis}},\n"
        "  year = {2019}\n"
        "}\n"
    )
    raw_md = (
        "## 3. Problem Statement\n\n"
        "Preliminary patent searches conducted on MyIPO, WIPO Patentscope, and Google Patents revealed no prior art.\n"
        "Intellectual property protection will be filed via Appendix J upon instrument completion.\n\n"
        "## 5. Methodology\n\n"
        "Internal consistency requires Cronbach's alpha >= 0.70 \\cite{okello2023uganda} and "
        "KMO >= 0.60 for exploratory factor analysis \\cite{hair2019multivariate, okello2023uganda} .\n"
    )
    valid_keys = {"okello2023uganda", "hair2019multivariate"}

    sanitized = verify_and_sanitize_proposal_citations(
        raw_md,
        valid_keys,
        paradigm="pragmatism",
        bib_text=bib_db,
        seed_refs=[],
    )
    # Unverified patent search claim removed when seed_refs has no patent records
    assert "Patentscope" not in sanitized
    assert "Google Patents" not in sanitized
    # Appendix J normalized to MyIPO Voluntary Notification (Form CR-1)
    assert "Appendix J" not in sanitized
    assert "MyIPO Voluntary Notification (Form CR-1)" in sanitized
    # Uganda case study stripped from Cronbach's alpha / EFA psychometric sentence, Hair retained, no " ."
    assert "okello2023uganda" not in sanitized
    assert "\\cite{hair2019multivariate}" in sanitized
    assert " ." not in sanitized

    # If seed_references explicitly contain prior-art search documentation, patent prose is preserved
    kept_with_seed = scrub_unverified_patent_search_claims(
        "Prior-art search on WIPO Patentscope (Seed Ref #1) identified 2 related filings.",
        seed_refs=[{"filename": "wipo_prior_art.pdf", "summary": "WIPO Patentscope search results"}],
    )
    assert "WIPO Patentscope" in kept_with_seed

    # Direct scrubber check
    direct_psych = scrub_misattributed_psychometric_citations(
        "Minimum pilot sample size for EFA follows \\cite{okello2023uganda}.",
        bib_text=bib_db,
    )
    assert "okello2023uganda" not in direct_psych
    assert direct_psych.endswith("follows.")


def test_conceptual_framework_bibtex_stripping_pilot_alignment_and_zero_truncation_figures(
    tmp_path: Path,
) -> None:
    """Ensure Figure 1 strips `[bibtex_key]`, labels exploratory pilots (`N<=100`), & Figures 2-3 never truncate with `...`."""
    assert strip_citations_for_figure("Scale items [aisyah2024tvet] and \\cite{hair2019}") == "Scale items and"

    pilot_cf = ConceptualFramework(
        theory_name="Social Cognitive Career Theory [lent1994scct]",
        theory_justification="Guides exploratory TVET employability construct mapping.",
        core_constructs_or_variables=[
            ConstructOrDimension(
                name="Digital Self-Efficacy [aisyah2024tvet]",
                role="IV",
                operational_definition_or_indicator=(
                    "6-item domain competence subscale [bibtex_key] \\cite{aisyah2024tvet}"
                ),
            ),
            ConstructOrDimension(
                name="Industry Mentorship Climate",
                role="Moderator",
                operational_definition_or_indicator=(
                    "Workplace supervisor coaching rubric [@mentor_2023_key]"
                ),
            ),
            ConstructOrDimension(
                name="Graduate Work-Readiness Index",
                role="DV",
                operational_definition_or_indicator=(
                    "Validated composite employability score [smith2025scale]"
                ),
            ),
        ],
        propositions_or_hypotheses=[
            "H1: Digital self-efficacy aligns with graduate work-readiness [aisyah2024tvet]."
        ],
    )
    pilot_methodology = MethodologyDesign(
        overview_and_paradigm="Exploratory sequential mixed-methods scale-validation study.",
        sampling_and_data_collection="Modified 2-round Fuzzy Delphi (N=20 experts) and pilot survey (N=65 graduates).",
        instruments_variables_or_architecture="I-CVI content validity and Likert pilot instrument.",
        analytical_techniques="Exploratory Factor Analysis (EFA) and Cronbach's alpha reliability.",
        ethical_considerations="University ethics clearance.",
        risk_mitigation="Follow-up reminders.",
    )

    assert is_exploratory_pilot_study(pilot_methodology, pilot_cf) is True

    cf_spec = prepare_conceptual_framework_render_spec(
        pilot_cf,
        "pragmatism",
        methodology=pilot_methodology,
    )
    assert cf_spec["is_exploratory_pilot"] is True
    assert cf_spec["arrow_label"] == EXPLORATORY_PILOT_ARROW_LABEL
    assert cf_spec["has_moderators"] is False

    rendered_cf_strings = " ".join(
        [cf_spec["banner_text"], *cf_spec["col_titles"], *cf_spec["wrapped_hyps"]]
        + [txt for txt, _ in cf_spec["left_specs"] + cf_spec["mid_specs"] + cf_spec["right_specs"]]
    )
    for forbidden_tok in (
        "bibtex_key",
        "aisyah2024tvet",
        "lent1994scct",
        "mentor_2023_key",
        "smith2025scale",
        "MODERATING CONDITION",
        "MEDIATING MECHANISMS",
    ):
        assert forbidden_tok not in rendered_cf_strings

    cf_png = generate_conceptual_framework_png(
        pilot_cf,
        "pragmatism",
        tmp_path / "figures" / "conceptual_framework.png",
        methodology=pilot_methodology,
    )
    assert cf_png.exists() and cf_png.read_bytes()[:8] == PNG_MAGIC

    # Verify zero '...' truncation in Flowchart & Gantt even with long multi-line descriptions
    long_stages = [
        FlowchartStage(
            stage_number=1,
            phase_title="Comprehensive Qualitative Stakeholder Discovery & Multi-Round Fuzzy Delphi Consensus",
            linked_rqs_ros="RQ1–RQ2 / RO1–RO2",
            inputs_and_data=(
                "Semi-structured interviews with 25 industry hiring directors across Penang, Selangor, "
                "and Johor plus 20 senior polytechnic curriculum panelists"
            ),
            methods_and_models=(
                "Reflexive thematic coding (Braun & Clarke) integrated with dual-round Fuzzy Delphi "
                "triangular defuzzification and item-level content validity screening"
            ),
            validation_or_robustness=(
                "Reflexive audit trail, member checking, peer debriefing, and threshold I-CVI >= 0.78 "
                "with consensus >= 75% across expert raters"
            ),
            key_outputs=(
                " Psychometrically screened 36-item Malaysian AI Work-Readiness Instrument & "
                "MyIPO Voluntary Notification (Form CR-1) filing"
            ),
        )
    ]
    fc_spec = prepare_flowchart_render_spec(long_stages)
    for col_txt in fc_spec[0]["cols"]:
        assert "..." not in col_txt
    assert "MyIPO Voluntary Notification (Form CR-1) filing" in " ".join(
        fc_spec[0]["cols"][3].split()
    )
    assert fc_spec[0]["height"] > 2.0

    fc_png = generate_flowchart_png(long_stages, tmp_path / "figures" / "research_flowchart.png")
    assert fc_png.exists() and fc_png.read_bytes()[:8] == PNG_MAGIC

    long_tasks = [
        GanttTask(
            task_id="T1",
            phase_name="Phase 1: Multi-State Qualitative Fieldwork & Expert Fuzzy Delphi Instrument Design",
            task_name=(
                "Institutional Ethics Clearance, Multi-Region Industry Interviews, and Two-Round "
                "Expert Content Validity Evaluation Across Malaysian Polytechnics"
            ),
            start_month=1,
            end_month=8,
            linked_ro="RO1",
        ),
        GanttTask(
            task_id="T2",
            phase_name="Phase 2: Quantitative Pilot Survey Administration & Exploratory Factor Validation",
            task_name=(
                "Stratified Pilot Survey Administration (N=80), Exploratory Factor Analysis, "
                "and National Policy Blueprint Dissemination"
            ),
            start_month=9,
            end_month=18,
            linked_ro="RO2-RO3",
        ),
    ]
    gantt_spec = prepare_gantt_render_spec(long_tasks, total_months=18)
    for y_lbl in gantt_spec["y_labels"]:
        assert "..." not in y_lbl
    assert "Malaysian Polytechnics" in " ".join(gantt_spec["y_labels"][0].split())
    for leg_lbl in gantt_spec["legend_labels"]:
        assert "..." not in leg_lbl
    gantt_png = generate_gantt_png(long_tasks, 18, tmp_path / "figures" / "gantt_chart.png")
    assert gantt_png.exists() and gantt_png.read_bytes()[:8] == PNG_MAGIC


def test_malaysian_grant_ip_terminology_timeline_ordering_and_vot29000_apc_audit(
    tmp_path: Path,
) -> None:
    """Verify Reviewer audit flags premature journal submissions, 'Appendix J' IP labels, & >10% Vot 29000 APCs."""
    assert (
        normalize_malaysian_ip_terminology("Copyright filed via Appendix J (copyright form).")
        == "Copyright filed via MyIPO Voluntary Notification (Form CR-1)."
    )

    # 1. Research Architect normalizer converts Appendix J and keeps fallback Vot 29000 <= 10%
    base_design = _make_sample_research_design()
    raw_design = base_design.model_copy(
        update={
            "milestones": [
                MilestoneItem(
                    milestone_id="M1",
                    title="Instrument Filing via Appendix J",
                    target_month=6,
                    deliverable="Copyright registration (Appendix J)",
                    kpi_metric="1 IP Filing (Appendix J)",
                ),
                *base_design.milestones[1:],
            ],
            "budget_table": [],
        }
    )
    norm_design = validate_and_normalize_research_design(
        raw_design,
        {"rostova2023asymmetric", "ibrahim2024smart"},
        grant_constraints={"budget_ceiling": 100_000.0, "currency": "RM", "duration_months": 24},
    )
    assert "Appendix J" not in norm_design.milestones[0].title
    assert "MyIPO Voluntary Notification (Form CR-1)" in norm_design.milestones[0].deliverable
    vot29_items = [b for b in norm_design.budget_table if "29000" in b.category]
    assert vot29_items and vot29_items[0].amount <= 10_000.0

    # 2. Defective design + proposal triggering all 3 Grant Officer audit rules:
    #    (a) RO2 journal submission at Month 6 while RO2 pilot survey runs Months 5-11
    #    (b) 'Appendix J' copyright label
    #    (c) Vot 29000 Open-Access APC = RM 16,000 on RM 100,000 ceiling (16% > 10%)
    rubric = GrantRubric(
        grant_title="GET Grant",
        funding_agency="KPT",
        budget_ceiling="RM 100,000",
        project_duration="24 months",
        summary="Exploratory grant.",
    )
    defective_design = {
        "gantt_tasks": [
            {
                "task_id": "T1",
                "phase_name": "Phase 1",
                "task_name": "Qualitative Interviews & Protocol",
                "start_month": 1,
                "end_month": 5,
                "linked_ro": "RO1",
            },
            {
                "task_id": "T2",
                "phase_name": "Phase 2",
                "task_name": "Pilot Survey Data Collection & EFA Validation",
                "start_month": 5,
                "end_month": 11,
                "linked_ro": "RO2",
            },
        ],
        "milestones": [
            {
                "milestone_id": "M2",
                "title": "RO2 Empirical Scale-Validation Manuscript Submission",
                "target_month": 6,
                "deliverable": "Q1 Journal Manuscript submitted for RO2",
                "kpi_metric": "Scopus/WoS Journal Submission #1",
            }
        ],
        "budget_table": [
            {
                "category": "Vot 11000 — GRA Stipend",
                "amount": 60000.0,
                "justification": "1 GRA stipend.",
            },
            {
                "category": "Vot 29000 — Open-Access Journal APCs",
                "amount": 16000.0,
                "justification": "Article processing charges (APCs) for open-access journals.",
            },
        ],
    }
    defective_md = (
        "# Sample GET Proposal\n\n"
        "## 7. Expected Outcomes\n\n"
        "Instrument copyright will be registered using Appendix J.\n"
    )

    violations = audit_malaysian_grant_and_timeline_compliance(
        defective_md, defective_design, rubric
    )
    assert len(violations) == 3
    assert any("Timeline contradiction in M2" in v and "RO2" in v for v in violations)
    assert any("MyIPO Voluntary Notification (Form CR-1)" in v for v in violations)
    assert any("Vot 29000" in v and "16.0%" in v for v in violations)

    # Verify review_committee_node injects deterministic Grant Officer fixes even if mock LLM missed them
    proj_dir = _seed_phase2_workspace(tmp_path / "ws_audit", "audit_proj")

    class _LenientPanelLLM:
        def with_structured_output(self, schema: Any) -> Any:
            return type(
                "_R",
                (),
                {
                    "invoke": lambda self, msgs: ReviewPanelLLMOutput(
                        criterion_scores=[
                            CriterionScore(
                                criterion_name="Overall",
                                weight=100.0,
                                score_out_of_100=92.0,
                                justification="Looks good.",
                            )
                        ],
                        panel_verdict="Fundable as is",
                        domain_specialist_critique=["Good."],
                        methodologist_critique=["Good."],
                        grant_officer_critique=["Good."],
                        required_fixes=[],
                        citation_audit_flags=[],
                    )
                },
            )()

    rc_out = review_committee_node(
        {
            "project_id": "audit_proj",
            "workspace_dir": str(tmp_path / "ws_audit"),
            "review_round": 1,
            "grant_rubric": rubric,
            "research_design": defective_design,
            "current_proposal_md": defective_md,
        },
        llm=_LenientPanelLLM(),
    )
    latest_round = rc_out["review_history"][-1]
    assert latest_round["panel_verdict"] == "Minor Revisions"
    assert len(latest_round["required_fixes"]) == 3

    # 3. Compliant schedule, MyIPO CR-1 terminology, and <=10% Vot 29000 APC produces ZERO violations
    compliant_design = {
        "gantt_tasks": defective_design["gantt_tasks"],
        "milestones": [
            {
                "milestone_id": "M2",
                "title": "RO2 Empirical Scale-Validation Manuscript Submission",
                "target_month": 12,
                "deliverable": "Q1 Journal Manuscript submitted for RO2",
                "kpi_metric": "MyIPO Voluntary Notification (Form CR-1) & Journal Submission",
            }
        ],
        "budget_table": [
            {
                "category": "Vot 11000 — GRA Stipend",
                "amount": 60000.0,
                "justification": "1 GRA stipend.",
            },
            {
                "category": "Vot 29000 — Open-Access Journal APCs",
                "amount": 8500.0,
                "justification": "Proportionate open-access APCs (8.5% of ceiling).",
            },
        ],
    }
    compliant_md = (
        "# Sample GET Proposal\n\n"
        "## 7. Expected Outcomes\n\n"
        "Instrument copyright will be filed via MyIPO Voluntary Notification (Form CR-1).\n"
    )
    assert (
        audit_malaysian_grant_and_timeline_compliance(compliant_md, compliant_design, rubric)
        == []
    )


def test_pybtex_rapidfuzz_pymupdf4llm_and_statsmodels_power_integration(
    tmp_path: Path,
) -> None:
    """Verify pybtex BibTeX AST parsing, rapidfuzz matching, pymupdf4llm PDF extraction, and statsmodels power."""
    import pymupdf as fitz

    from src.tools.document_exporter import parse_bibtex_file
    from src.tools.pdf_parser import extract_markdown_from_pdf
    from src.tools.power_analysis import (
        compute_design_power_benchmark,
        compute_sample_size_and_power,
    )

    # 1. pybtex: handles LaTeX diacritics and comma-formatted author names cleanly
    bib_file = tmp_path / "refs.bib"
    bib_file.write_text(
        "@article{ko2024work,\n"
        "  author = {Ko, Chang-Ryong and M{\\\"u}ller, S{\\'o}nia},\n"
        "  title = {{Graduate Work-Readiness in {ASEAN} Polytechnics}},\n"
        "  journal = {Journal of Higher Education Policy},\n"
        "  year = {2024},\n"
        "  doi = {10.1000/jhep.2024.01}\n"
        "}\n",
        encoding="utf-8",
    )
    parsed_bib = parse_bibtex_file(bib_file)
    assert "ko2024work" in parsed_bib
    entry = parsed_bib["ko2024work"]
    assert entry.authors == ["Chang-Ryong Ko", "Sónia Müller"]
    assert entry.inline_label() == "Ko & Müller, 2024"
    assert "Graduate Work-Readiness in ASEAN Polytechnics" in entry.title

    # 2. rapidfuzz: handles word reordering while rejecting unrelated titles
    assert (
        compute_title_similarity(
            "Signaling in Equity Crowdfunding",
            "Equity Crowdfunding: Signaling",
        )
        >= 0.85
    )
    assert (
        compute_title_similarity(
            "Signaling in Equity Crowdfunding",
            "Agricultural Cocoa Supply Chains in Rural Uganda",
        )
        < 0.50
    )

    # 3. pymupdf4llm: extracts clean Markdown/text from a PDF
    pdf_path = tmp_path / "layout_sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "GRANT EVALUATION RUBRIC\n"
        "Scientific Novelty: 40%\n"
        "Methodological Rigor: 35%\n"
        "Socio-Economic Impact: 25%\n",
    )
    doc.save(pdf_path)
    doc.close()

    extracted = extract_markdown_from_pdf(pdf_path, include_page_markers=True)
    assert "--- Page 1 ---" in extracted
    assert "Scientific Novelty" in extracted
    assert "40%" in extracted

    # 4. statsmodels: deterministic a priori power & sample size calculations
    reg_res = compute_sample_size_and_power(
        test_type="regression", effect_size=0.15, alpha=0.05, power=0.80, num_predictors=4
    )
    assert 70 <= reg_res["minimum_n"] <= 100
    assert "statsmodels" in reg_res["methodological_summary"]

    t_res = compute_sample_size_and_power(
        test_type="t_test", effect_size=0.50, alpha=0.05, power=0.80
    )
    assert t_res["n_per_group"] == 64
    assert t_res["minimum_n"] == 128

    anova_res = compute_sample_size_and_power(
        test_type="anova", effect_size=0.25, alpha=0.05, power=0.80, num_groups=3
    )
    assert anova_res["minimum_n"] >= 150

    assert compute_design_power_benchmark(paradigm="interpretivism") is None
    assert compute_design_power_benchmark(paradigm="positivism", num_constructs=4) is not None
