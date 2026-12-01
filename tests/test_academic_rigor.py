"""Offline automated pytest suite for Academic Quality & Methodological Rigor upgrades."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pymupdf as fitz
import pytest

from src.agents.latex_exporter import latex_exporter_node
from src.agents.lit_reviewer import (
    DraftedGap,
    LiteratureDraftOutput,
    SearchQueryPlan,
    extract_cite_keys,
    lit_reviewer_node,
)
from src.agents.proposal_drafter import scrub_ai_cliches
from src.agents.research_architect import (
    parse_bib_keys_from_file,
    validate_and_normalize_research_design,
)
from src.graph import Command, open_phase1_graph
from src.state import (
    BudgetLineItem,
    ConceptualFramework,
    ConstructOrDimension,
    GrantRubric,
    ProjectIdea,
)
from src.tools.figure_generator import generate_conceptual_framework_png
from src.tools.reference_ingestor import (
    SeedPDFLLMExtraction,
    ingest_seed_references,
)
from tests.test_phase1 import OfflineMockLLM, _create_synthetic_grant_pdf, _sample_verified_papers
from tests.test_phase2 import _make_sample_research_design
from tests.test_phase3 import _seed_phase2_workspace

PNG_MAGIC_BYTES = b"\x89PNG\r\n\x1a\n"


def _make_pdf(path: Path, body_text: str) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), body_text)
    doc.save(path)
    doc.close()
    return path


def test_mode_a_guided_vs_mode_b_fast_track_routing(tmp_path: Path) -> None:
    pdf_file = _create_synthetic_grant_pdf(tmp_path / "grant.pdf")
    workspace_dir = tmp_path / "workspace"
    db_path = workspace_dir / "checkpoints.db"

    aim_text = "To evaluate hybrid signaling and Mudarabah risk-sharing for ASEAN agrotech MSMEs"

    # 1. Mode A ('guided') -> MUST pause at hitl_select_idea
    mock_llm_guided = OfflineMockLLM()
    search_calls_guided = {"count": 0}
    with open_phase1_graph(
        db_path=db_path,
        llm=mock_llm_guided,
        search_fn=lambda qs, lim: (
            search_calls_guided.__setitem__("count", search_calls_guided["count"] + 1)
            or _sample_verified_papers()
        ),
    ) as graph_a:
        cfg_a = {"configurable": {"thread_id": "proj_mode_a"}}
        graph_a.invoke(
            {
                "project_id": "proj_mode_a",
                "workspace_dir": str(workspace_dir),
                "grant_pdf_path": str(pdf_file),
                "overarching_aim": aim_text,
                "aim_mode": "guided",
            },
            config=cfg_a,
        )
        snap_a = graph_a.get_state(cfg_a)
        assert snap_a.next == ("hitl_select_idea",)
        assert search_calls_guided["count"] == 0

    # 2. Mode B ('fast_track') -> auto-populates selected_idea, writes selected_idea.json,
    #    and skips hitl_select_idea straight through lit_reviewer to hitl_approve_gap!
    mock_llm_fast = OfflineMockLLM()
    search_calls_fast = {"count": 0}

    def _track_search(qs: list[str], lim: int):
        search_calls_fast["count"] += 1
        return _sample_verified_papers()

    with open_phase1_graph(
        db_path=db_path,
        llm=mock_llm_fast,
        search_fn=_track_search,
    ) as graph_b:
        cfg_b = {"configurable": {"thread_id": "proj_mode_b"}}
        graph_b.invoke(
            {
                "project_id": "proj_mode_b",
                "workspace_dir": str(workspace_dir),
                "grant_pdf_path": str(pdf_file),
                "overarching_aim": aim_text,
                "aim_mode": "fast_track",
            },
            config=cfg_b,
        )
        snap_b_ft = graph_b.get_state(cfg_b)
        assert snap_b_ft.next == ("hitl_upload_fulltexts",), (
            f"Expected fast_track to bypass hitl_select_idea and pause at hitl_upload_fulltexts, got {snap_b_ft.next}"
        )
        assert search_calls_fast["count"] == 1
        graph_b.invoke(Command(resume={"skip": True}), config=cfg_b)
        snap_b = graph_b.get_state(cfg_b)
        assert snap_b.next == ("hitl_approve_gap",), (
            f"Expected hitl_upload_fulltexts skip to advance to hitl_approve_gap, got {snap_b.next}"
        )
        assert search_calls_fast["count"] == 1
        selected_file = workspace_dir / "proj_mode_b" / "selected_idea.json"
        assert selected_file.exists()
        saved_selected = json.loads(selected_file.read_text(encoding="utf-8"))
        assert saved_selected["idea_id"] == "IDEA-1"


def test_seed_reference_ingestor_non_mandatory_citations_and_bibtex_merge(
    tmp_path: Path,
) -> None:
    seed_dir = tmp_path / "seed_pdfs"
    seed_dir.mkdir()
    _make_pdf(
        seed_dir / "01_ekonomi_madani.pdf",
        "Ministry of Economy (2024). Ekonomi MADANI Policy Blueprint. Target MSME GDP share: 45%.",
    )
    _make_pdf(
        seed_dir / "02_dosm_msme_report.pdf",
        "Department of Statistics Malaysia (2025). MSME Statistical Bulletin. MSMEs represent 97.4% of firms.",
    )
    _make_pdf(
        seed_dir / "03_irrelevant_coral_reefs.pdf",
        " Coral Reef Calcification in Pacific Atolls (2022) by Marine Smith.",
    )

    class _MockSeedAndLitLLM:
        def with_structured_output(self, schema: Any) -> Any:
            class _Runner:
                def invoke(self, messages: list[Any]) -> Any:
                    prompt = "\n".join(getattr(m, "content", str(m)) for m in messages)
                    if schema is SeedPDFLLMExtraction:
                        if "01_ekonomi_madani.pdf" in prompt:
                            return SeedPDFLLMExtraction(
                                doc_type="policy_blueprint",
                                title="Ekonomi MADANI Strategic Policy Framework",
                                authors_or_institution=["Ministry of Economy Malaysia"],
                                year=2024,
                                venue_or_publisher="Prime Minister's Department",
                                key_statistics_or_mandates=["Target MSME GDP share of 45% by 2030"],
                                core_claims=["Empower MSMEs via digital & alternative finance"],
                            )
                        if "02_dosm_msme_report.pdf" in prompt:
                            return SeedPDFLLMExtraction(
                                doc_type="statistical_report",
                                title="Malaysia MSME Economic Census & Statistical Profile",
                                authors_or_institution=["Department of Statistics Malaysia"],
                                year=2025,
                                venue_or_publisher="DOSM",
                                key_statistics_or_mandates=["MSMEs account for 97.4% of establishments"],
                                core_claims=["Credit rationing remains acute among micro-enterprises"],
                            )
                        return SeedPDFLLMExtraction(
                            doc_type="journal_article",
                            title="Coral Reef Calcification Rates in Pacific Atolls",
                            authors_or_institution=["Marine Smith"],
                            year=2022,
                            venue_or_publisher="Journal of Marine Biology",
                            key_statistics_or_mandates=["Calcification declined 4%"],
                            core_claims=["Ocean pH drives reef growth"],
                        )

                    if schema is SearchQueryPlan:
                        return SearchQueryPlan(
                            queries=[
                                "equity crowdfunding msme signaling",
                                "islamic blended venture finance",
                                "digital credit rationing asean",
                            ]
                        )

                    if schema is LiteratureDraftOutput:
                        # Cite the relevant policy + stats seed PDFs + API papers, NOT the irrelevant coral reef PDF!
                        return LiteratureDraftOutput(
                            state_of_the_art_markdown=(
                                "### Policy Context & Signaling Literature\n"
                                "MSMEs represent 97.4% of Malaysian firms \\cite{malaysia2025malaysia} and "
                                "anchor national targets \\cite{malaysia2024ekonomi}. Academic studies confirm "
                                "crowdfunding signaling effects \\cite{doe2023signaling, razak2024blended}."
                            ),
                            key_themes=["Policy urgency", "Signaling theory", "Blended finance"],
                            identified_gaps=[
                                DraftedGap(
                                    gap_id=f"GAP-{idx}",
                                    title=f"Gap #{idx}",
                                    description="Addresses MSME gap \\cite{malaysia2025malaysia, doe2023signaling}.",
                                    supporting_bibtex_keys=["malaysia2025malaysia", "doe2023signaling"],
                                    alignment_with_grant="Aligned with Ekonomi MADANI \\cite{malaysia2024ekonomi}.",
                                    novelty_rationale="First integrated model.",
                                    feasibility_notes="24 months.",
                                )
                                for idx in range(1, 4)
                            ],
                            recommended_focus="Prioritize GAP-1 \\cite{doe2023signaling}.",
                        )

                    raise AssertionError(f"Unexpected schema: {schema}")

            return _Runner()

    proj_dir = tmp_path / "workspace" / "seed_test_proj"
    mock_llm = _MockSeedAndLitLLM()

    seed_records = ingest_seed_references(seed_dir, project_dir=proj_dir, llm=mock_llm)
    assert len(seed_records) == 3
    assert {r.doc_type for r in seed_records} == {
        "policy_blueprint",
        "statistical_report",
        "journal_article",
    }
    assert any(r.bibtex.startswith("@techreport{") for r in seed_records)
    assert any(r.bibtex.startswith("@article{") for r in seed_records)
    assert (proj_dir / "seed_references.json").exists()

    rubric = GrantRubric(
        grant_title="GET Grant",
        funding_agency="KPT",
        summary="Exploratory research grant.",
    )
    idea = ProjectIdea(
        idea_id="IDEA-1",
        title="MSME Crowdfunding",
        target_theme="FinTech",
        core_concept="Concept",
        rubric_alignment="Aligned",
        preliminary_keywords=["crowdfunding"],
    )

    out = lit_reviewer_node(
        {
            "project_id": "seed_test_proj",
            "workspace_dir": str(tmp_path / "workspace"),
            "grant_rubric": rubric,
            "selected_idea": idea,
            "seed_references": [r.model_dump() for r in seed_records],
            "theoretical_lens": "Signaling Theory",
        },
        llm=mock_llm,
        search_fn=lambda qs, lim: _sample_verified_papers(),
    )

    bib_keys = parse_bib_keys_from_file(Path(out["references_bib_path"]))
    # All 3 seed entries + 2 API entries merged cleanly into references.bib
    assert len(bib_keys) == 5
    assert "smith2022coral" in bib_keys

    # Irrelevant coral reef PDF was NOT force-cited in lit_review.md or research_gap.md!
    lr_cites = extract_cite_keys(out["lit_review_md"])
    rg_cites = extract_cite_keys(out["research_gap_md"])
    assert "smith2022coral" not in lr_cites
    assert "smith2022coral" not in rg_cites
    assert "malaysia2025malaysia" in lr_cites
    for k in lr_cites + rg_cites:
        assert k in bib_keys


@pytest.mark.parametrize(
    ("req_paradigm", "expected_auto", "expected_keyword"),
    [
        ("positivism", False, "hypothes"),
        ("interpretivism", False, "saturation"),
        ("pragmatism", False, "sequential"),
        (None, True, ""),
    ],
)
def test_paradigm_enforcement_and_auto_recommendation(
    req_paradigm: Any,
    expected_auto: bool,
    expected_keyword: str,
) -> None:
    valid_keys = {"rostova2023asymmetric", "ibrahim2024smart"}
    raw_design = _make_sample_research_design()

    validated = validate_and_normalize_research_design(
        raw_design,
        valid_keys,
        requested_paradigm=req_paradigm,
        theoretical_lens="Signaling Theory & Institutional Theory",
        known_datasets_or_sample="Crunchbase + Bursa Malaysia + SME survey N=300",
    )

    assert validated.paradigm_positioning is not None
    assert validated.paradigm_positioning.was_auto_recommended is expected_auto
    if req_paradigm is not None:
        assert validated.paradigm_positioning.selected_paradigm == req_paradigm
        assert (
            expected_keyword
            in validated.paradigm_positioning.strand_design_or_rigor_protocol.lower()
        )
    else:
        assert validated.paradigm_positioning.selected_paradigm in {
            "positivism",
            "interpretivism",
            "pragmatism",
        }
        assert len(validated.paradigm_positioning.ontology) > 15
        assert len(validated.paradigm_positioning.epistemology) > 15

    assert validated.conceptual_framework is not None
    assert (
        validated.conceptual_framework.theory_name
        == "Signaling Theory & Institutional Theory"
    )
    assert "Crunchbase + Bursa Malaysia" in validated.methodology.sampling_and_data_collection


def test_budget_ceiling_compliance_anti_slop_and_conceptual_framework_png(
    tmp_path: Path,
) -> None:
    # 1. Verify budget_table strictly respects budget_ceiling (auto-scales down if raw items exceed cap!)
    over_budget_design = _make_sample_research_design().model_copy(
        update={
            "budget_table": [
                BudgetLineItem(
                    category="Talent / PhD GRA",
                    amount=180_000.0,
                    justification="PhD stipend",
                ),
                BudgetLineItem(
                    category="Data & Fieldwork",
                    amount=95_000.0,
                    justification="Survey N=300",
                ),
                BudgetLineItem(
                    category="Open-Access Publications",
                    amount=45_000.0,
                    justification="2 Q1 APCs",
                ),
            ]
        }
    )
    ceiling = 200_000.0
    validated = validate_and_normalize_research_design(
        over_budget_design,
        {"rostova2023asymmetric", "ibrahim2024smart"},
        requested_paradigm="positivism",
        grant_constraints={
            "budget_ceiling": ceiling,
            "currency": "RM",
            "duration_months": 36,
            "team_and_kpis": "1 PI, 2 Co-Is, 1 PhD GRA, 2 Q1 journals",
        },
    )
    total_allocated = sum(item.amount for item in validated.budget_table)
    assert 0 < total_allocated <= ceiling, (
        f"Expected total budget <= {ceiling}, got {total_allocated}"
    )

    # 2. Verify anti-"AI slop" prose scrubber
    sloppy = (
        "This groundbreaking and paradigm-shifting proposal delves into a holistic tapestry "
        "that is a testament to fintech and sheds light on MSMEs."
    )
    clean_prose = scrub_ai_cliches(sloppy).lower()
    for banned in (
        "delve",
        "groundbreaking",
        "paradigm-shifting",
        "holistic",
        "tapestry",
        "testament to",
        "shed light on",
        "sheds light on",
    ):
        assert banned not in clean_prose

    # 3. Verify 4th 300-DPI PNG (`figures/conceptual_framework.png`) for both Positivism & Interpretivism
    cf_pos = ConceptualFramework(
        theory_name="Signaling & Institutional Theory",
        theory_justification="Explains asymmetric capital allocation under regulatory norms.",
        core_constructs_or_variables=[
            ConstructOrDimension(
                name="Syndicate Co-Investment",
                role="IV",
                operational_definition_or_indicator="Lead investor equity share (%)",
            ),
            ConstructOrDimension(
                name="Investor Trust & Screening",
                role="Mediator",
                operational_definition_or_indicator="Campaign velocity score",
            ),
            ConstructOrDimension(
                name="Shariah Governance Tier",
                role="Moderator",
                operational_definition_or_indicator="Certified smart-contract audit dummy",
            ),
            ConstructOrDimension(
                name="24-Month MSME Survival",
                role="DV",
                operational_definition_or_indicator="Active registry status",
            ),
        ],
        propositions_or_hypotheses=[
            "H1: Syndicate co-investment positively predicts campaign completion.",
            "H2: Shariah governance positively moderates post-campaign survival.",
        ],
    )
    pos_png = generate_conceptual_framework_png(
        cf_pos, "positivism", tmp_path / "figures" / "conceptual_pos.png"
    )
    int_png = generate_conceptual_framework_png(
        validated.conceptual_framework,
        "interpretivism",
        tmp_path / "figures" / "conceptual_int.png",
    )
    assert pos_png.exists() and pos_png.read_bytes()[:8] == PNG_MAGIC_BYTES
    assert int_png.exists() and int_png.read_bytes()[:8] == PNG_MAGIC_BYTES

    # 4. Verify proposal.tex & proposal_overleaf_bundle.zip include `figures/conceptual_framework.png`
    workspace_dir = tmp_path / "workspace"
    project_id = "rigor_tex_proj"
    proj_dir = _seed_phase2_workspace(workspace_dir, project_id)
    (proj_dir / "proposal_final.md").write_text(
        (proj_dir / "proposal_v1.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    export_out = latex_exporter_node(
        {
            "project_id": project_id,
            "workspace_dir": str(workspace_dir),
            "research_design": validated.model_dump(),
        },
        compile_pdf=False,
    )
    tex_content = Path(export_out["proposal_tex_path"]).read_text(encoding="utf-8")
    assert "\\includegraphics[width=\\textwidth]{figures/conceptual_framework.png}" in tex_content
    assert "\\label{fig:conceptual}" in tex_content and "Figure~\\ref{fig:conceptual}" in tex_content

    with zipfile.ZipFile(export_out["overleaf_bundle_zip_path"], "r") as zf:
        assert "figures/conceptual_framework.png" in set(zf.namelist())
        assert zf.read("figures/conceptual_framework.png")[:8] == PNG_MAGIC_BYTES
