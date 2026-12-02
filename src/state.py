"""LangGraph state definition and Pydantic v2 schemas for Phases 1, 2, & 3."""

from __future__ import annotations

import operator
import re
from typing import Annotated, Any, Literal, Optional, TypedDict

from pydantic import BaseModel, Field, model_validator

ApprovalStatus = Literal["pending", "approved", "revision_requested", "rejected"]
LiteratureSourceAPI = Literal["semantic_scholar", "openalex", "crossref", "arxiv", "scopus"]
FullTextStatus = Literal["oa_fetched", "user_uploaded", "abstract_only"]
CitationIssueType = Literal["missing_citation", "misattributed_source", "outdated_evidence"]
AimMode = Literal["guided", "fast_track"]
ResearchParadigm = Literal["positivism", "interpretivism", "pragmatism"]
SeedDocType = Literal["journal_article", "policy_blueprint", "statistical_report"]
PanelVerdict = Literal[
    "Fundable as is",
    "Minor Revisions",
    "Major Revisions",
    "Reject",
]

PhaseStage = Literal[
    "initialized",
    "grant_analysis",
    "grant_review_hitl",
    "literature_review",
    "fulltext_upload_hitl",
    "literature_synthesis",
    "literature_review_hitl",
    "gap_refinement",
    "phase_1_complete",
    "research_architecture",
    "design_review_hitl",
    "design_refinement",
    "proposal_drafting",
    "phase_2_complete",
    "review_loop",
    "final_proposal_hitl",
    "final_proposal_polish",
    "latex_export",
    "phase_3_complete",
    "manuscript_conversion",
    "manuscript_review_hitl",
    "manuscript_refinement",
    "manuscript_latex_export",
    "phase_4_complete",
]


class EvaluationCriterion(BaseModel):
    """A single review or scoring criterion specified in the grant call."""

    name: str = Field(..., description="Criterion name (e.g., Scientific Merit, Novelty, Impact).")
    weight: Optional[str] = Field(
        default=None,
        description="Explicit weight, percentage, or mark allocation if stated in the call.",
    )
    description: str = Field(
        ..., description="Summary of what reviewers evaluate under this criterion."
    )


class GrantRubric(BaseModel):
    """Structured grant call rubric and constraints extracted by Agent 1 (Grant Analyst)."""

    grant_title: str = Field(..., description="Official title of the grant call or funding scheme.")
    funding_agency: str = Field(..., description="Name of the funding ministry, body, or agency.")
    program_or_call_id: Optional[str] = Field(
        default=None, description="Program code, scheme acronym, or solicitation ID if stated."
    )
    source_language: Optional[str] = Field(
        default=None,
        description="Language(s) of the grant guideline and allowed proposal submission languages.",
    )
    deadline: Optional[str] = Field(
        default=None,
        description="Submission deadline(s) or schedule if stated; None if not specified.",
    )
    budget_ceiling: Optional[str] = Field(
        default=None,
        description="Funding cap, budget range, or ceiling per project if stated.",
    )
    project_duration: Optional[str] = Field(
        default=None, description="Allowed or expected project duration (e.g., 24-36 months)."
    )
    eligibility_criteria: list[str] = Field(
        default_factory=list,
        description="Principal Investigator, team, institutional, or track record eligibility rules.",
    )
    allowable_budget_items: list[str] = Field(
        default_factory=list,
        description="Permitted expenditure categories (e.g., vote codes, talent, consumables, travel).",
    )
    non_allowable_budget_items: list[str] = Field(
        default_factory=list,
        description="Disallowed or restricted expenses explicitly noted in the guideline.",
    )
    thematic_priorities: list[str] = Field(
        default_factory=list,
        description="Priority research clusters, domains, national frameworks, or focus areas.",
    )
    mandatory_sections: list[str] = Field(
        default_factory=list,
        description="Required proposal sections, components, or application attachments.",
    )
    expected_outputs_kpis: list[str] = Field(
        default_factory=list,
        description="Required deliverables and KPIs (e.g., indexed publications, PhD/MSc talent, IP).",
    )
    formatting_and_submission_rules: list[str] = Field(
        default_factory=list,
        description="Submission portal, page/word limits, formatting, or governance rules.",
    )
    evaluation_criteria: list[EvaluationCriterion] = Field(
        default_factory=list,
        description="Evaluation rubric, assessment dimensions, and weights used by panels.",
    )
    key_keywords: list[str] = Field(
        default_factory=list,
        description="High-signal domain and policy keywords extracted from the call.",
    )
    summary: str = Field(
        ...,
        description="Concise executive summary of the grant scheme's purpose, philosophy, and expectations.",
    )


# Alias retained for compatibility
GrantRequirements = GrantRubric


class ProjectIdea(BaseModel):
    """A candidate grant proposal concept generated by Agent 1 aligned with the rubric."""

    idea_id: str = Field(..., description="Short unique identifier such as IDEA-1, IDEA-2, IDEA-3.")
    title: str = Field(..., description="Compelling academic grant proposal title.")
    target_theme: str = Field(
        ..., description="Specific grant priority area, cluster, or domain targeted by this idea."
    )
    core_concept: str = Field(
        ...,
        description="Clear summary of the research problem, core hypothesis/mechanism, and approach.",
    )
    rubric_alignment: str = Field(
        ...,
        description="Explanation of how this idea satisfies the grant's scope, evaluation criteria, and KPIs.",
    )
    preliminary_keywords: list[str] = Field(
        default_factory=list,
        description="Targeted academic search keywords to seed Agent 2's literature & gap search.",
    )
    estimated_duration_and_scope: Optional[str] = Field(
        default=None,
        description="Suggested duration, team/talent plan, and scope fitting the grant limits.",
    )


class GrantAnalystOutput(BaseModel):
    """Combined structured output returned by Agent 1 (Grant Analyst)."""

    grant_rubric: GrantRubric = Field(
        ..., description="Comprehensive rubric and rules extracted from the grant call PDF."
    )
    proposed_ideas: list[ProjectIdea] = Field(
        ...,
        min_length=3,
        description="3 distinct, high-scoring project ideas aligned with the grant rubric.",
    )


class PaperRecord(BaseModel):
    """Unified normalized academic paper schema across S2, OpenAlex, Crossref, and arXiv."""

    paper_id: str = Field(..., description="Provider-specific unique paper ID.")
    source_api: LiteratureSourceAPI = Field(
        default="semantic_scholar",
        description="Origin API ('semantic_scholar', 'openalex', 'crossref', or 'arxiv').",
    )
    title: str = Field(..., description="Paper title.")
    abstract: str = Field(default="", description="Plain-text paper abstract.")
    year: Optional[int] = Field(default=None, description="Publication year.")
    authors: list[str] = Field(default_factory=list, description="Author display names.")
    citation_count: int = Field(default=0, ge=0, description="Total citation count.")
    doi: Optional[str] = Field(default=None, description="Normalized DOI (e.g., 10.1016/...).")
    url: Optional[str] = Field(default=None, description="Canonical landing or DOI URL.")
    venue: Optional[str] = Field(default=None, description="Journal or conference venue.")
    bibtex_key: str = Field(default="", description="Verified citation key for LaTeX/Markdown.")
    bibtex: str = Field(default="", description="Valid BibTeX entry matching bibtex_key.")
    doi_verified: bool = Field(
        default=False,
        description="True when verified against doi.org / Crossref authoritative metadata.",
    )
    is_preprint: bool = Field(
        default=False,
        description="True for working papers / preprints (e.g., arXiv).",
    )
    oa_pdf_url: Optional[str] = Field(
        default=None,
        description="Direct Open-Access PDF URL if available from S2, OpenAlex, or arXiv.",
    )
    fulltext_status: FullTextStatus = Field(
        default="abstract_only",
        description="Full-text availability status ('oa_fetched', 'user_uploaded', or 'abstract_only').",
    )
    local_pdf_path: Optional[str] = Field(
        default=None,
        description="Local filesystem path to the auto-fetched or user-uploaded PDF if available.",
    )


class ShortlistedPaper(BaseModel):
    """Ranked high-relevance paper surfaced at `hitl_upload_fulltexts` for optional full-text enrichment."""

    bibtex_key: str = Field(..., description="Verified BibTeX key.")
    paper_id: str = Field(default="", description="Source paper ID.")
    title: str = Field(..., description="Paper title.")
    authors: list[str] = Field(default_factory=list, description="Author display names.")
    year: Optional[int] = Field(default=None, description="Publication year.")
    venue: Optional[str] = Field(default=None, description="Journal, conference, or preprint venue.")
    citation_count: int = Field(default=0, ge=0, description="Citation count.")
    source_api: str = Field(default="semantic_scholar", description="Origin scholarly API.")
    doi: Optional[str] = Field(default=None, description="Normalized DOI if available.")
    url: Optional[str] = Field(default=None, description="Landing page or DOI URL.")
    oa_pdf_url: Optional[str] = Field(default=None, description="Direct Open-Access PDF URL if available.")
    fulltext_status: FullTextStatus = Field(
        default="abstract_only",
        description="'oa_fetched' | 'user_uploaded' | 'abstract_only'.",
    )
    local_pdf_path: Optional[str] = Field(
        default=None, description="Path inside workspace/<project_id>/fulltext_pdfs/<bibtex_key>.pdf."
    )
    relevance_score: float = Field(default=0.0, description="Computed multi-signal relevance score.")


class FullTextEvidenceCard(BaseModel):
    """Structured methodological, empirical, and limitation extraction from a full-text scholarly PDF."""

    bibtex_key: str = Field(..., description="Verified BibTeX key matching references.bib.")
    title: str = Field(..., description="Paper title.")
    year: Optional[int] = Field(default=None, description="Publication year.")
    theoretical_framework_used: str = Field(
        ...,
        description="Core theory, conceptual lens, or analytical model used by the authors.",
    )
    sample_and_context: str = Field(
        ...,
        description="Empirical dataset, sample size, geographic/institutional context, and period.",
    )
    methodology_and_instruments: str = Field(
        ...,
        description="Econometric, experimental, qualitative, or ML methods, instruments, and measures.",
    )
    key_empirical_findings: str = Field(
        ...,
        description="Concrete effect estimates, qualitative themes, or core analytical results.",
    )
    author_stated_limitations_and_future_gaps: list[str] = Field(
        default_factory=list,
        description="Specific limitations, boundary conditions, and future research directions stated by the authors.",
    )


class ResearchGap(BaseModel):
    """A concrete, evidence-backed research gap identified by Agent 2."""

    gap_id: str = Field(..., description="Short unique identifier (e.g., GAP-1).")
    title: str = Field(..., description="Concise title describing the research gap.")
    description: str = Field(
        ...,
        description="Detailed explanation of what is unresolved in the literature, citing ONLY verified \\cite{key} keys.",
    )
    supporting_bibtex_keys: list[str] = Field(
        default_factory=list,
        description="Verified bibtex_key values from retrieved papers supporting this gap.",
    )
    supporting_paper_ids: list[str] = Field(
        default_factory=list,
        description="Corresponding paper_id values for traceability.",
    )
    alignment_with_grant: str = Field(
        ...,
        description="How addressing this gap directly aligns with the grant call priorities and rubric.",
    )
    novelty_rationale: str = Field(
        ..., description="Why this gap is timely, novel, and compelling to reviewers."
    )
    feasibility_notes: Optional[str] = Field(
        default=None,
        description="Practical scope, data, or methodological considerations.",
    )


class LiteratureSynthesis(BaseModel):
    """Structured literature review and gap analysis produced by Agent 2."""

    search_queries: list[str] = Field(
        default_factory=list,
        description="Queries executed via the unified literature router.",
    )
    total_papers_retrieved: int = Field(
        default=0, ge=0, description="Total deduplicated papers retrieved."
    )
    selected_papers: list[PaperRecord] = Field(
        default_factory=list,
        description="Verified papers available for citation.",
    )
    state_of_the_art_summary: str = Field(
        ...,
        description="Comprehensive thematic literature review markdown body citing ONLY verified \\cite{key} keys.",
    )
    key_themes: list[str] = Field(
        default_factory=list,
        description="Major recurring themes or research clusters in the reviewed literature.",
    )
    identified_gaps: list[ResearchGap] = Field(
        default_factory=list,
        description="Prioritized list of actionable, evidence-backed research gaps.",
    )
    recommended_focus: str = Field(
        ...,
        description="Recommended gap and strategic framing to carry forward into Phase 2 proposal design.",
    )
    source_stats: dict[str, int] = Field(
        default_factory=dict,
        description="Counts by source_api, seed_pdf, and doi_verified.",
    )


# ---------------------------------------------------------------------------
# Scholarly Rigor & Seed Reference Schemas (Academic Quality Upgrade)
# ---------------------------------------------------------------------------


class GrantConstraints(BaseModel):
    """Explicit researcher/scheme budget, duration, and team/KPI constraints."""

    budget_ceiling: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Numeric maximum budget ceiling (e.g., 250000.0).",
    )
    currency: str = Field(
        default="RM",
        description="Currency code or symbol (e.g., 'RM', 'USD', 'EUR').",
    )
    duration_months: Optional[int] = Field(
        default=None,
        ge=1,
        description="Project duration in integer months (e.g., 24 or 36).",
    )
    team_and_kpis: Optional[str] = Field(
        default=None,
        description="Team composition & target KPIs (e.g., '1 PI, 2 Co-Is, 1 PhD GRA, 2 Q1 journals').",
    )


class SeedReferenceRecord(BaseModel):
    """Structured metadata & verified BibTeX extracted from a researcher-supplied seed PDF."""

    file_name: str = Field(..., description="Source PDF filename inside seed_refs_dir.")
    doc_type: SeedDocType = Field(
        ...,
        description="Classification: 'journal_article', 'policy_blueprint', or 'statistical_report'.",
    )
    title: str = Field(..., description="Official document or article title.")
    authors_or_institution: list[str] = Field(
        default_factory=list,
        description="Author names or issuing ministry/agency/institution.",
    )
    year: Optional[int] = Field(default=None, description="Publication or release year.")
    venue_or_publisher: Optional[str] = Field(
        default=None, description="Journal name, ministry, or publishing body."
    )
    doi_or_url: Optional[str] = Field(default=None, description="DOI or official URL if stated.")
    key_statistics_or_mandates: list[str] = Field(
        default_factory=list,
        description="Concrete baseline figures, empirical statistics, or policy mandates extracted.",
    )
    core_claims: list[str] = Field(
        default_factory=list,
        description="Key theoretical, empirical, or policy claims relevant to academic framing.",
    )
    bibtex_key: str = Field(..., description="Deterministic ASCII BibTeX citation key.")
    bibtex: str = Field(..., description="Valid @article or @techreport BibTeX entry.")


class ConstructOrDimension(BaseModel):
    """A variable/construct (Positivism/Pragmatism) or core analytic dimension (Interpretivism)."""

    name: str = Field(..., description="Construct, variable, or qualitative dimension name.")
    role: str = Field(
        ...,
        description=(
            "Role in framework: 'IV', 'Mediator', 'Moderator', 'DV', 'Control' (positivism/pragmatism) "
            "or 'Theoretical Lens', 'Core Dimension', 'Phenomenon' (interpretivism)."
        ),
    )
    operational_definition_or_indicator: str = Field(
        ...,
        description="Measurement scale/proxy/instrument or qualitative sensitizing definition.",
    )


class ConceptualFramework(BaseModel):
    """Structured theoretical & conceptual framework produced by Agent 3."""

    theory_name: str = Field(
        ...,
        description="Anchor scholarly theory or theories (e.g., 'Signaling Theory & Institutional Theory').",
    )
    theory_justification: str = Field(
        ...,
        description="Why this theoretical lens explains the core mechanism or phenomenon better than alternatives.",
    )
    core_constructs_or_variables: list[ConstructOrDimension] = Field(
        default_factory=list,
        description="Structured constructs/variables with explicit roles and operational definitions.",
    )
    propositions_or_hypotheses: list[str] = Field(
        default_factory=list,
        description=(
            "Testable hypotheses (H1..Hn for Positivism), interpretive research propositions "
            "(Interpretivism), or strand-linked hypotheses/meta-inferences (Pragmatism)."
        ),
    )


class ParadigmPositioning(BaseModel):
    """Explicit philosophical & methodological paradigm positioning."""

    selected_paradigm: ResearchParadigm = Field(
        ..., description="'positivism', 'interpretivism', or 'pragmatism'."
    )
    was_auto_recommended: bool = Field(
        default=False,
        description="True when auto-recommended by Agent 3 because researcher left paradigm=None.",
    )
    ontology: str = Field(..., description="Ontological stance on the nature of the research reality.")
    epistemology: str = Field(..., description="Epistemological stance on valid knowledge generation.")
    methodological_fit_justification: str = Field(
        ...,
        description="Axiological & methodological justification linking paradigm to RQs, data, and rigor.",
    )
    strand_design_or_rigor_protocol: str = Field(
        ...,
        description=(
            "Positivism: identification, power & endogeneity checks; "
            "Interpretivism: purposive sampling, saturation & Lincoln-Guba trustworthiness; "
            "Pragmatism: named Mixed-Methods design (e.g., QUAN -> qual), strand weights & joint-display meta-inference."
        ),
    )


class BudgetLineItem(BaseModel):
    """Single itemized budget category entry strictly respecting `budget_ceiling`."""

    category: str = Field(
        ...,
        description=(
            "Vote/category (e.g., 'Talent / Postgraduate GRA', 'Data & Fieldwork', "
            "'Travel & Conferences', 'Publication & Open-Access Fees', 'Research Services')."
        ),
    )
    amount: float = Field(..., ge=0.0, description="Numeric allocation in grant currency.")
    justification: str = Field(
        ..., description="Concrete justification tied to team, sample size, fieldwork, and KPIs."
    )


# ---------------------------------------------------------------------------
# Phase 2 Pydantic Schemas (Agent 3 & Agent 4 + Plot-Ready Figure Schemas)
# ---------------------------------------------------------------------------


class ResearchQuestion(BaseModel):
    """A sharp, answerable academic research question (RQ1..RQn)."""

    rq_id: str = Field(..., description="Identifier such as RQ1, RQ2, RQ3.")
    question: str = Field(..., description="Sharp, specific, answerable research question.")


class ResearchObjective(BaseModel):
    """A measurable research objective mapped 1-to-1 with an RQ (RO1..ROn)."""

    ro_id: str = Field(..., description="Identifier such as RO1, RO2, RO3.")
    rq_id: str = Field(..., description="Corresponding RQ identifier (1-to-1 mapping, e.g., RQ1).")
    objective: str = Field(
        ...,
        description=(
            "Measurable objective starting with a strong action verb "
            "(e.g., 'To formulate...', 'To empirically evaluate...', 'To validate...')."
        ),
    )


class AlignmentMapping(BaseModel):
    """1-to-1 alignment matrix entry linking RQ, RO, data/sample, method, and expected output."""

    rq_id: str = Field(..., description="Research Question ID (e.g., RQ1).")
    ro_id: str = Field(..., description="Research Objective ID (e.g., RO1).")
    data_source_or_sample: str = Field(
        ..., description="Target dataset, sample frame, corpus, or experimental testbed."
    )
    method_and_analysis: str = Field(
        ..., description="Specific analytical, econometric, experimental, or ML/system technique."
    )
    expected_output: str = Field(
        ..., description="Concrete scholarly deliverable, model, artifact, or policy output."
    )


class MethodologyDesign(BaseModel):
    """Comprehensive research methodology covering all empirical/system & governance facets."""

    overview_and_paradigm: str = Field(
        ..., description="Overall research design, paradigm, and multi-phase operational logic."
    )
    sampling_and_data_collection: str = Field(
        ..., description="Data sources, sampling strategy, sample size rationale, and acquisition plan."
    )
    instruments_variables_or_architecture: str = Field(
        ...,
        description="Key constructs/variables, econometric specifications, experimental protocols, or system architecture.",
    )
    analytical_techniques: str = Field(
        ...,
        description="Statistical, econometric, qualitative, computational, or ML validation methods mapped to each RO.",
    )
    ethical_considerations: str = Field(
        ..., description="Data privacy, institutional ethics clearance, informed consent, or governance protocols."
    )
    risk_mitigation: str = Field(
        ..., description="Key technical, data, or execution risks and concrete contingency strategies."
    )


class GanttTask(BaseModel):
    """Plot-ready structured Gantt schedule task spanning integer months within the grant duration."""

    task_id: str = Field(..., description="Short task identifier such as T1, T2, WP1.1.")
    phase_name: str = Field(
        ..., description="Work package or phase group name (e.g., 'Phase 1: Data & Ethics')."
    )
    task_name: str = Field(..., description="Concise descriptive name of the research task.")
    start_month: int = Field(
        ..., ge=1, description="1-based start month integer (e.g., 1, 4, 7)."
    )
    end_month: int = Field(
        ..., ge=1, description="1-based inclusive end month integer (>= start_month, up to 24 or 36)."
    )
    linked_ro: str = Field(
        ..., description="Linked Research Objective ID(s), e.g., 'RO1', 'RO2', or 'All ROs'."
    )


class MilestoneItem(BaseModel):
    """Chronological plot-ready project milestone matched to the grant duration and KPIs."""

    milestone_id: str = Field(..., description="Identifier such as M1, M2, M3...")
    title: str = Field(..., description="Concise milestone name.")
    target_month: int = Field(
        default=6,
        ge=1,
        description="Target completion month integer within the grant duration (e.g., 6, 12, 18, 24).",
    )
    deliverable: str = Field(
        default="",
        description="Concrete milestone deliverable and verification artifact.",
    )
    kpi_metric: str = Field(
        default="",
        description="Measurable grant KPI metric satisfied by this milestone (e.g., 'Q1 Manuscript #1 Submitted').",
    )
    # Synchronized string aliases preserved for seamless backwards compatibility
    target_period: str = Field(
        default="",
        description="Formatted target month/quarter string (e.g., 'Month 6 (Q2)').",
    )
    deliverables: str = Field(
        default="",
        description="Alias synchronized with `deliverable`.",
    )
    kpi_link: str = Field(
        default="",
        description="Alias synchronized with `kpi_metric`.",
    )

    @model_validator(mode="before")
    @classmethod
    def _sync_milestone_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)

        # Synchronize deliverable <-> deliverables
        deliv = (out.get("deliverable") or out.get("deliverables") or "").strip()
        out["deliverable"] = deliv
        out["deliverables"] = out.get("deliverables") or deliv

        # Synchronize kpi_metric <-> kpi_link
        kpi = (out.get("kpi_metric") or out.get("kpi_link") or "").strip()
        out["kpi_metric"] = kpi
        out["kpi_link"] = out.get("kpi_link") or kpi

        # Synchronize target_month <-> target_period
        raw_tm = out.get("target_month")
        raw_tp = str(out.get("target_period") or "").strip()

        if raw_tm is None and raw_tp:
            m_month = re.search(r"month\s*(\d+)", raw_tp, flags=re.IGNORECASE)
            if m_month:
                raw_tm = int(m_month.group(1))
            else:
                m_q = re.search(r"q\s*(\d+)", raw_tp, flags=re.IGNORECASE)
                if m_q:
                    raw_tm = int(m_q.group(1)) * 3
                else:
                    m_any = re.search(r"(\d+)", raw_tp)
                    raw_tm = int(m_any.group(1)) if m_any else 6

        tm_int = max(1, int(raw_tm)) if raw_tm is not None else 6
        out["target_month"] = tm_int
        if not raw_tp:
            quarter = (tm_int - 1) // 3 + 1
            out["target_period"] = f"Month {tm_int} (Q{quarter})"

        return out


class FlowchartStage(BaseModel):
    """Granular multi-column research methodology stage for publication-grade architecture figures."""

    stage_number: int = Field(..., ge=1, description="Sequential stage number (1, 2, 3, 4...).")
    phase_title: str = Field(
        ..., description="Concise phase title (e.g., 'Empirical Panel & Instrument Construction')."
    )
    linked_rqs_ros: str = Field(
        ..., description="Explicitly linked RQs and ROs (e.g., 'RQ1 / RO1' or 'RQ2-RQ3 / RO2-RO3')."
    )
    inputs_and_data: str = Field(
        ...,
        description="Specific datasets, sampling frames, sample size N, variables, or archival sources.",
    )
    methods_and_models: str = Field(
        ...,
        description="Concrete econometric, statistical, experimental, qualitative, or AI/ML specifications.",
    )
    validation_or_robustness: str = Field(
        ...,
        description="Identification checks, endogeneity/2SLS tests, out-of-sample CV, sensitivity, or IRB validation.",
    )
    key_outputs: str = Field(
        ...,
        description="Tangible scholarly outputs, validated models, datasets, IP, or policy artifacts.",
    )


class ResearchDesign(BaseModel):
    """Structured output produced by Agent 3 (Research Architect)."""

    problem_statement: str = Field(
        ...,
        description=(
            "Crisp, evidence-backed problem statement anchored to research_gap.md "
            "and citing ONLY verified \\cite{key} entries from references.bib."
        ),
    )
    research_questions: list[ResearchQuestion] = Field(
        ...,
        min_length=3,
        max_length=4,
        description="3 to 4 sharp, answerable Research Questions (RQ1..RQn).",
    )
    research_objectives: list[ResearchObjective] = Field(
        ...,
        min_length=3,
        max_length=4,
        description="3 to 4 measurable Research Objectives (RO1..ROn) mapped 1-to-1 with RQ1..RQn.",
    )
    alignment_matrix: list[AlignmentMapping] = Field(
        ...,
        min_length=3,
        max_length=4,
        description="1-to-1 alignment rows connecting each RQ_i and RO_i to data, method, and output.",
    )
    methodology: MethodologyDesign = Field(
        ..., description="Detailed end-to-end research methodology and risk governance."
    )
    paradigm_positioning: Optional[ParadigmPositioning] = Field(
        default=None,
        description="Philosophical & methodological paradigm justification (positivism, interpretivism, or pragmatism).",
    )
    conceptual_framework: Optional[ConceptualFramework] = Field(
        default=None,
        description="Structured theoretical lens, constructs/roles, and hypotheses or propositions.",
    )
    budget_table: list[BudgetLineItem] = Field(
        default_factory=list,
        description="Itemized project budget allocation strictly <= budget_ceiling.",
    )
    gantt_tasks: list[GanttTask] = Field(
        default_factory=list,
        description=(
            "6 to 10 structured Gantt tasks (`task_id`, `phase_name`, `task_name`, "
            "`start_month`, `end_month`, `linked_ro`) spanning the full grant duration."
        ),
    )
    milestones: list[MilestoneItem] = Field(
        ...,
        min_length=4,
        description=(
            "Chronological milestones (`M1..Mn`) with integer `target_month`, "
            "`title`, `deliverable`, and `kpi_metric`."
        ),
    )
    detailed_flowchart_stages: list[FlowchartStage] = Field(
        default_factory=list,
        description=(
            "3 to 5 granular multi-column workflow stages capturing sampling/datasets, "
            "variables/instruments, analytical/AI models, robustness checks, and deliverables."
        ),
    )
    flowchart_mermaid: str = Field(
        ...,
        description=(
            "Standalone Mermaid `flowchart TD` diagram showing research phases, methods, and outputs, "
            'with all node labels wrapped in double quotes `["..."]`.'
        ),
    )
    gantt_mermaid: str = Field(
        ...,
        description="Standalone Mermaid `gantt` chart matching project duration, work packages/phases, and milestones.",
    )


class ProposalDraftOutput(BaseModel):
    """Structured narrative sections drafted by Agent 4 (Proposal Drafter)."""

    proposal_title: str = Field(..., description="Final polished academic grant proposal title.")
    executive_summary: str = Field(
        ...,
        description="Persuasive executive summary / abstract synthesizing problem, novelty, methods, and impact.",
    )
    background_and_literature_synthesis: str = Field(
        ...,
        description=(
            "Cohesive scholarly background & state-of-the-art literature review citing ONLY verified \\cite{key} entries."
        ),
    )
    problem_statement_and_research_gap: str = Field(
        ...,
        description=(
            "Compelling problem statement and research gap positioning citing ONLY verified \\cite{key} entries."
        ),
    )
    research_questions_and_objectives_narrative: str = Field(
        ...,
        description="Focused narrative introducing the 1-to-1 RQs, ROs, and overarching hypotheses/propositions.",
    )
    comprehensive_methodology_narrative: str = Field(
        ...,
        description=(
            "Rigorous methodology narrative aligned with the grant rubric, citing verified methodological precedents via \\cite{key} where relevant."
        ),
    )
    project_schedule_and_governance_narrative: str = Field(
        ...,
        description="Project management, work-package sequencing, postgraduate talent supervision, and milestone governance.",
    )
    expected_outcomes_impact_and_kpis: str = Field(
        ...,
        description="Concrete academic publications, talent development, socio-economic/policy impact, and KPI alignment.",
    )
    budget_justification_summary: str = Field(
        ...,
        description=(
            "Realistic budget allocation & justification strictly respecting the grant ceiling and allowable/non-allowable rules."
        ),
    )


# ---------------------------------------------------------------------------
# Phase 3 Pydantic Schemas (Agent 5: 3-Round Review Committee)
# ---------------------------------------------------------------------------


class CriterionScore(BaseModel):
    """Score for a single evaluation criterion from the grant rubric."""

    criterion_name: str = Field(..., description="Criterion name matching the grant rubric.")
    weight: float = Field(
        ...,
        ge=0.0,
        description="Numeric criterion weight (e.g., 40.0 for 40% weight).",
    )
    score_out_of_100: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Score on a 0 to 100 scale for this criterion.",
    )
    justification: str = Field(
        ...,
        description="Specific justification referencing strengths and weaknesses in the current draft.",
    )


class CitationAuditFlag(BaseModel):
    """Specific citation quality issue flagged by Agent 5 for bounded surgical literature lookup."""

    claim_or_location: str = Field(
        ...,
        description="The exact sentence or section containing a weak, outdated, or misattributed citation.",
    )
    current_cited_key: Optional[str] = Field(
        default=None,
        description="The problematic \\cite{key} currently in the draft, if any.",
    )
    issue_type: CitationIssueType = Field(
        ...,
        description="'missing_citation', 'misattributed_source', or 'outdated_evidence'.",
    )
    suggested_search_query: str = Field(
        ...,
        description="Crisp 4-7 word academic search query to retrieve a genuinely relevant source.",
    )


class ReviewPanelLLMOutput(BaseModel):
    """Structured output generated by the 3-persona Review Committee LLM call."""

    criterion_scores: list[CriterionScore] = Field(
        ...,
        min_length=1,
        description="Criterion-by-criterion scores covering the grant rubric.",
    )
    panel_verdict: PanelVerdict = Field(
        ...,
        description="Overall panel decision ('Fundable as is', 'Minor Revisions', 'Major Revisions', or 'Reject').",
    )
    domain_specialist_critique: list[str] = Field(
        ...,
        min_length=1,
        description="Domain Specialist critiques on novelty, theoretical framing, and literature depth.",
    )
    methodologist_critique: list[str] = Field(
        ...,
        min_length=1,
        description="Methodologist critiques on RQ-RO-method alignment, identification/sampling rigor, feasibility, and risks.",
    )
    grant_officer_critique: list[str] = Field(
        ...,
        min_length=1,
        description="Grant Officer critiques on funder priorities, milestones, KPI deliverables, budget, and ROI.",
    )
    required_fixes: list[str] = Field(
        default_factory=list,
        description="Concrete, actionable revision items the Reviser must execute in this round (empty if >=90/100 and ready).",
    )
    citation_audit_flags: list[CitationAuditFlag] = Field(
        default_factory=list,
        description="Targeted citation audit flags for missing, misattributed, or outdated citations.",
    )


class ReviewRoundResult(BaseModel):
    """Validated review record for a single round (with Python-computed weighted score)."""

    round_number: int = Field(..., ge=1, le=3, description="Review round number (1, 2, or 3).")
    criterion_scores: list[CriterionScore]
    overall_weighted_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Exact weighted score (0-100) computed deterministically in Python.",
    )
    panel_verdict: PanelVerdict
    domain_specialist_critique: list[str]
    methodologist_critique: list[str]
    grant_officer_critique: list[str]
    required_fixes: list[str]
    citation_audit_flags: list[CitationAuditFlag] = Field(
        default_factory=list,
        description="Targeted citation audit flags raised during this review round.",
    )
    revision_changelog: list[str] = Field(
        default_factory=list,
        description="Summary of concrete edits applied by `revise_proposal` to resolve `required_fixes`.",
    )


class ProposalRevisionOutput(BaseModel):
    """Structured output returned by `revise_proposal` and `polish_final_proposal`."""

    revised_proposal_md: str = Field(
        ...,
        description=(
            "Complete, improved grant proposal in Markdown preserving all required sections, "
            "tables, figure references, Mermaid diagrams, and ONLY verified \\cite{key} citations."
        ),
    )
    revision_changelog: list[str] = Field(
        ...,
        min_length=1,
        description="Concise item-by-item changelog explaining how each required fix or instruction was resolved.",
    )


class HumanFeedback(BaseModel):
    """Record of a Human-in-the-Loop (HITL) review decision."""

    stage: str = Field(..., description="Workflow stage reviewed by the human researcher.")
    status: ApprovalStatus = Field(default="pending", description="Decision outcome.")
    comments: str = Field(default="", description="Free-text guidance or revision instructions.")
    selected_idea_id: Optional[str] = Field(
        default=None, description="Chosen project idea ID after Agent 1 review."
    )
    selected_gap_ids: list[str] = Field(
        default_factory=list,
        description="Gap IDs chosen by the researcher to pursue (used after literature review).",
    )


# ---------------------------------------------------------------------------
# Phase 4 Pydantic Schemas (Agent 6b: IMRaD Journal Manuscript Converter)
# ---------------------------------------------------------------------------


class ResultFinding(BaseModel):
    """Structured empirical, analytical, or Registered-Report finding mapped to an RQ/RO."""

    finding_id: str = Field(..., description="Short identifier such as F1, F2, F3.")
    linked_rq_ro: str = Field(..., description="Linked Research Question & Objective (e.g., 'RQ1 / RO1').")
    hypothesis_or_focus: str = Field(
        ..., description="Tested hypothesis, proposition, or analytical inquiry."
    )
    primary_result: str = Field(
        ...,
        description=(
            "Key quantitative estimate, qualitative theme, or expected analytical finding "
            "(explicitly marked as '[EMPIRICAL PLACEHOLDER]' if empirical results were not yet supplied)."
        ),
    )
    validation_and_robustness: str = Field(
        ..., description="Statistical significance, confidence/robustness check, or validation outcome."
    )


class IMRaDManuscriptOutput(BaseModel):
    """Structured IMRaD journal manuscript produced by Agent 6b (`manuscript_converter`)."""

    manuscript_title: str = Field(
        ..., description="Publication-grade journal article title (distinct from grant scheme jargon)."
    )
    running_head: str = Field(
        ..., description="Concise running head (<= 55 characters) for journal page headers."
    )
    abstract: str = Field(
        ...,
        description=(
            "200-250 word journal abstract covering Background, Objective, Methods, Results, "
            "and Implications (must NOT contain \\cite{} commands)."
        ),
    )
    keywords: list[str] = Field(
        ...,
        min_length=4,
        max_length=6,
        description="4 to 6 scholarly indexing keywords.",
    )
    introduction_md: str = Field(
        ...,
        description=(
            "Scholarly IMRaD Introduction (motivation, theoretical framing, literature gap, RQs, "
            "and summary of contributions) written in present/past journal tense, citing ONLY verified \\cite{key} keys."
        ),
    )
    methods_md: str = Field(
        ...,
        description=(
            "Rigorous IMRaD Data, Identification & Methodology section (sample, variables/architecture, "
            "analytical models, and robustness design — NO grant budget or Gantt schedule), citing ONLY verified \\cite{key} keys."
        ),
    )
    results_findings: list[ResultFinding] = Field(
        ...,
        min_length=3,
        max_length=5,
        description="3 to 5 structured findings mapped to the study's RQs/ROs for Tables & Figures.",
    )
    results_md: str = Field(
        ...,
        description=(
            "IMRaD Results section presenting main findings, subgroup/heterogeneity analyses, and robustness checks."
        ),
    )
    discussion_md: str = Field(
        ...,
        description=(
            "IMRaD Discussion comparing findings with prior literature via verified \\cite{key} citations, "
            "theoretical contributions, policy/managerial implications, and limitations."
        ),
    )
    conclusion_md: str = Field(
        ..., description="Concise IMRaD Conclusion synthesizing core takeaways and future research."
    )
    declarations_md: str = Field(
        ...,
        description=(
            "Journal declarations covering Funding Acknowledgment (crediting the grant scheme & agency), "
            "Data & Code Availability, Institutional Ethics, and Competing Interests."
        ),
    )


class GraphState(TypedDict, total=False):
    """Shared LangGraph state persisted via SqliteSaver across Phases 1, 2, & 3."""

    # Project & session metadata
    project_id: str
    thread_id: str
    workspace_dir: str
    current_stage: PhaseStage

    # Researcher inputs & optional scholarly rigor context
    grant_pdf_path: str
    research_topic: str
    raw_grant_text: str
    researcher_context: Optional[dict[str, Any]]
    overarching_aim: Optional[str]
    aim_mode: AimMode
    seed_refs_dir: Optional[str]
    seed_references: list[dict[str, Any]]
    seed_references_path: Optional[str]
    paradigm: Optional[ResearchParadigm]
    theoretical_lens: Optional[str]
    known_datasets_or_sample: Optional[str]
    grant_constraints: Optional[dict[str, Any]]

    # Agent 1 (Grant Analyst) outputs
    grant_rubric: Optional[GrantRubric]
    proposed_ideas: list[ProjectIdea]
    grant_rubric_path: Optional[str]
    ideas_path: Optional[str]

    # HITL checkpoint 1 (hitl_select_idea)
    grant_approval_status: ApprovalStatus
    grant_human_feedback: str
    selected_idea: Optional[ProjectIdea]
    selected_idea_path: Optional[str]

    # Agent 2 (Literature & Gap Agent) + Full-Text PDF Enrichment outputs
    search_queries: list[str]
    retrieved_papers: list[PaperRecord]
    shortlisted_papers: list[dict[str, Any]]
    fulltext_evidence_cards: list[dict[str, Any]]
    fulltext_step_completed: bool
    uploaded_fulltext_pdf_paths: list[str]
    fulltext_dir: Optional[str]
    fulltext_evidence_path: Optional[str]
    literature_synthesis: Optional[LiteratureSynthesis]
    lit_review_md: str
    research_gap_md: str
    papers_raw_path: Optional[str]
    references_bib_path: Optional[str]
    lit_review_path: Optional[str]
    research_gap_path: Optional[str]

    # HITL checkpoint 2 (hitl_approve_gap & refine_gap)
    gap_approved: bool
    gap_feedback: str
    refetch_requested: bool
    lit_approval_status: ApprovalStatus
    lit_human_feedback: str
    selected_gap_ids: list[str]

    # Agent 3 (Research Architect) & HITL checkpoint 3 outputs (Phase 2)
    research_design: dict[str, Any]
    research_design_md: str
    flowchart_mmd: str
    timeline_mmd: str
    research_design_json_path: Optional[str]
    research_design_md_path: Optional[str]
    flowchart_mmd_path: Optional[str]
    timeline_mmd_path: Optional[str]
    flowchart_png_path: Optional[str]
    gantt_png_path: Optional[str]
    milestones_png_path: Optional[str]
    conceptual_framework_png_path: Optional[str]
    design_approved: bool
    design_feedback: Optional[str]

    # Agent 4 (Proposal Drafter) outputs (Phase 2)
    proposal_v1_md: str
    proposal_v1_path: Optional[str]

    # Agent 5 (3-Round Review Committee) & HITL checkpoint 4 outputs (Phase 3)
    current_proposal_md: str
    review_round: int
    review_loop_complete: bool
    review_history: list[dict[str, Any]]
    mid_review_citations_added: list[dict[str, Any]]
    review_scorecard_path: Optional[str]
    proposal_final_md: str
    proposal_final_path: Optional[str]
    final_approved: bool
    final_feedback: Optional[str]

    # Agent 6a (LaTeX / Word / Direct PDF Proposal Exporter) outputs (Phase 3)
    proposal_tex_path: str
    proposal_docx_path: Optional[str]
    proposal_pdf_path: Optional[str]
    readme_latex_path: Optional[str]
    overleaf_bundle_zip_path: Optional[str]

    # Agent 6b (IMRaD Journal Manuscript Converter) & HITL checkpoint 5 outputs (Phase 4)
    target_journal: str
    research_outputs_notes: str
    manuscript_data: dict[str, Any]
    manuscript_md: str
    manuscript_json_path: Optional[str]
    manuscript_md_path: Optional[str]
    manuscript_results_png_path: Optional[str]
    manuscript_approved: bool
    manuscript_feedback: Optional[str]
    manuscript_tex_path: Optional[str]
    manuscript_docx_path: Optional[str]
    manuscript_pdf_path: Optional[str]
    readme_manuscript_path: Optional[str]
    manuscript_overleaf_zip_path: Optional[str]

    # Cross-cutting tracking (append-only lists via operator.add)
    feedback_history: Annotated[list[HumanFeedback], operator.add]
    errors: Annotated[list[str], operator.add]
    revision_count: int
