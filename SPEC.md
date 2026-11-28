# SPEC.md — Multi-Agent Academic Grant & Publication System

## 1. Project Overview
Build a modular, Human-in-the-Loop (HITL) multi-agent AI system in Python that helps academic researchers go from a **grant call PDF** to a **peer-reviewed, LaTeX-formatted grant proposal**, and convert research outputs into an **Overleaf-ready IMRaD journal manuscript**.

The full system has 6 specialized agents across 4 phases (ALL PHASES IMPLEMENTED):
1. **Grant Analyst** (Phase 1 — Grant Rubric Extraction & Tailored Project Ideas)
2. **Literature & Gap Agent** (Phase 1 — 2-Strike Semantic Scholar -> OpenAlex Search, BibTeX, Review & Gaps)
3. **Research Architect** (Phase 2 — Problem Statement, 1-to-1 RQs & ROs, Alignment Matrix, Methodology, Milestones, & 300-DPI Matplotlib Figures)
4. **Proposal Drafter** (Phase 2 — Full Grant-Ready `proposal_v1.md` with Strict BibTeX Guardrails)
5. **3-Round Review Committee** (Phase 3 — Exact Weighted Scoring, Multi-Persona Critiques, Iterative Revision Loop `v1 -> v2 -> v3 -> final`)
6. **LaTeX & Publication Agent** (Phase 3a: Compilable `proposal.tex` + `proposal_overleaf_bundle.zip`; Phase 4 / Agent 6b: IMRaD Journal Manuscript Converter `manuscript_imrad.md` + `manuscript.tex` + `manuscript_overleaf_bundle.zip`)

---

## 2. Tech Stack & Dependencies
- **Language:** Python 3.11+
- **Orchestration:** `langgraph` + `langgraph-checkpoint-sqlite` (`SqliteSaver` backed by `workspace/checkpoints.db` for local state persistence and HITL pauses)
- **LLM Integration:** `langchain-google-genai` (default to `gemini-3.8-flash`, configurable via `.env`)
- **PDF Parsing:** `pymupdf` (`fitz`) to extract text from grant call PDFs and optional research result PDFs
- **HTTP Client:** `httpx` (with retry/backoff for API rate limits)
- **Publication Figures:** `matplotlib` (`Agg` backend, 300-DPI PNG generation for Methodology Flowchart, Gantt Schedule, Milestones Roadmap, and Manuscript Findings Summary)
- **Literature APIs & 2-Strike Fallback Rule:**
  - **Primary:** Semantic Scholar Academic Graph API (`https://api.semanticscholar.org/graph/v1/paper/search`)
  - **Automatic Fallback:** OpenAlex API (`https://api.openalex.org/works`, optional `OPENALEX_API_KEY`)
  - **2-Strike Fallback Rule:** Try Semantic Scholar up to **2 attempts** per query; if both fail (HTTP 429/5xx, timeout, network error, or 0 valid papers with abstracts), automatically switch to OpenAlex, reconstruct abstracts from `abstract_inverted_index`, and build `@article` BibTeX entries.
- **Citation Integrity Guardrail:** All drafting, revision, and IMRaD manuscript agents may ONLY cite `\cite{key}` entries present in `references.bib`; Python post-validation strips any unverified citation keys.
- **Data Validation:** `pydantic` v2 for structured LLM outputs
- **CLI / Testing:** `pytest` + interactive `main.py` CLI runner supporting Phases 1–4 HITL checkpoints and seamless resume

---

## 3. Workflow & HITL Checkpoints (Phases 1–4)
1. **`grant_analyst` (Agent 1):** Parses grant PDF -> saves `grant_rubric.json` and `ideas.md`.
2. **`hitl_select_idea` (HITL Gate 1):** Surfaces proposed ideas via `interrupt()`; saves `selected_idea.json`.
3. **`lit_reviewer` (Agent 2):** Runs 2-strike literature search -> saves `papers_raw.json`, `references.bib`, `lit_review.md`, and `research_gap.md`.
4. **`hitl_approve_gap` (HITL Gate 2) & `refine_gap`:** Approves or refines `research_gap.md` -> routes to `research_architect`.
5. **`research_architect` (Agent 3):** Generates 1-to-1 RQs & ROs, Alignment Matrix, Methodology, structured `gantt_tasks`, `milestones`, `detailed_flowchart_stages`, `.mmd` sources, and 300-DPI `figures/{research_flowchart,gantt_chart,milestones_roadmap}.png`.
6. **`hitl_approve_design` (HITL Gate 3) & `refine_design`:** Approves or refines research design -> routes to `proposal_drafter`.
7. **`proposal_drafter` (Agent 4):** Compiles `proposal_v1.md` -> routes to `init_review_loop`.
8. **`review_committee` <-> `revise_proposal` (Agent 5 — 3-Round Loop):** Scores and iteratively revises across Rounds 1–3 (`proposal_v2.md`, `proposal_v3.md`, `proposal_final.md`, `review_scorecard.md`).
9. **`hitl_approve_final_proposal` (HITL Gate 4) & `polish_final_proposal`:** Approves or polishes `proposal_final.md` -> routes to `latex_exporter`.
10. **`latex_exporter` (Agent 6a):** Exports `proposal.tex`, `proposal_overleaf_bundle.zip`, and `README_LATEX.md`.
11. **`manuscript_converter` (Agent 6b — Phase 4):** Transforms the approved grant research design, literature synthesis, and researcher outputs/findings into a full **IMRaD Journal Manuscript** (`manuscript_imrad.json`, `manuscript_imrad.md`, and 300-DPI `figures/manuscript_results_summary.png`).
12. **`hitl_approve_manuscript` (HITL Gate 5) & `refine_manuscript`:** Surfaces the IMRaD draft for researcher review/revision -> routes on approval to `manuscript_latex_exporter`.
13. **`manuscript_latex_exporter` (Agent 6b LaTeX):** Exports `manuscript.tex` (from `src/templates/manuscript_template.tex`), `manuscript_overleaf_bundle.zip`, and `README_MANUSCRIPT_LATEX.md` -> routes to `END`.

---

## 4. Directory Structure

```text
MyProposal/
├── SPEC.md
├── .env.example              # GEMINI_API_KEY, SEMANTIC_SCHOLAR_API_KEY, OPENALEX_API_KEY (optional)
├── requirements.txt
├── app.py                    # Streamlit Guided Phase Wizard Dashboard (Phases 1-4 + HITL + Analytics)
├── main.py                   # Interactive CLI entry point for Phases 1–4 with HITL & resume
├── .streamlit/
│   └── config.toml           # Clean Academic Light Theme configuration
├── workspace/                # File-based memory (all agent outputs + checkpoints.db saved here)
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── config.py             # Loads env vars and model settings
│   ├── state.py              # LangGraph GraphState TypedDict & Pydantic schemas (Phases 1–4)
│   ├── graph.py              # LangGraph StateGraph wiring + SqliteSaver + 5 HITL gate nodes
│   ├── ui/
│   │   ├── __init__.py
│   │   ├── state_bridge.py       # LangGraph checkpoint & workspace bridge for Streamlit
│   │   └── components.py         # Stepper, Dual-Mode HITL editors, 3-round analytics, & download hub
│   ├── templates/
│   │   ├── proposal_template.tex   # Overleaf-ready LaTeX grant proposal template
│   │   └── manuscript_template.tex # Overleaf-ready LaTeX IMRaD journal manuscript template
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── pdf_parser.py           # Extracts clean text from grant call / results PDFs
│   │   ├── reference_ingestor.py   # Seed PDF folder parser (journal/policy/stats -> BibTeX)
│   │   ├── semantic_scholar.py     # Primary Semantic Scholar API client (max 2 attempts)
│   │   ├── openalex.py             # OpenAlex fallback client + inverted-index abstract & BibTeX builder
│   │   ├── literature_search.py    # Unified 2-strike router & DOI/title deduplicator
│   │   └── figure_generator.py     # Deterministic 300-DPI Matplotlib PNG renderer (5 figures)
│   └── agents/
│       ├── __init__.py
│       ├── grant_analyst.py        # Agent 1 (Mode A guided vs Mode B fast-track + seed PDF context)
│       ├── lit_reviewer.py         # Agent 2
│       ├── research_architect.py   # Agent 3 (Paradigm enforcement, Conceptual Framework, Budget cap)
│       ├── proposal_drafter.py     # Agent 4 (Academic Prose Guardrail + itemized budget)
│       ├── review_committee.py     # Agent 5 (4-pillar academic rigor & 3-round revision committee)
│       ├── latex_exporter.py       # Agent 6a (grant proposal LaTeX & Overleaf ZIP exporter)
│       └── manuscript_converter.py # Agent 6b (Phase 4 IMRaD manuscript converter & LaTeX exporter)
└── tests/
    ├── test_phase1.py          # Offline unit & graph tests for Phase 1
    ├── test_phase2.py          # Offline unit & graph tests for Phase 2
    ├── test_phase3.py          # Offline unit & graph tests for Phase 3
    ├── test_figures.py         # 300-DPI PNG figure & Overleaf bundle tests
    ├── test_phase4.py          # Offline unit & graph tests for Phase 4 (IMRaD converter & LaTeX)
    ├── test_academic_rigor.py  # Offline tests for Mode A/B, seed PDFs, paradigms, budget cap, & anti-slop
    └── test_streamlit_ui.py    # Headless Streamlit AppTest suite for the Guided Phase Wizard UI
```
