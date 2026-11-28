# Overleaf & LaTeX Compilation Guide (`EntreEdu`)

Local `pdflatex` compilation was skipped or unavailable — upload directly to Overleaf below.

## Option A: 1-Click Overleaf ZIP Upload (Recommended)
1. Open [Overleaf](https://www.overleaf.com/) and click **New Project -> Upload Project**.
2. Select `proposal_overleaf_bundle.zip` from this workspace folder.
3. Overleaf will automatically unpack `proposal.tex`, `references.bib`, and all three 300-DPI figures inside `figures/` and compile your PDF.

## Option B: Manual File Upload to Overleaf
Upload the following into an Overleaf project preserving the `figures/` subfolder:
- `proposal.tex` (main document)
- `references.bib` (verified BibTeX database)
- `figures/conceptual_framework.png` (300-DPI theoretical & conceptual framework)
- `figures/research_flowchart.png` (300-DPI multi-stage methodology architecture)
- `figures/gantt_chart.png` (300-DPI phased Gantt schedule)
- `figures/milestones_roadmap.png` (300-DPI milestone & KPI roadmap)

## Local CLI Compilation (TeX Live / MiKTeX)
```bash
pdflatex -interaction=nonstopmode proposal.tex
bibtex proposal
pdflatex -interaction=nonstopmode proposal.tex
pdflatex -interaction=nonstopmode proposal.tex
```
