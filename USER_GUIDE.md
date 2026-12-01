# Research Grant Proposal and Output Crafter — User Guide
*Developed by ARA*

**Research Grant Proposal and Output Crafter** is a Human-in-the-Loop (HITL) multi-agent academic research system. It transforms a funding agency's **Grant Call PDF** into a peer-reviewed, citation-verified **Grant Proposal** (Word `.docx` / Google Docs, Direct `.pdf`, and Overleaf `.zip` / `.tex`)—and optionally converts the completed design and empirical findings into a journal-ready **IMRaD Manuscript**.

---

## 1. Before You Start: Choose Your AI Model & API Key (Left Sidebar)

Your API key is held **only in your current browser tab's memory (`st.session_state`)**. It is never written to disk, logged, or shared with other users.

1. In the left sidebar under **🔑 AI Model & API Key**, select an **AI Provider**:
   - **Google Gemini** *(Default: `gemini-2.5-flash`, plus `gemini-2.5-pro`, `gemini-2.5-flash-lite`, `gemini-2.0-flash`, `gemini-1.5-pro`; click **🔄 Fetch All Live Google Models** to load all models enabled on your key)* — [Get a Gemini API Key](https://aistudio.google.com/apikey)
   - **DeepSeek** *(Default: `deepseek-chat`, plus `deepseek-reasoner`)* — [Get a DeepSeek Key](https://platform.deepseek.com/api_keys)
   - **Qwen (Alibaba DashScope)** *(Default: `qwen-max`, plus `qwen-plus`, `qwen-flash`, `qwen-turbo`, with International/US/China region selector)* — [Get a DashScope Key](https://bailian.console.alibabacloud.com/?apiKey=1)
   - **Z.ai (GLM)** *(Default: `glm-5`, plus `glm-4.7-flash`, `glm-4.5`, with Standard & GLM Coding Plan endpoints)* — [Get a Z.ai Key](https://z.ai/manage-apikey/apikey-list)
   - **OpenAI** *(Default: `gpt-4.1`, plus `gpt-4.1-mini`, `gpt-4o`, `gpt-4o-mini`)* — [Get an OpenAI Key](https://platform.openai.com/api-keys)
   - **Anthropic Claude** *(Default: `claude-sonnet-4-5`, plus `claude-3-7-sonnet-latest`, `claude-3-5-haiku-latest`)* — [Get an Anthropic Key](https://console.anthropic.com/api-keys)
   - Choose **`Custom Model ID...`** under any provider to enter any newly released or preview model ID.
2. Paste your API key into the password box *(or enter an **Invite Code** if provided by your administrator)*.

---

## 2. Step-by-Step Workflow (Phases 1 → 4)

### Phase 1: Grant Analysis, Literature Retrieval & Research Gaps
1. **Upload Grant Call PDF:** Upload your funder's guideline PDF (e.g., FRGS, KPT, Horizon, NIH/NSF) or check **Use bundled `sample_grant.pdf`** to test immediately.
2. **Research Domain & Optional Aim:**
   - Leave **Overarching Research Aim** blank (or choose **Guided**) to receive **3 distinct grant-aligned ideas** at **HITL Checkpoint 1**.
   - Choose **Fast-Track** with an Overarching Aim to sharpen your concept automatically and jump straight to Literature Search.
3. **Advanced Academic Rigor & Seed Reference PDFs (Optional):**
   - Upload **Seed Reference PDFs** (key journal papers, national policy blueprints, DOSM/World Bank statistical reports) to anchor baseline statistics without forcing irrelevant citations.
   - Optionally specify **Philosophical Paradigm** (`positivism`, `interpretivism`, `pragmatism`, or `Auto-Recommend`), **Guiding Theoretical Lens**, **Known Datasets/Sample**, and **Budget Ceiling / Duration / Team KPIs**.
4. **Click 🚀 Launch Grant Analysis Pipeline:**
   - **HITL Checkpoint 1 (Select Idea):** Pick Candidate 1–3 (with optional modifications) or enter a custom idea.
   - **Multi-Source Literature Search & Ranking (Agent 2A):** Queries **Semantic Scholar** (2 tries) → **OpenAlex** → **Crossref Polite Pool**, blended with **Elsevier Scopus** (when configured) and recent **arXiv** working papers (`<= 25%` cap), verifies DOIs, ranks the **top 8–10 most relevant papers**, and automatically fetches available Open-Access full-text PDFs.
   - **📄 Optional Full-Text PDF Enrichment Checkpoint (`hitl_upload_fulltexts`):**
     - Review the shortlisted top papers table with status badges (`✅ OA Full Text Ready` vs. `🔒 Abstract Only — Upload PDF if Available`) and 1-click `https://doi.org/...` links to download paywalled articles via your university library.
     - Upload full-text PDFs for any shortlisted (or additional relevant) papers—Agent 2 automatically matches them by DOI/title (or extracts BibTeX and adds brand-new papers to `references.bib`) and builds structured **Full-Text Evidence Cards** (`fulltext_evidence.json`) capturing theories, sample sizes, instruments, findings, and author-stated limitations.
     - Click **📚 Process Uploaded PDFs & Synthesize Literature Review** — or click **⏭️ Skip Full-Text Upload & Synthesize Now** to proceed immediately.
   - **HITL Checkpoint 2 (Approve Research Gaps):** Review `research_gap.md`, toggle **Direct Edit** to hand-edit Markdown, or request AI refinement before approving.

### Phase 2: Research Architecture & Proposal Drafting
- **Research Architect (Agent 3):** Produces a strict 1-to-1 **RQ–RO Alignment Matrix**, paradigm-specific rigor protocol, itemized budget strictly within the scheme ceiling, and **4 publication-grade 300-DPI PNG figures**:
  1. `conceptual_framework.png`
  2. `research_flowchart.png`
  3. `gantt_chart.png`
  4. `milestones_roadmap.png`
- **HITL Checkpoint 3:** Inspect the 4 figures and `research_design.md` (edit directly or refine with AI), then approve to run **Proposal Drafter (Agent 4)**.

### Phase 3: 3-Round Peer Review Committee & Multi-Format Export
- **3-Round Review Committee (Agent 5):** Simulates a 3-member academic panel (*Domain Specialist*, *Methodologist*, *Grant Officer*) across **3 iterative revision rounds** with exact Python-computed weighted scores (`0–100`) and full changelogs.
- **HITL Checkpoint 4:** Inspect the interactive **Round 1 → 2 → 3 Score Progression Chart**, persona critiques, and `proposal_final.md`, then approve to export **4 ready-to-use deliverables**:
  - **📝 Word / Google Docs (`proposal.docx`):** Formatted headings, tables, embedded 300-DPI figures, `(Author, Year)` inline citations, and APA References. Upload directly to [Google Docs (`docs.new`)](https://docs.new) for live collaborative editing.
  - **📕 Direct PDF (`proposal.pdf`):** Clean A4 paginated PDF generated automatically (even without LaTeX installed).
  - **📦 Overleaf Bundle (`proposal_overleaf_bundle.zip`):** Complete archive (`proposal.tex`, `references.bib`, `figures/*.png`) ready for **Overleaf → Upload Project**.
  - **📄 LaTeX Source (`proposal.tex`)**.

### Phase 4 (On-Demand): IMRaD Journal Manuscript Converter
- Once Phase 2/3 is complete, use the **Step 4** card to convert your grant into a journal-ready **IMRaD Manuscript** (`manuscript.docx`, `manuscript.pdf`, `manuscript.tex`, `manuscript_overleaf_bundle.zip`, plus `manuscript_results_summary.png`).
- **With Empirical Results:** Upload a `.pdf`, `.md`, `.txt`, `.csv`, or `.json` findings file or paste estimates to populate the Results & Discussion sections.
- **Without Empirical Results:** Leave findings blank to generate a **Stage-1 Registered Report** shell with explicit `[EMPIRICAL PLACEHOLDER]` markers.
- Approve at **HITL Checkpoint 5** to export all IMRaD deliverables.

---

## 3. Cloud Privacy, Secret Tokens & Workspace Backup (`.zip`)

- **Private Session Isolation:** In Streamlit Community Cloud, each browser tab sees **only** its own projects. Every project receives a unique **Secret Project Token** (e.g., `frgs-fintech-9x4k2m`) and its own isolated SQLite checkpoint database.
- **Surviving Cloud Sleep:** Community Cloud containers reset after idle sleep (and abandon-cleanup prunes folders after 24 hours).
  - Click **💾 Download Full Project Workspace (.zip)** in the sidebar to save everything (`.json`, `.md`, `.bib`, `.tex`, `.docx`, `.pdf`, `figures/*.png`, and `checkpoints.db`).
  - Use **📂 Restore Project Workspace (.zip)** anytime—even months later—to restore your project and run **Phase 4 (Journal Publication)**!
  - Within an active cloud session, you can also resume a project in another tab via **🔑 Unlock Project by Secret Token**.
