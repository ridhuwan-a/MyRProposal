# Deploying & Sharing Research Grant Proposal and Output Crafter (Developed by ARA)

This app is pre-configured for **zero-cost multi-user cloud sharing**:
- **Bring Your Own Key (BYOK):** Friends enter their own **Google Gemini**, **DeepSeek**, **Qwen (Alibaba DashScope)**, **OpenAI**, or **Anthropic Claude** API key directly in the left sidebar (`st.session_state` memory only — never written to disk or shared across tabs).
- **Model Selector:** Defaults to **`gemini-3.8-flash`** alongside the full Google Gemini 4 / 3.8 / 3 / 2.5 / 2.0 / 1.5 catalog (plus a 1-click live Google API model refresher), **DeepSeek** (`deepseek-flash`, `deepseek-v4-pro`, etc.), **Qwen** (`qwen-max`, `qwen-plus`, `qwen-flash`, `qwen3.8-max`, etc. with region selector), **OpenAI**, **Anthropic**, and **Custom Model ID**.
- **Private Per-Browser Sessions in Cloud:** On Streamlit Community Cloud (or whenever `APP_MODE=cloud` / no `.env` exists), every browser tab gets an isolated `workspace/sessions/<session_id>/` folder and private `checkpoints.db`, so friends never see each other's PDFs or proposals.
- **Seamless Local Laptop Mode:** On your own laptop (where `.env` exists), the app automatically uses your `.env` key and displays your persistent `workspace/` projects.

---

## Step-by-Step: Deploy Free on Streamlit Community Cloud

### 1. Push the Latest Code to GitHub
From PowerShell inside `c:\Users\aridh\MyProposal`:
```powershell
git add .
git commit -m "Add multi-provider BYOK model selector and private cloud session mode"
git push
```
*(Verify `.env` is ignored via `git status` — it is protected by `.gitignore`.)*

### 2. Deploy on Streamlit Community Cloud
1. Open https://share.streamlit.io and sign in with your **GitHub** account.
2. Click **Create app** (top right).
3. Fill in:
   - **Repository:** `<your-github-username>/<your-repo-name>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. *(Important)* Leave **Advanced settings → Secrets** **blank** (or optionally set `APP_MODE = "cloud"`). Keeping API keys out of Cloud Secrets ensures friends must use their own keys and your personal quota is never billed.
5. Click **Deploy!**
   - Streamlit Cloud reads `requirements.txt` (Python packages) and `packages.txt` (TeX Live `pdflatex` + `bibtex` so the server can compile `proposal.pdf` & `manuscript.pdf` alongside the Overleaf `.zip` bundle).
   - First build takes ~2–3 minutes while TeX Live installs.

### 3. Share the Link with Friends
Send your friends the `https://<your-app-name>.streamlit.app` URL with 3 quick instructions:
1. Choose **Google Gemini**, **OpenAI**, or **Anthropic Claude** + a model in the left sidebar, and paste an API key:
   - Free-tier / low-cost Gemini key: https://aistudio.google.com/apikey
   - OpenAI key: https://platform.openai.com/api-keys
   - Anthropic key: https://console.anthropic.com/settings/keys
2. Upload a **Grant Call PDF** (or test with the bundled `sample_grant.pdf`) and walk through Steps 1 → 4.
3. Click **📦 Proposal Overleaf Bundle (.zip)** (and `proposal.pdf`) to download all files before closing the browser tab.
