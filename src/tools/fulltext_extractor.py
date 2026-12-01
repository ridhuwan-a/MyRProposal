"""Full-text scholarly PDF fetcher, section-aware evidence card extractor, & DOI/title matcher."""

from __future__ import annotations

import math
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

import httpx
import pymupdf as fitz
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.config import get_contact_email, get_llm
from src.state import (
    FullTextEvidenceCard,
    GrantRubric,
    PaperRecord,
    ProjectIdea,
    ShortlistedPaper,
)
from src.tools.llm_limiter import respect_llm_rate_limit
from src.tools.pdf_parser import _clean_page_text, extract_text_from_pdf
from src.tools.semantic_scholar import (
    build_article_bibtex,
    generate_bibtex_key,
    normalize_doi,
)

MAX_OA_PDF_BYTES = 15 * 1024 * 1024  # 15 MB hard ceiling per PDF
DEFAULT_OA_TIMEOUT_SECONDS = 8.0
MAX_EVIDENCE_EXCERPT_CHARS = 18_000

EVIDENCE_EXTRACTOR_SYSTEM_PROMPT = """You are an Academic Full-Text Evidence Extractor assisting a grant proposal literature review.
Given structured metadata and section-sampled full text from a scholarly paper, extract:
1. `theoretical_framework_used`: Named theory, conceptual model, or analytical lens used (state 'Descriptive / Atheoretical empirical study' if none is named).
2. `sample_and_context`: Exact dataset(s), sample size (N), firm/participant type, country/region, and study period.
3. `methodology_and_instruments`: Research design, econometric/statistical/qualitative/ML methods, identification strategy, or interview/survey instruments.
4. `key_empirical_findings`: Concrete quantitative effect sizes/significance or core qualitative themes reported.
5. `author_stated_limitations_and_future_gaps`: 2 to 5 specific limitations, unmeasured mechanisms, boundary conditions, or future research calls explicitly noted by the authors."""

UPLOADED_METADATA_SYSTEM_PROMPT = """You are a Bibliographic Metadata Extractor.
From the first two pages of an academic PDF, extract the exact `title`, `authors` (list of full names), `year` (4-digit publication year if present), `venue` (journal or conference name if present), `doi` (bare DOI if present), and a concise `abstract` summary."""


class FullTextEvidenceLLMOutput(BaseModel):
    """LLM extraction schema for `extract_evidence_card`."""

    theoretical_framework_used: str = Field(
        ..., description="Core theory, conceptual framework, or analytical model used."
    )
    sample_and_context: str = Field(
        ..., description="Sample size, dataset, geographic/institutional setting, and timeframe."
    )
    methodology_and_instruments: str = Field(
        ..., description="Analytical, econometric, experimental, or qualitative methodology and instruments."
    )
    key_empirical_findings: str = Field(
        ..., description="Main empirical estimates, statistical results, or qualitative findings."
    )
    author_stated_limitations_and_future_gaps: list[str] = Field(
        default_factory=list,
        description="Specific limitations and future research gaps stated in the paper.",
    )


class UploadedPaperMetadataLLM(BaseModel):
    """Bibliographic metadata extracted from a brand-new user-uploaded scholarly PDF."""

    title: str = Field(..., description="Exact paper title.")
    authors: list[str] = Field(default_factory=list, description="Author display names.")
    year: Optional[int] = Field(default=None, description="4-digit publication year.")
    venue: Optional[str] = Field(default=None, description="Journal or conference venue.")
    doi: Optional[str] = Field(default=None, description="Normalized DOI if present.")
    abstract: str = Field(default="", description="Paper abstract or 2-3 sentence summary.")


class FullTextMatchResult(dict):
    """Dictionary-compatible result returned by `match_uploaded_pdfs_to_papers`."""

    @property
    def shortlisted_papers(self) -> list[dict[str, Any]]:
        return self["shortlisted_papers"]

    @property
    def new_papers(self) -> list[PaperRecord]:
        return self["new_papers"]

    @property
    def matched_keys(self) -> list[str]:
        return self["matched_keys"]

    @property
    def added_keys(self) -> list[str]:
        return self["added_keys"]


def _normalize_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _content_tokens(text: str) -> set[str]:
    stop = {
        "the", "and", "for", "with", "from", "into", "that", "this", "study",
        "analysis", "using", "among", "between", "towards", "evidence", "based",
    }
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{4,}", (text or "").lower())
        if tok not in stop
    }


def rank_and_shortlist_papers(
    papers: Iterable[PaperRecord],
    idea: Optional[ProjectIdea] = None,
    rubric: Optional[GrantRubric] = None,
    *,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Rank retrieved papers by domain/idea relevance, journal rigor, recency, & citations (top 8-10)."""
    paper_list = list(papers)
    if not paper_list:
        return []

    target_text = " ".join(
        [
            idea.title if idea else "",
            idea.target_theme if idea else "",
            idea.core_concept if idea else "",
            " ".join(idea.preliminary_keywords) if idea else "",
            " ".join(rubric.thematic_priorities) if rubric else "",
            " ".join(rubric.key_keywords) if rubric else "",
        ]
    )
    query_tokens = _content_tokens(target_text)
    cur_year = datetime.now().year

    scored: list[tuple[float, int, PaperRecord]] = []
    for idx, p in enumerate(paper_list):
        title_tokens = _content_tokens(p.title)
        abs_tokens = _content_tokens(p.abstract)
        if query_tokens:
            title_hits = len(query_tokens & title_tokens) / max(1, min(len(query_tokens), 8))
            abs_hits = len(query_tokens & abs_tokens) / max(1, min(len(query_tokens), 12))
        else:
            title_hits, abs_hits = 0.5, 0.5

        recency_bonus = 0.0
        if p.year:
            age = max(0, cur_year - p.year)
            recency_bonus = max(0.0, 1.0 - (age / 12.0)) * 1.5

        cite_bonus = min(2.0, math.log10(max(1, p.citation_count + 1)) * 0.65)
        peer_review_bonus = 0.8 if not p.is_preprint else 0.0
        doi_bonus = 0.4 if (p.doi_verified or p.doi) else 0.0
        oa_bonus = 0.25 if p.oa_pdf_url else 0.0

        score = round(
            (title_hits * 4.0)
            + (abs_hits * 2.5)
            + recency_bonus
            + cite_bonus
            + peer_review_bonus
            + doi_bonus
            + oa_bonus,
            4,
        )
        scored.append((score, -idx, p))

    scored.sort(reverse=True)
    cap = max(1, min(top_k, len(scored)))
    shortlisted: list[dict[str, Any]] = []
    for score, _, p in scored[:cap]:
        doi_url = f"https://doi.org/{p.doi}" if p.doi else p.url
        status = p.fulltext_status if p.fulltext_status in {"oa_fetched", "user_uploaded"} else "abstract_only"
        shortlisted.append(
            ShortlistedPaper(
                bibtex_key=p.bibtex_key,
                paper_id=p.paper_id,
                title=p.title,
                authors=list(p.authors),
                year=p.year,
                venue=p.venue,
                citation_count=p.citation_count,
                source_api=p.source_api,
                doi=p.doi,
                url=doi_url,
                oa_pdf_url=p.oa_pdf_url,
                fulltext_status=status,
                local_pdf_path=p.local_pdf_path,
                relevance_score=score,
            ).model_dump()
        )
    return shortlisted


def _resolve_fulltext_pdf_dir(
    workspace_dir: str | Path,
    project_id: Optional[str] = None,
) -> Path:
    base = Path(workspace_dir)
    if project_id and base.name != project_id:
        base = base / project_id
    pdf_dir = base / "fulltext_pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    return pdf_dir


def try_fetch_oa_pdfs(
    shortlisted_papers: list[dict[str, Any]],
    workspace_dir: str | Path,
    max_downloads: int = 4,
    *,
    project_id: Optional[str] = None,
    timeout_seconds: float = DEFAULT_OA_TIMEOUT_SECONDS,
    max_bytes: int = MAX_OA_PDF_BYTES,
) -> list[dict[str, Any]]:
    """Best-effort HTTP fetch (8s timeout, <=15 MB, graceful fallback on 403/timeout) for OA PDFs."""
    if not shortlisted_papers:
        return []

    updated = [dict(item) for item in shortlisted_papers]
    candidates = [
        item
        for item in updated
        if item.get("oa_pdf_url")
        and str(item.get("oa_pdf_url")).startswith(("http://", "https://"))
        and item.get("fulltext_status") not in {"oa_fetched", "user_uploaded"}
    ]
    if not candidates or max_downloads <= 0:
        return updated

    pdf_dir = _resolve_fulltext_pdf_dir(workspace_dir, project_id=project_id)
    headers = {
        "User-Agent": f"MyProposal/1.0 (mailto:{get_contact_email()})",
        "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.5",
    }

    downloaded = 0
    try:
        with httpx.Client(
            timeout=timeout_seconds, follow_redirects=True, headers=headers
        ) as client:
            for item in updated:
                if downloaded >= max_downloads:
                    break
                oa_url = str(item.get("oa_pdf_url") or "").strip()
                bib_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(item.get("bibtex_key") or "paper"))
                if not oa_url.startswith(("http://", "https://")):
                    continue

                dest_path = pdf_dir / f"{bib_key}.pdf"
                if dest_path.exists() and dest_path.stat().st_size > 512:
                    item["fulltext_status"] = "oa_fetched"
                    item["local_pdf_path"] = str(dest_path)
                    downloaded += 1
                    continue

                try:
                    with client.stream("GET", oa_url) as resp:
                        if resp.status_code != 200:
                            continue
                        cl_header = resp.headers.get("Content-Length")
                        if cl_header and cl_header.isdigit() and int(cl_header) > max_bytes:
                            continue

                        chunks: list[bytes] = []
                        total_read = 0
                        too_large = False
                        for chunk in resp.iter_bytes(chunk_size=65_536):
                            total_read += len(chunk)
                            if total_read > max_bytes:
                                too_large = True
                                break
                            chunks.append(chunk)

                        if too_large or total_read < 128:
                            continue
                        payload = b"".join(chunks)
                        # Reject HTML paywall landing pages masquerading behind PDF links
                        if not payload.lstrip().startswith(b"%PDF"):
                            continue

                        dest_path.write_bytes(payload)
                        item["fulltext_status"] = "oa_fetched"
                        item["local_pdf_path"] = str(dest_path)
                        downloaded += 1
                except Exception:
                    # Graceful fallback on 403, timeout, TLS, or offline sandbox errors
                    continue
    except Exception:
        return updated

    return updated


def _extract_first_two_pages_text(pdf_path: Path) -> str:
    """Read at most the first 2 pages of `pdf_path`, guaranteeing `doc.close()` in `finally:`."""
    doc = fitz.open(pdf_path)
    pages: list[str] = []
    try:
        if doc.is_encrypted and not doc.authenticate(""):
            return ""
        for page_idx in range(min(2, len(doc))):
            raw = doc[page_idx].get_text("text", sort=True)
            cleaned = _clean_page_text(raw)
            if cleaned:
                pages.append(cleaned)
    finally:
        doc.close()
    return "\n\n".join(pages)


def sample_fulltext_sections(
    full_text: str,
    *,
    max_chars: int = MAX_EVIDENCE_EXCERPT_CHARS,
) -> str:
    """Smartly sample Intro/Theory, Methodology, Results, & Limitations/Conclusion up to ~18,000 chars."""
    if not full_text:
        return ""

    # Strip trailing References / Bibliography list so citations don't crowd out Limitations
    ref_split = re.split(
        r"\n\s*(?:\d+\.?\s*)?(?:references|bibliography|works cited)\s*\n",
        full_text,
        flags=re.IGNORECASE,
    )
    body = ref_split[0] if len(ref_split) > 1 and len(ref_split[0]) > len(full_text) * 0.45 else full_text

    if len(body) <= max_chars:
        return body

    intro_budget = int(max_chars * 0.24)     # ~4,320 chars
    method_budget = int(max_chars * 0.28)    # ~5,040 chars
    results_budget = int(max_chars * 0.22)   # ~3,960 chars
    lim_tail_budget = max_chars - intro_budget - method_budget - results_budget - 160

    intro_chunk = body[:intro_budget].strip()
    tail_chunk = body[-lim_tail_budget:].strip()
    middle = body[intro_budget : max(intro_budget, len(body) - lim_tail_budget)]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", middle) if len(p.strip()) >= 50]

    method_re = re.compile(
        r"\b(method|methodology|sample|dataset|data collection|participants|survey|interview|"
        r"instrument|variable|identification|econometric|thematic|protocol|measure)\b",
        flags=re.IGNORECASE,
    )
    results_re = re.compile(
        r"\b(result|finding|estimate|table\s+\d|coefficient|significant|theme|proposition|"
        r"limitation|future research|caveat|boundary condition|robustness)\b",
        flags=re.IGNORECASE,
    )

    def _pick_top_paragraphs(pattern: re.Pattern[str], budget: int, exclude_idxs: set[int]) -> tuple[str, set[int]]:
        scored_p: list[tuple[int, int, str]] = []
        for i, p in enumerate(paragraphs):
            if i in exclude_idxs:
                continue
            hits = len(pattern.findall(p))
            if hits > 0:
                scored_p.append((hits, -i, p))
        scored_p.sort(reverse=True)
        chosen: list[tuple[int, str]] = []
        used = 0
        picked_set: set[int] = set()
        for _, neg_i, p in scored_p:
            orig_i = -neg_i
            if used + len(p) + 2 > budget:
                continue
            chosen.append((orig_i, p))
            picked_set.add(orig_i)
            used += len(p) + 2
        chosen.sort(key=lambda pair: pair[0])
        return "\n\n".join(txt for _, txt in chosen), picked_set

    method_chunk, used_m = _pick_top_paragraphs(method_re, method_budget, set())
    results_chunk, _ = _pick_top_paragraphs(results_re, results_budget, used_m)

    sections = [f"=== INTRODUCTION & THEORETICAL FRAMING ===\n{intro_chunk}"]
    if method_chunk:
        sections.append(f"=== METHODOLOGY, SAMPLE & INSTRUMENTS ===\n{method_chunk}")
    if results_chunk:
        sections.append(f"=== EMPIRICAL RESULTS & LIMITATION EXCERPTS ===\n{results_chunk}")
    sections.append(f"=== DISCUSSION, LIMITATIONS & CONCLUSION ===\n{tail_chunk}")

    combined = "\n\n".join(sections)
    return combined[:max_chars]


def _heuristic_evidence_fallback(sampled_text: str, paper_meta: dict[str, Any]) -> FullTextEvidenceCard:
    """Deterministic fallback extractor if structured LLM extraction is unavailable."""
    paragraphs = [
        re.sub(r"\s+", " ", p).strip()
        for p in re.split(r"\n\s*\n", sampled_text)
        if len(p.strip()) > 35 and not p.strip().startswith("===")
    ]

    def _first_matching(pattern: str, default: str) -> str:
        rx = re.compile(pattern, flags=re.IGNORECASE)
        for p in paragraphs:
            if rx.search(p):
                return p[:320]
        return paragraphs[0][:320] if paragraphs else default

    lim_items: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", sampled_text):
        clean_s = re.sub(r"\s+", " ", sent).strip()
        if 30 <= len(clean_s) <= 320 and re.search(
            r"\b(limit|future research|caveat|unexplored|cross-sectional|generaliz|extend)\b",
            clean_s,
            flags=re.IGNORECASE,
        ):
            lim_items.append(clean_s)
            if len(lim_items) >= 4:
                break

    if not lim_items:
        lim_items = ["Authors note scope boundaries warranting further longitudinal and contextual investigation."]

    year_raw = paper_meta.get("year")
    year_val = int(year_raw) if isinstance(year_raw, int) or (isinstance(year_raw, str) and year_raw.isdigit()) else None

    return FullTextEvidenceCard(
        bibtex_key=str(paper_meta.get("bibtex_key") or "unknown_key"),
        title=str(paper_meta.get("title") or "Untitled Paper"),
        year=year_val,
        theoretical_framework_used=_first_matching(
            r"\b(theory|framework|lens|perspective|model)\b",
            "Domain-specific conceptual framework",
        ),
        sample_and_context=_first_matching(
            r"\b(sample|dataset|n\s*=|participants|firms|survey|interviews)\b",
            "Empirical sample reported in full text",
        ),
        methodology_and_instruments=_first_matching(
            r"\b(method|regression|panel|thematic|experiment|instrument|2sls|did)\b",
            "Empirical analytical methodology",
        ),
        key_empirical_findings=_first_matching(
            r"\b(find|result|significant|effect|increase|decrease|theme|demonstrate)\b",
            "Significant empirical relationships documented",
        ),
        author_stated_limitations_and_future_gaps=lim_items,
    )


def extract_evidence_card(
    pdf_path: str | Path,
    paper_meta: dict[str, Any],
    *,
    llm: Optional[Any] = None,
) -> dict[str, Any]:
    """Extract a structured `FullTextEvidenceCard` from `pdf_path` (closing PDF handles safely)."""
    raw_text = extract_text_from_pdf(pdf_path, include_page_markers=False)
    sampled = sample_fulltext_sections(raw_text, max_chars=MAX_EVIDENCE_EXCERPT_CHARS)

    bib_key = str(paper_meta.get("bibtex_key") or Path(pdf_path).stem).strip()
    title = str(paper_meta.get("title") or bib_key).strip()
    year_raw = paper_meta.get("year")
    year_val = (
        int(year_raw)
        if isinstance(year_raw, int) or (isinstance(year_raw, str) and str(year_raw).isdigit())
        else None
    )

    model = llm
    if model is None:
        try:
            model = get_llm()
        except Exception:
            model = None

    if model is not None:
        try:
            respect_llm_rate_limit(model)
            extractor = model.with_structured_output(FullTextEvidenceLLMOutput)
            user_msg = (
                f"BIBTEX_KEY: {bib_key}\n"
                f"TITLE: {title}\n"
                f"YEAR: {year_val or 'n.d.'}\n"
                f"VENUE: {paper_meta.get('venue') or 'N/A'}\n\n"
                f"{sampled}"
            )
            extracted: FullTextEvidenceLLMOutput = extractor.invoke(
                [
                    SystemMessage(content=EVIDENCE_EXTRACTOR_SYSTEM_PROMPT),
                    HumanMessage(content=user_msg),
                ]
            )
            card = FullTextEvidenceCard(
                bibtex_key=bib_key,
                title=title,
                year=year_val,
                theoretical_framework_used=extracted.theoretical_framework_used.strip(),
                sample_and_context=extracted.sample_and_context.strip(),
                methodology_and_instruments=extracted.methodology_and_instruments.strip(),
                key_empirical_findings=extracted.key_empirical_findings.strip(),
                author_stated_limitations_and_future_gaps=[
                    g.strip() for g in extracted.author_stated_limitations_and_future_gaps if g.strip()
                ]
                or ["See full-text discussion for boundary conditions and future extensions."],
            )
            return card.model_dump()
        except AssertionError:
            # Allows legacy unit-test mock LLMs that do not register FullTextEvidenceLLMOutput to fall back cleanly
            pass

    return _heuristic_evidence_fallback(sampled, paper_meta).model_dump()


def _extract_dois_from_text(text: str) -> list[str]:
    found: list[str] = []
    for m in re.finditer(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", text or ""):
        raw = m.group(1).rstrip(".,;:)]}>'\"")
        norm = normalize_doi(raw)
        if norm and norm.lower() not in found:
            found.append(norm.lower())
    return found


def _heuristic_metadata_from_front_pages(front_text: str, fallback_stem: str) -> UploadedPaperMetadataLLM:
    dois = _extract_dois_from_text(front_text)
    doi = dois[0] if dois else None

    lines = [ln.strip() for ln in front_text.splitlines() if ln.strip()]
    # Filter out journal header boilerplate lines when guessing title
    candidate_lines = [
        ln
        for ln in lines[:12]
        if len(ln) >= 12
        and not re.match(r"^(?:doi|issn|vol\.|volume|downloaded|available online|https?://|copyright|©)", ln, re.I)
    ]
    title = candidate_lines[0] if candidate_lines else fallback_stem.replace("_", " ").title()

    authors: list[str] = []
    if len(candidate_lines) >= 2:
        second = candidate_lines[1]
        if len(second) < 140 and not second.lower().startswith("abstract"):
            raw_parts = re.split(r",|;|\band\b", re.sub(r"[\d*†‡§]", "", second))
            authors = [
                p.strip()
                for p in raw_parts
                if 3 <= len(p.strip()) <= 45 and " " in p.strip()
            ][:6]

    years = [int(y) for y in re.findall(r"\b(19[89]\d|20[0-3]\d)\b", front_text[:1500])]
    year = years[0] if years else None

    abs_match = re.search(
        r"\babstract\b\s*[:.—-]?\s*(.{60,1200}?)(?:\n\s*\n|\bkeywords?\b|\b1\.?\s+introduction\b)",
        front_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    abstract = (
        re.sub(r"\s+", " ", abs_match.group(1)).strip()
        if abs_match
        else re.sub(r"\s+", " ", front_text[:600]).strip()
    )

    return UploadedPaperMetadataLLM(
        title=title,
        authors=authors or ["Research Author"],
        year=year,
        venue="Uploaded Full-Text Article",
        doi=doi,
        abstract=abstract,
    )


def _materialize_uploaded_pdf(item: Any, staging_dir: Path, idx: int) -> Optional[Path]:
    """Resolve a path or Streamlit UploadedFile-like object to a concrete `.pdf` Path on disk."""
    if isinstance(item, (str, Path)):
        p = Path(item)
        return p if p.exists() and p.is_file() and p.suffix.lower() == ".pdf" else None

    raw_bytes: Optional[bytes] = None
    name = getattr(item, "name", None) or f"uploaded_{idx}.pdf"
    if hasattr(item, "getvalue"):
        raw_bytes = item.getvalue()
    elif hasattr(item, "read"):
        raw_bytes = item.read()
        if hasattr(item, "seek"):
            try:
                item.seek(0)
            except Exception:
                pass
    if not raw_bytes:
        return None

    staging_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))
    if not safe_name.lower().endswith(".pdf"):
        safe_name += ".pdf"
    dest = staging_dir / safe_name
    dest.write_bytes(raw_bytes)
    return dest


def match_uploaded_pdfs_to_papers(
    uploaded_files: Iterable[Any],
    shortlisted_papers: list[dict[str, Any]],
    *,
    workspace_dir: Optional[str | Path] = None,
    references_bib_path: Optional[str | Path] = None,
    existing_papers: Optional[list[PaperRecord]] = None,
    llm: Optional[Any] = None,
) -> FullTextMatchResult:
    """Match user-uploaded PDFs to `shortlisted_papers` via DOI or title in pages 1-2;
    if an uploaded PDF is a brand-new paper, extract metadata + BibTeX and append to `references.bib`."""
    updated_shortlist = [dict(item) for item in (shortlisted_papers or [])]
    extra_papers: list[PaperRecord] = []
    matched_keys: list[str] = []
    added_keys: list[str] = []

    base_dir = Path(workspace_dir) if workspace_dir is not None else None
    if base_dir is None and references_bib_path is not None:
        base_dir = Path(references_bib_path).parent

    bib_path: Optional[Path] = (
        Path(references_bib_path)
        if references_bib_path is not None
        else ((base_dir / "references.bib") if base_dir is not None else None)
    )

    used_keys: set[str] = {
        str(item.get("bibtex_key") or "").strip()
        for item in updated_shortlist
        if item.get("bibtex_key")
    }
    for ep in existing_papers or []:
        if ep.bibtex_key:
            used_keys.add(ep.bibtex_key)
    if bib_path and bib_path.exists():
        used_keys.update(
            re.findall(
                r"^\s*@[A-Za-z]+\s*\{\s*([^,\s]+)\s*,",
                bib_path.read_text(encoding="utf-8"),
                flags=re.MULTILINE,
            )
        )

    staging_dir = (base_dir / "fulltext_uploads") if base_dir is not None else Path(".")
    pdf_store_dir = _resolve_fulltext_pdf_dir(base_dir) if base_dir is not None else None

    broader_by_key: dict[str, PaperRecord] = {
        p.bibtex_key: p for p in (existing_papers or []) if p.bibtex_key
    }

    for idx, raw_upload in enumerate(uploaded_files or [], start=1):
        src_pdf = _materialize_uploaded_pdf(raw_upload, staging_dir, idx)
        if src_pdf is None:
            continue

        try:
            front_text = _extract_first_two_pages_text(src_pdf)
        except Exception:
            continue
        if not front_text.strip():
            continue

        pdf_dois = set(_extract_dois_from_text(front_text))
        norm_front = _normalize_alnum(front_text)
        front_tokens = _content_tokens(front_text)
        stem_norm = _normalize_alnum(src_pdf.stem).replace(" ", "")

        matched_idx: Optional[int] = None

        # 1. Match against shortlisted_papers by DOI, exact normalized title, >=80% title token overlap, or bibtex_key stem
        for s_idx, item in enumerate(updated_shortlist):
            s_doi = normalize_doi(item.get("doi"))
            if s_doi and s_doi.lower() in pdf_dois:
                matched_idx = s_idx
                break

            s_key = str(item.get("bibtex_key") or "").strip()
            if s_key and s_key.lower() == stem_norm:
                matched_idx = s_idx
                break

            s_title_norm = _normalize_alnum(str(item.get("title") or ""))
            if len(s_title_norm) >= 16 and s_title_norm in norm_front:
                matched_idx = s_idx
                break

            t_tokens = _content_tokens(str(item.get("title") or ""))
            if len(t_tokens) >= 4 and len(t_tokens & front_tokens) / len(t_tokens) >= 0.80:
                matched_idx = s_idx
                break

        if matched_idx is not None:
            target_item = updated_shortlist[matched_idx]
            bkey = str(target_item.get("bibtex_key") or f"paper_{idx}")
            if pdf_store_dir is not None:
                dest = pdf_store_dir / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', bkey)}.pdf"
                if src_pdf.resolve() != dest.resolve():
                    shutil.copy2(src_pdf, dest)
            else:
                dest = src_pdf
            target_item["fulltext_status"] = "user_uploaded"
            target_item["local_pdf_path"] = str(dest)
            if bkey not in matched_keys:
                matched_keys.append(bkey)
            continue

        # 2. Check if it matches a paper in the broader retrieved corpus (promote to shortlist!)
        promoted_paper: Optional[PaperRecord] = None
        for bkey, p_rec in broader_by_key.items():
            p_doi = normalize_doi(p_rec.doi)
            p_title_norm = _normalize_alnum(p_rec.title)
            p_tokens = _content_tokens(p_rec.title)
            if (
                (p_doi and p_doi.lower() in pdf_dois)
                or (len(p_title_norm) >= 16 and p_title_norm in norm_front)
                or (len(p_tokens) >= 4 and len(p_tokens & front_tokens) / len(p_tokens) >= 0.80)
            ):
                promoted_paper = p_rec
                break

        if promoted_paper is not None:
            bkey = promoted_paper.bibtex_key
            if pdf_store_dir is not None:
                dest = pdf_store_dir / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', bkey)}.pdf"
                if src_pdf.resolve() != dest.resolve():
                    shutil.copy2(src_pdf, dest)
            else:
                dest = src_pdf
            updated_shortlist.append(
                ShortlistedPaper(
                    bibtex_key=bkey,
                    paper_id=promoted_paper.paper_id,
                    title=promoted_paper.title,
                    authors=list(promoted_paper.authors),
                    year=promoted_paper.year,
                    venue=promoted_paper.venue,
                    citation_count=promoted_paper.citation_count,
                    source_api=promoted_paper.source_api,
                    doi=promoted_paper.doi,
                    url=f"https://doi.org/{promoted_paper.doi}" if promoted_paper.doi else promoted_paper.url,
                    oa_pdf_url=promoted_paper.oa_pdf_url,
                    fulltext_status="user_uploaded",
                    local_pdf_path=str(dest),
                    relevance_score=5.0,
                ).model_dump()
            )
            if bkey not in matched_keys:
                matched_keys.append(bkey)
            continue

        # 3. Brand-new paper uploaded by the researcher -> extract metadata + BibTeX & append to references.bib!
        meta: Optional[UploadedPaperMetadataLLM] = None
        if llm is not None:
            try:
                respect_llm_rate_limit(llm)
                meta_extractor = llm.with_structured_output(UploadedPaperMetadataLLM)
                meta = meta_extractor.invoke(
                    [
                        SystemMessage(content=UPLOADED_METADATA_SYSTEM_PROMPT),
                        HumanMessage(
                            content=f"FILENAME: {src_pdf.name}\n\n=== FIRST TWO PAGES ===\n{front_text[:7000]}"
                        ),
                    ]
                )
            except Exception:
                meta = None

        if meta is None or not meta.title.strip():
            meta = _heuristic_metadata_from_front_pages(front_text, src_pdf.stem)

        norm_doi = normalize_doi(meta.doi) or (next(iter(pdf_dois), None))
        authors = [a.strip() for a in meta.authors if a.strip()] or ["Research Author"]
        base_key = generate_bibtex_key(authors=authors, year=meta.year, title=meta.title)
        final_key = base_key
        suffix_n = 0
        while final_key in used_keys:
            suffix_n += 1
            suffix = chr(ord("a") + suffix_n - 1) if suffix_n <= 26 else str(suffix_n)
            final_key = f"{base_key}{suffix}"
        used_keys.add(final_key)

        url = f"https://doi.org/{norm_doi}" if norm_doi else None
        bibtex_entry = build_article_bibtex(
            bibtex_key=final_key,
            title=meta.title.strip(),
            authors=authors,
            year=meta.year,
            venue=meta.venue or "Uploaded Full-Text Article",
            doi=norm_doi,
            url=url,
        )

        if pdf_store_dir is not None:
            dest = pdf_store_dir / f"{final_key}.pdf"
            if src_pdf.resolve() != dest.resolve():
                shutil.copy2(src_pdf, dest)
        else:
            dest = src_pdf

        new_record = PaperRecord(
            paper_id=f"UPLOAD:{src_pdf.name}",
            source_api="crossref",
            title=meta.title.strip(),
            abstract=meta.abstract.strip() or f"User-uploaded full-text reference: {meta.title.strip()}.",
            year=meta.year,
            authors=authors,
            citation_count=0,
            doi=norm_doi,
            url=url,
            venue=meta.venue or "Uploaded Full-Text Article",
            bibtex_key=final_key,
            bibtex=bibtex_entry,
            doi_verified=bool(norm_doi),
            fulltext_status="user_uploaded",
            local_pdf_path=str(dest),
        )
        extra_papers.append(new_record)
        added_keys.append(final_key)

        updated_shortlist.append(
            ShortlistedPaper(
                bibtex_key=final_key,
                paper_id=new_record.paper_id,
                title=new_record.title,
                authors=list(new_record.authors),
                year=new_record.year,
                venue=new_record.venue,
                citation_count=0,
                source_api="user_upload",
                doi=norm_doi,
                url=url,
                oa_pdf_url=None,
                fulltext_status="user_uploaded",
                local_pdf_path=str(dest),
                relevance_score=6.0,
            ).model_dump()
        )

        if bib_path is not None:
            bib_path.parent.mkdir(parents=True, exist_ok=True)
            existing_bib = bib_path.read_text(encoding="utf-8") if bib_path.exists() else ""
            updated_bib = (
                (existing_bib.rstrip() + "\n\n" if existing_bib.strip() else "")
                + bibtex_entry.strip()
                + "\n"
            )
            bib_path.write_text(updated_bib, encoding="utf-8")

    return FullTextMatchResult(
        shortlisted_papers=updated_shortlist,
        new_papers=extra_papers,
        matched_keys=matched_keys,
        added_keys=added_keys,
        references_bib_path=str(bib_path) if bib_path is not None else None,
    )
