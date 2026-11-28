"""Seed PDF folder parser (`seed_refs_dir`) for optional policy, statistical, & journal references."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.config import get_llm
from src.state import PaperRecord, SeedDocType, SeedReferenceRecord
from src.tools.pdf_parser import extract_text_from_pdf
from src.tools.semantic_scholar import (
    _escape_bibtex_value,
    build_article_bibtex,
    generate_bibtex_key,
    normalize_doi,
    rewrite_bibtex_key,
)

SEED_INGESTOR_SYSTEM_PROMPT = """You are an Academic & Policy Document Metadata Extractor.
Classify the provided PDF excerpt into one of three categories:
- `"journal_article"`: Peer-reviewed academic journal paper, conference paper, or working paper.
- `"policy_blueprint"`: Government strategic plan, national roadmap, ministry masterplan, or regulatory framework.
- `"statistical_report"`: Statistical bulletin, census/economic survey, central bank/DOSM/World Bank/OECD data report.

Extract:
1. `doc_type`
2. Exact `title`
3. `authors_or_institution` (individual authors for articles, or issuing ministry/agency/organization for policy/statistical reports)
4. `year` (integer publication year if identifiable, else None)
5. `venue_or_publisher` (journal name or issuing ministry/publisher)
6. `doi_or_url` (if stated in text, else None)
7. `key_statistics_or_mandates`: 2 to 5 concrete numerical baseline figures, growth targets, sample facts, or policy mandates stated verbatim/faithfully in the document.
8. `core_claims`: 2 to 4 concise scholarly findings, theoretical arguments, or strategic priorities."""


class SeedPDFLLMExtraction(BaseModel):
    """Structured metadata extracted from a single researcher-provided seed PDF."""

    doc_type: SeedDocType = Field(
        ..., description="'journal_article', 'policy_blueprint', or 'statistical_report'."
    )
    title: str = Field(..., description="Document or article title.")
    authors_or_institution: list[str] = Field(
        default_factory=list,
        description="Authors or issuing institution/ministry.",
    )
    year: Optional[int] = Field(default=None, description="Publication year if stated.")
    venue_or_publisher: Optional[str] = Field(
        default=None, description="Journal title or publishing agency/ministry."
    )
    doi_or_url: Optional[str] = Field(default=None, description="DOI or URL if present.")
    key_statistics_or_mandates: list[str] = Field(
        default_factory=list,
        description="Concrete baseline statistics, percentages, monetary figures, or policy mandates.",
    )
    core_claims: list[str] = Field(
        default_factory=list,
        description="Core findings, theoretical mechanisms, or policy objectives.",
    )


def select_high_signal_pdf_excerpt(full_text: str, max_chars: int = 14_000) -> str:
    """Extract front-matter, statistics/mandate-dense middle chunks, & tail so large PDFs never overflow context."""
    if len(full_text) <= max_chars:
        return full_text

    head_budget = 5_200
    mid_budget = 6_000
    tail_budget = max_chars - head_budget - mid_budget

    head = full_text[:head_budget]
    tail = full_text[-tail_budget:]
    middle_region = full_text[head_budget : len(full_text) - tail_budget]

    # Score middle paragraphs by density of quantitative figures, percentages, & policy/method terms
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", middle_region) if len(p.strip()) > 60]
    scored: list[tuple[int, int, str]] = []
    signal_pattern = re.compile(
        r"(\d+(?:\.\d+)?\s*%|\b(?:RM|USD|US\$|\$)\s*\d+|\b(?:million|billion|survey|sample|mandate|target|policy|hypothesis|regression|table)\b)",
        flags=re.IGNORECASE,
    )
    for idx, para in enumerate(paragraphs):
        hits = len(signal_pattern.findall(para))
        scored.append((hits, -idx, para))

    scored.sort(reverse=True)
    selected_paras: list[tuple[int, str]] = []
    used_chars = 0
    for _, neg_idx, para in scored:
        if used_chars + len(para) + 2 > mid_budget:
            continue
        selected_paras.append((-neg_idx, para))
        used_chars += len(para) + 2

    selected_paras.sort(key=lambda item: item[0])
    mid_excerpt = "\n\n".join(p for _, p in selected_paras)

    return (
        f"{head}\n\n"
        f"--- [HIGH-SIGNAL MIDDLE EXCERPTS] ---\n{mid_excerpt}\n\n"
        f"--- [DOCUMENT TAIL] ---\n{tail}"
    )


def build_techreport_bibtex(
    *,
    bibtex_key: str,
    title: str,
    authors_or_institution: list[str],
    year: Optional[int],
    institution: Optional[str],
    doc_type: SeedDocType,
    doi_or_url: Optional[str],
) -> str:
    """Build a valid BibTeX `@techreport` entry for policy blueprints and statistical reports."""
    author_list = [a.strip() for a in authors_or_institution if a.strip()]
    author_str = (
        " and ".join(_escape_bibtex_value(a) for a in author_list)
        if author_list
        else _escape_bibtex_value(institution or "Government / Institutional Report")
    )
    inst_str = _escape_bibtex_value(
        institution or (author_list[0] if author_list else "Official Issuing Agency")
    )
    title_str = _escape_bibtex_value(title)
    year_str = str(year) if year else "n.d."
    report_type = (
        "National Policy Blueprint"
        if doc_type == "policy_blueprint"
        else "Official Statistical Report"
    )

    fields = [
        f"  author = {{{author_str}}}",
        f"  title = {{{{{title_str}}}}}",
        f"  institution = {{{inst_str}}}",
        f"  type = {{{report_type}}}",
        f"  year = {{{year_str}}}",
    ]
    norm_doi = normalize_doi(doi_or_url) if doi_or_url and "10." in doi_or_url else None
    if norm_doi:
        fields.append(f"  doi = {{{norm_doi}}}")
    elif doi_or_url and doi_or_url.strip().startswith("http"):
        fields.append(f"  url = {{{doi_or_url.strip()}}}")

    body = ",\n".join(fields)
    return f"@techreport{{{bibtex_key},\n{body}\n}}"


def ingest_seed_references(
    seed_refs_dir: Optional[str | Path],
    *,
    project_dir: Optional[Path] = None,
    llm: Optional[Any] = None,
) -> list[SeedReferenceRecord]:
    """Scan `seed_refs_dir/*.pdf`, extract structured metadata & BibTeX, and save `seed_references.json`."""
    if not seed_refs_dir or not str(seed_refs_dir).strip():
        return []

    folder = Path(seed_refs_dir)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"seed_refs_dir not found or not a directory: {folder}")

    pdf_files = sorted(folder.glob("*.pdf"))
    if not pdf_files:
        return []

    model = llm or get_llm()
    extractor = model.with_structured_output(SeedPDFLLMExtraction)

    records: list[SeedReferenceRecord] = []
    used_keys: set[str] = set()

    for pdf_path in pdf_files:
        raw_text = extract_text_from_pdf(pdf_path, include_page_markers=True)
        excerpt = select_high_signal_pdf_excerpt(raw_text, max_chars=14_000)

        extracted: SeedPDFLLMExtraction = extractor.invoke(
            [
                SystemMessage(content=SEED_INGESTOR_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"SOURCE FILENAME: {pdf_path.name}\n\n"
                        f"=== BEGIN PDF EXCERPT ===\n{excerpt}\n=== END PDF EXCERPT ==="
                    )
                ),
            ]
        )

        title = extracted.title.strip() or pdf_path.stem.replace("_", " ")
        authors = [a.strip() for a in extracted.authors_or_institution if a.strip()]
        base_key = generate_bibtex_key(
            authors=authors or [extracted.venue_or_publisher or "report"],
            year=extracted.year,
            title=title,
        )
        final_key = base_key
        suffix_idx = 0
        while final_key in used_keys:
            suffix_idx += 1
            suffix = chr(ord("a") + suffix_idx - 1) if suffix_idx <= 26 else str(suffix_idx)
            final_key = f"{base_key}{suffix}"
        used_keys.add(final_key)

        if extracted.doc_type == "journal_article":
            norm_doi = (
                normalize_doi(extracted.doi_or_url)
                if extracted.doi_or_url and "10." in extracted.doi_or_url
                else None
            )
            url = (
                f"https://doi.org/{norm_doi}"
                if norm_doi
                else (
                    extracted.doi_or_url
                    if extracted.doi_or_url and extracted.doi_or_url.startswith("http")
                    else None
                )
            )
            bibtex = build_article_bibtex(
                bibtex_key=final_key,
                title=title,
                authors=authors,
                year=extracted.year,
                venue=extracted.venue_or_publisher,
                doi=norm_doi,
                url=url,
            )
        else:
            bibtex = build_techreport_bibtex(
                bibtex_key=final_key,
                title=title,
                authors_or_institution=authors,
                year=extracted.year,
                institution=extracted.venue_or_publisher,
                doc_type=extracted.doc_type,
                doi_or_url=extracted.doi_or_url,
            )

        records.append(
            SeedReferenceRecord(
                file_name=pdf_path.name,
                doc_type=extracted.doc_type,
                title=title,
                authors_or_institution=authors,
                year=extracted.year,
                venue_or_publisher=extracted.venue_or_publisher,
                doi_or_url=extracted.doi_or_url,
                key_statistics_or_mandates=extracted.key_statistics_or_mandates,
                core_claims=extracted.core_claims,
                bibtex_key=final_key,
                bibtex=bibtex,
            )
        )

    if project_dir is not None:
        project_dir.mkdir(parents=True, exist_ok=True)
        out_path = project_dir / "seed_references.json"
        out_path.write_text(
            json.dumps([r.model_dump() for r in records], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return records


def merge_seed_and_api_bibtex(
    seed_refs: Iterable[SeedReferenceRecord | dict[str, Any]],
    api_papers: Iterable[PaperRecord],
) -> tuple[str, list[SeedReferenceRecord], list[PaperRecord]]:
    """Combine seed reference BibTeX entries (`@article`/`@techreport`) and API papers without key collisions."""
    parsed_seeds = [
        s if isinstance(s, SeedReferenceRecord) else SeedReferenceRecord.model_validate(s)
        for s in seed_refs
    ]
    used_keys: set[str] = set()
    final_seeds: list[SeedReferenceRecord] = []

    for s in parsed_seeds:
        key = s.bibtex_key
        idx = 0
        while key in used_keys:
            idx += 1
            key = f"{s.bibtex_key}{chr(ord('a') + idx - 1)}"
        used_keys.add(key)
        if key != s.bibtex_key:
            s = s.model_copy(
                update={"bibtex_key": key, "bibtex": rewrite_bibtex_key(s.bibtex, key)}
            )
        final_seeds.append(s)

    final_papers: list[PaperRecord] = []
    seen_titles = {re.sub(r"[^a-z0-9]+", " ", s.title.lower()).strip() for s in final_seeds}

    for p in api_papers:
        t_norm = re.sub(r"[^a-z0-9]+", " ", p.title.lower()).strip()
        if t_norm in seen_titles:
            continue
        seen_titles.add(t_norm)
        key = p.bibtex_key
        idx = 0
        while key in used_keys:
            idx += 1
            suffix = chr(ord("a") + idx - 1) if idx <= 26 else str(idx)
            key = f"{p.bibtex_key}{suffix}"
        used_keys.add(key)
        if key != p.bibtex_key:
            p = p.model_copy(
                update={"bibtex_key": key, "bibtex": rewrite_bibtex_key(p.bibtex, key)}
            )
        final_papers.append(p)

    bib_blocks = [s.bibtex.strip() for s in final_seeds if s.bibtex.strip()] + [
        p.bibtex.strip() for p in final_papers if p.bibtex.strip()
    ]
    combined_bib = ("\n\n".join(bib_blocks) + "\n") if bib_blocks else ""
    return combined_bib, final_seeds, final_papers


def format_seed_references_for_prompt(
    seed_refs: Iterable[SeedReferenceRecord | dict[str, Any]],
) -> str:
    """Format seed PDFs for agent prompts with the explicit NON-MANDATORY CITATION RULE."""
    items = [
        s if isinstance(s, SeedReferenceRecord) else SeedReferenceRecord.model_validate(s)
        for s in seed_refs
    ]
    if not items:
        return ""

    lines = [
        "=== RESEARCHER-PROVIDED SEED REFERENCES (OPTIONAL — NON-MANDATORY CITATION RULE) ===",
        "Usage Rule: Use `policy_blueprint` and `statistical_report` items to anchor Background and Problem Statement urgency with concrete baseline figures (`\\cite{key}`) where relevant. Cite `journal_article` items ONLY when genuinely relevant to the topic or theoretical lens — NEVER force-cite irrelevant seed PDFs.",
        "",
    ]
    for idx, s in enumerate(items, start=1):
        authors_str = ", ".join(s.authors_or_institution[:3]) or "Official Source"
        stats_str = "; ".join(s.key_statistics_or_mandates) or "N/A"
        claims_str = "; ".join(s.core_claims) or "N/A"
        lines.append(
            f"[Seed {idx}] bibtex_key: {s.bibtex_key} | doc_type: {s.doc_type}\n"
            f"  Title: {s.title} ({authors_str}, {s.year or 'n.d.'})\n"
            f"  Key Statistics / Mandates: {stats_str}\n"
            f"  Core Claims: {claims_str}"
        )
    return "\n".join(lines)
