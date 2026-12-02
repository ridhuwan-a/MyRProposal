"""Direct Microsoft Word (`.docx` / Google Docs) and Pure-Python PDF (`.pdf`) Exporter.

Generates publication-grade `.docx` and `.pdf` deliverables directly from workspace artifacts
(`proposal_final.md` / `manuscript_imrad.json`, `research_design.json`, `references.bib`, and
300-DPI `figures/*.png`) with zero dependency on a local TeX Live / MiKTeX installation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from xml.sax.saxutils import escape as xml_escape

from src.state import GrantRubric, IMRaDManuscriptOutput, ProjectIdea


@dataclass
class BibEntry:
    """Parsed BibTeX reference entry for APA-style inline citations & bibliography."""

    key: str
    entry_type: str
    authors: list[str]
    year: str
    title: str
    venue: str
    doi: str
    url: str

    def inline_label(self) -> str:
        """Format short inline citation label, e.g. `Rostova, 2023` or `Ibrahim et al., 2024`."""
        surnames = [_extract_surname(a) for a in self.authors if a.strip()]
        if not surnames:
            who = self.venue or self.key
        elif len(surnames) == 1:
            who = surnames[0]
        elif len(surnames) == 2:
            who = f"{surnames[0]} & {surnames[1]}"
        else:
            who = f"{surnames[0]} et al."
        return f"{who}, {self.year or 'n.d.'}"

    def reference_line(self) -> str:
        """Format full APA-like bibliography entry."""
        if self.authors:
            auth_str = ", ".join(self.authors)
        else:
            auth_str = self.venue or "Institutional Source"
        yr = self.year or "n.d."
        parts = [f"{auth_str} ({yr}). {self.title}."]
        if self.venue and self.venue != auth_str:
            parts.append(f"*{self.venue}*.")
        if self.doi:
            clean_doi = self.doi.replace("https://doi.org/", "").strip()
            parts.append(f"https://doi.org/{clean_doi}")
        elif self.url:
            parts.append(self.url)
        return " ".join(parts)


def _extract_surname(author_raw: str) -> str:
    cleaned = re.sub(r"[{}]", "", author_raw).strip()
    if not cleaned:
        return "Author"
    # Institutional names (3+ capitalized words without comma, e.g. "Ministry of Economy Malaysia")
    if "," not in cleaned and any(
        tok in cleaned.lower()
        for tok in (
            "ministry",
            "bank",
            "department",
            "commission",
            "organization",
            "organisation",
            "institute",
            "agency",
            "council",
            "oecd",
            "unesco",
            "dosm",
        )
    ):
        return cleaned
    if "," in cleaned:
        return cleaned.split(",", 1)[0].strip()
    tokens = cleaned.split()
    return tokens[-1] if tokens else cleaned


def _clean_bib_field(val: str) -> str:
    out = val.strip().rstrip(",").strip()
    while len(out) >= 2 and out.startswith("{") and out.endswith("}"):
        out = out[1:-1].strip()
    if len(out) >= 2 and out.startswith('"') and out.endswith('"'):
        out = out[1:-1].strip()
    out = (
        out.replace("\\&", "&")
        .replace("\\%", "%")
        .replace("\\_", "_")
        .replace("\\#", "#")
        .replace("\\$", "$")
    )
    out = re.sub(r"[{}]", "", out)
    return re.sub(r"\s+", " ", out).strip()


def _format_pybtex_person(person: Any) -> str:
    """Format a `pybtex.database.Person` into clean `First [Middle] Last` (or `Last, First`) without run-together names."""
    try:
        import latexcodec  # noqa: F401
    except Exception:
        pass

    first_parts = [p for p in getattr(person, "first_names", []) if p]
    middle_parts = [p for p in getattr(person, "middle_names", []) if p]
    prelast_parts = [p for p in getattr(person, "prelast_names", []) if p]
    last_parts = [p for p in getattr(person, "last_names", []) if p]
    lineage_parts = [p for p in getattr(person, "lineage_names", []) if p]

    given = " ".join(first_parts + middle_parts).strip()
    family = " ".join(prelast_parts + last_parts + lineage_parts).strip()
    full = " ".join(p for p in (given, family) if p).strip()
    return _decode_latex_text(full)


def _decode_latex_text(raw_val: str) -> str:
    """Decode LaTeX diacritics (e.g. `{\\'a}`, `{\\\"o}`) to clean Unicode using `latexcodec` when available."""
    if not raw_val:
        return ""
    decoded = raw_val
    try:
        import codecs
        import latexcodec  # noqa: F401

        decoded = codecs.decode(raw_val, "ulatex+utf8")
    except Exception:
        decoded = raw_val
    return _clean_bib_field(decoded)


def parse_bibtex_file(bib_path: Path) -> dict[str, BibEntry]:
    """Parse a `.bib` file into `{bibtex_key: BibEntry}` using `pybtex` (with regex fallback)."""
    if not bib_path.exists():
        return {}
    raw = bib_path.read_text(encoding="utf-8")
    entries: dict[str, BibEntry] = {}

    try:
        from pybtex.database.input import bibtex as pybtex_bibtex

        parser = pybtex_bibtex.Parser()
        bib_data = parser.parse_string(raw)
        for key, entry in bib_data.entries.items():
            fields = {k.lower(): _decode_latex_text(str(v)) for k, v in entry.fields.items()}
            persons = entry.persons.get("author") or entry.persons.get("editor") or []
            authors = [_format_pybtex_person(p) for p in persons]
            authors = [a for a in authors if a]
            if not authors and fields.get("author"):
                authors = [a.strip() for a in re.split(r"\s+and\s+", fields["author"]) if a.strip()]
            venue = (
                fields.get("journal")
                or fields.get("booktitle")
                or fields.get("institution")
                or fields.get("publisher")
                or ""
            )
            entries[key] = BibEntry(
                key=key,
                entry_type=entry.type.lower(),
                authors=authors,
                year=fields.get("year", "n.d.") or "n.d.",
                title=fields.get("title", key) or key,
                venue=venue,
                doi=fields.get("doi", ""),
                url=fields.get("url", ""),
            )
        if entries:
            return entries
    except Exception:
        entries = {}

    pattern = re.compile(
        r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}",
        flags=re.DOTALL,
    )
    field_pat = re.compile(
        r"([A-Za-z_]+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\"|[^,\n]+)",
        flags=re.DOTALL,
    )

    for m in pattern.finditer(raw):
        etype = m.group(1).lower()
        key = m.group(2).strip()
        body = m.group(3)
        fields_fb: dict[str, str] = {}
        for fm in field_pat.finditer(body):
            fields_fb[fm.group(1).lower()] = _decode_latex_text(fm.group(2))

        raw_authors = fields_fb.get("author", "")
        authors = [a.strip() for a in re.split(r"\s+and\s+", raw_authors) if a.strip()]
        venue = (
            fields_fb.get("journal")
            or fields_fb.get("booktitle")
            or fields_fb.get("institution")
            or fields_fb.get("publisher")
            or ""
        )
        entries[key] = BibEntry(
            key=key,
            entry_type=etype,
            authors=authors,
            year=fields_fb.get("year", "n.d."),
            title=fields_fb.get("title", key),
            venue=venue,
            doi=fields_fb.get("doi", ""),
            url=fields_fb.get("url", ""),
        )
    return entries


_LATEX_SYMBOL_MAP = {
    r"\rightarrow": "→",
    r"\epsilon": "ε",
    r"\approx": "≈",
    r"\lambda": "λ",
    r"\Delta": "Δ",
    r"\Sigma": "Σ",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\theta": "θ",
    r"\sigma": "σ",
    r"\omega": "ω",
    r"\times": "×",
    r"\leq": "≤",
    r"\geq": "≥",
    r"\neq": "≠",
    r"\chi": "χ",
    r"\tau": "τ",
    r"\mu": "μ",
    r"\le": "≤",
    r"\ge": "≥",
    r"\pm": "±",
    r"\to": "→",
}

_SUPERSCRIPT_CHAR_MAP = {
    "0": "⁰",
    "1": "¹",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
    "+": "⁺",
    "-": "⁻",
    "n": "ⁿ",
}


def _repair_mangled_cvi_tokens(text: str) -> str:
    """Fix OCR/pipe-mangled Content Validity Index tokens (`|-CV|`, `I-CV|`, `|-CVI`) to `I-CVI` / `S-CVI`."""
    if not text:
        return ""
    repaired = re.sub(r"\|-CV\|", "I-CVI", text)
    repaired = re.sub(r"\|-CVI\b", "I-CVI", repaired)
    repaired = re.sub(r"\bI-CV\|", "I-CVI", repaired)
    repaired = re.sub(r"\|I-CVI\|", "I-CVI", repaired)
    repaired = re.sub(r"\bS-CV\|", "S-CVI", repaired)
    repaired = re.sub(r"\|S-CVI\|", "S-CVI", repaired)
    return repaired


def _to_unicode_superscript(exp_str: str) -> str:
    if exp_str and all(ch in _SUPERSCRIPT_CHAR_MAP for ch in exp_str):
        return "".join(_SUPERSCRIPT_CHAR_MAP[ch] for ch in exp_str)
    return f"^{exp_str}"


def _normalize_math_segment(expr: str) -> str:
    """Convert an inner LaTeX math segment (without `$`) to clean spaced Unicode prose."""
    seg = _repair_mangled_cvi_tokens(expr)
    seg = re.sub(r"\\(?:text|mathrm|mathbf|mathit)\{([^{}]*)\}", r"\1", seg)
    for cmd, sym in _LATEX_SYMBOL_MAP.items():
        seg = seg.replace(cmd, sym)
    seg = seg.replace(">=", "≥").replace("<=", "≤").replace("!=", "≠")
    seg = seg.replace("\\%", "%").replace("\\_", "_")
    seg = re.sub(r"_\{([0-9a-zA-Z+-]+)\}", r"_\1", seg)
    seg = re.sub(r"\^\{([0-9+-n]+)\}", lambda m: _to_unicode_superscript(m.group(1)), seg)
    seg = re.sub(r"\^([0-9+-n]+)", lambda m: _to_unicode_superscript(m.group(1)), seg)
    seg = re.sub(r"\^\{([^{}]+)\}", r"^\1", seg)
    seg = seg.replace("{", "").replace("}", "")
    seg = re.sub(r"\s*(≥|≤|≠|≈|=|<|>)\s*", r" \1 ", seg)
    seg = re.sub(r"\s+%", "%", seg)
    seg = re.sub(r"\s+([.,;:!?])", r"\1", seg)
    seg = re.sub(r"[ \t]{2,}", " ", seg)
    return seg.strip()


def clean_math_for_prose(text: str) -> str:
    """Sanitize inline/display LaTeX math (`$N=25$`, `$>=75\\%$`, `$\\alpha>=0.70$`, `$h^2 > 0.60$`) and `|-CV|` to Unicode."""
    if not text:
        return ""

    out = _repair_mangled_cvi_tokens(text)

    # Normalize explicit currency prefixes (e.g. US$55,000 -> USD 55,000) so zero raw '$' signs remain
    out = re.sub(r"\bUS\$\s*(?=\d)", "USD ", out)
    out = re.sub(r"\bSG\$\s*(?=\d)", "SGD ", out)

    # Convert $$...$$, \(...\), \[...\], and $...$ math expressions
    out = re.sub(r"\$\$([^$]+?)\$\$", lambda m: _normalize_math_segment(m.group(1)), out)
    out = re.sub(r"\\\((.+?)\\\)", lambda m: _normalize_math_segment(m.group(1)), out)
    out = re.sub(r"\\\[(.+?)\\\]", lambda m: _normalize_math_segment(m.group(1)), out)
    out = re.sub(r"(?<!\\)\$([^\$\n]+?)\$", lambda m: _normalize_math_segment(m.group(1)), out)

    # Clean any bare LaTeX symbols, superscripts, comparisons, or escaped punctuation outside $...$
    for cmd, sym in _LATEX_SYMBOL_MAP.items():
        out = out.replace(cmd, sym)
    out = re.sub(
        r"(?<=[A-Za-z0-9α-ωΑ-Ω)])\^\{?([0-9+-n]+)\}?",
        lambda m: _to_unicode_superscript(m.group(1)),
        out,
    )
    out = re.sub(r"(?<!=)>=(?!=)\s*", "≥ ", out)
    out = re.sub(r"(?<!=)<=(?!=)\s*", "≤ ", out)
    out = re.sub(r"\s+(≥|≤)", r" \1", out)
    out = (
        out.replace("\\%", "%")
        .replace("\\&", "&")
        .replace("\\#", "#")
        .replace("\\_", "_")
        .replace("\\|", "|")
        .replace("\\$", "")
        .replace("$", "")
    )
    out = _repair_mangled_cvi_tokens(out)
    out = re.sub(r"\s+([.,;:!?])", r"\1", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


def clean_academic_text_and_citations(
    text: str,
    bib_map: dict[str, BibEntry],
    cited_collector: Optional[list[str]] = None,
) -> str:
    """Convert `\\cite{k1, k2}` to `(Author, Year)` & clean inline LaTeX commands/math for Word/PDF."""
    if not text:
        return ""

    def _replace_cite(match: re.Match[str]) -> str:
        raw_keys = [k.strip() for k in re.split(r"[,;]", match.group(1)) if k.strip()]
        labels: list[str] = []
        for k in raw_keys:
            clean_k = k.lstrip("@").strip()
            if clean_k in bib_map:
                if cited_collector is not None and clean_k not in cited_collector:
                    cited_collector.append(clean_k)
                labels.append(bib_map[clean_k].inline_label())
        return f"({'; '.join(labels)})" if labels else ""

    out = _repair_mangled_cvi_tokens(text)
    out = re.sub(r"\\cite[a-zA-Z*]*\{([^}]+)\}", _replace_cite, out)
    out = re.sub(
        r"\[((?:\s*@[A-Za-z0-9_:-]+\s*(?:;\s*@[A-Za-z0-9_:-]+\s*)*))\]",
        _replace_cite,
        out,
    )
    if "\\cite" in text or "@" in text:
        out = re.sub(r"\(\s*[,;]*\s*\)", "", out)

    # Convert \textbf{...} and \emph{...} / \textit{...} to Markdown bold/italic
    out = re.sub(r"\\textbf\{([^{}]+)\}", r"**\1**", out)
    out = re.sub(r"\\(?:emph|textit)\{([^{}]+)\}", r"*\1*", out)
    out = re.sub(r"\\texttt\{([^{}]+)\}", r"\1", out)

    # Strip inline Markdown backticks (`code` -> code) so Word & PDF contain clean academic prose
    out = re.sub(r"`([^`\n]+)`", r"\1", out)
    out = out.replace("`", "")

    out = clean_math_for_prose(out.replace("~", " "))
    out = re.sub(r"\s+([.,;:!?])", r"\1", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


def _deduplicate_budget_cells(category: str, justification: str) -> tuple[str, str]:
    """Preserve official Vot codes (e.g. Vot 11000, Vot 21000) while removing duplicated repeated text."""
    from src.agents.research_architect import deduplicate_budget_item_fields

    return deduplicate_budget_item_fields(category, justification)


# ---------------------------------------------------------------------------
# Intermediate Block Representation (shared by DOCX and ReportLab PDF writers)
# ---------------------------------------------------------------------------


@dataclass
class DocBlock:
    kind: str  # "h1", "h2", "h3", "para", "bullet", "table", "figure"
    text: str = ""
    rows: Optional[list[list[str]]] = None
    image_path: Optional[Path] = None
    caption: str = ""


_TOP_METADATA_LINE_RE = re.compile(
    r"^\*\*(?:Grant Scheme|Funding Agency|Target Priority|Proposed Duration|Project Duration|"
    r"Requested Budget|Budget Ceiling|Research Paradigm|Theoretical Lens)\b",
    flags=re.IGNORECASE,
)


def _parse_markdown_to_blocks(
    md_text: str,
    bib_map: dict[str, BibEntry],
    cited_keys: list[str],
) -> list[DocBlock]:
    """Parse Markdown into structured `DocBlock` items (stripping mermaid, raw bib dumps, & top-matter duplicates)."""
    # Repair mangled |-CV| tokens upfront so pipe-table splitting never breaks on |-CV|
    cleaned_md = _repair_mangled_cvi_tokens(md_text)
    # Remove any legacy raw `## 9. Verified References Cited (references.bib)` debug dump
    cleaned_md = re.sub(
        r"\n*##\s*\d*\.?\s*Verified References Cited[^\n]*[\s\S]*$",
        "",
        cleaned_md,
        flags=re.IGNORECASE,
    )
    # Strip ```mermaid ... ``` blocks since we embed 300-DPI PNG figures instead
    cleaned_md = re.sub(r"```mermaid.*?```", "", cleaned_md, flags=re.DOTALL)
    cleaned_md = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", cleaned_md)

    lines = cleaned_md.splitlines()
    blocks: list[DocBlock] = []
    idx = 0
    seen_first_section = False

    while idx < len(lines):
        raw = lines[idx].strip()
        if not raw or raw in {"---", "***"}:
            idx += 1
            continue

        # Skip duplicate plain-text metadata lines above the first `## ` section
        # (these fields are already rendered in the top Metadata Summary Table)
        if not seen_first_section and _TOP_METADATA_LINE_RE.match(raw):
            idx += 1
            continue

        # Markdown pipe table
        if raw.startswith("|") and raw.endswith("|") and idx + 1 < len(lines):
            table_rows: list[list[str]] = []
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                row_line = lines[idx].strip()
                cells = [
                    c.replace("\\|", "|").strip()
                    for c in re.split(r"(?<!\\)\|", row_line.strip("|"))
                ]
                # Skip separator rows like |---|---|
                if not all(re.match(r"^:?-{2,}:?$", c or "---") for c in cells):
                    table_rows.append(
                        [
                            clean_academic_text_and_citations(c, bib_map, cited_keys)
                            for c in cells
                        ]
                    )
                idx += 1
            if len(table_rows) >= 2:
                hdr_joined = " ".join(table_rows[0]).lower()
                if any(k in hdr_joined for k in ("budget", "vote", "vot", "allocation")) and len(table_rows[0]) >= 3:
                    for r_i in range(1, len(table_rows)):
                        row_cells = table_rows[r_i]
                        if len(row_cells) >= 3 and "total" not in row_cells[0].lower():
                            c_dedup, j_dedup = _deduplicate_budget_cells(row_cells[0], row_cells[2])
                            row_cells[0] = c_dedup
                            row_cells[2] = j_dedup
                blocks.append(DocBlock(kind="table", rows=table_rows))
            continue

        # Headings
        if raw.startswith("# ") and not raw.startswith("## "):
            # Skip top-level H1 title since we render a dedicated Title Banner
            idx += 1
            continue
        if raw.startswith("## "):
            seen_first_section = True
            blocks.append(
                DocBlock(
                    kind="h2",
                    text=clean_academic_text_and_citations(raw[3:], bib_map, cited_keys),
                )
            )
            idx += 1
            continue
        if raw.startswith("### "):
            seen_first_section = True
            blocks.append(
                DocBlock(
                    kind="h3",
                    text=clean_academic_text_and_citations(raw[4:], bib_map, cited_keys),
                )
            )
            idx += 1
            continue
        if raw.startswith("#### "):
            seen_first_section = True
            blocks.append(
                DocBlock(
                    kind="h3",
                    text=clean_academic_text_and_citations(raw[5:], bib_map, cited_keys),
                )
            )
            idx += 1
            continue

        # Bullets & numbered lists
        bullet_match = re.match(r"^(?:[-*•]|\d+\.)\s+(.+)$", raw)
        if bullet_match:
            blocks.append(
                DocBlock(
                    kind="bullet",
                    text=clean_academic_text_and_citations(
                        bullet_match.group(1), bib_map, cited_keys
                    ),
                )
            )
            idx += 1
            continue

        # Paragraph (merge contiguous non-heading/non-list lines)
        para_lines = [raw]
        idx += 1
        while idx < len(lines):
            nxt = lines[idx].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("|")
                or re.match(r"^(?:[-*•]|\d+\.)\s+", nxt)
                or nxt in {"---", "***"}
                or (not seen_first_section and _TOP_METADATA_LINE_RE.match(nxt))
            ):
                break
            para_lines.append(nxt)
            idx += 1
        blocks.append(
            DocBlock(
                kind="para",
                text=clean_academic_text_and_citations(
                    " ".join(para_lines), bib_map, cited_keys
                ),
            )
        )

    return blocks


def _build_proposal_blocks(
    *,
    project_dir: Path,
    proposal_md: str,
    research_design: dict[str, Any],
    bib_map: dict[str, BibEntry],
) -> tuple[list[DocBlock], list[BibEntry]]:
    """Assemble full proposal `DocBlock` list with exact subheading figure placement, tables, & 100%-matched APA References."""
    cited_keys: list[str] = []
    raw_blocks = _parse_markdown_to_blocks(proposal_md, bib_map, cited_keys)

    fig_dir = project_dir / "figures"
    cf_png = fig_dir / "conceptual_framework.png"
    flow_png = fig_dir / "research_flowchart.png"
    gantt_png = fig_dir / "gantt_chart.png"
    mile_png = fig_dir / "milestones_roadmap.png"

    has_md_tables = any(b.kind == "table" for b in raw_blocks)
    has_budget_table = any(
        b.kind == "table"
        and b.rows
        and any(k in " ".join(b.rows[0]).lower() for k in ("budget", "vote", "vot", "allocation"))
        for b in raw_blocks
    )
    has_h3_cf = any(
        b.kind == "h3" and any(k in b.text.lower() for k in ("2.1", "conceptual framework"))
        for b in raw_blocks
    )
    has_h3_flow = any(
        b.kind == "h3"
        and any(k in b.text.lower() for k in ("5.1", "flowchart", "research architecture"))
        for b in raw_blocks
    )
    has_h3_gantt = any(
        b.kind == "h3"
        and any(k in b.text.lower() for k in ("6.1", "implementation timeline", "gantt"))
        for b in raw_blocks
    )

    enriched: list[DocBlock] = []
    inserted_cf = False
    inserted_flow = False
    inserted_schedule = False
    inserted_budget = False

    for b_idx, blk in enumerate(raw_blocks):
        enriched.append(blk)
        h_low = blk.text.lower()

        if blk.kind == "h3":
            if not inserted_cf and any(k in h_low for k in ("2.1", "conceptual framework")):
                if cf_png.exists():
                    enriched.append(
                        DocBlock(
                            kind="figure",
                            image_path=cf_png,
                            caption="Figure 1: Theoretical & Conceptual Framework.",
                        )
                    )
                    inserted_cf = True

            elif not inserted_flow and any(
                k in h_low for k in ("5.1", "flowchart", "research architecture")
            ):
                if flow_png.exists():
                    enriched.append(
                        DocBlock(
                            kind="figure",
                            image_path=flow_png,
                            caption="Figure 2: Multi-Stage Research Methodology & Validation Architecture.",
                        )
                    )
                    inserted_flow = True

            elif not inserted_schedule and any(
                k in h_low for k in ("6.1", "implementation timeline", "gantt")
            ):
                if gantt_png.exists():
                    enriched.append(
                        DocBlock(
                            kind="figure",
                            image_path=gantt_png,
                            caption="Figure 3: Phased Work-Package Gantt Schedule.",
                        )
                    )
                if mile_png.exists():
                    enriched.append(
                        DocBlock(
                            kind="figure",
                            image_path=mile_png,
                            caption="Figure 4: Project Milestones & Measurable KPI Roadmap.",
                        )
                    )
                inserted_schedule = True

            elif any(k in h_low for k in ("6.2", "key project milestones")):
                # Ensure 6.2 is never left empty if Milestones table was omitted during revision
                next_blk = raw_blocks[b_idx + 1] if b_idx + 1 < len(raw_blocks) else None
                if (next_blk is None or next_blk.kind in {"h2", "h3"}) and research_design.get("milestones"):
                    ms_rows = [["Milestone", "Title", "Target Period", "Deliverables", "KPI Contribution"]]
                    for ms in research_design["milestones"]:
                        ms_rows.append(
                            [
                                clean_academic_text_and_citations(str(ms.get("milestone_id", "")), bib_map, cited_keys),
                                clean_academic_text_and_citations(str(ms.get("title", "")), bib_map, cited_keys),
                                clean_academic_text_and_citations(str(ms.get("target_period") or f"Month {ms.get('target_month', '')}"), bib_map, cited_keys),
                                clean_academic_text_and_citations(str(ms.get("deliverable") or ms.get("deliverables", "")), bib_map, cited_keys),
                                clean_academic_text_and_citations(str(ms.get("kpi_metric") or ms.get("kpi_link", "")), bib_map, cited_keys),
                            ]
                        )
                    enriched.append(DocBlock(kind="table", rows=ms_rows))

        elif blk.kind == "h2":
            if (
                not has_h3_cf
                and not inserted_cf
                and any(k in h_low for k in ("background", "theoretical", "framework", "literature"))
            ):
                if cf_png.exists():
                    enriched.append(
                        DocBlock(
                            kind="figure",
                            image_path=cf_png,
                            caption="Figure 1: Theoretical & Conceptual Framework.",
                        )
                    )
                    inserted_cf = True

            elif (
                not has_h3_flow
                and not inserted_flow
                and any(k in h_low for k in ("methodology", "architecture", "methods"))
            ):
                if flow_png.exists():
                    enriched.append(
                        DocBlock(
                            kind="figure",
                            image_path=flow_png,
                            caption="Figure 2: Multi-Stage Research Methodology & Validation Architecture.",
                        )
                    )
                    inserted_flow = True

            elif not has_md_tables and "alignment" in h_low and research_design.get("alignment_matrix"):
                rows = [["RQ", "RO", "Data / Sample", "Method & Analysis", "Expected Output"]]
                for item in research_design["alignment_matrix"]:
                    rows.append(
                        [
                            clean_academic_text_and_citations(str(item.get("rq_id", "")), bib_map, cited_keys),
                            clean_academic_text_and_citations(str(item.get("ro_id", "")), bib_map, cited_keys),
                            clean_academic_text_and_citations(str(item.get("data_source_or_sample", "")), bib_map, cited_keys),
                            clean_academic_text_and_citations(str(item.get("method_and_analysis", "")), bib_map, cited_keys),
                            clean_academic_text_and_citations(str(item.get("expected_output", "")), bib_map, cited_keys),
                        ]
                    )
                enriched.append(DocBlock(kind="table", rows=rows))

            elif (
                not has_h3_gantt
                and not inserted_schedule
                and any(k in h_low for k in ("schedule", "gantt", "milestone", "timeline"))
            ):
                if gantt_png.exists():
                    enriched.append(
                        DocBlock(
                            kind="figure",
                            image_path=gantt_png,
                            caption="Figure 3: Phased Work-Package Gantt Schedule.",
                        )
                    )
                if mile_png.exists():
                    enriched.append(
                        DocBlock(
                            kind="figure",
                            image_path=mile_png,
                            caption="Figure 4: Project Milestones & Measurable KPI Roadmap.",
                        )
                    )
                inserted_schedule = True

            elif (
                not inserted_budget
                and not has_budget_table
                and "budget" in h_low
                and (research_design.get("budget_table") or research_design.get("budget_breakdown"))
            ):
                raw_b_list = research_design.get("budget_table") or research_design.get("budget_breakdown") or []
                currency = str(research_design.get("budget_currency") or "RM")
                b_rows = [["Budget Category / Vote", f"Allocation ({currency})", "Justification"]]
                total_amt = 0.0
                for b in raw_b_list:
                    amt = float(b.get("amount") or 0.0)
                    total_amt += amt
                    cat_s = clean_academic_text_and_citations(str(b.get("category", "")), bib_map, cited_keys)
                    just_s = clean_academic_text_and_citations(str(b.get("justification", "")), bib_map, cited_keys)
                    cat_s, just_s = _deduplicate_budget_cells(cat_s, just_s)
                    b_rows.append([cat_s, f"{amt:,.2f}", just_s])
                b_rows.append(["Total Grant Request", f"{total_amt:,.2f}", "Strictly within funding scheme ceiling"])
                enriched.append(DocBlock(kind="table", rows=b_rows))
                inserted_budget = True

    # Append any remaining figures at the end before References only if custom section headings omitted them
    for flag, png, cap in [
        (inserted_cf, cf_png, "Figure 1: Theoretical & Conceptual Framework."),
        (inserted_flow, flow_png, "Figure 2: Multi-Stage Research Methodology Architecture."),
        (inserted_schedule, gantt_png, "Figure 3: Phased Work-Package Gantt Schedule."),
        (inserted_schedule, mile_png, "Figure 4: Project Milestones & Measurable KPI Roadmap."),
    ]:
        if not flag and png.exists():
            enriched.append(DocBlock(kind="figure", image_path=png, caption=cap))

    unique_cited_keys = list(dict.fromkeys(cited_keys))
    ref_entries = [bib_map[k] for k in unique_cited_keys if k in bib_map]
    ref_entries.sort(key=lambda e: (e.inline_label().lower(), e.year))
    return enriched, ref_entries


# ---------------------------------------------------------------------------
# Microsoft Word (.docx) Renderer (Word + Google Docs 100% Native Import)
# ---------------------------------------------------------------------------


def _add_formatted_runs_docx(paragraph: Any, text: str) -> None:
    """Render inline `**bold**` and `*italic*` spans cleanly into `python-docx` runs (with math & backticks cleaned)."""
    clean_text = clean_math_for_prose(text.replace("`", ""))
    tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", clean_text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            run = paragraph.add_run(tok[2:-2])
            run.bold = True
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            run = paragraph.add_run(tok[1:-1])
            run.italic = True
        else:
            paragraph.add_run(tok)


def _style_docx_document(doc: Any) -> None:
    from docx.shared import Inches, Pt, RGBColor

    for section in doc.sections:
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.9)
        section.left_margin = Inches(0.95)
        section.right_margin = Inches(0.95)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15


def _write_blocks_to_docx(
    *,
    output_path: Path,
    title: str,
    subtitle_pairs: list[tuple[str, str]],
    abstract_text: Optional[str],
    keywords_line: Optional[str],
    blocks: list[DocBlock],
    references: list[BibEntry],
) -> Path:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    _style_docx_document(doc)

    # Title Banner
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    title_p.paragraph_format.space_after = Pt(8)
    t_run = title_p.add_run(title)
    t_run.bold = True
    t_run.font.size = Pt(18)
    t_run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    # Metadata Summary Table
    if subtitle_pairs:
        meta_tbl = doc.add_table(rows=len(subtitle_pairs), cols=2)
        meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        meta_tbl.style = "Table Grid"
        for idx, (k, v) in enumerate(subtitle_pairs):
            c0 = meta_tbl.rows[idx].cells[0]
            c1 = meta_tbl.rows[idx].cells[1]
            c0.width = Inches(1.9)
            c1.width = Inches(4.6)
            shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="EFF6FF"/>')
            c0._tc.get_or_add_tcPr().append(shading)
            r0 = c0.paragraphs[0].add_run(k)
            r0.bold = True
            r0.font.size = Pt(9.5)
            r0.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
            r1 = c1.paragraphs[0].add_run(v)
            r1.font.size = Pt(9.5)
        doc.add_paragraph()

    if abstract_text:
        abs_h = doc.add_heading("Abstract", level=2)
        for r in abs_h.runs:
            r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
        p_abs = doc.add_paragraph()
        _add_formatted_runs_docx(p_abs, abstract_text)
        if keywords_line:
            p_kw = doc.add_paragraph()
            rk = p_kw.add_run("Keywords: ")
            rk.bold = True
            p_kw.add_run(keywords_line)

    # Body Blocks
    for blk in blocks:
        if blk.kind == "h2":
            h = doc.add_heading(level=1)
            run = h.add_run(blk.text)
            run.font.size = Pt(13.5)
            run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
        elif blk.kind == "h3":
            h = doc.add_heading(level=2)
            run = h.add_run(blk.text)
            run.font.size = Pt(11.5)
            run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)
        elif blk.kind == "para":
            p = doc.add_paragraph()
            _add_formatted_runs_docx(p, blk.text)
        elif blk.kind == "bullet":
            p = doc.add_paragraph(style="List Bullet")
            _add_formatted_runs_docx(p, blk.text)
        elif blk.kind == "table" and blk.rows:
            n_cols = max(len(r) for r in blk.rows)
            tbl = doc.add_table(rows=len(blk.rows), cols=n_cols)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.style = "Table Grid"
            for r_idx, row in enumerate(blk.rows):
                for c_idx in range(n_cols):
                    val = row[c_idx] if c_idx < len(row) else ""
                    cell = tbl.rows[r_idx].cells[c_idx]
                    p_cell = cell.paragraphs[0]
                    p_cell.paragraph_format.space_after = Pt(2)
                    if r_idx == 0:
                        shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="1F4E79"/>')
                        cell._tc.get_or_add_tcPr().append(shd)
                        hr = p_cell.add_run(re.sub(r"\*+", "", val))
                        hr.bold = True
                        hr.font.size = Pt(9.5)
                        hr.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                    else:
                        if r_idx % 2 == 0:
                            shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>')
                            cell._tc.get_or_add_tcPr().append(shd)
                        _add_formatted_runs_docx(p_cell, val)
                        for run in p_cell.runs:
                            run.font.size = Pt(9.5)
            doc.add_paragraph()
        elif blk.kind == "figure" and blk.image_path and blk.image_path.exists():
            fig_p = doc.add_paragraph()
            fig_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            fig_p.add_run().add_picture(str(blk.image_path), width=Inches(6.2))
            if blk.caption:
                cap_p = doc.add_paragraph()
                cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cr = cap_p.add_run(blk.caption)
                cr.italic = True
                cr.font.size = Pt(9.5)
                cr.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    if references:
        ref_h = doc.add_heading(level=1)
        rr = ref_h.add_run("References")
        rr.font.size = Pt(13.5)
        rr.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
        for entry in references:
            rp = doc.add_paragraph()
            rp.paragraph_format.left_indent = Inches(0.35)
            rp.paragraph_format.first_line_indent = Inches(-0.35)
            rp.paragraph_format.space_after = Pt(4)
            _add_formatted_runs_docx(rp, entry.reference_line())
            for run in rp.runs:
                run.font.size = Pt(10)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


# ---------------------------------------------------------------------------
# Pure-Python Direct PDF (.pdf) Renderer (ReportLab — Zero LaTeX Dependency)
# ---------------------------------------------------------------------------


def _register_unicode_pdf_fonts() -> tuple[str, str, str]:
    """Register Matplotlib's bundled DejaVuSans TTF family so ReportLab renders `≥`, `≤`, `α`, `²` cleanly."""
    try:
        import matplotlib
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont

        if "DejaVuSans" not in pdfmetrics.getRegisteredFontNames():
            ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
            reg = ttf_dir / "DejaVuSans.ttf"
            bold = ttf_dir / "DejaVuSans-Bold.ttf"
            oblique = ttf_dir / "DejaVuSans-Oblique.ttf"
            bold_oblique = ttf_dir / "DejaVuSans-BoldOblique.ttf"
            if reg.exists() and bold.exists() and oblique.exists():
                pdfmetrics.registerFont(TTFont("DejaVuSans", str(reg)))
                pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(bold)))
                pdfmetrics.registerFont(TTFont("DejaVuSans-Oblique", str(oblique)))
                if bold_oblique.exists():
                    pdfmetrics.registerFont(TTFont("DejaVuSans-BoldOblique", str(bold_oblique)))
                pdfmetrics.registerFontFamily(
                    "DejaVuSans",
                    normal="DejaVuSans",
                    bold="DejaVuSans-Bold",
                    italic="DejaVuSans-Oblique",
                    boldItalic="DejaVuSans-BoldOblique" if bold_oblique.exists() else "DejaVuSans-Bold",
                )
        if "DejaVuSans" in pdfmetrics.getRegisteredFontNames():
            return ("DejaVuSans", "DejaVuSans-Bold", "DejaVuSans-Oblique")
    except Exception:
        pass
    return ("Helvetica", "Helvetica-Bold", "Helvetica-Oblique")


def _md_inline_to_reportlab_xml(text: str) -> str:
    """Sanitize math/backticks, escape XML special chars, and convert `**bold**` / `*italic*` to ReportLab tags."""
    safe = xml_escape(clean_math_for_prose(text.replace("`", "")))
    safe = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", safe)
    safe = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", safe)
    return safe


def _write_blocks_to_pdf(
    *,
    output_path: Path,
    title: str,
    subtitle_pairs: list[tuple[str, str]],
    abstract_text: Optional[str],
    keywords_line: Optional[str],
    blocks: list[DocBlock],
    references: list[BibEntry],
) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import (
        HRFlowable,
        Image,
        KeepTogether,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    page_w, page_h = A4
    margin = 0.75 * inch
    usable_w = page_w - 2 * margin

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin,
        title=title,
    )

    base = getSampleStyleSheet()
    font_reg, font_bold, font_italic = _register_unicode_pdf_fonts()
    navy = colors.HexColor("#1F4E79")
    slate = colors.HexColor("#0F172A")
    muted = colors.HexColor("#475569")

    st_title = ParagraphStyle(
        "AgyTitle",
        parent=base["Title"],
        fontName=font_bold,
        fontSize=16.5,
        leading=21,
        alignment=0,
        textColor=navy,
        spaceAfter=10,
    )
    st_h2 = ParagraphStyle(
        "AgyH2",
        parent=base["Heading2"],
        fontName=font_bold,
        fontSize=12.5,
        leading=16,
        textColor=navy,
        spaceBefore=12,
        spaceAfter=5,
    )
    st_h3 = ParagraphStyle(
        "AgyH3",
        parent=base["Heading3"],
        fontName=font_bold,
        fontSize=10.8,
        leading=14,
        textColor=colors.HexColor("#1E3A5F"),
        spaceBefore=8,
        spaceAfter=4,
    )
    st_body = ParagraphStyle(
        "AgyBody",
        parent=base["BodyText"],
        fontName=font_reg,
        fontSize=10,
        leading=14.2,
        textColor=slate,
        spaceAfter=6,
    )
    st_bullet = ParagraphStyle(
        "AgyBullet",
        parent=st_body,
        leftIndent=14,
        firstLineIndent=-9,
        spaceAfter=4,
    )
    st_cell = ParagraphStyle(
        "AgyCell",
        parent=st_body,
        fontSize=8.5,
        leading=11.5,
        spaceAfter=0,
    )
    st_cell_hdr = ParagraphStyle(
        "AgyCellHdr",
        parent=st_cell,
        fontName=font_bold,
        textColor=colors.white,
    )
    st_caption = ParagraphStyle(
        "AgyCaption",
        parent=st_body,
        fontName=font_italic,
        fontSize=8.8,
        leading=12,
        alignment=1,
        textColor=muted,
        spaceBefore=3,
        spaceAfter=9,
    )
    st_ref = ParagraphStyle(
        "AgyRef",
        parent=st_body,
        fontSize=9,
        leading=12.5,
        leftIndent=18,
        firstLineIndent=-18,
        spaceAfter=4,
    )

    story: list[Any] = [Paragraph(_md_inline_to_reportlab_xml(title), st_title)]

    if subtitle_pairs:
        meta_rows = [
            [
                Paragraph(f"<b>{xml_escape(k)}</b>", st_cell),
                Paragraph(_md_inline_to_reportlab_xml(v), st_cell),
            ]
            for k, v in subtitle_pairs
        ]
        meta_tbl = Table(meta_rows, colWidths=[usable_w * 0.28, usable_w * 0.72])
        meta_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EFF6FF")),
                    ("BACKGROUND", (1, 0), (1, -1), colors.HexColor("#F8FAFC")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.extend([meta_tbl, Spacer(1, 10)])

    if abstract_text:
        story.append(Paragraph("Abstract", st_h2))
        story.append(Paragraph(_md_inline_to_reportlab_xml(abstract_text), st_body))
        if keywords_line:
            story.append(
                Paragraph(f"<b>Keywords:</b> {_md_inline_to_reportlab_xml(keywords_line)}", st_body)
            )
        story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#CBD5E1")))
        story.append(Spacer(1, 6))

    for blk in blocks:
        if blk.kind == "h2":
            story.append(Paragraph(_md_inline_to_reportlab_xml(blk.text), st_h2))
        elif blk.kind == "h3":
            story.append(Paragraph(_md_inline_to_reportlab_xml(blk.text), st_h3))
        elif blk.kind == "para":
            story.append(Paragraph(_md_inline_to_reportlab_xml(blk.text), st_body))
        elif blk.kind == "bullet":
            story.append(Paragraph(f"• {_md_inline_to_reportlab_xml(blk.text)}", st_bullet))
        elif blk.kind == "table" and blk.rows:
            n_cols = max(len(r) for r in blk.rows)
            col_w = usable_w / max(1, n_cols)
            p_rows: list[list[Any]] = []
            for r_idx, row in enumerate(blk.rows):
                style = st_cell_hdr if r_idx == 0 else st_cell
                p_rows.append(
                    [
                        Paragraph(
                            _md_inline_to_reportlab_xml(
                                re.sub(r"\*+", "", row[c_idx]) if r_idx == 0 else row[c_idx]
                            )
                            if c_idx < len(row)
                            else "",
                            style,
                        )
                        for c_idx in range(n_cols)
                    ]
                )
            tbl = Table(p_rows, colWidths=[col_w] * n_cols, repeatRows=1)
            tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), navy),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 5),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.extend([Spacer(1, 4), tbl, Spacer(1, 8)])
        elif blk.kind == "figure" and blk.image_path and blk.image_path.exists():
            img_reader = ImageReader(str(blk.image_path))
            iw, ih = img_reader.getSize()
            max_w = usable_w * 0.96
            max_h = (page_h - 2 * margin) * 0.52
            scale = min(max_w / max(1, iw), max_h / max(1, ih))
            img_flow = Image(str(blk.image_path), width=iw * scale, height=ih * scale)
            cap_flow = Paragraph(_md_inline_to_reportlab_xml(blk.caption), st_caption)
            story.append(KeepTogether([Spacer(1, 6), img_flow, cap_flow]))

    if references:
        story.append(Paragraph("References", st_h2))
        for entry in references:
            story.append(Paragraph(_md_inline_to_reportlab_xml(entry.reference_line()), st_ref))

    def _add_page_number(canvas: Any, doc_obj: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(muted)
        canvas.drawRightString(page_w - margin, 0.45 * inch, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    return output_path


# ---------------------------------------------------------------------------
# Public High-Level Export Entrypoints (Proposal & Phase 4 IMRaD Manuscript)
# ---------------------------------------------------------------------------


def export_proposal_docx_and_pdf(
    project_dir: Path,
    *,
    rubric: Optional[GrantRubric] = None,
    idea: Optional[ProjectIdea] = None,
    proposal_md: Optional[str] = None,
    research_design: Optional[dict[str, Any]] = None,
    overwrite_pdf: bool = True,
) -> tuple[Path, Path]:
    """Export `proposal.docx` (Word / Google Docs) and `proposal.pdf` directly from project artifacts."""
    if rubric is None and (project_dir / "grant_rubric.json").exists():
        rubric = GrantRubric.model_validate_json(
            (project_dir / "grant_rubric.json").read_text(encoding="utf-8")
        )
    if idea is None and (project_dir / "selected_idea.json").exists():
        idea = ProjectIdea.model_validate_json(
            (project_dir / "selected_idea.json").read_text(encoding="utf-8")
        )
    if proposal_md is None:
        if (project_dir / "proposal_final.md").exists():
            proposal_md = (project_dir / "proposal_final.md").read_text(encoding="utf-8")
        elif (project_dir / "proposal_v1.md").exists():
            proposal_md = (project_dir / "proposal_v1.md").read_text(encoding="utf-8")
        else:
            raise FileNotFoundError(f"No proposal Markdown draft found in {project_dir}")

    if research_design is None:
        rd_path = project_dir / "research_design.json"
        research_design = json.loads(rd_path.read_text(encoding="utf-8")) if rd_path.exists() else {}

    bib_map = parse_bibtex_file(project_dir / "references.bib")
    title_match = re.search(r"^#\s+(.+)$", proposal_md, flags=re.MULTILINE)
    raw_title = (
        title_match.group(1).strip()
        if title_match
        else (idea.title if idea else "Academic Grant Research Proposal")
    )
    clean_title = clean_academic_text_and_citations(raw_title, bib_map)

    subtitle_pairs: list[tuple[str, str]] = []
    if rubric:
        subtitle_pairs.extend(
            [
                ("Grant Scheme", rubric.grant_title.replace("`", "")),
                ("Funding Agency", rubric.funding_agency.replace("`", "")),
            ]
        )
    if idea:
        subtitle_pairs.append(("Target Priority Theme", idea.target_theme.replace("`", "")))
    if rubric:
        subtitle_pairs.extend(
            [
                ("Project Duration", (rubric.project_duration or "24 months").replace("`", "")),
                ("Budget Ceiling", (rubric.budget_ceiling or "Within scheme cap").replace("`", "")),
            ]
        )

    # Merge Research Paradigm and Theoretical Lens directly into the top Metadata Summary Table
    rd_dict = research_design if isinstance(research_design, dict) else {}
    pos_dict = rd_dict.get("paradigm_positioning") if isinstance(rd_dict.get("paradigm_positioning"), dict) else {}
    cf_dict = rd_dict.get("conceptual_framework") if isinstance(rd_dict.get("conceptual_framework"), dict) else {}

    paradigm_str = str(pos_dict.get("selected_paradigm") or "").strip()
    if not paradigm_str:
        m_par = re.search(r"^\*\*Research Paradigm:\*\*\s*(.+)$", proposal_md, flags=re.MULTILINE)
        if m_par:
            paradigm_str = m_par.group(1).strip()
    if paradigm_str:
        paradigm_clean = clean_academic_text_and_citations(paradigm_str, bib_map)
        subtitle_pairs.append(("Research Paradigm", paradigm_clean[:1].upper() + paradigm_clean[1:]))

    theory_str = str(cf_dict.get("theory_name") or "").strip()
    if not theory_str:
        m_th = re.search(r"^\*\*Theoretical Lens:\*\*\s*(.+)$", proposal_md, flags=re.MULTILINE)
        if m_th:
            theory_str = m_th.group(1).strip()
    if theory_str:
        subtitle_pairs.append(("Theoretical Lens", clean_academic_text_and_citations(theory_str, bib_map)))

    blocks, refs = _build_proposal_blocks(
        project_dir=project_dir,
        proposal_md=proposal_md,
        research_design=rd_dict,
        bib_map=bib_map,
    )

    docx_path = project_dir / "proposal.docx"
    _write_blocks_to_docx(
        output_path=docx_path,
        title=clean_title,
        subtitle_pairs=subtitle_pairs,
        abstract_text=None,
        keywords_line=None,
        blocks=blocks,
        references=refs,
    )

    pdf_path = project_dir / "proposal.pdf"
    if overwrite_pdf or not pdf_path.exists():
        _write_blocks_to_pdf(
            output_path=pdf_path,
            title=clean_title,
            subtitle_pairs=subtitle_pairs,
            abstract_text=None,
            keywords_line=None,
            blocks=blocks,
            references=refs,
        )

    return docx_path, pdf_path


def export_manuscript_docx_and_pdf(
    project_dir: Path,
    *,
    manuscript: Optional[IMRaDManuscriptOutput] = None,
    target_journal: str = "Peer-Reviewed International Academic Journal",
    research_design: Optional[dict[str, Any]] = None,
    overwrite_pdf: bool = True,
) -> tuple[Path, Path]:
    """Export `manuscript.docx` (Word / Google Docs) and `manuscript.pdf` for Phase 4 IMRaD."""
    if manuscript is None:
        ms_json = project_dir / "manuscript_imrad.json"
        if not ms_json.exists():
            raise FileNotFoundError(f"Missing manuscript_imrad.json in {project_dir}")
        manuscript = IMRaDManuscriptOutput.model_validate_json(
            ms_json.read_text(encoding="utf-8")
        )

    if research_design is None:
        rd_path = project_dir / "research_design.json"
        research_design = json.loads(rd_path.read_text(encoding="utf-8")) if rd_path.exists() else {}

    bib_map = parse_bibtex_file(project_dir / "references.bib")
    cited_keys: list[str] = []

    blocks: list[DocBlock] = []
    blocks.append(DocBlock(kind="h2", text="1. Introduction"))
    blocks.extend(_parse_markdown_to_blocks(manuscript.introduction_md, bib_map, cited_keys))

    blocks.append(DocBlock(kind="h2", text="2. Data and Methodology"))
    blocks.extend(_parse_markdown_to_blocks(manuscript.methods_md, bib_map, cited_keys))

    flow_png = project_dir / "figures" / "research_flowchart.png"
    if flow_png.exists():
        blocks.append(
            DocBlock(
                kind="figure",
                image_path=flow_png,
                caption="Figure 1: Multi-Stage Study Design, Empirical Identification, and Validation Architecture.",
            )
        )

    blocks.append(DocBlock(kind="h2", text="3. Results"))
    blocks.extend(_parse_markdown_to_blocks(manuscript.results_md, bib_map, cited_keys))

    res_png = project_dir / "figures" / "manuscript_results_summary.png"
    if res_png.exists():
        blocks.append(
            DocBlock(
                kind="figure",
                image_path=res_png,
                caption="Figure 2: Summary of IMRaD Empirical Findings, Effect Estimates, and Robustness Checks.",
            )
        )

    if manuscript.results_findings:
        f_rows = [["ID", "Linked RQ/RO", "Hypothesis / Focus", "Primary Result", "Validation & Robustness"]]
        for f in manuscript.results_findings:
            f_rows.append(
                [
                    f.finding_id,
                    clean_academic_text_and_citations(f.linked_rq_ro, bib_map, cited_keys),
                    clean_academic_text_and_citations(f.hypothesis_or_focus, bib_map, cited_keys),
                    clean_academic_text_and_citations(f.primary_result, bib_map, cited_keys),
                    clean_academic_text_and_citations(f.validation_and_robustness, bib_map, cited_keys),
                ]
            )
        blocks.append(DocBlock(kind="table", rows=f_rows))

    blocks.append(DocBlock(kind="h2", text="4. Discussion"))
    blocks.extend(_parse_markdown_to_blocks(manuscript.discussion_md, bib_map, cited_keys))

    blocks.append(DocBlock(kind="h2", text="5. Conclusion"))
    blocks.extend(_parse_markdown_to_blocks(manuscript.conclusion_md, bib_map, cited_keys))

    blocks.append(DocBlock(kind="h2", text="Declarations and Funding Acknowledgment"))
    blocks.extend(_parse_markdown_to_blocks(manuscript.declarations_md, bib_map, cited_keys))

    abs_clean = clean_academic_text_and_citations(manuscript.abstract, bib_map, cited_keys)
    kw_clean = "; ".join(k.replace("`", "") for k in manuscript.keywords)
    clean_title = clean_academic_text_and_citations(manuscript.manuscript_title, bib_map)

    unique_ms_keys = list(dict.fromkeys(cited_keys))
    ref_entries = [bib_map[k] for k in unique_ms_keys if k in bib_map]
    ref_entries.sort(key=lambda e: (e.inline_label().lower(), e.year))

    subtitle_pairs = [
        ("Target Journal", target_journal.replace("`", "")),
        ("Running Head", manuscript.running_head.replace("`", "")),
    ]

    docx_path = project_dir / "manuscript.docx"
    _write_blocks_to_docx(
        output_path=docx_path,
        title=clean_title,
        subtitle_pairs=subtitle_pairs,
        abstract_text=abs_clean,
        keywords_line=kw_clean,
        blocks=blocks,
        references=ref_entries,
    )

    pdf_path = project_dir / "manuscript.pdf"
    if overwrite_pdf or not pdf_path.exists():
        _write_blocks_to_pdf(
            output_path=pdf_path,
            title=clean_title,
            subtitle_pairs=subtitle_pairs,
            abstract_text=abs_clean,
            keywords_line=kw_clean,
            blocks=blocks,
            references=ref_entries,
        )

    return docx_path, pdf_path
