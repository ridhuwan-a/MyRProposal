"""Deterministic 300-DPI academic PNG figure renderer using Matplotlib (Agg backend)."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any, Iterable, Optional

import matplotlib

# Non-interactive Agg backend so figures never open GUI windows during CLI or pytest runs
matplotlib.use("Agg")

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from src.state import (  # noqa: E402
    ConceptualFramework,
    ConstructOrDimension,
    FlowchartStage,
    GanttTask,
    MilestoneItem,
    ResultFinding,
)

# Colorblind-safe muted academic palette (Okabe-Ito / Elsevier-inspired slate & earth tones)
ACADEMIC_PHASE_PALETTE = [
    "#1F4E79",  # Deep Navy
    "#2E75B6",  # Slate Blue
    "#2B7A68",  # Muted Teal
    "#B86B24",  # Warm Ochre
    "#6C4F77",  # Muted Plum
    "#4A607A",  # Steel Slate
]

_BASE_RCPARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}


def strip_citations_for_figure(text: str) -> str:
    r"""Remove LaTeX `\cite{...}` commands and bracketed `[bibtex_key]` tokens from figure labels."""
    if not text:
        return ""
    cleaned = re.sub(r"\\cite[a-zA-Z*]*\{[^}]*\}", "", text)
    cleaned = re.sub(r"\[\s*@[^\]]+\]", "", cleaned)
    cleaned = re.sub(
        r"\[\s*@?[A-Za-z][A-Za-z0-9_:-]*(?:19|20)\d{2}[A-Za-z0-9_:-]*"
        r"(?:\s*[,;]\s*@?[A-Za-z][A-Za-z0-9_:-]*(?:19|20)\d{2}[A-Za-z0-9_:-]*)*\s*\]",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r"\[\s*[a-z][a-z0-9_:-]{2,}(?:\s*[,;]\s*[a-z][a-z0-9_:-]{2,})*\s*\]",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


_strip_latex_cites_for_figure = strip_citations_for_figure


def _strip_definition_brackets(text: str) -> str:
    """Strip any remaining `[bibtex_key]` citation brackets inside operational definitions."""
    cleaned = strip_citations_for_figure(text)
    if not cleaned:
        return ""
    cleaned = re.sub(r"\[\s*[A-Za-z_][A-Za-z0-9_:-]*(?:\s*[,;]\s*[A-Za-z_][A-Za-z0-9_:-]*)*\s*\]", "", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _wrap_full_lines(text: str, width: int) -> list[str]:
    """Wrap text on whole-word boundaries without mid-word splitting or truncation."""
    clean = strip_citations_for_figure(text)
    if not clean:
        return ["—"]
    lines = textwrap.wrap(
        clean, width=max(10, width), break_long_words=False, break_on_hyphens=False
    )
    return lines or [clean]


def _wrap_full_text(text: str, width: int) -> str:
    """Wrap text across full whole-word lines with zero `...` truncation."""
    return "\n".join(_wrap_full_lines(text, width))


def _wrap_block(text: str, width: int, max_lines: Optional[int] = None) -> str:
    """Wrap text cleanly on word boundaries; never truncates unless `max_lines` is explicitly set."""
    clean = strip_citations_for_figure(text)
    if not clean:
        return "—"
    wrapped_lines = textwrap.wrap(
        clean, width=max(10, width), break_long_words=False, break_on_hyphens=False
    )
    if max_lines is not None and len(wrapped_lines) > max_lines:
        kept = wrapped_lines[:max_lines]
        last = kept[-1].rstrip(".,;: ")
        if len(last) > width - 3 and " " in last:
            last = last.rsplit(" ", 1)[0].rstrip(".,;: ")
        kept[-1] = f"{last}..."
        wrapped_lines = kept
    return "\n".join(wrapped_lines)


def parse_total_months(
    duration_str: Optional[str],
    tasks: Optional[Iterable[Any]] = None,
    milestones: Optional[Iterable[Any]] = None,
) -> int:
    """Resolve total project months (defaulting to 24) and expand to fit all tasks/milestones."""
    base_months = 24
    if duration_str:
        month_matches = [
            int(m)
            for m in re.findall(r"(\d+)\s*month", duration_str, flags=re.IGNORECASE)
        ]
        if month_matches:
            # Prefer 24 if '24 or 36 months' unless tasks go beyond 24; else take first/explicit value
            base_months = month_matches[0]
        else:
            year_matches = [
                int(y)
                for y in re.findall(r"(\d+)\s*year", duration_str, flags=re.IGNORECASE)
            ]
            if year_matches:
                base_months = year_matches[0] * 12

    max_observed = base_months
    if tasks:
        for t in tasks:
            end_m = (
                t.get("end_month", 1)
                if isinstance(t, dict)
                else getattr(t, "end_month", 1)
            )
            max_observed = max(max_observed, int(end_m))
    if milestones:
        for ms in milestones:
            tm = (
                ms.get("target_month", 1)
                if isinstance(ms, dict)
                else getattr(ms, "target_month", 1)
            )
            max_observed = max(max_observed, int(tm))

    return max(12, max_observed)


def prepare_gantt_render_spec(
    gantt_tasks: Iterable[GanttTask | dict[str, Any]],
    total_months: int,
) -> dict[str, Any]:
    """Pre-compute full non-truncated Gantt task labels, legend labels, and dynamic figure height."""
    parsed_tasks = [
        t if isinstance(t, GanttTask) else GanttTask.model_validate(t)
        for t in gantt_tasks
    ]
    if not parsed_tasks:
        parsed_tasks = [
            GanttTask(
                task_id="T1",
                phase_name="Phase 1: Foundation",
                task_name="Data Collection & Framework Setup",
                start_month=1,
                end_month=max(6, total_months // 3),
                linked_ro="RO1",
            ),
            GanttTask(
                task_id="T2",
                phase_name="Phase 2: Analysis & Validation",
                task_name="Core Modeling, Estimation & Dissemination",
                start_month=max(2, total_months // 3),
                end_month=total_months,
                linked_ro="RO2-RO3",
            ),
        ]

    horizon = max(total_months, max(t.end_month for t in parsed_tasks))
    phases_in_order: list[str] = []
    for t in parsed_tasks:
        if t.phase_name not in phases_in_order:
            phases_in_order.append(t.phase_name)
    phase_colors = {
        phase: ACADEMIC_PHASE_PALETTE[idx % len(ACADEMIC_PHASE_PALETTE)]
        for idx, phase in enumerate(phases_in_order)
    }

    y_labels: list[str] = []
    for task in parsed_tasks:
        raw_label = f"[{task.task_id}] {task.task_name} ({task.linked_ro})"
        y_labels.append(_wrap_full_text(raw_label, width=40))

    legend_labels = [_wrap_full_text(p, width=42) for p in phases_in_order]
    total_y_lines = sum(lbl.count("\n") + 1 for lbl in y_labels)
    max_legend_lines = max((lbl.count("\n") + 1 for lbl in legend_labels), default=1)
    max_legend_chars = max((len(strip_citations_for_figure(p)) for p in phases_in_order), default=0)
    legend_ncol = min(
        2 if max_legend_chars > 42 else 3,
        max(1, len(phases_in_order)),
    )
    legend_rows = (len(phases_in_order) + legend_ncol - 1) // legend_ncol
    fig_height = max(
        4.8,
        2.1 + 0.42 * len(parsed_tasks) + 0.19 * total_y_lines + 0.25 * legend_rows * max_legend_lines,
    )

    return {
        "parsed_tasks": parsed_tasks,
        "horizon": horizon,
        "phases_in_order": phases_in_order,
        "phase_colors": phase_colors,
        "y_labels": y_labels,
        "legend_labels": legend_labels,
        "legend_ncol": legend_ncol,
        "legend_rows": legend_rows,
        "fig_height": fig_height,
    }


def generate_gantt_png(
    gantt_tasks: Iterable[GanttTask | dict[str, Any]],
    total_months: int,
    output_path: str | Path,
) -> Path:
    """Render a 300-DPI phased horizontal Gantt chart to `figures/gantt_chart.png` with zero truncation."""
    spec = prepare_gantt_render_spec(gantt_tasks, total_months)
    parsed_tasks: list[GanttTask] = spec["parsed_tasks"]
    horizon: int = spec["horizon"]
    phases_in_order: list[str] = spec["phases_in_order"]
    phase_colors: dict[str, str] = spec["phase_colors"]
    y_labels: list[str] = spec["y_labels"]
    legend_labels: list[str] = spec["legend_labels"]
    legend_ncol: int = spec["legend_ncol"]
    legend_rows: int = spec["legend_rows"]
    fig_height: float = spec["fig_height"]
    n_tasks = len(parsed_tasks)

    with plt.rc_context(_BASE_RCPARAMS):
        fig, ax = plt.subplots(figsize=(13.4, fig_height), dpi=300)
        try:
            y_positions = list(range(n_tasks))

            for idx, task in enumerate(parsed_tasks):
                start = max(1, min(task.start_month, horizon))
                end = max(start, min(task.end_month, horizon))
                duration = end - start + 1
                left_edge = start - 1
                color = phase_colors[task.phase_name]

                ax.barh(
                    idx,
                    width=duration,
                    left=left_edge,
                    height=0.56,
                    color=color,
                    edgecolor="#0F172A",
                    linewidth=0.75,
                    alpha=0.92,
                    zorder=3,
                )

                dur_text = f"M{start}–M{end} ({duration}m)"
                if duration >= max(3, horizon * 0.14):
                    ax.text(
                        left_edge + duration / 2.0,
                        idx,
                        dur_text,
                        va="center",
                        ha="center",
                        fontsize=8.5,
                        fontweight="bold",
                        color="white",
                        zorder=4,
                    )
                else:
                    text_x = (
                        left_edge + duration + 0.25
                        if (left_edge + duration) <= horizon - 3
                        else max(0.15, left_edge - 0.25)
                    )
                    ha_align = (
                        "left" if (left_edge + duration) <= horizon - 3 else "right"
                    )
                    ax.text(
                        text_x,
                        idx,
                        dur_text,
                        va="center",
                        ha=ha_align,
                        fontsize=8.2,
                        fontweight="bold",
                        color="#1E293B",
                        zorder=4,
                    )

            ax.set_yticks(y_positions)
            ax.set_yticklabels(y_labels, fontsize=9.0, color="#0F172A")
            ax.invert_yaxis()

            step = 1 if horizon <= 24 else 2
            tick_indices = list(range(0, horizon, step))
            ax.set_xticks([m + 0.5 for m in tick_indices])
            ax.set_xticklabels(
                [f"M{m + 1}" for m in tick_indices], fontsize=8.5, color="#334155"
            )
            ax.set_xlim(0, horizon + 0.4)
            ax.set_xlabel(
                f"Project Timeline (Months 1 to {horizon})",
                fontsize=10.2,
                fontweight="bold",
                color="#0F172A",
                labelpad=8,
            )

            # Subtle vertical month gridlines
            for m in range(0, horizon + 1):
                ax.axvline(
                    m,
                    color="#CBD5E1",
                    linestyle="--" if m % 3 != 0 else "-",
                    linewidth=0.55 if m % 3 != 0 else 0.85,
                    alpha=0.65,
                    zorder=1,
                )

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            legend_handles = [
                mpatches.Patch(
                    facecolor=phase_colors[p],
                    edgecolor="#0F172A",
                    linewidth=0.6,
                    label=lbl,
                )
                for p, lbl in zip(phases_in_order, legend_labels)
            ]
            ax.legend(
                handles=legend_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=legend_ncol,
                frameon=True,
                facecolor="#F8FAFC",
                edgecolor="#CBD5E1",
                fontsize=8.6,
            )

            fig.suptitle(
                "Project Implementation Schedule & Work-Package Gantt Chart",
                fontsize=12.5,
                fontweight="bold",
                color="#0F172A",
                y=1.02 + 0.035 * max(1, legend_rows),
            )

            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        finally:
            plt.close(fig)

    return out


def generate_milestones_png(
    milestones: Iterable[MilestoneItem | dict[str, Any]],
    total_months: int,
    output_path: str | Path,
) -> Path:
    """Render a 300-DPI non-overlapping horizontal milestone roadmap to `figures/milestones_roadmap.png`."""
    parsed_ms = sorted(
        (
            m if isinstance(m, MilestoneItem) else MilestoneItem.model_validate(m)
            for m in milestones
        ),
        key=lambda item: (item.target_month, item.milestone_id),
    )
    if not parsed_ms:
        parsed_ms = [
            MilestoneItem(
                milestone_id="M1",
                title="Framework & Dataset Ready",
                target_month=max(6, total_months // 2),
                deliverable="Validated dataset & protocol",
                kpi_metric="Working Paper #1",
            ),
            MilestoneItem(
                milestone_id="M2",
                title="Final Validation & Submission",
                target_month=total_months,
                deliverable="Final technical report",
                kpi_metric="Indexed Publication",
            ),
        ]

    horizon = max(total_months, max(m.target_month for m in parsed_ms))
    n_ms = len(parsed_ms)
    wrap_w = 30 if n_ms >= 5 else 36

    # Pre-wrap milestone card text on whole words without mid-word truncation
    prepared_cards: list[tuple[str, int]] = []
    for ms in parsed_ms:
        hdr_lines = _wrap_full_lines(
            f"{ms.milestone_id}: {ms.title} (Month {ms.target_month})", width=wrap_w
        )
        deliv_lines = _wrap_full_lines(f"Deliverable: {ms.deliverable}", width=wrap_w)
        kpi_lines = _wrap_full_lines(f"KPI: {ms.kpi_metric}", width=wrap_w)
        card_lines = hdr_lines + ["—"] + deliv_lines + kpi_lines
        prepared_cards.append(("\n".join(card_lines), len(card_lines)))

    max_card_lines = max((cnt for _, cnt in prepared_cards), default=6)
    extra_card_pad = max(0.0, (max_card_lines - 6) * 0.16)

    fig_width = max(14.2, 2.65 * n_ms)
    use_two_tiers_per_side = n_ms > 6
    fig_height = (7.6 if use_two_tiers_per_side else 6.5) + extra_card_pad * 1.4

    with plt.rc_context(_BASE_RCPARAMS):
        fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=300)
        try:

            spine_left, spine_right = 0.8, float(horizon) + 0.6
            # Horizontal spine
            ax.plot(
                [spine_left, spine_right],
                [0.0, 0.0],
                color="#1E293B",
                linewidth=2.6,
                zorder=2,
            )
            # End arrow tip on timeline spine
            ax.annotate(
                "",
                xy=(spine_right + 0.45, 0.0),
                xytext=(spine_right - 0.1, 0.0),
                arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.35", color="#1E293B", lw=2.2),
                zorder=2,
            )

            # Determine upper/lower placement of milestones first so tick labels never collide with badges
            upper_ms_months = [
                float(min(max(1, ms.target_month), horizon))
                for i, ms in enumerate(parsed_ms)
                if i % 2 == 0
            ]
            lower_ms_months = [
                float(min(max(1, ms.target_month), horizon))
                for i, ms in enumerate(parsed_ms)
                if i % 2 == 1
            ]

            # Subtle quarter ticks along the timeline spine (offset away from milestone badges)
            q_step = 3 if horizon <= 36 else 6
            for m_tick in range(q_step, horizon + 1, q_step):
                ax.plot(
                    [m_tick, m_tick],
                    [-0.08, 0.08],
                    color="#64748B",
                    linewidth=1.0,
                    zorder=2,
                )
                near_lower = any(abs(mx - m_tick) < 1.15 for mx in lower_ms_months)
                near_upper = any(abs(mx - m_tick) < 1.15 for mx in upper_ms_months)
                if near_lower and not near_upper:
                    tick_y, tick_va = 0.13, "bottom"
                elif not near_lower:
                    tick_y, tick_va = -0.13, "top"
                else:
                    # Both upper and lower milestones already mark this exact month on the spine
                    continue
                ax.text(
                    m_tick,
                    tick_y,
                    f"M{m_tick}",
                    ha="center",
                    va=tick_va,
                    fontsize=7.6,
                    color="#64748B",
                    zorder=2,
                )

            # Evenly spaced horizontal card centers across [1.6, horizon - 0.3] to guarantee ZERO overlap
            if n_ms == 1:
                card_xs = [horizon / 2.0]
            else:
                left_slot = 1.6
                right_slot = max(left_slot + 1.0, float(horizon) - 0.3)
                slot_span = (right_slot - left_slot) / (n_ms - 1)
                card_xs = [left_slot + i * slot_span for i in range(n_ms)]

            base_tier_1 = 1.62 + extra_card_pad * 0.55
            base_tier_2 = 2.88 + extra_card_pad * 1.15
            upper_levels = [base_tier_1, base_tier_2] if use_two_tiers_per_side else [base_tier_1]
            lower_levels = [-base_tier_1, -base_tier_2] if use_two_tiers_per_side else [-base_tier_1]

            for idx, (ms, card_x, (card_body, line_cnt)) in enumerate(
                zip(parsed_ms, card_xs, prepared_cards)
            ):
                color = ACADEMIC_PHASE_PALETTE[idx % len(ACADEMIC_PHASE_PALETTE)]
                is_upper = idx % 2 == 0
                tier_idx = (idx // 2) % len(upper_levels)
                card_y = upper_levels[tier_idx] if is_upper else lower_levels[tier_idx]

                marker_x = float(min(max(1, ms.target_month), horizon))

                # Diamond milestone marker on spine
                ax.scatter(
                    [marker_x],
                    [0.0],
                    s=115,
                    marker="D",
                    facecolor=color,
                    edgecolor="white",
                    linewidth=1.5,
                    zorder=5,
                )

                # Leader line from exact target_month on spine to the evenly-spaced callout card
                card_half_h = 0.24 + 0.08 * line_cnt
                y_anchor_edge = card_y - card_half_h if is_upper else card_y + card_half_h
                ax.plot(
                    [marker_x, card_x],
                    [0.09 if is_upper else -0.09, y_anchor_edge],
                    color=color,
                    linestyle="-",
                    linewidth=1.35,
                    alpha=0.88,
                    zorder=3,
                )

                # Offset milestone badge cleanly above/below the spine & quarter ticks so they NEVER collide
                pill_frac = 0.34
                pill_x = marker_x + pill_frac * (card_x - marker_x)
                pill_y = 0.52 if is_upper else -0.52
                ax.text(
                    pill_x,
                    pill_y,
                    f"{ms.milestone_id} (M{ms.target_month})",
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    fontweight="bold",
                    color=color,
                    bbox=dict(
                        boxstyle="round,pad=0.20",
                        facecolor="white",
                        edgecolor=color,
                        lw=0.9,
                    ),
                    zorder=6,
                )

                ax.text(
                    card_x,
                    card_y,
                    card_body,
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    color="#0F172A",
                    linespacing=1.26,
                    bbox=dict(
                        boxstyle="round,pad=0.46,rounding_size=0.18",
                        facecolor="#F8FAFC",
                        edgecolor=color,
                        linewidth=1.5,
                    ),
                    zorder=6,
                )

            y_bound = (3.85 if use_two_tiers_per_side else 2.75) + extra_card_pad * 1.15
            ax.set_xlim(-0.5, float(horizon) + 1.9)
            ax.set_ylim(-y_bound, y_bound)
            ax.axis("off")

            ax.set_title(
                f"Project Milestones, Deliverables & KPI Roadmap (Months 1–{horizon})",
                fontsize=12.8,
                fontweight="bold",
                color="#0F172A",
                pad=14,
            )

            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        finally:
            plt.close(fig)

    return out


def prepare_flowchart_render_spec(
    detailed_flowchart_stages: Iterable[FlowchartStage | dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pre-wrap every flowchart column on whole words with zero truncation & compute dynamic row heights."""
    stages = sorted(
        (
            s if isinstance(s, FlowchartStage) else FlowchartStage.model_validate(s)
            for s in detailed_flowchart_stages
        ),
        key=lambda item: item.stage_number,
    )
    if not stages:
        stages = [
            FlowchartStage(
                stage_number=1,
                phase_title="Empirical Design & Data Assembly",
                linked_rqs_ros="RQ1 / RO1",
                inputs_and_data="Archival & primary sample dataset",
                methods_and_models="Econometric & statistical baseline modeling",
                validation_or_robustness="Sample diagnostics & IRB ethics compliance",
                key_outputs="Cleaned dataset & Working Paper #1",
            ),
            FlowchartStage(
                stage_number=2,
                phase_title="Core Estimation & Policy Validation",
                linked_rqs_ros="RQ2–RQ3 / RO2–RO3",
                inputs_and_data="Validated panel & experimental cohort",
                methods_and_models="Causal identification & simulation architecture",
                validation_or_robustness="Instrumental variables & out-of-sample checks",
                key_outputs="Q1 Journal Manuscripts & Policy Toolkit",
            ),
        ]

    prepared_rows: list[dict[str, Any]] = []
    for st in stages:
        col1 = (
            f"STAGE {st.stage_number}  [{strip_citations_for_figure(st.linked_rqs_ros)}]\n"
            + _wrap_full_text(st.phase_title, width=22)
        )
        col2 = _wrap_full_text(st.inputs_and_data, width=31)
        col3 = _wrap_full_text(st.methods_and_models, width=33)
        col4 = (
            "Validation: "
            + _wrap_full_text(st.validation_or_robustness, width=29)
            + "\nOutput: "
            + _wrap_full_text(st.key_outputs, width=31)
        )

        max_lines = max(
            col1.count("\n") + 1,
            col2.count("\n") + 1,
            col3.count("\n") + 1,
            col4.count("\n") + 1,
        )
        row_h = max(1.32, 0.46 + 0.215 * max_lines)
        prepared_rows.append(
            {
                "stage_num": st.stage_number,
                "cols": (col1, col2, col3, col4),
                "height": row_h,
                "max_lines": max_lines,
            }
        )
    return prepared_rows


def generate_flowchart_png(
    detailed_flowchart_stages: Iterable[FlowchartStage | dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Render a 300-DPI multi-column architectural research methodology flowchart with zero truncation."""
    prepared_rows = prepare_flowchart_render_spec(detailed_flowchart_stages)

    fig_w = 15.2
    row_gap = 0.52
    header_band_h = 0.56
    top_title_h = 0.65
    bottom_pad = 0.28

    total_rows_h = sum(r["height"] for r in prepared_rows) + row_gap * max(
        0, len(prepared_rows) - 1
    )
    fig_h = bottom_pad + total_rows_h + 0.30 + header_band_h + top_title_h

    # Horizontal column geometry (x, width) across [0.25 .. 14.95]
    col_specs = [
        (0.25, 2.75, "PHASE & RQ / RO", "#1F4E79", "#1F4E79", "white"),
        (3.38, 3.45, "DATA, SAMPLE & INPUTS", "#2E75B6", "#EFF6FF", "#0F172A"),
        (7.21, 3.65, "ANALYTICAL METHODS & MODELS", "#2B7A68", "#ECFDF5", "#0F172A"),
        (
            11.24,
            3.70,
            "VALIDATION, ROBUSTNESS & OUTPUTS",
            "#B86B24",
            "#FFFBEB",
            "#0F172A",
        ),
    ]

    with plt.rc_context(_BASE_RCPARAMS):
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
        try:
            ax.set_xlim(0, fig_w)
            ax.set_ylim(0, fig_h)
            ax.axis("off")

            # Main figure title
            ax.text(
                fig_w / 2.0,
                fig_h - 0.30,
                "Multi-Stage Research Methodology, Analytical Models & Validation Architecture",
                ha="center",
                va="center",
                fontsize=13.2,
                fontweight="bold",
                color="#0F172A",
            )

            # Column header banners
            header_y = fig_h - top_title_h - header_band_h
            for x0, w, hdr_title, border_col, _, _ in col_specs:
                hdr_patch = FancyBboxPatch(
                    (x0, header_y),
                    w,
                    header_band_h - 0.08,
                    boxstyle="round,pad=0.03,rounding_size=0.07",
                    facecolor=border_col,
                    edgecolor=border_col,
                    linewidth=1.0,
                    zorder=3,
                )
                ax.add_patch(hdr_patch)
                ax.text(
                    x0 + w / 2.0,
                    header_y + (header_band_h - 0.08) / 2.0,
                    hdr_title,
                    ha="center",
                    va="center",
                    fontsize=8.7,
                    fontweight="bold",
                    color="white",
                    zorder=4,
                )

            # Draw stage rows top-to-bottom
            cursor_top = header_y - 0.24
            stage_badge_centers: list[tuple[float, float, float]] = []

            for row_idx, row in enumerate(prepared_rows):
                rh = row["height"]
                y0 = cursor_top - rh
                yc = y0 + rh / 2.0
                cols_text = row["cols"]

                for col_idx, ((x0, w, _, border_col, fill_col, txt_col), cell_txt) in enumerate(
                    zip(col_specs, cols_text)
                ):
                    # Alternate badge shade slightly by stage while keeping muted academic palette
                    if col_idx == 0:
                        badge_col = ACADEMIC_PHASE_PALETTE[
                            row_idx % len(ACADEMIC_PHASE_PALETTE)
                        ]
                        f_col, e_col = badge_col, badge_col
                        font_w = "bold"
                    else:
                        f_col, e_col = fill_col, border_col
                        font_w = "normal"

                    box = FancyBboxPatch(
                        (x0, y0),
                        w,
                        rh,
                        boxstyle="round,pad=0.04,rounding_size=0.09",
                        facecolor=f_col,
                        edgecolor=e_col,
                        linewidth=1.35,
                        zorder=3,
                    )
                    ax.add_patch(box)

                    ax.text(
                        x0 + w / 2.0 if col_idx == 0 else x0 + 0.14,
                        yc,
                        cell_txt,
                        ha="center" if col_idx == 0 else "left",
                        va="center",
                        fontsize=8.6 if col_idx == 0 else 8.3,
                        fontweight=font_w,
                        color=txt_col,
                        linespacing=1.26,
                        zorder=4,
                    )

                    # Horizontal directional arrow to the next column inside the same stage
                    if col_idx < len(col_specs) - 1:
                        next_x0 = col_specs[col_idx + 1][0]
                        arrow = FancyArrowPatch(
                            (x0 + w + 0.05, yc),
                            (next_x0 - 0.05, yc),
                            arrowstyle="-|>,head_length=5.5,head_width=3.5",
                            color="#334155",
                            linewidth=1.35,
                            zorder=5,
                        )
                        ax.add_patch(arrow)

                badge_x_mid = col_specs[0][0] + col_specs[0][1] / 2.0
                stage_badge_centers.append((badge_x_mid, y0, y0 + rh))
                cursor_top = y0 - row_gap

            # Sequential vertical arrows connecting Stage i -> Stage i+1 along both left badge spine & output feedback
            for idx in range(len(stage_badge_centers) - 1):
                bx, prev_bottom, _ = stage_badge_centers[idx]
                _, _, next_top = stage_badge_centers[idx + 1]
                v_arrow = FancyArrowPatch(
                    (bx, prev_bottom - 0.05),
                    (bx, next_top + 0.05),
                    arrowstyle="-|>,head_length=6.5,head_width=4.2",
                    color="#1F4E79",
                    linewidth=1.8,
                    zorder=5,
                )
                ax.add_patch(v_arrow)

                # Subtle feed-forward arrow from Stage i Output/Validation down into Stage i+1 Data/Methods
                mid_x = col_specs[2][0] + col_specs[2][1] / 2.0
                f_arrow = FancyArrowPatch(
                    (mid_x, prev_bottom - 0.05),
                    (mid_x, next_top + 0.05),
                    arrowstyle="-|>,head_length=5.5,head_width=3.5",
                    color="#64748B",
                    linestyle="--",
                    linewidth=1.2,
                    zorder=4,
                )
                ax.add_patch(f_arrow)

            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        finally:
            plt.close(fig)

    return out


EXPLORATORY_PILOT_ARROW_LABEL = "Exploratory Conceptual Linkages / Propositions"


def is_exploratory_pilot_study(
    methodology: Any = None,
    conceptual_framework: Any = None,
    alignment_matrix: Any = None,
) -> bool:
    """Detect whether the quantitative strand is an exploratory pilot / scale-validation study (`N <= 100`, EFA/Delphi)."""
    text_chunks: list[str] = []

    if methodology is not None:
        if isinstance(methodology, dict):
            text_chunks.extend(str(v or "") for v in methodology.values())
        elif isinstance(methodology, str):
            text_chunks.append(methodology)
        else:
            for attr in (
                "overview_and_paradigm",
                "sampling_and_data_collection",
                "instruments_variables_or_architecture",
                "analytical_techniques",
            ):
                text_chunks.append(str(getattr(methodology, attr, "") or ""))

    if alignment_matrix:
        for row in alignment_matrix:
            if isinstance(row, dict):
                text_chunks.append(str(row.get("data_source_or_sample") or ""))
                text_chunks.append(str(row.get("method_and_analysis") or ""))
            else:
                text_chunks.append(str(getattr(row, "data_source_or_sample", "") or ""))
                text_chunks.append(str(getattr(row, "method_and_analysis", "") or ""))

    if conceptual_framework is not None:
        if isinstance(conceptual_framework, dict):
            text_chunks.append(str(conceptual_framework.get("theory_justification") or ""))
            for h in conceptual_framework.get("propositions_or_hypotheses") or []:
                text_chunks.append(str(h))
            for c in conceptual_framework.get("core_constructs_or_variables") or []:
                if isinstance(c, dict):
                    text_chunks.append(str(c.get("operational_definition_or_indicator") or ""))
        else:
            text_chunks.append(str(getattr(conceptual_framework, "theory_justification", "") or ""))
            for h in getattr(conceptual_framework, "propositions_or_hypotheses", []) or []:
                text_chunks.append(str(h))
            for c in getattr(conceptual_framework, "core_constructs_or_variables", []) or []:
                text_chunks.append(str(getattr(c, "operational_definition_or_indicator", "") or ""))

    combined = " ".join(text_chunks)
    if not combined.strip():
        return False

    exploratory_markers = re.compile(
        r"\b(?:exploratory\s+factor\s+analysis|\bEFA\b|delphi|scale[- ]validation|"
        r"pilot\s+(?:study|survey|validation|testing|trial|sample)|"
        r"instrument\s+(?:validation|development|pilot)|\bI-CVI\b|feasibility\s+pilot)\b",
        re.IGNORECASE,
    )
    if not exploratory_markers.search(combined):
        return False

    sample_sizes: list[int] = []
    for raw_num in re.findall(r"\b[Nn]\s*=\s*(\d[\d,]*)", combined):
        try:
            sample_sizes.append(int(raw_num.replace(",", "")))
        except ValueError:
            pass
    for raw_num in re.findall(r"\bsample\s+(?:size\s+)?of\s+(\d[\d,]*)", combined, flags=re.IGNORECASE):
        try:
            sample_sizes.append(int(raw_num.replace(",", "")))
        except ValueError:
            pass

    if sample_sizes:
        return max(sample_sizes) <= 100

    confirmatory_markers = re.compile(
        r"\b(?:2SLS|difference[- ]in[- ]differences|staggered\s+DiD|panel\s+econometric|"
        r"covariance[- ]based\s+SEM|\bCB-SEM\b|full\s+hypothesis[- ]testing\s+survey)\b",
        re.IGNORECASE,
    )
    return not bool(confirmatory_markers.search(combined))


def generate_all_project_figures(
    *,
    gantt_tasks: Iterable[GanttTask | dict[str, Any]],
    milestones: Iterable[MilestoneItem | dict[str, Any]],
    detailed_flowchart_stages: Iterable[FlowchartStage | dict[str, Any]],
    project_duration: Optional[str],
    project_dir: str | Path,
    conceptual_framework: ConceptualFramework | dict[str, Any] | None = None,
    paradigm: Optional[str] = None,
    methodology: Any = None,
    alignment_matrix: Any = None,
    exploratory_pilot: Optional[bool] = None,
) -> dict[str, Path]:
    """Generate all 4 publication-grade 300-DPI PNG figures inside `<project_dir>/figures/`."""
    tasks_list = list(gantt_tasks)
    ms_list = list(milestones)
    stages_list = list(detailed_flowchart_stages)

    total_months = parse_total_months(project_duration, tasks_list, ms_list)
    figures_dir = Path(project_dir) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    conceptual_path = generate_conceptual_framework_png(
        conceptual_framework,
        paradigm,
        figures_dir / "conceptual_framework.png",
        methodology=methodology,
        alignment_matrix=alignment_matrix,
        exploratory_pilot=exploratory_pilot,
    )
    flowchart_path = generate_flowchart_png(
        stages_list, figures_dir / "research_flowchart.png"
    )
    gantt_path = generate_gantt_png(
        tasks_list, total_months, figures_dir / "gantt_chart.png"
    )
    milestones_path = generate_milestones_png(
        ms_list, total_months, figures_dir / "milestones_roadmap.png"
    )

    return {
        "conceptual_framework_png_path": conceptual_path,
        "flowchart_png_path": flowchart_path,
        "gantt_png_path": gantt_path,
        "milestones_png_path": milestones_path,
    }


def prepare_conceptual_framework_render_spec(
    conceptual_framework: ConceptualFramework | dict[str, Any] | None,
    paradigm: Optional[str] = None,
    *,
    methodology: Any = None,
    alignment_matrix: Any = None,
    exploratory_pilot: Optional[bool] = None,
) -> dict[str, Any]:
    """Prepare cleaned construct box texts, column headers, & linkage labels for Figure 1."""
    if conceptual_framework is None:
        cf = ConceptualFramework(
            theory_name="Core Theoretical Framework",
            theory_justification="Guides construct relationships and empirical inquiry.",
            core_constructs_or_variables=[
                ConstructOrDimension(
                    name="Exogenous Determinants",
                    role="IV",
                    operational_definition_or_indicator="Primary explanatory factors",
                ),
                ConstructOrDimension(
                    name="Core Mediating Mechanism",
                    role="Mediator",
                    operational_definition_or_indicator="Intervening structural process",
                ),
                ConstructOrDimension(
                    name="Target Outcome Performance",
                    role="DV",
                    operational_definition_or_indicator="Primary study outcome metric",
                ),
            ],
            propositions_or_hypotheses=["H1: Explanatory factors positively influence target outcomes."],
        )
    elif isinstance(conceptual_framework, dict):
        cf = ConceptualFramework.model_validate(conceptual_framework)
    else:
        cf = conceptual_framework

    norm_paradigm = (paradigm or "positivism").strip().lower()
    is_pilot = (
        exploratory_pilot
        if exploratory_pilot is not None
        else (
            norm_paradigm != "interpretivism"
            and is_exploratory_pilot_study(
                methodology=methodology,
                conceptual_framework=cf,
                alignment_matrix=alignment_matrix,
            )
        )
    )

    constructs = list(cf.core_constructs_or_variables)
    arrow_label: Optional[str] = None

    if norm_paradigm == "interpretivism":
        left_group = [
            c for c in constructs if "lens" in c.role.lower() or "context" in c.role.lower()
        ]
        mid_group = [
            c
            for c in constructs
            if c not in left_group and "phenom" not in c.role.lower() and "outcome" not in c.role.lower()
        ]
        right_group = [
            c for c in constructs if c not in left_group and c not in mid_group
        ]
        if not left_group:
            left_group = [
                ConstructOrDimension(
                    name=cf.theory_name,
                    role="Theoretical Lens",
                    operational_definition_or_indicator=cf.theory_justification,
                )
            ]
        if not mid_group and right_group:
            mid_group = right_group[:-1] or right_group
        if not right_group:
            right_group = [
                ConstructOrDimension(
                    name="Situated Meaning-Making & Lived Practice",
                    role="Phenomenon",
                    operational_definition_or_indicator="Emergent interpretive themes & transferability",
                )
            ]
        mod_group: list[ConstructOrDimension] = []
        col_titles = (
            "GUIDING THEORETICAL LENS",
            "CORE ANALYTIC DIMENSIONS",
            "SITUATED PHENOMENON & INSIGHTS",
        )
    else:
        left_group = [
            c
            for c in constructs
            if any(k in c.role.lower() for k in ("iv", "independent", "exogenous", "input", "predictor", "antecedent"))
        ]
        mod_group = [
            c for c in constructs if "moderat" in c.role.lower()
        ]
        right_group = [
            c
            for c in constructs
            if any(k in c.role.lower() for k in ("dv", "dependent", "outcome", "endogenous", "target"))
        ]
        mid_group = [
            c
            for c in constructs
            if c not in left_group and c not in mod_group and c not in right_group
        ]
        if not left_group and constructs:
            left_group = [constructs[0]]
        if not right_group and len(constructs) >= 2:
            right_group = [constructs[-1]]
        if not mid_group and len(constructs) >= 3:
            mid_group = [c for c in constructs[1:-1] if c not in mod_group]

        if is_pilot:
            if mod_group:
                mid_group = mid_group + mod_group
                mod_group = []
            col_titles = (
                "EXPLORATORY ANTECEDENTS",
                "CONCEPTUAL DIMENSIONS",
                "TARGET OUTCOME CONSTRUCTS",
            )
            arrow_label = EXPLORATORY_PILOT_ARROW_LABEL
        else:
            col_titles = (
                "INDEPENDENT / EXOGENOUS (IVs)",
                "MEDIATING MECHANISMS",
                "DEPENDENT OUTCOMES (DVs)",
            )

    def _clean_role_badge(raw_role: str) -> str:
        clean_r = strip_citations_for_figure(raw_role)
        if is_pilot and any(k in clean_r.lower() for k in ("moderat", "mediat", "iv", "dv")):
            if "dv" in clean_r.lower() or "outcome" in clean_r.lower():
                return "Target Construct"
            if "iv" in clean_r.lower():
                return "Antecedent Construct"
            return "Exploratory Dimension"
        return clean_r

    def _prepare_column_specs(
        items: list[ConstructOrDimension],
    ) -> tuple[list[tuple[str, float]], float]:
        if not items:
            return [], 0.0
        specs: list[tuple[str, float]] = []
        gap = 0.24
        for item in items:
            clean_name = _strip_definition_brackets(item.name)
            clean_role = _clean_role_badge(item.role)
            clean_def = _strip_definition_brackets(item.operational_definition_or_indicator)
            title_lns = _wrap_full_lines(f"{clean_name}  [{clean_role}]", width=33)
            def_lns = _wrap_full_lines(clean_def, width=37)
            all_lns = title_lns + def_lns
            req_bh = max(0.92, 0.34 + 0.20 * len(all_lns))
            specs.append(("\n".join(all_lns), req_bh))
        col_req_h = sum(bh for _, bh in specs) + gap * max(0, len(specs) - 1)
        return specs, col_req_h

    left_specs, left_h = _prepare_column_specs(left_group)
    mid_specs, mid_h = _prepare_column_specs(mid_group)
    right_specs, right_h = _prepare_column_specs(right_group)

    has_moderators = bool(mod_group) and not is_pilot
    mod_lines: list[str] = []
    mod_h = 0.0
    if has_moderators:
        mod_raw = " | ".join(
            f"{_strip_definition_brackets(m.name)}: {_strip_definition_brackets(m.operational_definition_or_indicator)}"
            for m in mod_group[:2]
        )
        mod_lines = ["MODERATING CONDITION(S)"] + _wrap_full_lines(mod_raw, width=48)
        mod_h = max(0.84, 0.30 + 0.20 * len(mod_lines))

    raw_hyps = list(cf.propositions_or_hypotheses[:4])
    wrapped_hyps: list[str] = []
    total_hyp_lines = 0
    for h in raw_hyps:
        clean_h = _strip_definition_brackets(h)
        if is_pilot:
            clean_h = re.sub(r"^H(\d+)\s*:", r"P\1 (Exploratory):", clean_h)
        h_lns = _wrap_full_lines(clean_h, width=122)
        wrapped_hyps.append("• " + "\n  ".join(h_lns))
        total_hyp_lines += len(h_lns)

    raw_banner_title = (
        f"Conceptual Framework — {_strip_definition_brackets(cf.theory_name)}  "
        f"[Paradigm: {norm_paradigm.capitalize()}]"
    )
    banner_lines = _wrap_full_lines(raw_banner_title, width=80)

    return {
        "cf": cf,
        "norm_paradigm": norm_paradigm,
        "is_exploratory_pilot": is_pilot,
        "arrow_label": arrow_label,
        "col_titles": col_titles,
        "banner_lines": banner_lines,
        "banner_text": "\n".join(banner_lines),
        "left_specs": left_specs,
        "left_h": left_h,
        "mid_specs": mid_specs,
        "mid_h": mid_h,
        "right_specs": right_specs,
        "right_h": right_h,
        "has_moderators": has_moderators,
        "mod_lines": mod_lines,
        "mod_h": mod_h,
        "wrapped_hyps": wrapped_hyps,
        "total_hyp_lines": total_hyp_lines,
    }


def generate_conceptual_framework_png(
    conceptual_framework: ConceptualFramework | dict[str, Any] | None,
    paradigm: Optional[str],
    output_path: str | Path,
    *,
    methodology: Any = None,
    alignment_matrix: Any = None,
    exploratory_pilot: Optional[bool] = None,
) -> Path:
    """Render a 300-DPI Conceptual & Theoretical Framework diagram (`figures/conceptual_framework.png`)."""
    spec = prepare_conceptual_framework_render_spec(
        conceptual_framework,
        paradigm,
        methodology=methodology,
        alignment_matrix=alignment_matrix,
        exploratory_pilot=exploratory_pilot,
    )
    is_pilot: bool = spec["is_exploratory_pilot"]
    arrow_label: Optional[str] = spec["arrow_label"]
    col_titles: tuple[str, str, str] = spec["col_titles"]
    banner_lines: list[str] = spec["banner_lines"]
    banner_text: str = spec["banner_text"]
    left_specs: list[tuple[str, float]] = spec["left_specs"]
    left_h: float = spec["left_h"]
    mid_specs: list[tuple[str, float]] = spec["mid_specs"]
    mid_h: float = spec["mid_h"]
    right_specs: list[tuple[str, float]] = spec["right_specs"]
    right_h: float = spec["right_h"]
    has_moderators: bool = spec["has_moderators"]
    mod_lines: list[str] = spec["mod_lines"]
    mod_h: float = spec["mod_h"]
    wrapped_hyps: list[str] = spec["wrapped_hyps"]
    total_hyp_lines: int = spec["total_hyp_lines"]
    hyps = wrapped_hyps

    fig_w = 14.6

    if len(banner_lines) == 1:
        header_fs = 11.4 if len(banner_lines[0]) <= 68 else 10.3
        banner_h = 0.68
    elif len(banner_lines) == 2:
        header_fs = 10.2
        banner_h = 0.92
    else:
        header_fs = 9.2
        banner_h = 0.44 + 0.24 * len(banner_lines)

    hyp_h = (0.38 + 0.24 * max(1, total_hyp_lines)) if hyps else 0.20
    col_area_h = max(2.8, left_h, mid_h, right_h)
    pilot_band_h = 0.48 if arrow_label else 0.0
    mod_band_h = (mod_h + 0.38) if has_moderators else pilot_band_h
    body_h = col_area_h + mod_band_h + 0.55
    fig_h = banner_h + 0.85 + body_h + hyp_h

    with plt.rc_context(_BASE_RCPARAMS):
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
        try:
            ax.set_xlim(0, fig_w)
            ax.set_ylim(0, fig_h)
            ax.axis("off")

            # Top Theory & Paradigm Header Banner
            banner_bot = fig_h - banner_h - 0.22
            banner = FancyBboxPatch(
                (0.35, banner_bot),
                fig_w - 0.70,
                banner_h,
                boxstyle="round,pad=0.04,rounding_size=0.09",
                facecolor="#1F4E79",
                edgecolor="#1F4E79",
                linewidth=1.2,
                zorder=3,
            )
            ax.add_patch(banner)
            ax.text(
                fig_w / 2.0,
                banner_bot + banner_h / 2.0,
                banner_text,
                ha="center",
                va="center",
                fontsize=header_fs,
                fontweight="bold",
                color="white",
                linespacing=1.22,
                zorder=4,
            )

            col_xs = [0.55, 5.35, 10.15]
            box_w = 3.90
            col_colors = [
                ("#2E75B6", "#EFF6FF"),
                ("#2B7A68", "#ECFDF5"),
                ("#1F4E79", "#F1F5F9"),
            ]

            # Column subheaders
            sub_y = banner_bot - 0.36
            for (cx, ctitle), (b_col, _) in zip(zip(col_xs, col_titles), col_colors):
                ax.text(
                    cx + box_w / 2.0,
                    sub_y,
                    ctitle,
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    fontweight="bold",
                    color=b_col,
                )

            area_top = sub_y - 0.28 - mod_band_h
            area_bottom = hyp_h + 0.35

            def _draw_column_boxes(
                specs: list[tuple[str, float]],
                x_left: float,
                border_col: str,
                fill_col: str,
            ) -> list[tuple[float, float, float, float]]:
                if not specs:
                    return []
                n = len(specs)
                avail_h = max(1.4, area_top - area_bottom)
                gap = 0.24 if n > 1 else 0.0
                total_used = sum(bh for _, bh in specs) + (n - 1) * gap
                start_top = area_bottom + (avail_h + total_used) / 2.0

                coords: list[tuple[float, float, float, float]] = []
                cur_top = start_top
                for txt, bh in specs:
                    y_top = cur_top
                    y_bot = y_top - bh
                    yc = (y_top + y_bot) / 2.0
                    patch = FancyBboxPatch(
                        (x_left, y_bot),
                        box_w,
                        bh,
                        boxstyle="round,pad=0.04,rounding_size=0.09",
                        facecolor=fill_col,
                        edgecolor=border_col,
                        linewidth=1.4,
                        zorder=3,
                    )
                    ax.add_patch(patch)
                    ax.text(
                        x_left + box_w / 2.0,
                        yc,
                        txt,
                        ha="center",
                        va="center",
                        fontsize=8.3,
                        color="#0F172A",
                        linespacing=1.24,
                        zorder=4,
                    )
                    coords.append((x_left, x_left + box_w, yc, y_top))
                    cur_top = y_bot - gap
                return coords

            left_coords = _draw_column_boxes(left_specs, col_xs[0], *col_colors[0])
            mid_coords = _draw_column_boxes(mid_specs, col_xs[1], *col_colors[1])
            right_coords = _draw_column_boxes(right_specs, col_xs[2], *col_colors[2])

            # Directional arrows: Left -> Mid -> Right (or Left -> Right directly if no mediators)
            arrow_line_style = "--" if is_pilot else "-"
            if mid_coords:
                for _, lx_r, ly_c, _ in left_coords:
                    for mx_l, _, my_c, _ in mid_coords:
                        ax.add_patch(
                            FancyArrowPatch(
                                (lx_r + 0.06, ly_c),
                                (mx_l - 0.06, my_c),
                                arrowstyle="-|>,head_length=6.0,head_width=3.8",
                                color="#1E293B",
                                linestyle=arrow_line_style,
                                linewidth=1.4,
                                zorder=5,
                            )
                        )
                for _, mx_r, my_c, _ in mid_coords:
                    for rx_l, _, ry_c, _ in right_coords:
                        ax.add_patch(
                            FancyArrowPatch(
                                (mx_r + 0.06, my_c),
                                (rx_l - 0.06, ry_c),
                                arrowstyle="-|>,head_length=6.0,head_width=3.8",
                                color="#1E293B",
                                linestyle=arrow_line_style,
                                linewidth=1.4,
                                zorder=5,
                            )
                        )
            else:
                for _, lx_r, ly_c, _ in left_coords:
                    for rx_l, _, ry_c, _ in right_coords:
                        ax.add_patch(
                            FancyArrowPatch(
                                (lx_r + 0.06, ly_c),
                                (rx_l - 0.06, ry_c),
                                arrowstyle="-|>,head_length=6.5,head_width=4.0",
                                color="#1E293B",
                                linestyle=arrow_line_style,
                                linewidth=1.5,
                                zorder=5,
                            )
                        )

            if arrow_label:
                ax.text(
                    fig_w / 2.0,
                    area_top + 0.22,
                    f"Arrows: {arrow_label}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#1E3A8A",
                    bbox=dict(
                        boxstyle="round,pad=0.28,rounding_size=0.12",
                        facecolor="#EFF6FF",
                        edgecolor="#2E75B6",
                        linestyle="--",
                        linewidth=1.1,
                    ),
                    zorder=6,
                )

            # Moderator boxes at upper center with dashed moderating arrows onto causal paths
            if has_moderators:
                mod_y_bot = area_top + 0.25
                mod_box = FancyBboxPatch(
                    (col_xs[1] - 0.35, mod_y_bot),
                    box_w + 0.70,
                    mod_h,
                    boxstyle="round,pad=0.04,rounding_size=0.09",
                    facecolor="#FFFBEB",
                    edgecolor="#B86B24",
                    linewidth=1.4,
                    linestyle="--",
                    zorder=3,
                )
                ax.add_patch(mod_box)
                ax.text(
                    col_xs[1] + box_w / 2.0,
                    mod_y_bot + mod_h / 2.0,
                    "\n".join(mod_lines),
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#7C2D12",
                    linespacing=1.22,
                    zorder=4,
                )
                target_y = (area_top + area_bottom) / 2.0 + 0.25
                for target_x in (col_xs[0] + box_w + 0.72, col_xs[1] + box_w + 0.72):
                    ax.add_patch(
                        FancyArrowPatch(
                            (col_xs[1] + box_w / 2.0, mod_y_bot - 0.03),
                            (target_x, target_y),
                            arrowstyle="-|>,head_length=5.5,head_width=3.5",
                            color="#B86B24",
                            linestyle="--",
                            linewidth=1.35,
                            zorder=5,
                        )
                    )

            # Bottom Hypotheses / Propositions Summary Panel
            if hyps:
                hyp_panel = FancyBboxPatch(
                    (0.55, 0.18),
                    fig_w - 1.10,
                    hyp_h - 0.12,
                    boxstyle="round,pad=0.04,rounding_size=0.08",
                    facecolor="#F8FAFC",
                    edgecolor="#CBD5E1",
                    linewidth=1.1,
                    zorder=3,
                )
                ax.add_patch(hyp_panel)
                hyp_lines = "\n".join(wrapped_hyps)
                ax.text(
                    0.80,
                    0.18 + (hyp_h - 0.12) / 2.0,
                    hyp_lines,
                    ha="left",
                    va="center",
                    fontsize=8.2,
                    color="#1E293B",
                    linespacing=1.28,
                    zorder=4,
                )

            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        finally:
            plt.close(fig)

    return out


def generate_manuscript_findings_png(
    results_findings: Iterable[ResultFinding | dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Render a 300-DPI IMRaD Empirical & Analytical Findings Synthesis figure (`figures/manuscript_results_summary.png`)."""
    findings = [
        f if isinstance(f, ResultFinding) else ResultFinding.model_validate(f)
        for f in results_findings
    ]
    if not findings:
        findings = [
            ResultFinding(
                finding_id="F1",
                linked_rq_ro="RQ1 / RO1",
                hypothesis_or_focus="Core hypothesis evaluation",
                primary_result="[EMPIRICAL PLACEHOLDER] Primary effect estimate",
                validation_and_robustness="Robustness specification confirmed",
            )
        ]

    prepared_rows: list[dict[str, Any]] = []
    for f in findings:
        c1 = f"{f.finding_id}\n[{strip_citations_for_figure(f.linked_rq_ro)}]"
        c2 = _wrap_full_text(f.hypothesis_or_focus, width=32)
        c3 = _wrap_full_text(f.primary_result, width=36)
        c4 = _wrap_full_text(f.validation_and_robustness, width=32)

        max_lines = max(
            c1.count("\n") + 1,
            c2.count("\n") + 1,
            c3.count("\n") + 1,
            c4.count("\n") + 1,
        )
        row_h = max(1.18, 0.38 + 0.21 * max_lines)
        prepared_rows.append({"cols": (c1, c2, c3, c4), "height": row_h})

    fig_w = 14.8
    row_gap = 0.36
    header_band_h = 0.54
    top_title_h = 0.62
    bottom_pad = 0.26

    total_rows_h = sum(r["height"] for r in prepared_rows) + row_gap * max(
        0, len(prepared_rows) - 1
    )
    fig_h = bottom_pad + total_rows_h + 0.26 + header_band_h + top_title_h

    col_specs = [
        (0.25, 2.05, "FINDING & RQ/RO", "#1F4E79", "#1F4E79", "white"),
        (2.62, 3.70, "HYPOTHESIS / INQUIRY", "#2E75B6", "#EFF6FF", "#0F172A"),
        (6.64, 4.15, "KEY EMPIRICAL / ANALYTICAL RESULT", "#2B7A68", "#ECFDF5", "#0F172A"),
        (11.11, 3.44, "VALIDATION & ROBUSTNESS", "#6C4F77", "#F5F3FF", "#0F172A"),
    ]

    with plt.rc_context(_BASE_RCPARAMS):
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
        try:
            ax.set_xlim(0, fig_w)
            ax.set_ylim(0, fig_h)
            ax.axis("off")

            ax.text(
                fig_w / 2.0,
                fig_h - 0.28,
                "Summary of Research Findings, Effect Estimates & Robustness Evidence",
                ha="center",
                va="center",
                fontsize=13.0,
                fontweight="bold",
                color="#0F172A",
            )

            header_y = fig_h - top_title_h - header_band_h
            for x0, w, hdr_title, border_col, _, _ in col_specs:
                hdr_patch = FancyBboxPatch(
                    (x0, header_y),
                    w,
                    header_band_h - 0.08,
                    boxstyle="round,pad=0.03,rounding_size=0.07",
                    facecolor=border_col,
                    edgecolor=border_col,
                    linewidth=1.0,
                    zorder=3,
                )
                ax.add_patch(hdr_patch)
                ax.text(
                    x0 + w / 2.0,
                    header_y + (header_band_h - 0.08) / 2.0,
                    hdr_title,
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    fontweight="bold",
                    color="white",
                    zorder=4,
                )

            cursor_top = header_y - 0.22
            for row_idx, row in enumerate(prepared_rows):
                rh = row["height"]
                y0 = cursor_top - rh
                yc = y0 + rh / 2.0

                for col_idx, ((x0, w, _, border_col, fill_col, txt_col), cell_txt) in enumerate(
                    zip(col_specs, row["cols"])
                ):
                    if col_idx == 0:
                        badge_col = ACADEMIC_PHASE_PALETTE[
                            row_idx % len(ACADEMIC_PHASE_PALETTE)
                        ]
                        f_col, e_col, fw = badge_col, badge_col, "bold"
                    else:
                        f_col, e_col, fw = fill_col, border_col, "normal"

                    box = FancyBboxPatch(
                        (x0, y0),
                        w,
                        rh,
                        boxstyle="round,pad=0.04,rounding_size=0.08",
                        facecolor=f_col,
                        edgecolor=e_col,
                        linewidth=1.3,
                        zorder=3,
                    )
                    ax.add_patch(box)

                    ax.text(
                        x0 + w / 2.0 if col_idx == 0 else x0 + 0.14,
                        yc,
                        cell_txt,
                        ha="center" if col_idx == 0 else "left",
                        va="center",
                        fontsize=8.8 if col_idx == 0 else 8.3,
                        fontweight=fw,
                        color=txt_col,
                        linespacing=1.25,
                        zorder=4,
                    )

                    if col_idx < len(col_specs) - 1:
                        next_x0 = col_specs[col_idx + 1][0]
                        arrow = FancyArrowPatch(
                            (x0 + w + 0.04, yc),
                            (next_x0 - 0.04, yc),
                            arrowstyle="-|>,head_length=5.0,head_width=3.2",
                            color="#334155",
                            linewidth=1.25,
                            zorder=5,
                        )
                        ax.add_patch(arrow)

                cursor_top = y0 - row_gap

            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        finally:
            plt.close(fig)

    return out
