"""Pure-Python standalone SVG chart generator for Regret-First evaluation reports.

Zero external plotting dependencies (works cleanly without matplotlib in minimal 2-CPU/4GB venvs).
Produces crisp, accessible, self-contained vector SVG charts with exact numeric labels.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Sequence


_BG = "#ffffff"
_GRID = "#e5e7eb"
_AXIS = "#374151"
_TEXT = "#111827"
_MUTED = "#6b7280"
_BLUE = "#2563eb"
_TEAL = "#0d9488"
_AMBER = "#d97706"
_RED = "#dc2626"
_SLATE = "#64748b"
_FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"


def _svg_open(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        f'<rect width="{width}" height="{height}" fill="{_BG}" rx="8"/>',
        f'<style>text {{ font-family: {_FONT}; fill: {_TEXT}; }}</style>',
    ]


def render_regret_comparison_svg(
    rows: Sequence[dict[str, object]],
    *,
    title: str = "Per-Decision Regret Comparison (Mean w/ 95% CI, Median, p95)",
    output_path: str | Path,
) -> str:
    """Horizontal bar chart comparing Mean Regret (with 95% bootstrap CI), Median, and p95."""
    valid = [r for r in rows if r.get("regret_summary") is not None]
    width = 860
    pad_left = 210
    pad_right = 80
    pad_top = 74
    pad_bottom = 52
    row_h = 58
    height = pad_top + pad_bottom + max(1, len(valid)) * row_h

    max_val = 0.05
    for r in valid:
        rs = r["regret_summary"]  # type: ignore[index]
        max_val = max(max_val, float(rs["p95_regret"]), float(rs["ci_95_high_bootstrap"]))  # type: ignore[index]
    x_max = max_val * 1.15
    plot_w = width - pad_left - pad_right

    def sx(v: float) -> float:
        return pad_left + (max(0.0, v) / max(1e-9, x_max)) * plot_w

    lines = _svg_open(width, height, title)
    lines.append(f'<text x="24" y="34" font-size="16" font-weight="700">{escape(title)}</text>')
    lines.append(
        f'<text x="24" y="54" font-size="11" fill="{_MUTED}">'
        'Lower is better (units of initial bet lost per single decision vs Blackjack 1.1 Oracle).'
        '</text>'
    )
    # Legend
    lx = width - 310
    lines.append(f'<rect x="{lx}" y="22" width="12" height="10" fill="{_BLUE}" rx="2"/>')
    lines.append(f'<text x="{lx + 17}" y="31" font-size="11">Mean (95% CI)</text>')
    lines.append(f'<rect x="{lx + 106}" y="22" width="12" height="10" fill="{_TEAL}" rx="2"/>')
    lines.append(f'<text x="{lx + 123}" y="31" font-size="11">Median</text>')
    lines.append(f'<rect x="{lx + 174}" y="22" width="12" height="10" fill="{_AMBER}" rx="2"/>')
    lines.append(f'<text x="{lx + 191}" y="31" font-size="11">p95</text>')

    # Grid ticks
    n_ticks = 5
    for t in range(n_ticks + 1):
        val = x_max * (t / n_ticks)
        xp = sx(val)
        lines.append(
            f'<line x1="{xp:.1f}" y1="{pad_top - 6}" x2="{xp:.1f}" '
            f'y2="{height - pad_bottom + 4}" stroke="{_GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{xp:.1f}" y="{height - pad_bottom + 20}" font-size="10" '
            f'text-anchor="middle" fill="{_MUTED}">{val:.3f}</text>'
        )

    for idx, r in enumerate(valid):
        name = str(r["model_name"])
        fam = str(r["model_family"])
        rs = r["regret_summary"]  # type: ignore[index]
        mean_r = float(rs["mean_regret"])  # type: ignore[index]
        med_r = float(rs["median_regret"])  # type: ignore[index]
        p95_r = float(rs["p95_regret"])  # type: ignore[index]
        ci_lo = float(rs["ci_95_low_bootstrap"])  # type: ignore[index]
        ci_hi = float(rs["ci_95_high_bootstrap"])  # type: ignore[index]
        y0 = pad_top + idx * row_h

        lines.append(
            f'<text x="{pad_left - 12}" y="{y0 + 22}" font-size="12" font-weight="600" '
            f'text-anchor="end">{escape(name)}</text>'
        )
        lines.append(
            f'<text x="{pad_left - 12}" y="{y0 + 36}" font-size="10" fill="{_MUTED}" '
            f'text-anchor="end">{escape(fam)}</text>'
        )

        # Mean bar + CI whisker
        lines.append(
            f'<rect x="{pad_left}" y="{y0 + 6}" width="{max(1.5, sx(mean_r) - pad_left):.1f}" '
            f'height="11" fill="{_BLUE}" rx="2"/>'
        )
        lines.append(
            f'<line x1="{sx(ci_lo):.1f}" y1="{y0 + 11.5:.1f}" x2="{sx(ci_hi):.1f}" '
            f'y2="{y0 + 11.5:.1f}" stroke="{_AXIS}" stroke-width="1.6"/>'
        )
        lines.append(
            f'<line x1="{sx(ci_lo):.1f}" y1="{y0 + 7.5:.1f}" x2="{sx(ci_lo):.1f}" '
            f'y2="{y0 + 15.5:.1f}" stroke="{_AXIS}" stroke-width="1.4"/>'
        )
        lines.append(
            f'<line x1="{sx(ci_hi):.1f}" y1="{y0 + 7.5:.1f}" x2="{sx(ci_hi):.1f}" '
            f'y2="{y0 + 15.5:.1f}" stroke="{_AXIS}" stroke-width="1.4"/>'
        )
        lines.append(
            f'<text x="{sx(ci_hi) + 6:.1f}" y="{y0 + 15:.1f}" font-size="10" '
            f'fill="{_BLUE}">{mean_r:.4f}</text>'
        )

        # Median bar
        lines.append(
            f'<rect x="{pad_left}" y="{y0 + 21}" width="{max(1.5, sx(med_r) - pad_left):.1f}" '
            f'height="9" fill="{_TEAL}" rx="2"/>'
        )
        lines.append(
            f'<text x="{sx(med_r) + 6:.1f}" y="{y0 + 29:.1f}" font-size="9.5" '
            f'fill="{_TEAL}">{med_r:.4f}</text>'
        )

        # p95 bar
        lines.append(
            f'<rect x="{pad_left}" y="{y0 + 34}" width="{max(1.5, sx(p95_r) - pad_left):.1f}" '
            f'height="9" fill="{_AMBER}" rx="2"/>'
        )
        lines.append(
            f'<text x="{sx(p95_r) + 6:.1f}" y="{y0 + 42:.1f}" font-size="9.5" '
            f'fill="{_AMBER}">{p95_r:.4f}</text>'
        )

    lines.append(
        f'<text x="{pad_left + plot_w / 2:.1f}" y="{height - 14}" font-size="11" '
        f'text-anchor="middle" fill="{_MUTED}">Regret (initial bet units per decision)</text>'
    )
    lines.append("</svg>")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(out)


def render_exact_vs_hybrid_svg(
    error_reports: Sequence[dict[str, object]],
    *,
    title: str = "Mean Regret: Exact Oracle vs Hybrid Monte Carlo States",
    output_path: str | Path,
) -> str:
    """Grouped bar chart contrasting Exact Combinatorial vs Hybrid/MC regret."""
    width = 820
    pad_left = 72
    pad_right = 36
    pad_top = 74
    pad_bottom = 82
    height = 390
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    max_v = 0.05
    for er in error_reports:
        by_m = er["by_oracle_method"]  # type: ignore[index]
        max_v = max(
            max_v,
            float(by_m["exact_combinatorial"]["mean_regret"]),  # type: ignore[index]
            float(by_m["hybrid_or_mc"]["mean_regret"]),  # type: ignore[index]
        )
    y_max = max_v * 1.2

    def sy(v: float) -> float:
        return pad_top + plot_h - (max(0.0, v) / max(1e-9, y_max)) * plot_h

    lines = _svg_open(width, height, title)
    lines.append(f'<text x="24" y="34" font-size="16" font-weight="700">{escape(title)}</text>')
    lines.append(
        f'<text x="24" y="54" font-size="11" fill="{_MUTED}">'
        'Separates deterministic exact combinatorial spots from noisy Monte Carlo fallback spots.'
        '</text>'
    )
    lines.append(f'<rect x="{width - 230}" y="22" width="12" height="10" fill="{_BLUE}" rx="2"/>')
    lines.append(f'<text x="{width - 213}" y="31" font-size="11">Exact Oracle</text>')
    lines.append(f'<rect x="{width - 122}" y="22" width="12" height="10" fill="{_RED}" rx="2"/>')
    lines.append(f'<text x="{width - 105}" y="31" font-size="11">Hybrid / MC</text>')

    for t in range(5):
        val = y_max * (t / 4.0)
        yp = sy(val)
        lines.append(
            f'<line x1="{pad_left}" y1="{yp:.1f}" x2="{width - pad_right}" y2="{yp:.1f}" '
            f'stroke="{_GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{pad_left - 8}" y="{yp + 4:.1f}" font-size="10" '
            f'text-anchor="end" fill="{_MUTED}">{val:.3f}</text>'
        )

    n = max(1, len(error_reports))
    group_w = plot_w / n
    bar_w = min(38.0, group_w * 0.30)

    for idx, er in enumerate(error_reports):
        name = str(er["model_name"])
        by_m = er["by_oracle_method"]  # type: ignore[index]
        ex = float(by_m["exact_combinatorial"]["mean_regret"])  # type: ignore[index]
        hy = float(by_m["hybrid_or_mc"]["mean_regret"])  # type: ignore[index]
        cx = pad_left + idx * group_w + group_w / 2.0

        # Exact bar
        lines.append(
            f'<rect x="{cx - bar_w - 3:.1f}" y="{sy(ex):.1f}" width="{bar_w:.1f}" '
            f'height="{max(1.0, sy(0) - sy(ex)):.1f}" fill="{_BLUE}" rx="2"/>'
        )
        lines.append(
            f'<text x="{cx - bar_w / 2 - 3:.1f}" y="{sy(ex) - 5:.1f}" font-size="9.5" '
            f'text-anchor="middle" fill="{_BLUE}">{ex:.3f}</text>'
        )
        # Hybrid bar
        lines.append(
            f'<rect x="{cx + 3:.1f}" y="{sy(hy):.1f}" width="{bar_w:.1f}" '
            f'height="{max(1.0, sy(0) - sy(hy)):.1f}" fill="{_RED}" rx="2"/>'
        )
        lines.append(
            f'<text x="{cx + bar_w / 2 + 3:.1f}" y="{sy(hy) - 5:.1f}" font-size="9.5" '
            f'text-anchor="middle" fill="{_RED}">{hy:.3f}</text>'
        )

        # Label wrapped neatly on 2 lines if long
        label_short = name.replace(" (DP Approx)", "").replace(" AI", "")
        lines.append(
            f'<text x="{cx:.1f}" y="{height - pad_bottom + 20}" font-size="11" '
            f'font-weight="600" text-anchor="middle">{escape(label_short)}</text>'
        )
        ex_n = int(by_m["exact_combinatorial"]["n_states"])  # type: ignore[index]
        hy_n = int(by_m["hybrid_or_mc"]["n_states"])  # type: ignore[index]
        lines.append(
            f'<text x="{cx:.1f}" y="{height - pad_bottom + 35}" font-size="9.5" '
            f'fill="{_MUTED}" text-anchor="middle">n={ex_n}/{hy_n}</text>'
        )

    lines.append("</svg>")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(out)


def render_paired_forest_svg(
    paired_rows: Sequence[dict[str, object]],
    *,
    title: str = "Paired Differences (95% Student-t CI)",
    subtitle: str = "Zero line crossed = insufficient evidence to distinguish models.",
    output_path: str | Path,
) -> str:
    """Forest plot of paired differences (`model_a - model_b`) with 95% CIs and zero line."""
    width = 880
    pad_left = 290
    pad_right = 150
    pad_top = 74
    pad_bottom = 48
    row_h = 34
    height = pad_top + pad_bottom + max(1, len(paired_rows)) * row_h

    lo_all = min((float(r["ci_95_low_t"]) for r in paired_rows), default=-0.1)
    hi_all = max((float(r["ci_95_high_t"]) for r in paired_rows), default=0.1)
    span = max(0.02, max(abs(lo_all), abs(hi_all)) * 1.15)
    x_min, x_max = -span, span
    plot_w = width - pad_left - pad_right

    def sx(v: float) -> float:
        return pad_left + ((v - x_min) / (x_max - x_min)) * plot_w

    lines = _svg_open(width, height, title)
    lines.append(f'<text x="24" y="34" font-size="16" font-weight="700">{escape(title)}</text>')
    lines.append(f'<text x="24" y="54" font-size="11" fill="{_MUTED}">{escape(subtitle)}</text>')

    # Grid & zero reference line
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        val = x_min + frac * (x_max - x_min)
        xp = sx(val)
        stroke = _AXIS if abs(val) < 1e-9 else _GRID
        sw = "1.6" if abs(val) < 1e-9 else "1.0"
        dash = ' stroke-dasharray="4,3"' if abs(val) < 1e-9 else ""
        lines.append(
            f'<line x1="{xp:.1f}" y1="{pad_top - 6}" x2="{xp:.1f}" '
            f'y2="{height - pad_bottom + 4}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
        )
        lines.append(
            f'<text x="{xp:.1f}" y="{height - pad_bottom + 20}" font-size="10" '
            f'text-anchor="middle" fill="{_MUTED}">{val:+.3f}</text>'
        )

    for idx, r in enumerate(paired_rows):
        label = f"{r['model_a']} − {r['model_b']}"
        md = float(r["mean_diff"])
        lo = float(r["ci_95_low_t"])
        hi = float(r["ci_95_high_t"])
        p_val = float(r["p_value_two_sided"])
        sig = str(r["evidence_status"]) == "statistically_distinguishable"
        color = _BLUE if sig else _SLATE
        yc = pad_top + idx * row_h + row_h / 2.0

        lines.append(
            f'<text x="{pad_left - 12}" y="{yc + 4:.1f}" font-size="11" '
            f'text-anchor="end">{escape(label)}</text>'
        )
        lines.append(
            f'<line x1="{sx(lo):.1f}" y1="{yc:.1f}" x2="{sx(hi):.1f}" y2="{yc:.1f}" '
            f'stroke="{color}" stroke-width="2.2"/>'
        )
        lines.append(
            f'<circle cx="{sx(md):.1f}" cy="{yc:.1f}" r="4.2" fill="{color}"/>'
        )
        lines.append(
            f'<text x="{width - pad_right + 10}" y="{yc + 4:.1f}" font-size="10" '
            f'fill="{color}">{md:+.4f} (p={p_val:.3g})</text>'
        )

    lines.append("</svg>")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(out)


def render_error_impact_svg(
    error_reports: Sequence[dict[str, object]],
    *,
    title: str = "Error Share: Low-Regret (<0.02) vs High-Regret (>=0.10) Impact",
    output_path: str | Path,
) -> str:
    """Stacked 100% horizontal bars showing share of TOTAL regret by error severity."""
    width = 820
    pad_left = 200
    pad_right = 56
    pad_top = 74
    pad_bottom = 44
    row_h = 44
    height = pad_top + pad_bottom + max(1, len(error_reports)) * row_h
    plot_w = width - pad_left - pad_right

    lines = _svg_open(width, height, title)
    lines.append(f'<text x="24" y="34" font-size="16" font-weight="700">{escape(title)}</text>')
    lines.append(
        f'<text x="24" y="54" font-size="11" fill="{_MUTED}">'
        'Fraction of total accumulated regret coming from minor close calls vs major blunders.'
        '</text>'
    )
    lx = width - 300
    lines.append(f'<rect x="{lx}" y="22" width="12" height="10" fill="{_TEAL}" rx="2"/>')
    lines.append(f'<text x="{lx + 16}" y="31" font-size="10.5">Low (&lt;0.02)</text>')
    lines.append(f'<rect x="{lx + 86}" y="22" width="12" height="10" fill="{_AMBER}" rx="2"/>')
    lines.append(f'<text x="{lx + 102}" y="31" font-size="10.5">Mid (0.02-0.10)</text>')
    lines.append(f'<rect x="{lx + 190}" y="22" width="12" height="10" fill="{_RED}" rx="2"/>')
    lines.append(f'<text x="{lx + 206}" y="31" font-size="10.5">High (&gt;=0.10)</text>')

    for idx, er in enumerate(error_reports):
        name = str(er["model_name"])
        ec = er["error_concentration"]  # type: ignore[index]
        low_s = float(ec["low_regret_share_of_total_regret"])  # type: ignore[index]
        high_s = float(ec["high_regret_share_of_total_regret"])  # type: ignore[index]
        mid_s = max(0.0, 1.0 - low_s - high_s)
        y0 = pad_top + idx * row_h + 10
        h = 20

        lines.append(
            f'<text x="{pad_left - 12}" y="{y0 + 14}" font-size="12" font-weight="600" '
            f'text-anchor="end">{escape(name)}</text>'
        )
        w_low = low_s * plot_w
        w_mid = mid_s * plot_w
        w_high = high_s * plot_w
        x = float(pad_left)
        if w_low > 0.5:
            lines.append(f'<rect x="{x:.1f}" y="{y0}" width="{w_low:.1f}" height="{h}" fill="{_TEAL}"/>')
            x += w_low
        if w_mid > 0.5:
            lines.append(f'<rect x="{x:.1f}" y="{y0}" width="{w_mid:.1f}" height="{h}" fill="{_AMBER}"/>')
            x += w_mid
        if w_high > 0.5:
            lines.append(f'<rect x="{x:.1f}" y="{y0}" width="{w_high:.1f}" height="{h}" fill="{_RED}"/>')
        lines.append(
            f'<text x="{pad_left + plot_w + 8}" y="{y0 + 14}" font-size="10.5" '
            f'fill="{_MUTED}">{high_s * 100:.0f}% hi</text>'
        )

    lines.append("</svg>")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(out)
