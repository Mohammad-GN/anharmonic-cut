"""Cache-backed, journal-quality plotter for CUT energies, errors, direct comparisons, and ROD.

This module depends strictly on ``anharmonic_cut.benchmark.cache`` (never importing
symbolic builders, ODE integrators, or Exact Diagonalization solvers) so plot
regeneration is guaranteed to be pure visualization from stored numerical results.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, LogLocator, MaxNLocator, NullFormatter, ScalarFormatter
import numpy as np

from anharmonic_cut.benchmark.cache import (
    CachedBenchmarkData,
    CachedDirectComparison,
    CachedEDData,
    CachedRunData,
    POINT_STATUS_CONVERGED,
    POINT_STATUS_DIVERGED,
)

FIGURE_METADATA_FILENAME = "figure_metadata.json"

_SUPPORTED_ERROR_Y_SCALES = ("linear", "log")
_SUPPORTED_FIGURE_FORMATS = ("pdf", "png")
_SUPPORTED_ERROR_DOMAIN_MODES = ("common", "method_specific", "both")

# Consistent journal figure size across plot families
_FIGSIZE = (6.8, 4.8)

# Colorblind-safe Okabe-Ito / Tol-inspired deterministic palette for perturbative orders
# Format: (color, linestyle, linewidth, marker)
_ORDER_PALETTE: dict[int, tuple[str, object, float, str]] = {
    1: ("#66a61e", ":", 1.8, "v"),
    2: ("#D55E00", "-.", 1.9, "s"),
    3: ("#CC79A7", "--", 1.9, "^"),
    4: ("#0072B2", "-", 2.2, "o"),
    5: ("#009E73", (0, (5, 1.4)), 2.0, "D"),
    6: ("#E69F00", (0, (2.2, 1.1)), 2.0, "P"),
    7: ("#882255", (0, (5, 1.4, 1.2, 1.4)), 2.0, "X"),
    8: ("#332288", "-", 1.9, "*"),
}

# Distinct color + linestyle + marker styles for direct multi-method / variant comparisons
_METHOD_STYLE_CYCLE: list[tuple[str, object, float, str]] = [
    ("#0072B2", "-", 2.1, "o"),
    ("#D55E00", "--", 2.0, "s"),
    ("#009E73", "-.", 2.0, "^"),
    ("#882255", (0, (5, 1.4, 1.2, 1.4)), 2.0, "D"),
    ("#E69F00", ":", 2.1, "P"),
    ("#CC79A7", (0, (3.5, 1.3)), 2.0, "v"),
    ("#332288", "--", 1.9, "X"),
]

_ROD_COLORS: list[str] = [
    "#1f4e79",
    "#0072B2",
    "#009E73",
    "#66a61e",
    "#b8860b",
    "#E69F00",
    "#D55E00",
    "#CC79A7",
    "#882255",
    "#a50f15",
]

_ED_STYLE: dict[str, object] = {
    "color": "#111111",
    "linestyle": "-",
    "linewidth": 1.65,
    "zorder": 10,
}


def _order_style(order: int | None, fallback_idx: int) -> tuple[str, object, float, str]:
    if order is not None and order in _ORDER_PALETTE:
        return _ORDER_PALETTE[order]
    return _METHOD_STYLE_CYCLE[fallback_idx % len(_METHOD_STYLE_CYCLE)]


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": True,
            "legend.fancybox": False,
            "legend.edgecolor": "#666666",
            "legend.facecolor": "white",
            "legend.framealpha": 0.90,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )


def _validate_plot_format_args(figure_format: str, png_dpi: int) -> tuple[str, int]:
    if not isinstance(figure_format, str):
        raise ValueError(
            f"figure_format must be a string in {list(_SUPPORTED_FIGURE_FORMATS)}, got {figure_format!r}."
        )
    fmt = figure_format.strip().lower()
    if fmt not in _SUPPORTED_FIGURE_FORMATS:
        raise ValueError(
            f"Unsupported figure_format {figure_format!r}. Supported: {list(_SUPPORTED_FIGURE_FORMATS)}."
        )
    if isinstance(png_dpi, bool) or not isinstance(png_dpi, int) or png_dpi < 72:
        raise ValueError(f"png_dpi must be an integer >= 72, got {png_dpi!r}.")
    return fmt, int(png_dpi)


def _validate_error_y_scale(scale: str) -> str:
    if not isinstance(scale, str):
        raise ValueError(
            f"error_y_scale must be a string in {list(_SUPPORTED_ERROR_Y_SCALES)}, got {scale!r}."
        )
    norm = scale.strip().lower()
    if norm not in _SUPPORTED_ERROR_Y_SCALES:
        raise ValueError(
            f"Unsupported error_y_scale {scale!r}. Supported: {list(_SUPPORTED_ERROR_Y_SCALES)}."
        )
    return norm


def _validate_error_domain_mode(mode: str) -> str:
    if not isinstance(mode, str):
        raise ValueError(
            f"error_domain_mode must be a string in {list(_SUPPORTED_ERROR_DOMAIN_MODES)}, got {mode!r}."
        )
    norm = mode.strip().lower()
    if norm not in _SUPPORTED_ERROR_DOMAIN_MODES:
        raise ValueError(
            f"Unsupported error_domain_mode {mode!r}. Supported: {list(_SUPPORTED_ERROR_DOMAIN_MODES)}."
        )
    return norm


def _save_fig(
    fig: plt.Figure,
    fig_dir: Path,
    stem: str,
    *,
    figure_format: str,
    png_dpi: int = 300,
) -> Path:
    """Save a figure in EXACTLY ONE selected format ('pdf' or 'png') and close it."""
    fmt, dpi = _validate_plot_format_args(figure_format, png_dpi)
    out_path = fig_dir / f"{stem}.{fmt}"
    if fmt == "png":
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    else:
        fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Metadata-driven scientific label & parameter annotation builders (Part H)
# ---------------------------------------------------------------------------


def format_generator_short(run: CachedRunData) -> str:
    """Return a concise, unambiguous generator label derived solely from cached metadata."""
    gname = run.generator_name.strip()
    if gname.startswith("Wegner(truncate_generator="):
        val = gname.split("=", 1)[1].rstrip(")")
        return f"Wegner(trunc={val})"
    return gname


def format_truncation_base(run: CachedRunData) -> str:
    """Return a concise truncation label (without Omax suffix) from cached metadata."""
    tname = run.truncation_name.strip()
    if " + DeepCUTOmax(" in tname:
        tname = tname.split(" + DeepCUTOmax(", 1)[0].strip()
    if run.truncation_type == "perturbative_order":
        return "Perturbative"
    if tname.startswith("Degree(max_degree="):
        deg = tname.split("=", 1)[1].rstrip(")")
        return f"Degree({deg})"
    if tname.startswith("BandWidth(max_band="):
        bw = tname.split("=", 1)[1].rstrip(")")
        return f"BandWidth({bw})"
    return tname


def format_omax_short(run: CachedRunData) -> str | None:
    """Return concise DeepCUT O_max label if enabled on this run, else None."""
    omax = run.omax_info or {}
    if not omax.get("enabled", False):
        return None
    if omax.get("target_qp") is not None:
        return f"Omax (qp={omax['target_qp']})"
    tmonos = omax.get("target_monomials")
    if tmonos:
        return f"Omax ({len(tmonos)} targets)"
    return "Omax"


def format_method_legend_label(
    run: CachedRunData,
    *,
    for_primary_sweep: bool = False,
) -> str:
    """Build an unambiguous scientific legend label directly from cached run metadata.

    Examples:
      - Primary perturbative sweep: ``"O4"``, ``"O6 (Omax qp=1)"``
      - Direct comparison: ``"MKU O6 Full"``, ``"MKU O6 Omax (qp=1)"``,
        ``"Reduced(qp=1) O7 Full"``, ``"Wegner(trunc=True) Degree(4)"``
    """
    omax_str = format_omax_short(run)
    if for_primary_sweep and run.truncation_type == "perturbative_order" and run.order is not None:
        if omax_str is not None:
            return f"O{run.order} {omax_str}"
        return f"O{run.order}"

    gen_s = format_generator_short(run)
    if run.truncation_type == "perturbative_order" and run.order is not None:
        variant_s = omax_str if omax_str is not None else "Full"
        return f"{gen_s} O{run.order} {variant_s}"

    trunc_s = format_truncation_base(run)
    if omax_str is not None:
        return f"{gen_s} {trunc_s} {omax_str}"
    return f"{gen_s} {trunc_s}"


def _deduplicate_legend_labels(
    runs: Sequence[CachedRunData],
    *,
    for_primary_sweep: bool = False,
) -> list[str]:
    raw_labels = [format_method_legend_label(r, for_primary_sweep=for_primary_sweep) for r in runs]
    counts: dict[str, int] = {}
    for lbl in raw_labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    out: list[str] = []
    for r, lbl in zip(runs, raw_labels):
        if counts[lbl] > 1:
            out.append(f"{lbl} [{r.run_id}]")
        else:
            out.append(lbl)
    return out


def _summarize_orders(runs: Sequence[CachedRunData]) -> str | None:
    orders = sorted({r.order for r in runs if r.order is not None})
    if not orders:
        return None
    if len(orders) == 1:
        return f"O{orders[0]}"
    if orders == list(range(orders[0], orders[-1] + 1)):
        return f"O{orders[0]}–O{orders[-1]}"
    return ", ".join(f"O{o}" for o in orders)


def build_energy_annotation(
    omega: float,
    runs: Sequence[CachedRunData],
    *,
    is_direct_comparison: bool = False,
) -> str:
    """Build compact parameter annotation for Energy figures strictly from cached metadata."""
    lines: list[str] = []
    gens = list(dict.fromkeys(format_generator_short(r) for r in runs))
    truncs = list(dict.fromkeys(format_truncation_base(r) for r in runs))
    omaxes = list(dict.fromkeys(format_omax_short(r) for r in runs))

    if is_direct_comparison:
        line1 = rf"$\omega = {omega:g}$"
        if len(gens) == 1:
            line1 += f", {gens[0]}"
        lines.append(line1)
        if len(truncs) == 1:
            ord_s = _summarize_orders(runs)
            if truncs[0] == "Perturbative" and ord_s:
                lines.append(f"Perturbative ({ord_s})")
            else:
                lines.append(truncs[0])
        return "\n".join(lines)

    gen_part = gens[0] if len(gens) == 1 else "Multiple generators"
    lines.append(rf"$\omega = {omega:g}$, {gen_part}")
    trunc_part = truncs[0] if len(truncs) == 1 else "Multiple truncations"
    ord_s = _summarize_orders(runs)
    if trunc_part == "Perturbative" and ord_s:
        t_line = f"Perturbative ({ord_s})"
    else:
        t_line = trunc_part
    if len(omaxes) == 1 and omaxes[0] is not None:
        t_line += f", {omaxes[0]}"
    lines.append(t_line)
    return "\n".join(lines)


def build_error_annotation(
    omega: float,
    level: int,
    runs: Sequence[CachedRunData],
    *,
    domain_scope: str,
    is_direct_comparison: bool = False,
    common_point_count: int | None = None,
) -> str:
    """Build compact parameter annotation for Error figures strictly from cached metadata."""
    domain_text = (
        f"Common domain ({common_point_count} pts)"
        if (domain_scope == "common" and common_point_count is not None)
        else ("Common domain" if domain_scope == "common" else "Method-specific domain")
    )
    gens = list(dict.fromkeys(format_generator_short(r) for r in runs))
    truncs = list(dict.fromkeys(format_truncation_base(r) for r in runs))
    omaxes = list(dict.fromkeys(format_omax_short(r) for r in runs))

    lines: list[str] = [rf"$\omega = {omega:g}$, $E_{level}$"]
    if not is_direct_comparison:
        gen_part = gens[0] if len(gens) == 1 else "Multiple generators"
        trunc_part = truncs[0] if len(truncs) == 1 else "Multiple truncations"
        ord_s = _summarize_orders(runs)
        if trunc_part == "Perturbative" and ord_s:
            spec_line = f"{gen_part}, Perturbative ({ord_s})"
        else:
            spec_line = f"{gen_part}, {trunc_part}"
        if len(omaxes) == 1 and omaxes[0] is not None:
            spec_line += f", {omaxes[0]}"
        lines.append(spec_line)
    elif len(gens) == 1 and len(truncs) == 1:
        ord_s = _summarize_orders(runs)
        if truncs[0] == "Perturbative" and ord_s:
            lines.append(f"{gens[0]}, Perturbative ({ord_s})")
        else:
            lines.append(f"{gens[0]}, {truncs[0]}")
    lines.append(domain_text)
    return "\n".join(lines)


def build_rod_annotation(omega: float, run: CachedRunData) -> str:
    """Build compact parameter annotation for ROD figures strictly from cached metadata."""
    gen_s = format_generator_short(run)
    omax_s = format_omax_short(run)
    if run.truncation_type == "perturbative_order" and run.order is not None:
        line2 = f"Perturbative O{run.order}, {omax_s}" if omax_s else f"Perturbative O{run.order} Full"
    else:
        trunc_s = format_truncation_base(run)
        line2 = f"{trunc_s}, {omax_s}" if omax_s else trunc_s
    return f"$\\omega = {omega:g}$, {gen_s}\n{line2}"


def _place_annotation_box(
    ax: plt.Axes,
    text: str,
    *,
    x: float,
    y: float,
    ha: str,
    va: str,
) -> None:
    """Draw a subtle, publication-ready in-axes parameter annotation box."""
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=8.6,
        color="#222222",
        linespacing=1.28,
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": "white",
            "edgecolor": "#999999",
            "linewidth": 0.65,
            "alpha": 0.90,
        },
        zorder=11,
    )


def _pick_open_corner(
    ax: plt.Axes,
    plotted_xy: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    log_y: bool,
    preferred: Sequence[str],
) -> tuple[str, float, float, str, str]:
    """Choose the clearest corner among ``preferred`` based on actual plotted curve coordinates."""
    corner_specs: dict[str, tuple[float, float, str, str, tuple[float, float, float, float]]] = {
        "upper left": (0.025, 0.965, "left", "top", (0.01, 0.36, 0.78, 0.99)),
        "upper center": (0.52, 0.965, "center", "top", (0.34, 0.70, 0.78, 0.99)),
        "upper right": (0.975, 0.965, "right", "top", (0.64, 0.99, 0.78, 0.99)),
        "lower left": (0.025, 0.04, "left", "bottom", (0.01, 0.36, 0.01, 0.23)),
        "lower right": (0.975, 0.04, "right", "bottom", (0.64, 0.99, 0.01, 0.23)),
    }
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_span = max(x1 - x0, 1e-12)
    if log_y:
        ly0 = math.log10(max(y0, 1e-300))
        ly1 = math.log10(max(y1, 1e-299))
        ly_span = max(ly1 - ly0, 1e-12)
    else:
        y_span = max(y1 - y0, 1e-12)

    norm_pts: list[tuple[float, float]] = []
    for xs, ys in plotted_xy:
        for xv, yv in zip(xs, ys):
            if not (math.isfinite(float(xv)) and math.isfinite(float(yv))):
                continue
            nx = (float(xv) - x0) / x_span
            if log_y:
                if float(yv) <= 0.0:
                    continue
                ny = (math.log10(float(yv)) - ly0) / ly_span
            else:
                ny = (float(yv) - y0) / y_span
            norm_pts.append((nx, ny))

    best_name = preferred[0]
    best_score = float("inf")
    for name in preferred:
        _, _, _, _, (bx0, bx1, by0, by1) = corner_specs[name]
        hits = sum(1 for nx, ny in norm_pts if bx0 <= nx <= bx1 and by0 <= ny <= by1)
        if hits < best_score:
            best_score = hits
            best_name = name
    px, py, ha, va, _ = corner_specs[best_name]
    return best_name, px, py, ha, va


# ---------------------------------------------------------------------------
# Convergence policy & segment helpers (preserving broken lines across failures)
# ---------------------------------------------------------------------------


def apply_convergence_policy(
    values: np.ndarray,
    statuses: Sequence[str],
    policy: str = "all_independent",
) -> np.ndarray:
    """Filter plotted values according to the configured convergence policy.

    - ``"all_independent"``: retains every independently ``"converged"`` point; non-converged
      points become ``NaN`` so plotting breaks lines across failures without bridging.
    - ``"stop_after_first_failure"``: masks all points at and after the first non-converged
      coupling point (while leaving stored raw cache records completely intact).
    """
    arr = np.array(values, dtype=np.float64, copy=True)
    if arr.shape[0] != len(statuses):
        raise ValueError(
            f"Length mismatch between values ({arr.shape[0]}) and statuses ({len(statuses)})."
        )

    pol = policy.strip().lower()
    if pol not in ("all_independent", "stop_after_first_failure"):
        raise ValueError(
            f"Unknown convergence policy {policy!r}. Expected 'all_independent' or 'stop_after_first_failure'."
        )

    conv_mask = np.array([st == POINT_STATUS_CONVERGED for st in statuses], dtype=bool)
    arr[~conv_mask] = np.nan

    if pol == "stop_after_first_failure":
        fail_indices = np.nonzero(~conv_mask)[0]
        if fail_indices.size > 0:
            arr[int(fail_indices[0]) :] = np.nan

    return arr


def contiguous_valid_segments(
    gs: np.ndarray,
    vals: np.ndarray,
    *,
    require_positive: bool = False,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split ``(gs, vals)`` into contiguous valid segments so lines NEVER bridge failed points.

    When ``require_positive=True`` (logarithmic error axes), values ``<= 0`` are excluded
    purely at the visualization layer without altering stored numerical arrays or connecting
    across failed gaps.
    """
    valid = np.isfinite(vals)
    if require_positive:
        valid = valid & (vals > 0.0)
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    start: int | None = None
    for idx, ok in enumerate(valid):
        if ok and start is None:
            start = idx
        elif not ok and start is not None:
            segments.append((gs[start:idx], vals[start:idx]))
            start = None
    if start is not None:
        segments.append((gs[start:], vals[start:]))
    return segments


def _extract_ed_series(ed: CachedEDData, level: int) -> tuple[np.ndarray, np.ndarray, bool]:
    if level not in ed.energies_by_level:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), False
    e_arr = ed.energies_by_level[level]
    mask = ed.converged & np.isfinite(e_arr)
    all_conv = int(np.count_nonzero(mask)) == int(ed.g_values.size)
    return ed.g_values[mask], e_arr[mask], all_conv


def compute_common_plot_mask(
    runs: Sequence[CachedRunData],
    ed_ref: CachedEDData,
    level: int,
    convergence_policy: str,
) -> tuple[np.ndarray, bool]:
    """Return ``(common_mask, domains_differ)`` over all eligible runs supporting ``level``."""
    n_g = ed_ref.g_values.shape[0]
    eligible = [
        r for r in runs if (r.decoupled_max_level is None) or (level <= r.decoupled_max_level)
    ]
    if len(eligible) < 2 or level not in ed_ref.energies_by_level:
        return np.zeros(n_g, dtype=bool), False

    ed_ok = ed_ref.converged & np.isfinite(ed_ref.energies_by_level[level])
    per_run: list[np.ndarray] = []
    common = ed_ok.copy()
    for r in eligible:
        raw_e = r.energies_by_level.get(level)
        if raw_e is None:
            m = np.zeros(n_g, dtype=bool)
        else:
            filt = apply_convergence_policy(raw_e, r.statuses, convergence_policy)
            m = np.isfinite(filt) & ed_ok
        per_run.append(m)
        common &= m

    domains_differ = any(not np.array_equal(m, per_run[0]) for m in per_run[1:])
    return common, domains_differ


# ---------------------------------------------------------------------------
# Individual figure renderers
# ---------------------------------------------------------------------------


def _plot_energy_figure(
    *,
    level: int,
    omega: float,
    ed_ref: CachedEDData,
    series: list[tuple[str, CachedRunData, tuple[str, object, float, str]]],
    g_min: float,
    g_max: float,
    inset_enabled: bool,
    inset_g_range: tuple[float, float],
    convergence_policy: str,
    fig_dir: Path,
    stem: str,
    figure_format: str,
    png_dpi: int,
    is_direct_comparison: bool = False,
) -> Path | None:
    """Render a journal-quality energy figure E_level(g) with broken lines across failed points."""
    fig, ax = plt.subplots(figsize=_FIGSIZE)

    g_ed, e_ed, ed_all_conv = _extract_ed_series(ed_ref, level)
    sparse_grid = int(ed_ref.g_values.size) <= 22

    all_y_vals: list[float] = list(e_ed)
    plotted_series: list[tuple[str, np.ndarray, np.ndarray, tuple[str, object, float, str]]] = []
    plotted_runs: list[CachedRunData] = []

    for idx, (label, run_res, style) in enumerate(series):
        if run_res.decoupled_max_level is not None and level > run_res.decoupled_max_level:
            continue
        gs = np.asarray(run_res.g_values, dtype=np.float64)
        es = apply_convergence_policy(
            run_res.energies_by_level[level], run_res.statuses, convergence_policy
        )
        segs = contiguous_valid_segments(gs, es, require_positive=False)
        if not segs:
            continue
        color, linestyle, lw, marker = style
        for seg_i, (sg, se) in enumerate(segs):
            if sg.size == 1:
                ax.plot(
                    sg,
                    se,
                    label=label if seg_i == 0 else None,
                    color=color,
                    linestyle="None",
                    marker=marker,
                    markersize=5.2,
                    markeredgecolor="#222222",
                    markeredgewidth=0.5,
                    zorder=4 + idx,
                )
            else:
                ax.plot(
                    sg,
                    se,
                    label=label if seg_i == 0 else None,
                    color=color,
                    linestyle=linestyle,
                    linewidth=lw,
                    marker=marker if sparse_grid else None,
                    markersize=3.8 if sparse_grid else 0.0,
                    zorder=3 + idx,
                )
            all_y_vals.extend(float(v) for v in se)
        plotted_series.append((label, gs, es, style))
        plotted_runs.append(run_res)

    if not plotted_series and g_ed.size == 0:
        plt.close(fig)
        return None

    if g_ed.size > 0:
        ed_label = "ED" if ed_all_conv else rf"ED ($g \leq {g_ed[-1]:.2f}$)"
        ax.plot(g_ed, e_ed, label=ed_label, **_ED_STYLE)

    ax.set_xlabel(r"$g$", fontsize=13.0)
    ax.set_ylabel(rf"$E_{level}$", fontsize=13.0)
    ax.set_xlim(g_min, g_max)

    if all_y_vals:
        y_lo, y_hi = min(all_y_vals), max(all_y_vals)
        span = max(y_hi - y_lo, 0.2)
        ax.set_ylim(y_lo - 0.07 * span, y_hi + 0.14 * span)

    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(axis="both", which="major", labelsize=11.0, length=5.5, width=0.85, top=True, right=True)
    ax.tick_params(axis="both", which="minor", length=3.0, width=0.60, top=True, right=True)
    ax.grid(False)

    leg = ax.legend(
        loc="upper left",
        fontsize=8.9,
        frameon=True,
        handlelength=2.3,
        borderpad=0.38,
        labelspacing=0.32,
    )
    leg.get_frame().set_linewidth(0.65)
    leg.set_zorder(12)

    # Optional single zoom inset (strictly data-driven, no artificial divergence markers)
    inset_drawn = False
    in_g_min, in_g_max = inset_g_range
    if inset_enabled and in_g_min >= g_min and in_g_max <= g_max and plotted_series:
        inset_y: list[float] = []
        if g_ed.size > 0:
            ed_mask = (g_ed >= in_g_min) & (g_ed <= in_g_max)
            inset_y.extend(float(v) for v in e_ed[ed_mask])
        for _, gs, es, _ in plotted_series:
            in_mask = (gs >= in_g_min) & (gs <= in_g_max) & np.isfinite(es)
            inset_y.extend(float(v) for v in es[in_mask])

        if len(inset_y) >= 2:
            inset_drawn = True
            ax_in = ax.inset_axes([0.55, 0.11, 0.41, 0.36])
            ax_in.set_facecolor("#f7f7f7")
            for idx, (_, gs, es, style) in enumerate(plotted_series):
                color, linestyle, lw, marker = style
                for sg, se in contiguous_valid_segments(gs, es, require_positive=False):
                    if sg.size == 1:
                        ax_in.plot(
                            sg,
                            se,
                            color=color,
                            linestyle="None",
                            marker=marker,
                            markersize=3.6,
                            zorder=3 + idx,
                        )
                    else:
                        ax_in.plot(
                            sg,
                            se,
                            color=color,
                            linestyle=linestyle,
                            linewidth=float(lw) * 0.9,
                            zorder=3 + idx,
                        )
            if g_ed.size > 0:
                ax_in.plot(
                    g_ed,
                    e_ed,
                    color=_ED_STYLE["color"],
                    linestyle=_ED_STYLE["linestyle"],
                    linewidth=1.45,
                    zorder=10,
                )
            iy_lo, iy_hi = min(inset_y), max(inset_y)
            iy_span = max(iy_hi - iy_lo, 1e-3)
            ax_in.set_xlim(in_g_min, in_g_max)
            ax_in.set_ylim(iy_lo - 0.14 * iy_span, iy_hi + 0.14 * iy_span)
            ax_in.xaxis.set_minor_locator(AutoMinorLocator())
            ax_in.yaxis.set_minor_locator(AutoMinorLocator())
            ax_in.tick_params(
                axis="both", which="major", labelsize=8.2, length=3.8, width=0.70, top=True, right=True
            )
            ax_in.tick_params(
                axis="both", which="minor", length=2.2, width=0.50, top=True, right=True
            )

    # Mandatory compact parameter annotation from cached metadata (Part H1 / H4)
    ann_text = build_energy_annotation(
        omega,
        plotted_runs if plotted_runs else [r for _, r, _ in series],
        is_direct_comparison=is_direct_comparison,
    )
    if inset_drawn:
        _place_annotation_box(ax, ann_text, x=0.52, y=0.965, ha="center", va="top")
    else:
        _place_annotation_box(ax, ann_text, x=0.97, y=0.045, ha="right", va="bottom")

    return _save_fig(fig, fig_dir, stem, figure_format=figure_format, png_dpi=png_dpi)


def _plot_error_figure(
    *,
    level: int,
    omega: float,
    kind: str,  # "abs" or "rel"
    error_y_scale: str,  # "linear" or "log"
    series: list[tuple[str, CachedRunData, tuple[str, object, float, str]]],
    g_min: float,
    g_max: float,
    convergence_policy: str,
    fig_dir: Path,
    stem: str,
    figure_format: str,
    png_dpi: int,
    domain_mask: np.ndarray | None = None,
    is_direct_comparison: bool = False,
) -> Path | None:
    """Render a CUT-vs-ED error figure (linear default or log) without mutating stored error arrays."""
    scale = _validate_error_y_scale(error_y_scale)
    require_pos = scale == "log"

    fig, ax = plt.subplots(figsize=_FIGSIZE)

    y_vals: list[float] = []
    plotted_gs: list[float] = []
    plotted_xy: list[tuple[np.ndarray, np.ndarray]] = []
    plotted_runs: list[CachedRunData] = []
    any_plotted = False

    n_valid_points_hint = (
        int(np.count_nonzero(domain_mask))
        if domain_mask is not None
        else (int(series[0][1].g_values.size) if series else 0)
    )
    sparse_grid = n_valid_points_hint <= 22

    for idx, (label, run_res, style) in enumerate(series):
        if run_res.decoupled_max_level is not None and level > run_res.decoupled_max_level:
            continue
        raw_err = (
            run_res.abs_errors_by_level.get(level)
            if kind == "abs"
            else run_res.rel_errors_pct_by_level.get(level)
        )
        if raw_err is None:
            continue

        gs = np.asarray(run_res.g_values, dtype=np.float64)
        filtered = apply_convergence_policy(raw_err, run_res.statuses, convergence_policy)
        if domain_mask is not None:
            filtered = np.where(domain_mask, filtered, np.nan)
        # Visualization-only masking: exact zeros stay in linear mode and are masked only in log mode
        segs = contiguous_valid_segments(gs, filtered, require_positive=require_pos)
        if not segs:
            continue
        any_plotted = True
        plotted_runs.append(run_res)
        color, linestyle, lw, marker = style
        for seg_i, (sg, sv) in enumerate(segs):
            if sg.size == 1:
                ax.plot(
                    sg,
                    sv,
                    label=label if seg_i == 0 else None,
                    color=color,
                    linestyle="None",
                    marker=marker,
                    markersize=5.2,
                    markeredgecolor="#222222",
                    markeredgewidth=0.5,
                    zorder=4 + idx,
                )
            else:
                ax.plot(
                    sg,
                    sv,
                    label=label if seg_i == 0 else None,
                    color=color,
                    linestyle=linestyle,
                    linewidth=lw,
                    marker=marker if sparse_grid else None,
                    markersize=3.8 if sparse_grid else 0.0,
                    zorder=3 + idx,
                )
            y_vals.extend(float(v) for v in sv)
            plotted_gs.extend(float(x) for x in sg)
            plotted_xy.append((sg, sv))

    if not any_plotted:
        plt.close(fig)
        return None

    ax.set_xlabel(r"$g$", fontsize=13.0)
    if kind == "abs":
        ax.set_ylabel(rf"$|E_{level}^{{\mathrm{{CUT}}}} - E_{level}^{{\mathrm{{ED}}}}|$", fontsize=12.8)
    else:
        ax.set_ylabel(
            rf"$|E_{level}^{{\mathrm{{CUT}}}} - E_{level}^{{\mathrm{{ED}}}}| / |E_{level}^{{\mathrm{{ED}}}}|\;(\%)$",
            fontsize=12.4,
        )

    if domain_mask is not None and plotted_gs:
        x_lo = min(g_min, min(plotted_gs))
        x_hi = max(plotted_gs)
        if x_hi <= x_lo:
            x_hi = max(g_max, x_lo + 0.1)
        else:
            pad = 0.04 * (x_hi - x_lo)
            x_hi = min(g_max, x_hi + pad)
        ax.set_xlim(x_lo, x_hi)
    else:
        ax.set_xlim(g_min, g_max)

    if scale == "log":
        ax.set_yscale("log")
        y_lo = min(y_vals)
        y_hi = max(y_vals)
        lo_exp = math.floor(math.log10(max(y_lo, 1e-16))) - 0.35
        hi_exp = math.ceil(math.log10(max(y_hi, 1e-15))) + 0.55
        if hi_exp <= lo_exp + 0.5:
            hi_exp = lo_exp + 1.5
        ax.set_ylim(10.0**lo_exp, 10.0**hi_exp)
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=15))
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10).tolist(), numticks=100))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_yscale("linear")
        y_hi = max(y_vals) if y_vals else 1.0
        if y_hi <= 0.0:
            ax.set_ylim(-0.05, 1.0)
        else:
            ax.set_ylim(-0.025 * y_hi, y_hi * 1.24)
        sf = ScalarFormatter(useMathText=True)
        sf.set_powerlimits((-2, 3))
        ax.yaxis.set_major_formatter(sf)
        ax.yaxis.set_minor_locator(AutoMinorLocator())

    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(axis="both", which="major", labelsize=11.0, length=5.5, width=0.85, top=True, right=True)
    ax.tick_params(axis="both", which="minor", length=3.0, width=0.60, top=True, right=True)
    ax.grid(False)

    # Place legend and parameter annotation in non-overlapping open corners
    if scale == "log":
        leg_loc = "lower right"
        ann_preferred = ("upper left", "upper center", "lower left", "upper right")
    else:
        leg_loc = "upper left"
        ann_preferred = ("upper center", "upper right", "lower right", "lower left")
        # For linear plots, pick the clearest region for the annotation (never colliding with upper left legend)
        _, ax_x, ax_y, ha, va = _pick_open_corner(
            ax, plotted_xy, log_y=False, preferred=ann_preferred
        )

    leg = ax.legend(
        loc=leg_loc,
        fontsize=8.9,
        frameon=True,
        handlelength=2.3,
        borderpad=0.38,
        labelspacing=0.32,
    )
    leg.get_frame().set_linewidth(0.65)
    leg.set_zorder(12)

    domain_scope = "common" if domain_mask is not None else "method_specific"
    common_cnt = int(np.count_nonzero(domain_mask)) if domain_mask is not None else None
    ann_text = build_error_annotation(
        omega,
        level,
        plotted_runs,
        domain_scope=domain_scope,
        is_direct_comparison=is_direct_comparison,
        common_point_count=common_cnt,
    )
    if scale == "log":
        _, ax_x, ax_y, ha, va = _pick_open_corner(
            ax, plotted_xy, log_y=True, preferred=ann_preferred
        )
    _place_annotation_box(ax, ann_text, x=ax_x, y=ax_y, ha=ha, va=va)

    return _save_fig(fig, fig_dir, stem, figure_format=figure_format, png_dpi=png_dpi)


def _plot_error_vs_order_figure(
    *,
    level: int,
    omega: float,
    kind: str,  # "abs" or "rel"
    error_y_scale: str,
    runs: list[CachedRunData],
    target_couplings: Sequence[float],
    convergence_policy: str,
    fig_dir: Path,
    stem: str,
    figure_format: str,
    png_dpi: int,
) -> Path | None:
    """Render optional error-vs-perturbative-order figure at exact cached coupling values."""
    scale = _validate_error_y_scale(error_y_scale)
    ordered = sorted(
        [r for r in runs if r.order is not None and (r.decoupled_max_level is None or level <= r.decoupled_max_level)],
        key=lambda r: int(r.order or 0),
    )
    if len(ordered) < 2:
        return None

    g_grid = np.asarray(ordered[0].g_values, dtype=np.float64)
    if g_grid.size == 0:
        return None

    # Match exact grid points (no interpolation!)
    matched_indices: list[tuple[int, float]] = []
    for g_req in target_couplings:
        diffs = np.abs(g_grid - float(g_req))
        best = int(np.argmin(diffs))
        if float(diffs[best]) <= 1e-9:
            g_val = float(g_grid[best])
            if all(idx != best for idx, _ in matched_indices):
                matched_indices.append((best, g_val))

    if not matched_indices:
        # Fallback to up to 3 exact positive grid points
        pos_idxs = [i for i, gv in enumerate(g_grid) if gv > 0.0]
        if not pos_idxs:
            return None
        picks = np.unique(np.linspace(0, len(pos_idxs) - 1, num=min(3, len(pos_idxs)), dtype=int))
        matched_indices = [(pos_idxs[int(p)], float(g_grid[pos_idxs[int(p)]])) for p in picks]

    fig, ax = plt.subplots(figsize=_FIGSIZE)
    y_vals: list[float] = []
    plotted_xy: list[tuple[np.ndarray, np.ndarray]] = []
    any_plotted = False

    for c_idx, (g_idx, g_val) in enumerate(matched_indices):
        xs: list[float] = []
        ys: list[float] = []
        for r in ordered:
            raw_err = (
                r.abs_errors_by_level.get(level)
                if kind == "abs"
                else r.rel_errors_pct_by_level.get(level)
            )
            if raw_err is None or g_idx >= raw_err.size:
                continue
            filt = apply_convergence_policy(raw_err, r.statuses, convergence_policy)
            val = float(filt[g_idx])
            if not math.isfinite(val):
                continue
            if scale == "log" and val <= 0.0:
                continue
            xs.append(float(r.order))
            ys.append(val)
        if not xs:
            continue
        any_plotted = True
        color, linestyle, lw, marker = _METHOD_STYLE_CYCLE[c_idx % len(_METHOD_STYLE_CYCLE)]
        x_arr = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(ys, dtype=np.float64)
        ax.plot(
            x_arr,
            y_arr,
            label=rf"$g = {g_val:g}$",
            color=color,
            linestyle=linestyle,
            linewidth=lw,
            marker=marker,
            markersize=5.2,
            zorder=3 + c_idx,
        )
        y_vals.extend(ys)
        plotted_xy.append((x_arr, y_arr))

    if not any_plotted:
        plt.close(fig)
        return None

    ax.set_xlabel("Perturbative order $O$", fontsize=13.0)
    if kind == "abs":
        ax.set_ylabel(rf"$|E_{level}^{{\mathrm{{CUT}}}} - E_{level}^{{\mathrm{{ED}}}}|$", fontsize=12.8)
    else:
        ax.set_ylabel(
            rf"$|E_{level}^{{\mathrm{{CUT}}}} - E_{level}^{{\mathrm{{ED}}}}| / |E_{level}^{{\mathrm{{ED}}}}|\;(\%)$",
            fontsize=12.4,
        )

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if scale == "log":
        ax.set_yscale("log")
        y_lo, y_hi = min(y_vals), max(y_vals)
        lo_exp = math.floor(math.log10(max(y_lo, 1e-16))) - 0.35
        hi_exp = math.ceil(math.log10(max(y_hi, 1e-15))) + 0.55
        if hi_exp <= lo_exp + 0.5:
            hi_exp = lo_exp + 1.5
        ax.set_ylim(10.0**lo_exp, 10.0**hi_exp)
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=15))
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10).tolist(), numticks=100))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_yscale("linear")
        y_hi = max(y_vals) if y_vals else 1.0
        ax.set_ylim(-0.025 * max(y_hi, 1e-12), max(y_hi * 1.18, 1e-12))
        sf = ScalarFormatter(useMathText=True)
        sf.set_powerlimits((-2, 3))
        ax.yaxis.set_major_formatter(sf)
        ax.yaxis.set_minor_locator(AutoMinorLocator())

    ax.tick_params(axis="both", which="major", labelsize=11.0, length=5.5, width=0.85, top=True, right=True)
    ax.tick_params(axis="both", which="minor", length=3.0, width=0.60, top=True, right=True)
    ax.grid(False)

    leg = ax.legend(loc="upper right", fontsize=8.9, frameon=True, handlelength=2.2, borderpad=0.38)
    leg.get_frame().set_linewidth(0.65)
    leg.set_zorder(12)

    ann_text = build_error_annotation(
        omega,
        level,
        ordered,
        domain_scope="method_specific",
        is_direct_comparison=False,
    )
    _, ax_x, ax_y, ha, va = _pick_open_corner(
        ax, plotted_xy, log_y=(scale == "log"), preferred=("lower left", "upper left", "lower right")
    )
    _place_annotation_box(ax, ann_text, x=ax_x, y=ax_y, ha=ha, va=va)

    return _save_fig(fig, fig_dir, stem, figure_format=figure_format, png_dpi=png_dpi)


def _compute_rod_xlim(res: CachedRunData) -> float:
    """Choose a readable flow-parameter window without squishing fast curves behind a slow outlier."""
    endpoints = [float(t.ell[-1]) for t in res.rod_trajectories if t.ell.size > 0]
    if not endpoints:
        return 10.0
    max_all = max(endpoints)
    if max_all <= 30.0:
        return float(np.ceil(max_all * 1.12))
    others = [e for e in endpoints if e <= 35.0]
    if others:
        return max(25.0, float(np.ceil(max(others) * 1.12)))
    return float(np.ceil(max_all * 1.08))


def _plot_rod_figure(
    *,
    omega: float,
    res: CachedRunData,
    rod_tol: float,
    div_limit: float,
    fig_dir: Path,
    stem: str,
    figure_format: str,
    png_dpi: int,
) -> Path | None:
    """Render a journal-quality Hamiltonian ROD(ell) figure with exact y-label 'ROD'."""
    fig, ax = plt.subplots(figsize=_FIGSIZE)

    has_unconverged = False
    any_plotted = False
    for idx, traj in enumerate(res.rod_trajectories):
        mask = np.isfinite(traj.ell) & np.isfinite(traj.rod_weighted) & (traj.rod_weighted > 0.0)
        ell_p = traj.ell[mask]
        rod_p = traj.rod_weighted[mask]
        if ell_p.size == 0:
            continue
        any_plotted = True

        color = _ROD_COLORS[idx % len(_ROD_COLORS)]
        if traj.status == POINT_STATUS_CONVERGED:
            ax.plot(
                ell_p,
                rod_p,
                color=color,
                linestyle="-",
                linewidth=1.65,
                label=rf"$g = {traj.g:g}$",
                zorder=3,
            )
            ax.scatter(
                [ell_p[-1]],
                [rod_p[-1]],
                color=color,
                marker="o",
                s=20,
                edgecolors="#222222",
                linewidths=0.45,
                zorder=5,
            )
        else:
            has_unconverged = True
            tag = "div." if traj.status == POINT_STATUS_DIVERGED else traj.status.replace("_", " ")
            ax.plot(
                ell_p,
                rod_p,
                color=color,
                linestyle="--",
                linewidth=1.85,
                label=rf"$g = {traj.g:g}$ ({tag})",
                zorder=4,
            )
            ax.scatter(
                [ell_p[-1]],
                [rod_p[-1]],
                color=color,
                marker="X",
                s=42,
                edgecolors="#222222",
                linewidths=0.55,
                zorder=6,
            )

    if not any_plotted:
        plt.close(fig)
        return None

    ax.axhline(rod_tol, color="#333333", linestyle="--", linewidth=1.05, zorder=2)
    exp_str = f"{rod_tol:.0e}"
    ax.text(
        0.985,
        rod_tol * 1.45,
        exp_str,
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=8.6,
        color="#333333",
    )
    if has_unconverged:
        ax.axhline(div_limit, color="#8c1515", linestyle=":", linewidth=1.0, zorder=2)

    ax.set_yscale("log")
    ax.set_ylim(max(rod_tol * 0.2, 1e-12), max(div_limit * 4.0, 4e2) if has_unconverged else 4e1)
    ax.set_xlim(0.0, _compute_rod_xlim(res))

    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=15))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10).tolist(), numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="both", which="major", labelsize=11.0, length=5.5, width=0.85, top=True, right=True)
    ax.tick_params(axis="both", which="minor", length=3.0, width=0.60, top=True, right=True)
    ax.grid(False)

    ax.set_xlabel(r"$\ell$", fontsize=13.0)
    # Exact y-axis label per Part G & H3
    ax.set_ylabel("ROD", fontsize=13.0)

    n_curves = len(res.rod_trajectories)
    ncol = 2 if (has_unconverged or n_curves >= 8) else 1
    leg = ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.985, 0.91 if has_unconverged else 0.975),
        ncol=ncol,
        fontsize=8.4,
        borderpad=0.38,
        handlelength=1.9,
        columnspacing=0.85,
    )
    leg.get_frame().set_linewidth(0.65)
    leg.set_zorder(12)

    # Compact parameter annotation in lower-left open region above rod_tol line (Part H3)
    _place_annotation_box(
        ax,
        build_rod_annotation(omega, res),
        x=0.025,
        y=0.145,
        ha="left",
        va="bottom",
    )

    return _save_fig(fig, fig_dir, stem, figure_format=figure_format, png_dpi=png_dpi)


# ---------------------------------------------------------------------------
# Figure generation planning & provenance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FigurePlanItem:
    """Single planned figure file before rendering."""

    category: str
    stem: str
    filename: str
    description: str


@dataclass(frozen=True)
class FigurePlan:
    """Summary of all figures that will be generated for a cached dataset."""

    figure_format: str
    png_dpi: int
    error_y_scale: str
    error_domain_mode: str
    warning_threshold: int
    items: tuple[FigurePlanItem, ...]

    @property
    def total_files(self) -> int:
        return len(self.items)

    @property
    def counts_by_category(self) -> dict[str, int]:
        counts = {
            "energy": 0,
            "error_vs_g": 0,
            "error_vs_order": 0,
            "rod": 0,
            "direct_comparisons": 0,
        }
        for item in self.items:
            counts[item.category] = counts.get(item.category, 0) + 1
        return counts

    @property
    def exceeds_warning_threshold(self) -> bool:
        return self.total_files > self.warning_threshold


def format_figure_plan(plan: FigurePlan) -> str:
    """Format a concise human-readable figure generation plan for CLI output."""
    counts = plan.counts_by_category
    fmt_tag = (
        f"{plan.figure_format.upper()} (dpi={plan.png_dpi})"
        if plan.figure_format == "png"
        else plan.figure_format.upper()
    )
    lines = [
        f"Figure generation plan ({fmt_tag}, error_y_scale={plan.error_y_scale}, error_domain={plan.error_domain_mode}):",
        f"  energy             : {counts['energy']}",
        f"  error_vs_g         : {counts['error_vs_g']}",
        f"  error_vs_order     : {counts['error_vs_order']}",
        f"  rod                : {counts['rod']}",
        f"  direct_comparisons : {counts['direct_comparisons']}",
        f"  total files        : {plan.total_files}",
    ]
    if plan.exceeds_warning_threshold:
        lines.append(
            f"  WARNING: Planned figure count ({plan.total_files}) exceeds "
            f"FIGURE_COUNT_WARNING_THRESHOLD ({plan.warning_threshold}). "
            f"Use PLOT_SELECTION or ERROR_DOMAIN_MODE to reduce output if desired."
        )
    return "\n".join(lines)


def _resolve_direct_comparisons(data: CachedBenchmarkData) -> list[CachedDirectComparison]:
    """Resolve active direct comparison groups without duplicating identical member sets."""
    if data.direct_comparisons:
        out: list[CachedDirectComparison] = []
        seen_sets: set[frozenset[str]] = set()
        for dc in data.direct_comparisons:
            valid_members = tuple(m for m in dc.members if m in data.run_results)
            if len(valid_members) >= 2:
                key = frozenset(valid_members)
                if key not in seen_sets:
                    out.append(CachedDirectComparison(name=dc.name, members=valid_members))
                    seen_sets.add(key)
        return out

    # Backward compatibility for legacy Milestone 8.1/8.2 caches: derive cleanly & deduplicate
    derived: list[CachedDirectComparison] = []
    seen_sets = set()

    groups: dict[str, list[str]] = defaultdict(list)
    for res in data.run_results.values():
        if res.comparison_group is not None:
            groups[res.comparison_group].append(res.run_id)
    for grp_name, member_ids in groups.items():
        if len(member_ids) >= 2:
            key = frozenset(member_ids)
            if key not in seen_sets:
                derived.append(CachedDirectComparison(name=grp_name, members=tuple(member_ids)))
                seen_sets.add(key)

    omax_pairs: dict[str, list[str]] = defaultdict(list)
    for res in data.run_results.values():
        if res.omax_pair_key is not None:
            omax_pairs[res.omax_pair_key].append(res.run_id)
    for pkey, member_ids in omax_pairs.items():
        if len(member_ids) >= 2:
            key = frozenset(member_ids)
            if key not in seen_sets:
                clean_name = pkey.replace("_omax_cmp", "_OMAX_comparison")
                derived.append(CachedDirectComparison(name=clean_name, members=tuple(member_ids)))
                seen_sets.add(key)

    return derived


def _primary_runs_for_plot(data: CachedBenchmarkData) -> list[CachedRunData]:
    primary_sweep = [res for res in data.run_results.values() if res.source == "primary_sweep"]
    primary_omax_only = [
        res
        for res in data.run_results.values()
        if res.source == "primary_omax" and res.omax_pair_key is None
    ]
    out = primary_sweep + primary_omax_only
    out.sort(key=lambda r: (-(r.order or 0), r.run_id))
    return out


def _effective_plot_selection(data: CachedBenchmarkData) -> dict[str, bool]:
    sel = {
        "energy": True,
        "error_vs_g": bool(data.generate_error_plots),
        "error_vs_order": False,
        "rod": True,
        "direct_comparisons": True,
    }
    if isinstance(data.plot_selection, Mapping):
        for k, v in data.plot_selection.items():
            if k in sel:
                sel[k] = bool(v)
    return sel


def _should_emit_error_domains(
    runs: Sequence[CachedRunData],
    ed_ref: CachedEDData,
    level: int,
    convergence_policy: str,
    error_domain_mode: str,
) -> tuple[bool, bool, np.ndarray | None]:
    """Decide whether to emit method-specific and/or common-domain error plots.

    Returns ``(emit_method_specific, emit_common, common_mask)``.
    """
    eligible = [
        r for r in runs if (r.decoupled_max_level is None) or (level <= r.decoupled_max_level)
    ]
    if len(eligible) < 2:
        # Single run: method-specific IS the only domain
        return True, False, None

    common_mask, _ = compute_common_plot_mask(eligible, ed_ref, level, convergence_policy)
    has_common = bool(np.any(common_mask))

    if error_domain_mode == "common":
        if has_common:
            return False, True, common_mask
        return True, False, None
    if error_domain_mode == "method_specific":
        return True, False, None
    # "both"
    return True, has_common, (common_mask if has_common else None)


def _provenance_entry(
    *,
    filename: str,
    category: str,
    figure_format: str,
    data: CachedBenchmarkData,
    runs: Sequence[CachedRunData],
    legend_labels: Sequence[str],
    level: int | None = None,
    error_kind: str | None = None,
    error_y_scale: str | None = None,
    domain_scope: str | None = None,
    g_range: tuple[float, float] | None = None,
    num_grid_points: int | None = None,
) -> dict[str, Any]:
    uids = list(dict.fromkeys(r.source_run_uid or data.run_uid for r in runs))
    fps = list(dict.fromkeys(r.source_config_fingerprint or data.config_fingerprint for r in runs))
    entry: dict[str, Any] = {
        "filename": filename,
        "category": category,
        "figure_format": figure_format,
        "omega": float(data.omega),
        "source_run_uids": uids,
        "source_config_fingerprints": fps,
        "coupling_grid": {
            "g_min": float(g_range[0]) if g_range is not None else float(data.g_min),
            "g_max": float(g_range[1]) if g_range is not None else float(data.g_max),
            "num_points": int(num_grid_points)
            if num_grid_points is not None
            else int(data.ed_reference.g_values.size),
        },
        "runs": [
            {
                "run_id": r.run_id,
                "legend_label": lbl,
                "generator": r.generator_name,
                "truncation": r.truncation_name,
                "order": r.order,
                "omax": dict(r.omax_info),
            }
            for r, lbl in zip(runs, legend_labels)
        ],
    }
    if level is not None:
        entry["energy_level"] = int(level)
    if error_kind is not None:
        entry["error_kind"] = error_kind
    if error_y_scale is not None:
        entry["error_y_scale"] = error_y_scale
    if domain_scope is not None:
        entry["domain_scope"] = domain_scope
    return entry


class BenchmarkPlotter:
    """Generates user-selected, journal-quality figures strictly from cached numerical results."""

    def _coerce_data(self, data_or_result: Any) -> CachedBenchmarkData:
        if isinstance(data_or_result, CachedBenchmarkData):
            return data_or_result
        if hasattr(data_or_result, "to_cached_data"):
            return data_or_result.to_cached_data()
        raise TypeError(
            f"BenchmarkPlotter expects CachedBenchmarkData or BenchmarkResult, "
            f"got {type(data_or_result).__name__}."
        )

    def plan_figures(self, data_or_result: Any) -> FigurePlan:
        """Compute the exact list and category counts of figures that ``plot_all`` will produce."""
        data = self._coerce_data(data_or_result)
        fmt, dpi = _validate_plot_format_args(data.figure_format, data.png_dpi)
        scale = _validate_error_y_scale(data.error_y_scale)
        domain_mode = _validate_error_domain_mode(data.error_domain_mode)
        sel = _effective_plot_selection(data)

        items: list[FigurePlanItem] = []

        # 1. Primary sweep figures
        primary_runs = _primary_runs_for_plot(data)
        if primary_runs:
            for level in data.energy_levels:
                if not any(
                    r.decoupled_max_level is None or level <= r.decoupled_max_level
                    for r in primary_runs
                ):
                    continue
                if sel["energy"]:
                    stem = f"E{level}_vs_g"
                    items.append(
                        FigurePlanItem("energy", stem, f"{stem}.{fmt}", f"Primary energy E_{level}(g)")
                    )
                if sel["error_vs_g"]:
                    emit_ms, emit_cm, _ = _should_emit_error_domains(
                        primary_runs, data.ed_reference, level, data.convergence_policy, domain_mode
                    )
                    if emit_ms:
                        for kind in ("abs", "rel"):
                            stem = f"E{level}_{kind}_error_vs_g"
                            items.append(
                                FigurePlanItem(
                                    "error_vs_g",
                                    stem,
                                    f"{stem}.{fmt}",
                                    f"Primary E_{level} {kind} error (method-specific)",
                                )
                            )
                    if emit_cm:
                        for kind in ("abs", "rel"):
                            stem = f"E{level}_common_domain_{kind}_error_vs_g"
                            items.append(
                                FigurePlanItem(
                                    "error_vs_g",
                                    stem,
                                    f"{stem}.{fmt}",
                                    f"Primary E_{level} {kind} error (common domain)",
                                )
                            )
                if sel["error_vs_order"]:
                    ordered_lvl = [
                        r
                        for r in primary_runs
                        if r.order is not None
                        and (r.decoupled_max_level is None or level <= r.decoupled_max_level)
                    ]
                    if len(ordered_lvl) >= 2:
                        for kind in ("abs", "rel"):
                            stem = f"E{level}_{kind}_error_vs_order"
                            items.append(
                                FigurePlanItem(
                                    "error_vs_order",
                                    stem,
                                    f"{stem}.{fmt}",
                                    f"Primary E_{level} {kind} error vs order",
                                )
                            )

        # 2. Direct comparisons (deduplicated)
        if sel["direct_comparisons"]:
            for dc in _resolve_direct_comparisons(data):
                cmp_runs = [data.run_results[m] for m in dc.members]
                for level in data.energy_levels:
                    eligible = [
                        r
                        for r in cmp_runs
                        if r.decoupled_max_level is None or level <= r.decoupled_max_level
                    ]
                    if not eligible:
                        continue
                    stem_e = f"E{level}_compare_{dc.name}"
                    items.append(
                        FigurePlanItem(
                            "direct_comparisons",
                            stem_e,
                            f"{stem_e}.{fmt}",
                            f"Direct comparison '{dc.name}' E_{level}(g)",
                        )
                    )
                    if sel["error_vs_g"] or data.generate_error_plots:
                        emit_ms, emit_cm, _ = _should_emit_error_domains(
                            eligible, data.ed_reference, level, data.convergence_policy, domain_mode
                        )
                        if emit_ms:
                            for kind in ("abs", "rel"):
                                stem_err = f"E{level}_compare_{dc.name}_{kind}_error"
                                items.append(
                                    FigurePlanItem(
                                        "direct_comparisons",
                                        stem_err,
                                        f"{stem_err}.{fmt}",
                                        f"Direct comparison '{dc.name}' E_{level} {kind} error",
                                    )
                                )
                        if emit_cm:
                            for kind in ("abs", "rel"):
                                stem_err = f"E{level}_compare_{dc.name}_common_domain_{kind}_error"
                                items.append(
                                    FigurePlanItem(
                                        "direct_comparisons",
                                        stem_err,
                                        f"{stem_err}.{fmt}",
                                        f"Direct comparison '{dc.name}' E_{level} {kind} error (common domain)",
                                    )
                                )

        # 3. ROD figures
        if sel["rod"]:
            for run_id, res in data.run_results.items():
                if not res.rod_trajectories:
                    continue
                stem = f"ROD_{run_id}_vs_ell"
                items.append(
                    FigurePlanItem("rod", stem, f"{stem}.{fmt}", f"ROD(ell) for {run_id}")
                )

        return FigurePlan(
            figure_format=fmt,
            png_dpi=dpi,
            error_y_scale=scale,
            error_domain_mode=domain_mode,
            warning_threshold=int(data.figure_count_warning_threshold),
            items=tuple(items),
        )

    def plot_all(
        self,
        data_or_result: Any,
        *,
        update_manifest: bool = True,
        emit_warning: bool = True,
    ) -> list[Path]:
        """Generate all planned figures in ONE selected format and write figure_metadata.json."""
        data = self._coerce_data(data_or_result)
        fmt, dpi = _validate_plot_format_args(data.figure_format, data.png_dpi)
        scale = _validate_error_y_scale(data.error_y_scale)
        domain_mode = _validate_error_domain_mode(data.error_domain_mode)
        sel = _effective_plot_selection(data)

        plan = self.plan_figures(data)
        if emit_warning and plan.exceeds_warning_threshold:
            warnings.warn(
                f"Generating {plan.total_files} {fmt.upper()} figures exceeds "
                f"FIGURE_COUNT_WARNING_THRESHOLD={plan.warning_threshold}. "
                f"Adjust PLOT_SELECTION or ERROR_DOMAIN_MODE to reduce output.",
                UserWarning,
                stacklevel=2,
            )

        _configure_matplotlib()
        fig_dir = data.figures_dir
        fig_dir.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        fig_records: list[dict[str, Any]] = []

        # --------------------------------------------------------------
        # 1. Primary sweep energy, error_vs_g, and optional error_vs_order
        # --------------------------------------------------------------
        primary_runs = _primary_runs_for_plot(data)
        if primary_runs:
            prim_labels = _deduplicate_legend_labels(primary_runs, for_primary_sweep=True)
            series_main = [
                (lbl, r, _order_style(r.order, idx))
                for idx, (lbl, r) in enumerate(zip(prim_labels, primary_runs))
            ]
            for level in data.energy_levels:
                eligible_prim = [
                    (lbl, r, st)
                    for lbl, r, st in series_main
                    if r.decoupled_max_level is None or level <= r.decoupled_max_level
                ]
                if not eligible_prim:
                    continue
                e_runs = [r for _, r, _ in eligible_prim]
                e_lbls = [lbl for lbl, _, _ in eligible_prim]

                if sel["energy"]:
                    out = _plot_energy_figure(
                        level=level,
                        omega=data.omega,
                        ed_ref=data.ed_reference,
                        series=eligible_prim,
                        g_min=data.g_min,
                        g_max=data.g_max,
                        inset_enabled=data.energy_inset_enabled,
                        inset_g_range=data.energy_inset_g_range,
                        convergence_policy=data.convergence_policy,
                        fig_dir=fig_dir,
                        stem=f"E{level}_vs_g",
                        figure_format=fmt,
                        png_dpi=dpi,
                        is_direct_comparison=False,
                    )
                    if out is not None:
                        saved.append(out)
                        fig_records.append(
                            _provenance_entry(
                                filename=out.name,
                                category="energy",
                                figure_format=fmt,
                                data=data,
                                runs=e_runs,
                                legend_labels=e_lbls,
                                level=level,
                            )
                        )

                if sel["error_vs_g"]:
                    emit_ms, emit_cm, common_mask = _should_emit_error_domains(
                        e_runs, data.ed_reference, level, data.convergence_policy, domain_mode
                    )
                    if emit_ms:
                        for kind in ("abs", "rel"):
                            out = _plot_error_figure(
                                level=level,
                                omega=data.omega,
                                kind=kind,
                                error_y_scale=scale,
                                series=eligible_prim,
                                g_min=data.g_min,
                                g_max=data.g_max,
                                convergence_policy=data.convergence_policy,
                                fig_dir=fig_dir,
                                stem=f"E{level}_{kind}_error_vs_g",
                                figure_format=fmt,
                                png_dpi=dpi,
                                domain_mask=None,
                                is_direct_comparison=False,
                            )
                            if out is not None:
                                saved.append(out)
                                fig_records.append(
                                    _provenance_entry(
                                        filename=out.name,
                                        category="error_vs_g",
                                        figure_format=fmt,
                                        data=data,
                                        runs=e_runs,
                                        legend_labels=e_lbls,
                                        level=level,
                                        error_kind=kind,
                                        error_y_scale=scale,
                                        domain_scope="method_specific",
                                    )
                                )
                    if emit_cm and common_mask is not None:
                        cm_gs = data.ed_reference.g_values[common_mask]
                        cm_range = (float(cm_gs[0]), float(cm_gs[-1])) if cm_gs.size > 0 else None
                        for kind in ("abs", "rel"):
                            out = _plot_error_figure(
                                level=level,
                                omega=data.omega,
                                kind=kind,
                                error_y_scale=scale,
                                series=eligible_prim,
                                g_min=data.g_min,
                                g_max=data.g_max,
                                convergence_policy=data.convergence_policy,
                                fig_dir=fig_dir,
                                stem=f"E{level}_common_domain_{kind}_error_vs_g",
                                figure_format=fmt,
                                png_dpi=dpi,
                                domain_mask=common_mask,
                                is_direct_comparison=False,
                            )
                            if out is not None:
                                saved.append(out)
                                fig_records.append(
                                    _provenance_entry(
                                        filename=out.name,
                                        category="error_vs_g",
                                        figure_format=fmt,
                                        data=data,
                                        runs=e_runs,
                                        legend_labels=e_lbls,
                                        level=level,
                                        error_kind=kind,
                                        error_y_scale=scale,
                                        domain_scope="common",
                                        g_range=cm_range,
                                        num_grid_points=int(cm_gs.size),
                                    )
                                )

                if sel["error_vs_order"]:
                    for kind in ("abs", "rel"):
                        out = _plot_error_vs_order_figure(
                            level=level,
                            omega=data.omega,
                            kind=kind,
                            error_y_scale=scale,
                            runs=e_runs,
                            target_couplings=data.error_vs_order_couplings,
                            convergence_policy=data.convergence_policy,
                            fig_dir=fig_dir,
                            stem=f"E{level}_{kind}_error_vs_order",
                            figure_format=fmt,
                            png_dpi=dpi,
                        )
                        if out is not None:
                            saved.append(out)
                            fig_records.append(
                                _provenance_entry(
                                    filename=out.name,
                                    category="error_vs_order",
                                    figure_format=fmt,
                                    data=data,
                                    runs=e_runs,
                                    legend_labels=e_lbls,
                                    level=level,
                                    error_kind=kind,
                                    error_y_scale=scale,
                                    domain_scope="method_specific",
                                )
                            )

        # --------------------------------------------------------------
        # 2. Deduplicated Direct Comparisons (energy + error)
        # --------------------------------------------------------------
        if sel["direct_comparisons"]:
            for dc in _resolve_direct_comparisons(data):
                cmp_runs = [data.run_results[m] for m in dc.members]
                cmp_labels = _deduplicate_legend_labels(cmp_runs, for_primary_sweep=False)
                cmp_styles = {
                    r.run_id: _METHOD_STYLE_CYCLE[idx % len(_METHOD_STYLE_CYCLE)]
                    for idx, r in enumerate(cmp_runs)
                }
                for level in data.energy_levels:
                    eligible_cmp = [
                        (lbl, r, cmp_styles[r.run_id])
                        for lbl, r in zip(cmp_labels, cmp_runs)
                        if r.decoupled_max_level is None or level <= r.decoupled_max_level
                    ]
                    if not eligible_cmp:
                        continue
                    c_runs = [r for _, r, _ in eligible_cmp]
                    c_lbls = [lbl for lbl, _, _ in eligible_cmp]

                    out_e = _plot_energy_figure(
                        level=level,
                        omega=data.omega,
                        ed_ref=data.ed_reference,
                        series=eligible_cmp,
                        g_min=data.g_min,
                        g_max=data.g_max,
                        inset_enabled=False,
                        inset_g_range=data.energy_inset_g_range,
                        convergence_policy=data.convergence_policy,
                        fig_dir=fig_dir,
                        stem=f"E{level}_compare_{dc.name}",
                        figure_format=fmt,
                        png_dpi=dpi,
                        is_direct_comparison=True,
                    )
                    if out_e is not None:
                        saved.append(out_e)
                        fig_records.append(
                            _provenance_entry(
                                filename=out_e.name,
                                category="direct_comparisons",
                                figure_format=fmt,
                                data=data,
                                runs=c_runs,
                                legend_labels=c_lbls,
                                level=level,
                            )
                        )

                    if sel["error_vs_g"] or data.generate_error_plots:
                        emit_ms, emit_cm, grp_common = _should_emit_error_domains(
                            c_runs, data.ed_reference, level, data.convergence_policy, domain_mode
                        )
                        if emit_ms:
                            for kind in ("abs", "rel"):
                                out_err = _plot_error_figure(
                                    level=level,
                                    omega=data.omega,
                                    kind=kind,
                                    error_y_scale=scale,
                                    series=eligible_cmp,
                                    g_min=data.g_min,
                                    g_max=data.g_max,
                                    convergence_policy=data.convergence_policy,
                                    fig_dir=fig_dir,
                                    stem=f"E{level}_compare_{dc.name}_{kind}_error",
                                    figure_format=fmt,
                                    png_dpi=dpi,
                                    domain_mask=None,
                                    is_direct_comparison=True,
                                )
                                if out_err is not None:
                                    saved.append(out_err)
                                    fig_records.append(
                                        _provenance_entry(
                                            filename=out_err.name,
                                            category="direct_comparisons",
                                            figure_format=fmt,
                                            data=data,
                                            runs=c_runs,
                                            legend_labels=c_lbls,
                                            level=level,
                                            error_kind=kind,
                                            error_y_scale=scale,
                                            domain_scope="method_specific",
                                        )
                                    )
                        if emit_cm and grp_common is not None:
                            cm_gs = data.ed_reference.g_values[grp_common]
                            cm_range = (
                                (float(cm_gs[0]), float(cm_gs[-1])) if cm_gs.size > 0 else None
                            )
                            for kind in ("abs", "rel"):
                                out_err = _plot_error_figure(
                                    level=level,
                                    omega=data.omega,
                                    kind=kind,
                                    error_y_scale=scale,
                                    series=eligible_cmp,
                                    g_min=data.g_min,
                                    g_max=data.g_max,
                                    convergence_policy=data.convergence_policy,
                                    fig_dir=fig_dir,
                                    stem=f"E{level}_compare_{dc.name}_common_domain_{kind}_error",
                                    figure_format=fmt,
                                    png_dpi=dpi,
                                    domain_mask=grp_common,
                                    is_direct_comparison=True,
                                )
                                if out_err is not None:
                                    saved.append(out_err)
                                    fig_records.append(
                                        _provenance_entry(
                                            filename=out_err.name,
                                            category="direct_comparisons",
                                            figure_format=fmt,
                                            data=data,
                                            runs=c_runs,
                                            legend_labels=c_lbls,
                                            level=level,
                                            error_kind=kind,
                                            error_y_scale=scale,
                                            domain_scope="common",
                                            g_range=cm_range,
                                            num_grid_points=int(cm_gs.size),
                                        )
                                    )

        # --------------------------------------------------------------
        # 3. Independent Hamiltonian ROD figures per configured run
        # --------------------------------------------------------------
        if sel["rod"]:
            for run_id, res in data.run_results.items():
                if not res.rod_trajectories:
                    continue
                out_rod = _plot_rod_figure(
                    omega=data.omega,
                    res=res,
                    rod_tol=data.rod_tol,
                    div_limit=data.div_limit,
                    fig_dir=fig_dir,
                    stem=f"ROD_{run_id}_vs_ell",
                    figure_format=fmt,
                    png_dpi=dpi,
                )
                if out_rod is not None:
                    saved.append(out_rod)
                    fig_records.append(
                        _provenance_entry(
                            filename=out_rod.name,
                            category="rod",
                            figure_format=fmt,
                            data=data,
                            runs=[res],
                            legend_labels=[format_method_legend_label(res)],
                            num_grid_points=len(res.rod_trajectories),
                        )
                    )

        # --------------------------------------------------------------
        # 4. Write figure provenance metadata inside figures_dir (Part H5)
        # --------------------------------------------------------------
        meta_payload: dict[str, Any] = {
            "output_name": data.output_name,
            "source_run_uid": data.run_uid,
            "source_config_fingerprint": data.config_fingerprint,
            "figure_format": fmt,
            "png_dpi": dpi if fmt == "png" else None,
            "error_y_scale": scale,
            "error_domain_mode": domain_mode,
            "convergence_policy": data.convergence_policy,
            "plot_selection": dict(sel),
            "planned_counts_by_category": plan.counts_by_category,
            "generated_file_count": len(saved),
            "figures": fig_records,
        }
        (fig_dir / FIGURE_METADATA_FILENAME).write_text(
            json.dumps(meta_payload, indent=2), encoding="utf-8"
        )

        # Optionally update manifest["figure_generation"] ONLY when explicitly enabled
        # (never modifies benchmark_results.npz, cache_metadata.json, config.json, or scientific descriptors).
        manifest_path = data.results_dir / "manifest.json"
        if update_manifest and manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["figure_generation"] = {
                "status": "completed",
                "figure_format": fmt,
                "png_dpi": dpi if fmt == "png" else None,
                "error_y_scale": scale,
                "error_domain_mode": domain_mode,
                "convergence_policy": data.convergence_policy,
                "plot_selection": dict(sel),
                "num_files": len(saved),
                "figures": [f"figures/{data.output_name}/{p.name}" for p in saved],
                "metadata_file": f"figures/{data.output_name}/{FIGURE_METADATA_FILENAME}",
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return saved
