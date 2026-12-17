"""Cache-backed, publication-quality LaTeX plotter for DeepCUT energies, absolute errors, and ROD.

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
import shutil
from typing import Any, Mapping, Sequence
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter, ScalarFormatter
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
_DEEPCUT_ORDER_TYPES = ("deepcut_order", "perturbative_order")


@dataclass(frozen=True)
class PlotStyleConfig:
    """Centralized publication typography, tick, linewidth, and figure-size settings."""

    use_tex: bool = True
    latex_preamble: str = r"\usepackage{mathptmx}"
    figsize: tuple[float, float] = (6.8, 4.9)
    rod_figsize: tuple[float, float] = (6.8, 4.9)
    axis_label_size: float = 13.5
    tick_label_size: float = 11.5
    legend_font_size: float = 10.5
    param_font_size: float = 10.5
    axes_linewidth: float = 0.9
    major_tick_length: float = 6.5
    major_tick_width: float = 0.9
    minor_tick_length: float = 3.5
    minor_tick_width: float = 0.7

    @classmethod
    def from_mapping(
        cls, raw: Mapping[str, Any] | None = None, *, use_tex: bool | None = None
    ) -> "PlotStyleConfig":
        base = cls()
        if not raw and use_tex is None:
            return base
        data: dict[str, Any] = {
            "use_tex": base.use_tex,
            "latex_preamble": base.latex_preamble,
            "figsize": base.figsize,
            "rod_figsize": base.rod_figsize,
            "axis_label_size": base.axis_label_size,
            "tick_label_size": base.tick_label_size,
            "legend_font_size": base.legend_font_size,
            "param_font_size": base.param_font_size,
            "axes_linewidth": base.axes_linewidth,
            "major_tick_length": base.major_tick_length,
            "major_tick_width": base.major_tick_width,
            "minor_tick_length": base.minor_tick_length,
            "minor_tick_width": base.minor_tick_width,
        }
        if raw:
            unknown = set(raw.keys()) - set(data.keys())
            if unknown:
                raise ValueError(
                    f"Unknown PLOT_STYLE keys {sorted(unknown)}. Allowed: {sorted(data.keys())}."
                )
            for k, v in raw.items():
                if k in ("figsize", "rod_figsize"):
                    data[k] = (float(v[0]), float(v[1]))
                elif k == "use_tex":
                    if not isinstance(v, bool):
                        raise ValueError(f"PLOT_STYLE['use_tex'] must be bool, got {v!r}.")
                    data[k] = v
                elif k == "latex_preamble":
                    data[k] = str(v)
                else:
                    data[k] = float(v)
        if use_tex is not None:
            data["use_tex"] = bool(use_tex)
        return cls(**data)


# Colorblind-safe Okabe-Ito / Tol-inspired deterministic palette for DeepCUT orders
# Format: (color, linestyle, linewidth, marker)
_ORDER_PALETTE: dict[int, tuple[str, object, float, str]] = {
    1: ("#66a61e", ":", 1.9, "v"),
    2: ("#D55E00", "-.", 2.0, "s"),
    3: ("#CC79A7", "--", 2.0, "^"),
    4: ("#0072B2", "-", 2.3, "o"),
    5: ("#009E73", (0, (5, 1.4)), 2.1, "D"),
    6: ("#E69F00", (0, (2.2, 1.1)), 2.1, "P"),
    7: ("#882255", (0, (5, 1.4, 1.2, 1.4)), 2.1, "X"),
    8: ("#332288", "-", 2.0, "*"),
}

# Distinct color + linestyle + marker styles for direct multi-method / variant comparisons
_METHOD_STYLE_CYCLE: list[tuple[str, object, float, str]] = [
    ("#0072B2", "-", 2.2, "o"),
    ("#D55E00", "--", 2.1, "s"),
    ("#009E73", "-.", 2.1, "^"),
    ("#882255", (0, (5, 1.4, 1.2, 1.4)), 2.1, "D"),
    ("#E69F00", ":", 2.2, "P"),
    ("#CC79A7", (0, (3.5, 1.3)), 2.1, "v"),
    ("#332288", "--", 2.0, "X"),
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
    "linewidth": 1.7,
    "zorder": 10,
}


def _order_style(order: int | None, fallback_idx: int) -> tuple[str, object, float, str]:
    if order is not None and order in _ORDER_PALETTE:
        return _ORDER_PALETTE[order]
    return _METHOD_STYLE_CYCLE[fallback_idx % len(_METHOD_STYLE_CYCLE)]


def _tex_escape(text: str) -> str:
    """Escape bare underscores for safe LaTeX text rendering."""
    return text.replace("_", r"\_")


def _configure_matplotlib(style: PlotStyleConfig) -> None:
    """Configure Matplotlib with real LaTeX rendering (raising clearly if LaTeX is absent)."""
    if style.use_tex and shutil.which("latex") is None:
        raise RuntimeError(
            "LaTeX rendering (USE_TEX=True) was requested, but no 'latex' executable was found "
            "on PATH. Install a TeX distribution (e.g., texlive-latex-base + texlive-fonts-recommended "
            "+ dvipng) or explicitly set USE_TEX = False in benchmark_config.py / --no-tex. "
            "Silent fallback to mathtext is intentionally disabled."
        )

    plt.rcParams.update(
        {
            "text.usetex": style.use_tex,
            "text.latex.preamble": style.latex_preamble if style.use_tex else "",
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.linewidth": style.axes_linewidth,
            "axes.labelsize": style.axis_label_size,
            "xtick.labelsize": style.tick_label_size,
            "ytick.labelsize": style.tick_label_size,
            "legend.fontsize": style.legend_font_size,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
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
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    else:
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Metadata-driven DeepCUT label & frameless parameter annotation builders
# ---------------------------------------------------------------------------


def format_generator_short(run: CachedRunData) -> str:
    """Return a concise, unambiguous generator label derived solely from cached metadata."""
    gname = run.generator_name.strip()
    if gname.startswith("Wegner(truncate_generator="):
        val = gname.split("=", 1)[1].rstrip(")")
        return f"Wegner(trunc={val})"
    return gname


def format_truncation_base(run: CachedRunData) -> str:
    """Return a concise DeepCUT-accurate truncation label from cached metadata."""
    tname = run.truncation_name.strip()
    if " + DeepCUTOmax(" in tname:
        tname = tname.split(" + DeepCUTOmax(", 1)[0].strip()
    if run.truncation_type in _DEEPCUT_ORDER_TYPES:
        return "DeepCUT"
    if tname.startswith("Degree(max_degree="):
        deg = tname.split("=", 1)[1].rstrip(")")
        return f"Degree({deg})"
    if tname.startswith("BandWidth(max_band="):
        bw = tname.split("=", 1)[1].rstrip(")")
        return f"BandWidth({bw})"
    return _tex_escape(tname)


def format_omax_short(run: CachedRunData, *, latex: bool = False) -> str | None:
    """Return concise O_max-pruned DeepCUT descriptor if enabled on this run, else None."""
    omax = run.omax_info or {}
    if not omax.get("enabled", False):
        return None
    if omax.get("target_qp") is not None:
        qp = omax["target_qp"]
        return rf"$O_{{\max}}$-pruned ($\mathrm{{qp}}={qp}$)" if latex else f"O_max-pruned (qp={qp})"
    tmonos = omax.get("target_monomials")
    if tmonos:
        return (
            rf"$O_{{\max}}$-pruned ({len(tmonos)} targets)"
            if latex
            else f"O_max-pruned ({len(tmonos)} targets)"
        )
    return r"$O_{\max}$-pruned" if latex else "O_max-pruned"


def format_method_legend_label(
    run: CachedRunData,
    *,
    for_primary_sweep: bool = False,
    latex: bool = False,
) -> str:
    """Build an unambiguous DeepCUT legend label directly from cached run metadata.

    Examples:
      - Primary DeepCUT order sweep: ``"Order 4"``, ``"Order 6 (O_max-pruned, qp=1)"``
      - Direct comparison: ``"MKU, Order 6 (Full-basis)"``,
        ``"MKU, Order 6 (O_max-pruned, qp=1)"``, ``"Reduced(qp=1), Order 7 (Full-basis)"``,
        ``"Wegner(trunc=True), Degree(4)"``
    """
    omax_str = format_omax_short(run, latex=latex)
    is_order_trunc = run.truncation_type in _DEEPCUT_ORDER_TYPES and run.order is not None

    if for_primary_sweep and is_order_trunc:
        if omax_str is not None:
            return f"Order {run.order} ({omax_str})"
        return f"Order {run.order}"

    gen_s = format_generator_short(run)
    if is_order_trunc:
        if omax_str is not None:
            return f"{gen_s}, Order {run.order} ({omax_str})"
        return f"{gen_s}, Order {run.order} (Full-basis)"

    trunc_s = format_truncation_base(run)
    if omax_str is not None:
        return f"{gen_s}, {trunc_s} ({omax_str})"
    return f"{gen_s}, {trunc_s}"


def _deduplicate_legend_labels(
    runs: Sequence[CachedRunData],
    *,
    for_primary_sweep: bool = False,
    latex: bool = False,
) -> list[str]:
    raw_labels = [
        format_method_legend_label(r, for_primary_sweep=for_primary_sweep, latex=latex)
        for r in runs
    ]
    counts: dict[str, int] = {}
    for lbl in raw_labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    out: list[str] = []
    for r, lbl in zip(runs, raw_labels):
        if counts[lbl] > 1:
            rid_safe = _tex_escape(r.run_id) if latex else r.run_id
            out.append(f"{lbl} [{rid_safe}]")
        else:
            out.append(lbl)
    return out


def _summarize_orders(runs: Sequence[CachedRunData], *, latex: bool = False) -> str | None:
    orders = sorted({r.order for r in runs if r.order is not None})
    if not orders:
        return None
    if len(orders) == 1:
        return rf"$\mathrm{{Order}} = {orders[0]}$" if latex else f"Order = {orders[0]}"
    if orders == list(range(orders[0], orders[-1] + 1)):
        return (
            rf"$\mathrm{{Order}} = {orders[0]}\text{{--}}{orders[-1]}$"
            if False
            else (f"Order {orders[0]}--{orders[-1]}" if latex else f"Order {orders[0]}-{orders[-1]}")
        )
    joined = ", ".join(str(o) for o in orders)
    return f"Order {joined}"


def build_energy_annotation(
    omega: float,
    runs: Sequence[CachedRunData],
    *,
    is_direct_comparison: bool = False,
    latex: bool = True,
) -> str:
    """Build clean frameless DeepCUT parameter annotation for Energy figures from cached metadata."""
    lines: list[str] = []
    gens = list(dict.fromkeys(format_generator_short(r) for r in runs))
    truncs = list(dict.fromkeys(format_truncation_base(r) for r in runs))
    omaxes = list(dict.fromkeys(format_omax_short(r, latex=latex) for r in runs))

    if is_direct_comparison:
        line1 = rf"$\omega = {omega:g}$"
        if len(gens) == 1:
            line1 += f", {gens[0]}"
        lines.append(line1)
        if len(truncs) == 1:
            ord_s = _summarize_orders(runs, latex=latex)
            if truncs[0] == "DeepCUT" and ord_s:
                lines.append(f"DeepCUT ({ord_s})")
            else:
                lines.append(truncs[0])
        else:
            lines.append("DeepCUT")
        return "\n".join(lines)

    gen_part = gens[0] if len(gens) == 1 else "Multiple generators"
    lines.append(rf"$\omega = {omega:g}$, {gen_part}")
    trunc_part = truncs[0] if len(truncs) == 1 else "Multiple truncations"
    ord_s = _summarize_orders(runs, latex=latex)
    if trunc_part == "DeepCUT" and ord_s:
        if len(omaxes) == 1 and omaxes[0] is not None:
            lines.append(f"DeepCUT ({ord_s}), {omaxes[0]}")
        else:
            lines.append(f"Full-basis DeepCUT ({ord_s})")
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
    is_direct_comparison: bool = False,
    latex: bool = True,
) -> str:
    """Build clean frameless DeepCUT parameter annotation for Absolute Error figures."""
    gens = list(dict.fromkeys(format_generator_short(r) for r in runs))
    truncs = list(dict.fromkeys(format_truncation_base(r) for r in runs))
    omaxes = list(dict.fromkeys(format_omax_short(r, latex=latex) for r in runs))

    lines: list[str] = [rf"$\omega = {omega:g}$, $E_{level}$"]
    if not is_direct_comparison:
        gen_part = gens[0] if len(gens) == 1 else "Multiple generators"
        trunc_part = truncs[0] if len(truncs) == 1 else "Multiple truncations"
        ord_s = _summarize_orders(runs, latex=latex)
        if trunc_part == "DeepCUT" and ord_s:
            if len(omaxes) == 1 and omaxes[0] is not None:
                lines.append(f"{gen_part}, DeepCUT ({ord_s})")
                lines.append(omaxes[0])
            else:
                lines.append(f"{gen_part}, Full-basis DeepCUT ({ord_s})")
        else:
            spec_line = f"{gen_part}, {trunc_part}"
            if len(omaxes) == 1 and omaxes[0] is not None:
                spec_line += f", {omaxes[0]}"
            lines.append(spec_line)
    elif len(gens) == 1 and len(truncs) == 1:
        ord_s = _summarize_orders(runs, latex=latex)
        if truncs[0] == "DeepCUT" and ord_s:
            lines.append(f"{gens[0]}, DeepCUT ({ord_s})")
        else:
            lines.append(f"{gens[0]}, {truncs[0]}")
    else:
        lines.append("DeepCUT")
    return "\n".join(lines)


def build_rod_annotation(omega: float, run: CachedRunData, *, latex: bool = True) -> str:
    """Build clean frameless DeepCUT parameter annotation for ROD figures (omega, order, variant)."""
    gen_s = format_generator_short(run)
    omax_s = format_omax_short(run, latex=latex)
    lines: list[str] = [rf"$\omega = {omega:g}$, {gen_s}"]
    if run.truncation_type in _DEEPCUT_ORDER_TYPES and run.order is not None:
        if omax_s is not None:
            lines.append(rf"DeepCUT, $\mathrm{{Order}} = {run.order}$")
            lines.append(omax_s)
        else:
            lines.append(rf"Full-basis DeepCUT, $\mathrm{{Order}} = {run.order}$")
    else:
        trunc_s = format_truncation_base(run)
        lines.append(f"{trunc_s}, {omax_s}" if omax_s else trunc_s)
    return "\n".join(lines)


def _place_frameless_annotation(
    ax: plt.Axes,
    text: str,
    *,
    x: float,
    y: float,
    ha: str,
    va: str,
    fontsize: float,
) -> None:
    """Draw a frameless in-axes parameter annotation (NO surrounding box)."""
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        multialignment=ha if ha in ("left", "center", "right") else "left",
        fontsize=fontsize,
        color="#111111",
        linespacing=1.35,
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
        "upper left": (0.03, 0.96, "left", "top", (0.01, 0.38, 0.76, 0.99)),
        "upper center": (0.52, 0.96, "center", "top", (0.33, 0.71, 0.76, 0.99)),
        "upper right": (0.97, 0.96, "right", "top", (0.62, 0.99, 0.76, 0.99)),
        "lower left": (0.03, 0.05, "left", "bottom", (0.01, 0.38, 0.01, 0.25)),
        "lower right": (0.97, 0.05, "right", "bottom", (0.62, 0.99, 0.01, 0.25)),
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
    """Filter plotted values according to the configured convergence policy."""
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
    """Split ``(gs, vals)`` into contiguous valid segments so lines NEVER bridge failed points."""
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
    """Return ``(common_mask, domains_differ)`` over eligible runs supporting ``level``.

    Retained for quantitative audit/diagnostic utilities; ordinary error plots display
    each run's own valid converged points without masking other curves.
    """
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


def _style_ticks(ax: plt.Axes, style: PlotStyleConfig) -> None:
    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        labelsize=style.tick_label_size,
        length=style.major_tick_length,
        width=style.major_tick_width,
        top=True,
        right=True,
        pad=4.0,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=style.minor_tick_length,
        width=style.minor_tick_width,
        top=True,
        right=True,
    )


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
    style: PlotStyleConfig,
    is_direct_comparison: bool = False,
) -> Path | None:
    """Render a publication-quality DeepCUT energy figure E_level(g) with frameless labels."""
    fig, ax = plt.subplots(figsize=style.figsize)

    g_ed, e_ed, ed_all_conv = _extract_ed_series(ed_ref, level)
    sparse_grid = int(ed_ref.g_values.size) <= 22

    all_y_vals: list[float] = list(e_ed)
    plotted_series: list[tuple[str, np.ndarray, np.ndarray, tuple[str, object, float, str]]] = []
    plotted_runs: list[CachedRunData] = []

    for idx, (label, run_res, st) in enumerate(series):
        if run_res.decoupled_max_level is not None and level > run_res.decoupled_max_level:
            continue
        gs = np.asarray(run_res.g_values, dtype=np.float64)
        es = apply_convergence_policy(
            run_res.energies_by_level[level], run_res.statuses, convergence_policy
        )
        segs = contiguous_valid_segments(gs, es, require_positive=False)
        if not segs:
            continue
        color, linestyle, lw, marker = st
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
        plotted_series.append((label, gs, es, st))
        plotted_runs.append(run_res)

    if not plotted_series and g_ed.size == 0:
        plt.close(fig)
        return None

    if g_ed.size > 0:
        ed_label = "ED" if ed_all_conv else rf"ED ($g \leq {g_ed[-1]:.2f}$)"
        ax.plot(g_ed, e_ed, label=ed_label, **_ED_STYLE)

    ax.set_xlabel(r"$g$", fontsize=style.axis_label_size)
    ax.set_ylabel(rf"$E_{level}$", fontsize=style.axis_label_size)
    ax.set_xlim(g_min, g_max)

    if all_y_vals:
        y_lo, y_hi = min(all_y_vals), max(all_y_vals)
        span = max(y_hi - y_lo, 0.2)
        ax.set_ylim(y_lo - 0.07 * span, y_hi + 0.16 * span)

    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    _style_ticks(ax, style)
    ax.grid(False)

    # Frameless legend (Part A2)
    leg = ax.legend(
        loc="upper left",
        fontsize=style.legend_font_size,
        frameon=False,
        handlelength=2.2,
        handletextpad=0.5,
        labelspacing=0.35,
    )
    leg.set_zorder(12)

    # Optional zoom inset ONLY when enabled and scientifically helpful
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
            ax_in.set_facecolor("#f8f8f8")
            for idx, (_, gs, es, st) in enumerate(plotted_series):
                color, linestyle, lw, marker = st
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
                axis="both", which="major", direction="in", labelsize=8.8, length=4.0, width=0.75, top=True, right=True
            )
            ax_in.tick_params(
                axis="both", which="minor", direction="in", length=2.2, width=0.55, top=True, right=True
            )

    # Frameless DeepCUT parameter annotation from cached metadata (Part A2 / C)
    ann_text = build_energy_annotation(
        omega,
        plotted_runs if plotted_runs else [r for _, r, _ in series],
        is_direct_comparison=is_direct_comparison,
        latex=style.use_tex,
    )
    if inset_drawn:
        _place_frameless_annotation(
            ax, ann_text, x=0.54, y=0.96, ha="center", va="top", fontsize=style.param_font_size
        )
    else:
        _place_frameless_annotation(
            ax, ann_text, x=0.97, y=0.05, ha="right", va="bottom", fontsize=style.param_font_size
        )

    return _save_fig(fig, fig_dir, stem, figure_format=figure_format, png_dpi=png_dpi)


def _plot_abs_error_figure(
    *,
    level: int,
    omega: float,
    error_y_scale: str,  # "linear" or "log"
    series: list[tuple[str, CachedRunData, tuple[str, object, float, str]]],
    g_min: float,
    g_max: float,
    convergence_policy: str,
    fig_dir: Path,
    stem: str,
    figure_format: str,
    png_dpi: int,
    style: PlotStyleConfig,
    is_direct_comparison: bool = False,
) -> Path | None:
    """Render an absolute-error figure |E_n^DeepCUT - E_n^ED| (linear default or log).

    Each curve displays its own valid converged data points on the coupling grid
    (breaking lines across failed points; never masking another order's valid points).
    """
    scale = _validate_error_y_scale(error_y_scale)
    require_pos = scale == "log"

    fig, ax = plt.subplots(figsize=style.figsize)

    y_vals: list[float] = []
    plotted_xy: list[tuple[np.ndarray, np.ndarray]] = []
    plotted_runs: list[CachedRunData] = []
    any_plotted = False

    n_grid_pts = int(series[0][1].g_values.size) if series else 0
    sparse_grid = n_grid_pts <= 22

    for idx, (label, run_res, st) in enumerate(series):
        if run_res.decoupled_max_level is not None and level > run_res.decoupled_max_level:
            continue
        raw_err = run_res.abs_errors_by_level.get(level)
        if raw_err is None:
            continue

        gs = np.asarray(run_res.g_values, dtype=np.float64)
        filtered = apply_convergence_policy(raw_err, run_res.statuses, convergence_policy)
        # Visualization-only masking: exact zeros stay in linear mode and are masked only in log mode
        segs = contiguous_valid_segments(gs, filtered, require_positive=require_pos)
        if not segs:
            continue
        any_plotted = True
        plotted_runs.append(run_res)
        color, linestyle, lw, marker = st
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
            plotted_xy.append((sg, sv))

    if not any_plotted:
        plt.close(fig)
        return None

    ax.set_xlabel(r"$g$", fontsize=style.axis_label_size)
    ax.set_ylabel(
        rf"$|E_{level}^{{\mathrm{{DeepCUT}}}} - E_{level}^{{\mathrm{{ED}}}}|$",
        fontsize=style.axis_label_size,
    )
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
    _style_ticks(ax, style)
    ax.grid(False)

    # Frameless legend & frameless annotation in non-overlapping open corners
    if scale == "log":
        leg_loc = "lower right"
        ann_preferred = ("upper left", "upper center", "lower left", "upper right")
    else:
        leg_loc = "upper left"
        ann_preferred = ("upper center", "upper right", "lower right", "lower left")

    leg = ax.legend(
        loc=leg_loc,
        fontsize=style.legend_font_size,
        frameon=False,
        handlelength=2.2,
        handletextpad=0.5,
        labelspacing=0.35,
    )
    leg.set_zorder(12)

    ann_text = build_error_annotation(
        omega,
        level,
        plotted_runs,
        is_direct_comparison=is_direct_comparison,
        latex=style.use_tex,
    )
    _, ax_x, ax_y, ha, va = _pick_open_corner(
        ax, plotted_xy, log_y=(scale == "log"), preferred=ann_preferred
    )
    _place_frameless_annotation(
        ax, ann_text, x=ax_x, y=ax_y, ha=ha, va=va, fontsize=style.param_font_size
    )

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
    style: PlotStyleConfig,
) -> Path | None:
    """Render a clean publication-quality ROD(ell) figure: no inset, frameless legend & annotation."""
    fig, ax = plt.subplots(figsize=style.rod_figsize)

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
                linewidth=1.75,
                label=rf"$g = {traj.g:g}$",
                zorder=3,
            )
            ax.scatter(
                [ell_p[-1]],
                [rod_p[-1]],
                color=color,
                marker="o",
                s=22,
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
                linewidth=1.9,
                label=rf"$g = {traj.g:g}$ ({tag})",
                zorder=4,
            )
            ax.scatter(
                [ell_p[-1]],
                [rod_p[-1]],
                color=color,
                marker="X",
                s=44,
                edgecolors="#222222",
                linewidths=0.55,
                zorder=6,
            )

    if not any_plotted:
        plt.close(fig)
        return None

    ax.axhline(rod_tol, color="#333333", linestyle="--", linewidth=1.0, zorder=2)
    exp_val = int(round(math.log10(rod_tol))) if rod_tol > 0 else -8
    tol_txt = rf"$10^{{{exp_val}}}$" if math.isclose(rod_tol, 10.0**exp_val, rel_tol=1e-6) else f"{rod_tol:.0e}"
    ax.text(
        0.985,
        rod_tol * 1.5,
        tol_txt,
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=style.tick_label_size - 2.0,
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
    _style_ticks(ax, style)
    ax.grid(False)

    ax.set_xlabel(r"$\ell$", fontsize=style.axis_label_size)
    ax.set_ylabel(r"$\mathrm{ROD}(\ell)$", fontsize=style.axis_label_size)

    # Frameless legend (Part A2 & A3)
    n_curves = len(res.rod_trajectories)
    ncol = 2 if (has_unconverged or n_curves >= 8) else 1
    leg = ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.985, 0.90 if has_unconverged else 0.975),
        ncol=ncol,
        fontsize=max(style.legend_font_size - 1.2, 8.5),
        frameon=False,
        handlelength=1.8,
        handletextpad=0.45,
        columnspacing=0.85,
        labelspacing=0.30,
    )
    leg.set_zorder(12)

    # Frameless parameter annotation in open lower-left or lower-right region (Part A2 & A3)
    rod_xy = [
        (t.ell[np.isfinite(t.ell) & np.isfinite(t.rod_weighted) & (t.rod_weighted > 0.0)],
         t.rod_weighted[np.isfinite(t.ell) & np.isfinite(t.rod_weighted) & (t.rod_weighted > 0.0)])
        for t in res.rod_trajectories
    ]
    _, ax_x, ax_y, ha, va = _pick_open_corner(
        ax, rod_xy, log_y=True, preferred=("lower left", "lower right")
    )
    # Keep comfortably above the horizontal rod_tol dashed line & 10^-8 label
    y_place = 0.145 if ha == "left" else 0.22
    _place_frameless_annotation(
        ax,
        build_rod_annotation(omega, res, latex=style.use_tex),
        x=ax_x,
        y=y_place,
        ha=ha,
        va="bottom",
        fontsize=style.param_font_size,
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
    use_tex: bool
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
    tex_tag = "LaTeX" if plan.use_tex else "mathtext"
    lines = [
        f"Figure generation plan ({fmt_tag}, {tex_tag}, error_y_scale={plan.error_y_scale}, abs-error only):",
        f"  energy             : {counts['energy']}",
        f"  error_vs_g         : {counts['error_vs_g']}",
        f"  rod                : {counts['rod']}",
        f"  direct_comparisons : {counts['direct_comparisons']}",
        f"  total files        : {plan.total_files}",
    ]
    if plan.exceeds_warning_threshold:
        lines.append(
            f"  WARNING: Planned figure count ({plan.total_files}) exceeds "
            f"FIGURE_COUNT_WARNING_THRESHOLD ({plan.warning_threshold}). "
            f"Use PLOT_SELECTION to reduce output if desired."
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
        "rod": True,
        "direct_comparisons": True,
    }
    if isinstance(data.plot_selection, Mapping):
        for k, v in data.plot_selection.items():
            if k in sel:
                sel[k] = bool(v)
    return sel


def _provenance_entry(
    *,
    filename: str,
    category: str,
    figure_format: str,
    data: CachedBenchmarkData,
    runs: Sequence[CachedRunData],
    legend_labels: Sequence[str],
    level: int | None = None,
    error_y_scale: str | None = None,
    num_grid_points: int | None = None,
) -> dict[str, Any]:
    uids = list(dict.fromkeys(r.source_run_uid or data.run_uid for r in runs))
    fps = list(dict.fromkeys(r.source_config_fingerprint or data.config_fingerprint for r in runs))
    entry: dict[str, Any] = {
        "filename": filename,
        "category": category,
        "method": "DeepCUT",
        "figure_format": figure_format,
        "omega": float(data.omega),
        "source_run_uids": uids,
        "source_config_fingerprints": fps,
        "coupling_grid": {
            "g_min": float(data.g_min),
            "g_max": float(data.g_max),
            "num_points": int(num_grid_points)
            if num_grid_points is not None
            else int(data.ed_reference.g_values.size),
        },
        "runs": [
            {
                "run_id": r.run_id,
                "legend_label": lbl,
                "generator": r.generator_name,
                "truncation": (
                    f"DeepCUTOrder(order={r.order})"
                    if (r.truncation_type in _DEEPCUT_ORDER_TYPES and r.order is not None)
                    else r.truncation_name
                ),
                "deepcut_order": r.order,
                "variant": "O_max-pruned DeepCUT" if (r.omax_info or {}).get("enabled") else "Full-basis DeepCUT",
                "omax": dict(r.omax_info),
            }
            for r, lbl in zip(runs, legend_labels)
        ],
    }
    if level is not None:
        entry["energy_level"] = int(level)
    if error_y_scale is not None:
        entry["error_kind"] = "abs"
        entry["error_y_scale"] = error_y_scale
    return entry


class BenchmarkPlotter:
    """Generates publication-quality DeepCUT figures strictly from cached numerical results."""

    def _coerce_data(self, data_or_result: Any) -> CachedBenchmarkData:
        if isinstance(data_or_result, CachedBenchmarkData):
            return data_or_result
        if hasattr(data_or_result, "to_cached_data"):
            return data_or_result.to_cached_data()
        raise TypeError(
            f"BenchmarkPlotter expects CachedBenchmarkData or BenchmarkResult, "
            f"got {type(data_or_result).__name__}."
        )

    def _resolve_style(self, data: CachedBenchmarkData) -> PlotStyleConfig:
        return PlotStyleConfig.from_mapping(data.plot_style, use_tex=data.use_tex)

    def plan_figures(self, data_or_result: Any) -> FigurePlan:
        """Compute the exact list and category counts of figures that ``plot_all`` will produce."""
        data = self._coerce_data(data_or_result)
        fmt, dpi = _validate_plot_format_args(data.figure_format, data.png_dpi)
        scale = _validate_error_y_scale(data.error_y_scale)
        style = self._resolve_style(data)
        sel = _effective_plot_selection(data)

        items: list[FigurePlanItem] = []

        # 1. Primary sweep energy & absolute error figures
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
                        FigurePlanItem("energy", stem, f"{stem}.{fmt}", f"DeepCUT energy E_{level}(g)")
                    )
                if sel["error_vs_g"]:
                    stem = f"E{level}_abs_error_vs_g"
                    items.append(
                        FigurePlanItem(
                            "error_vs_g",
                            stem,
                            f"{stem}.{fmt}",
                            f"DeepCUT absolute error |E_{level}^DeepCUT - E_{level}^ED|",
                        )
                    )

        # 2. Direct comparisons (deduplicated; energy + absolute error only)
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
                        stem_err = f"E{level}_compare_{dc.name}_abs_error"
                        items.append(
                            FigurePlanItem(
                                "direct_comparisons",
                                stem_err,
                                f"{stem_err}.{fmt}",
                                f"Direct comparison '{dc.name}' E_{level} absolute error",
                            )
                        )

        # 3. ROD figures (no inset)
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
            use_tex=style.use_tex,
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
        style = self._resolve_style(data)
        sel = _effective_plot_selection(data)

        plan = self.plan_figures(data)
        if emit_warning and plan.exceeds_warning_threshold:
            warnings.warn(
                f"Generating {plan.total_files} {fmt.upper()} figures exceeds "
                f"FIGURE_COUNT_WARNING_THRESHOLD={plan.warning_threshold}. "
                f"Adjust PLOT_SELECTION to reduce output.",
                UserWarning,
                stacklevel=2,
            )

        _configure_matplotlib(style)
        fig_dir = data.figures_dir
        fig_dir.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        fig_records: list[dict[str, Any]] = []

        # --------------------------------------------------------------
        # 1. Primary DeepCUT sweep energy & absolute error figures
        # --------------------------------------------------------------
        primary_runs = _primary_runs_for_plot(data)
        if primary_runs:
            prim_labels_plot = _deduplicate_legend_labels(
                primary_runs, for_primary_sweep=True, latex=style.use_tex
            )
            prim_labels_plain = _deduplicate_legend_labels(
                primary_runs, for_primary_sweep=True, latex=False
            )
            series_main = [
                (lbl, r, _order_style(r.order, idx))
                for idx, (lbl, r) in enumerate(zip(prim_labels_plot, primary_runs))
            ]
            for level in data.energy_levels:
                eligible_pairs = [
                    (series_main[i], prim_labels_plain[i])
                    for i, r in enumerate(primary_runs)
                    if r.decoupled_max_level is None or level <= r.decoupled_max_level
                ]
                if not eligible_pairs:
                    continue
                eligible_prim = [p[0] for p in eligible_pairs]
                e_runs = [r for _, r, _ in eligible_prim]
                e_lbls_plain = [p[1] for p in eligible_pairs]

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
                        style=style,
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
                                legend_labels=e_lbls_plain,
                                level=level,
                            )
                        )

                if sel["error_vs_g"]:
                    out = _plot_abs_error_figure(
                        level=level,
                        omega=data.omega,
                        error_y_scale=scale,
                        series=eligible_prim,
                        g_min=data.g_min,
                        g_max=data.g_max,
                        convergence_policy=data.convergence_policy,
                        fig_dir=fig_dir,
                        stem=f"E{level}_abs_error_vs_g",
                        figure_format=fmt,
                        png_dpi=dpi,
                        style=style,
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
                                legend_labels=e_lbls_plain,
                                level=level,
                                error_y_scale=scale,
                            )
                        )

        # --------------------------------------------------------------
        # 2. Deduplicated Direct Comparisons (energy + absolute error)
        # --------------------------------------------------------------
        if sel["direct_comparisons"]:
            for dc in _resolve_direct_comparisons(data):
                cmp_runs = [data.run_results[m] for m in dc.members]
                cmp_labels_plot = _deduplicate_legend_labels(
                    cmp_runs, for_primary_sweep=False, latex=style.use_tex
                )
                cmp_labels_plain = _deduplicate_legend_labels(
                    cmp_runs, for_primary_sweep=False, latex=False
                )
                cmp_styles = {
                    r.run_id: _METHOD_STYLE_CYCLE[idx % len(_METHOD_STYLE_CYCLE)]
                    for idx, r in enumerate(cmp_runs)
                }
                for level in data.energy_levels:
                    eligible_pairs = [
                        ((cmp_labels_plot[i], r, cmp_styles[r.run_id]), cmp_labels_plain[i])
                        for i, r in enumerate(cmp_runs)
                        if r.decoupled_max_level is None or level <= r.decoupled_max_level
                    ]
                    if not eligible_pairs:
                        continue
                    eligible_cmp = [p[0] for p in eligible_pairs]
                    c_runs = [r for _, r, _ in eligible_cmp]
                    c_lbls_plain = [p[1] for p in eligible_pairs]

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
                        style=style,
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
                                legend_labels=c_lbls_plain,
                                level=level,
                            )
                        )

                    if sel["error_vs_g"] or data.generate_error_plots:
                        out_err = _plot_abs_error_figure(
                            level=level,
                            omega=data.omega,
                            error_y_scale=scale,
                            series=eligible_cmp,
                            g_min=data.g_min,
                            g_max=data.g_max,
                            convergence_policy=data.convergence_policy,
                            fig_dir=fig_dir,
                            stem=f"E{level}_compare_{dc.name}_abs_error",
                            figure_format=fmt,
                            png_dpi=dpi,
                            style=style,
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
                                    legend_labels=c_lbls_plain,
                                    level=level,
                                    error_y_scale=scale,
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
                    style=style,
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
                            legend_labels=[format_method_legend_label(res, latex=False)],
                            num_grid_points=len(res.rod_trajectories),
                        )
                    )

        # --------------------------------------------------------------
        # 4. Write figure provenance metadata inside figures_dir
        # --------------------------------------------------------------
        meta_payload: dict[str, Any] = {
            "output_name": data.output_name,
            "method": "DeepCUT",
            "source_run_uid": data.run_uid,
            "source_config_fingerprint": data.config_fingerprint,
            "figure_format": fmt,
            "png_dpi": dpi if fmt == "png" else None,
            "use_tex": style.use_tex,
            "error_y_scale": scale,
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
        manifest_path = data.results_dir / "manifest.json"
        if update_manifest and manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["figure_generation"] = {
                "status": "completed",
                "figure_format": fmt,
                "png_dpi": dpi if fmt == "png" else None,
                "use_tex": style.use_tex,
                "error_y_scale": scale,
                "convergence_policy": data.convergence_policy,
                "plot_selection": dict(sel),
                "num_files": len(saved),
                "figures": [f"figures/{data.output_name}/{p.name}" for p in saved],
                "metadata_file": f"figures/{data.output_name}/{FIGURE_METADATA_FILENAME}",
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return saved
