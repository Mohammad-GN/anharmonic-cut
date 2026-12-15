"""Compact compressed NPZ result cache and quantitative validation summary storage.

This module intentionally has ZERO imports from symbolic flow builders, ODE integrators,
or the Exact Diagonalization solver so plot-only entrypoints can load cached numerical
data cleanly without ever pulling in or invoking scientific computation engines.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

CACHE_SCHEMA_VERSION = "1.0"
CACHE_NPZ_FILENAME = "benchmark_results.npz"
CACHE_METADATA_FILENAME = "cache_metadata.json"
VALIDATION_SUMMARY_FILENAME = "validation_summary.json"

_CACHE_ERROR_Y_SCALES = ("linear", "log")
_CACHE_FIGURE_FORMATS = ("pdf", "png")
_CACHE_ERROR_DOMAIN_MODES = ("common", "method_specific", "both")
_CACHE_CONVERGENCE_POLICIES = ("all_independent", "stop_after_first_failure")
_CACHE_PLOT_CATEGORIES = (
    "energy",
    "error_vs_g",
    "error_vs_order",
    "rod",
    "direct_comparisons",
)
_CACHE_DEFAULT_PLOT_SELECTION: dict[str, bool] = {
    "energy": True,
    "error_vs_g": True,
    "error_vs_order": False,
    "rod": True,
    "direct_comparisons": True,
}
_CACHE_DEFAULT_ERROR_VS_ORDER_COUPLINGS: tuple[float, ...] = (0.25, 0.5, 1.0)

POINT_STATUS_CONVERGED = "converged"
POINT_STATUS_DIVERGED = "diverged"
POINT_STATUS_L_MAX_REACHED = "l_max_reached"
POINT_STATUS_INTEGRATOR_FAILED = "integrator_failed"
POINT_STATUS_NON_FINITE = "non_finite_solution"
POINT_STATUS_INVALID_SPECTRUM = "invalid_spectrum"
POINT_STATUS_NOT_RUN = "not_run"

VALID_POINT_STATUSES = (
    POINT_STATUS_CONVERGED,
    POINT_STATUS_DIVERGED,
    POINT_STATUS_L_MAX_REACHED,
    POINT_STATUS_INTEGRATOR_FAILED,
    POINT_STATUS_NON_FINITE,
    POINT_STATUS_INVALID_SPECTRUM,
    POINT_STATUS_NOT_RUN,
)


def downsample_rod_trajectory(
    ell: np.ndarray, rod_weighted: np.ndarray, max_points: int = 600
) -> tuple[np.ndarray, np.ndarray]:
    """Compactly downsample a ROD(ell) trajectory while preserving endpoints and log decay fidelity.

    If ``ell.size <= max_points``, returns exact float64 copies without modification.
    Otherwise selects indices covering the start, end, and uniform spacing across the
    curve so logarithmic ROD plots reproduce the full trajectory reliably in compact form.
    """
    ell_arr = np.asarray(ell, dtype=np.float64)
    rod_arr = np.asarray(rod_weighted, dtype=np.float64)
    n = ell_arr.shape[0]
    if n <= max_points or max_points < 2:
        return ell_arr.copy(), rod_arr.copy()

    # Combine uniform index samples with uniform log-ROD transition samples so sharp
    # blowups or rapid initial decay are preserved cleanly.
    half = max(2, max_points // 2)
    idx_uniform = np.linspace(0, n - 1, num=half, dtype=np.int64)

    with np.errstate(divide="ignore", invalid="ignore"):
        valid_pos = np.isfinite(rod_arr) & (rod_arr > 0.0)
        if np.count_nonzero(valid_pos) >= 2:
            log_r = np.zeros(n, dtype=np.float64)
            log_r[valid_pos] = np.log10(rod_arr[valid_pos])
            # Cumulative arc length in (normalized ell, normalized log_r)
            de = np.diff(ell_arr)
            dlr = np.diff(log_r)
            de_scale = max(float(np.max(np.abs(de))), 1e-12)
            dlr_scale = max(float(np.max(np.abs(dlr))), 1e-12)
            step_arc = np.hypot(de / de_scale, dlr / dlr_scale)
            cum_arc = np.concatenate(([0.0], np.cumsum(step_arc)))
            total_arc = float(cum_arc[-1])
            if total_arc > 0.0:
                targets = np.linspace(0.0, total_arc, num=max_points - half + 1)
                idx_arc = np.searchsorted(cum_arc, targets, side="left")
                idx_arc = np.clip(idx_arc, 0, n - 1).astype(np.int64)
            else:
                idx_arc = np.array([0, n - 1], dtype=np.int64)
        else:
            idx_arc = np.array([0, n - 1], dtype=np.int64)

    all_idx = np.unique(np.concatenate(([0, n - 1], idx_uniform, idx_arc)))
    if all_idx.size > max_points:
        pick = np.linspace(0, all_idx.size - 1, num=max_points, dtype=np.int64)
        idx = all_idx[np.unique(np.concatenate(([0, all_idx.size - 1], pick)))]
    else:
        idx = all_idx
    return ell_arr[idx].copy(), rod_arr[idx].copy()


@dataclass(frozen=True)
class CachedEDData:
    """Cached independent Exact Diagonalization reference arrays."""

    omega: float
    cutoffs: tuple[int, ...]
    tol: float
    levels: tuple[int, ...]
    g_values: np.ndarray
    converged: np.ndarray  # bool (N_g,)
    n_basis: np.ndarray  # int64 (N_g,)
    verified_through_max: np.ndarray  # bool (N_g,)
    energies_by_level: dict[int, np.ndarray]  # float64 (N_g,), NaN where unconverged
    cutoff_errors_by_level: dict[int, np.ndarray]  # float64 (N_g,)

    @property
    def converged_count(self) -> int:
        return int(np.count_nonzero(self.converged))

    @property
    def unconverged_couplings(self) -> list[float]:
        return [float(self.g_values[i]) for i in range(self.g_values.size) if not self.converged[i]]


@dataclass(frozen=True)
class CachedRODTrajectory:
    """Cached ROD_weighted(ell) trajectory for a single coupling value."""

    g: float
    status: str
    ell: np.ndarray
    rod_weighted: np.ndarray


@dataclass(frozen=True)
class CachedRunData:
    """Plot-ready and audit-ready numerical data for a single CUT benchmark run."""

    run_id: str
    display_label: str
    source: str
    comparison_group: str | None
    omax_pair_key: str | None
    generator_name: str
    generator_type: str
    generator_stability: str
    truncation_name: str
    truncation_type: str
    truncation_stability: str
    is_experimental: bool
    order: int | None
    variant: str
    omax_info: dict[str, Any]
    decoupled_max_level: int | None
    num_operators: int
    num_raw_constants: int
    num_combined_terms: int
    g_values: np.ndarray
    statuses: tuple[str, ...]
    termination_reasons: tuple[str, ...]
    cut_valid_flags: np.ndarray  # bool (N_g,)
    ell_finals: np.ndarray
    rod_finals: np.ndarray
    rod_selected_finals: np.ndarray
    generator_norm_finals: np.ndarray
    all_offdiag_finals: np.ndarray
    accepted_steps: np.ndarray
    rejected_steps: np.ndarray
    reached_l_max: np.ndarray
    reached_rod_tol: np.ndarray
    reached_div_limit: np.ndarray
    is_finite_solution: np.ndarray
    energies_by_level: dict[int, np.ndarray]
    abs_errors_by_level: dict[int, np.ndarray]
    rel_errors_pct_by_level: dict[int, np.ndarray]
    rod_trajectories: tuple[CachedRODTrajectory, ...]
    status_counts: dict[str, int]
    last_converged_g: float | None
    first_unsuccessful_g: float | None
    build_time_seconds: float = 0.0
    integration_time_seconds: float = 0.0
    source_run_uid: str = ""
    source_config_fingerprint: str = ""


@dataclass(frozen=True)
class CachedDirectComparison:
    """Resolved direct comparison group stored in cache or built across caches."""

    name: str
    members: tuple[str, ...]


@dataclass(frozen=True)
class CachedBenchmarkData:
    """Complete self-contained numerical benchmark cache loaded from disk or memory."""

    schema_version: str
    run_uid: str
    created_utc: str
    output_name: str
    config_fingerprint: str
    results_dir: Path
    figures_dir: Path
    omega: float
    g_min: float
    g_max: float
    g_step: float
    energy_levels: tuple[int, ...]
    rod_convention: str
    rod_tol: float
    div_limit: float
    energy_inset_enabled: bool
    energy_inset_g_range: tuple[float, float]
    convergence_policy: str
    generate_error_plots: bool
    ed_reference: CachedEDData
    run_results: dict[str, CachedRunData]
    metadata: dict[str, Any]
    error_y_scale: str = "linear"
    figure_format: str = "pdf"
    png_dpi: int = 300
    plot_selection: dict[str, bool] = field(
        default_factory=lambda: dict(_CACHE_DEFAULT_PLOT_SELECTION)
    )
    error_domain_mode: str = "common"
    figure_count_warning_threshold: int = 20
    error_vs_order_couplings: tuple[float, ...] = _CACHE_DEFAULT_ERROR_VS_ORDER_COUPLINGS
    direct_comparisons: tuple[CachedDirectComparison, ...] = ()


def has_disconnected_convergence(statuses: Sequence[str]) -> bool:
    """Return True iff converged points are separated by at least one unsuccessful point."""
    seen_converged = False
    seen_failure_after_converged = False
    for st in statuses:
        if st == POINT_STATUS_CONVERGED:
            if seen_failure_after_converged:
                return True
            seen_converged = True
        elif seen_converged:
            seen_failure_after_converged = True
    return False


def compute_error_arrays(
    *,
    cut_energies_by_level: Mapping[int, np.ndarray],
    cut_valid_flags: np.ndarray,
    ed_reference: CachedEDData,
    energy_levels: Sequence[int],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Compute exact absolute error |E_CUT - E_ED| and relative error % arrays.

    Non-converged / invalid CUT or ED points remain strictly NaN.
    """
    n_g = ed_reference.g_values.shape[0]
    abs_errs: dict[int, np.ndarray] = {}
    rel_errs_pct: dict[int, np.ndarray] = {}
    ed_conv = ed_reference.converged
    cut_ok = np.asarray(cut_valid_flags, dtype=bool)

    for lvl in energy_levels:
        abs_arr = np.full(n_g, np.nan, dtype=np.float64)
        rel_arr = np.full(n_g, np.nan, dtype=np.float64)
        if lvl in cut_energies_by_level and lvl in ed_reference.energies_by_level:
            e_cut = cut_energies_by_level[lvl]
            e_ed = ed_reference.energies_by_level[lvl]
            mask = cut_ok & ed_conv & np.isfinite(e_cut) & np.isfinite(e_ed)
            if np.any(mask):
                diff = np.abs(e_cut[mask] - e_ed[mask])
                abs_arr[mask] = diff
                denom = np.abs(e_ed[mask])
                nonzero = denom > 0.0
                rel_vals = np.full(diff.shape, np.nan, dtype=np.float64)
                rel_vals[nonzero] = (diff[nonzero] / denom[nonzero]) * 100.0
                rel_arr[mask] = rel_vals
        abs_errs[lvl] = abs_arr
        rel_errs_pct[lvl] = rel_arr

    return abs_errs, rel_errs_pct


def _hash_canonical_json(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def inspect_existing_output_directory(results_dir: Path) -> dict[str, Any]:
    """Inspect an existing results directory for provenance without modifying any files."""
    res_dir = Path(results_dir)
    if not res_dir.exists():
        return {"exists": False, "has_existing_run": False}

    meta_path = res_dir / CACHE_METADATA_FILENAME
    manifest_path = res_dir / "manifest.json"
    config_path = res_dir / "config.json"
    npz_path = res_dir / CACHE_NPZ_FILENAME

    marker_files = [
        p.name for p in (meta_path, manifest_path, config_path, npz_path) if p.exists()
    ]
    if not marker_files:
        return {"exists": True, "has_existing_run": False, "marker_files": []}

    existing_fp: str | None = None
    fp_source: str | None = None
    existing_runs: list[str] = []
    executed_utc: str | None = None
    parse_error: str | None = None

    try:
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            existing_fp = meta.get("config_fingerprint")
            fp_source = CACHE_METADATA_FILENAME
            executed_utc = meta.get("created_utc")
            existing_runs = [str(r.get("run_id", "")) for r in meta.get("runs", [])]
        if existing_fp is None and manifest_path.exists():
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
            if man.get("config_fingerprint"):
                existing_fp = str(man["config_fingerprint"])
                fp_source = "manifest.json"
            if executed_utc is None:
                executed_utc = man.get("executed_utc")
            if not existing_runs and isinstance(man.get("runs"), Mapping):
                existing_runs = list(man["runs"].keys())
        if existing_fp is None and config_path.exists():
            snap = json.loads(config_path.read_text(encoding="utf-8"))
            existing_fp = _hash_canonical_json(snap)
            fp_source = "config.json"
            if not existing_runs and isinstance(snap.get("resolved_runs"), Sequence):
                existing_runs = [str(r.get("run_id", "")) for r in snap["resolved_runs"]]
    except Exception as exc:
        parse_error = str(exc)

    return {
        "exists": True,
        "has_existing_run": True,
        "marker_files": marker_files,
        "config_fingerprint": existing_fp,
        "fingerprint_source": fp_source,
        "executed_utc": executed_utc,
        "runs": existing_runs,
        "parse_error": parse_error,
    }


def check_output_directory_safety(
    results_dir: Path,
    new_config_fingerprint: str,
    *,
    overwrite: bool = False,
) -> None:
    """Enforce run immutability: never silently overwrite an existing result directory.

    Must be called BEFORE any calculation, ED sweep, symbolic build, or file write begins.
    Raises ``FileExistsError`` whenever ``results_dir`` already contains a previous run
    (whether its configuration fingerprint is different, identical, unreadable, or a legacy
    Milestone 7 directory without a numerical cache) unless ``overwrite=True`` is explicitly set.
    """
    if overwrite:
        return
    info = inspect_existing_output_directory(results_dir)
    if not info["has_existing_run"]:
        return

    existing_fp = info.get("config_fingerprint")
    runs_str = ", ".join(info.get("runs") or ["unknown"])
    ts_str = info.get("executed_utc") or "unknown timestamp"
    marker_files = info.get("marker_files") or []
    is_legacy = (CACHE_NPZ_FILENAME not in marker_files) and (CACHE_METADATA_FILENAME not in marker_files)

    if existing_fp is None or info.get("parse_error"):
        raise FileExistsError(
            f"Refusing to overwrite existing output directory '{results_dir}' because its "
            f"provenance metadata ({marker_files}) could not be verified "
            f"(error: {info.get('parse_error')}). Choose a new OUTPUT_NAME or pass --overwrite explicitly."
        )

    if is_legacy:
        raise FileExistsError(
            f"Refusing to overwrite legacy output directory '{results_dir}' (contains {marker_files} "
            f"without a numerical cache):\n"
            f"  Existing fingerprint : {existing_fp[:16]}... (from {info.get('fingerprint_source')}, {ts_str})\n"
            f"  Existing runs        : {runs_str}\n"
            f"  New fingerprint      : {new_config_fingerprint[:16]}...\n"
            f"Legacy directories are preserved untouched by default. Set a new OUTPUT_NAME in "
            f"benchmark_config.py, or pass '--overwrite' (overwrite=True) explicitly."
        )

    if existing_fp == new_config_fingerprint:
        raise FileExistsError(
            f"Refusing to silently overwrite existing completed run in '{results_dir}' with the "
            f"SAME configuration fingerprint (preserving run immutability):\n"
            f"  Fingerprint   : {existing_fp[:16]}... (from {info.get('fingerprint_source')}, {ts_str})\n"
            f"  Existing runs : {runs_str}\n"
            f"To regenerate figures without recomputing, run 'python3 scripts/plot_benchmark.py'. "
            f"To intentionally replace this run, pass '--overwrite' (overwrite=True) or choose a new OUTPUT_NAME."
        )

    raise FileExistsError(
        f"Refusing to overwrite existing results in '{results_dir}' because they belong to a "
        f"DIFFERENT configuration:\n"
        f"  Existing fingerprint : {existing_fp[:16]}... (from {info.get('fingerprint_source')}, {ts_str})\n"
        f"  Existing runs        : {runs_str}\n"
        f"  New fingerprint      : {new_config_fingerprint[:16]}...\n"
        f"To preserve existing results, set a new OUTPUT_NAME in benchmark_config.py, "
        f"or re-run explicitly with '--overwrite' (overwrite=True)."
    )


def compute_common_domain_summary(
    runs: Sequence[CachedRunData],
    ed: CachedEDData,
    energy_levels: Sequence[int],
) -> dict[str, Any]:
    """Compute fair CUT-vs-ED error statistics restricted strictly to the common valid coupling domain.

    For each requested energy level, selects only coupling points where ALL eligible
    compared runs are converged with finite energy AND ED is converged with finite energy.
    """
    levels_out: dict[str, Any] = {}
    g_vals = ed.g_values
    n_total = int(g_vals.size)

    for lvl in energy_levels:
        eligible = [
            r for r in runs if (r.decoupled_max_level is None) or (lvl <= r.decoupled_max_level)
        ]
        if len(eligible) < 2:
            continue

        ed_ok = (
            ed.converged
            & np.isfinite(ed.energies_by_level[lvl])
            if lvl in ed.energies_by_level
            else np.zeros(n_total, dtype=bool)
        )

        per_run_masks: dict[str, np.ndarray] = {}
        common_mask = ed_ok.copy()
        for r in eligible:
            e_arr = r.energies_by_level.get(lvl)
            a_arr = r.abs_errors_by_level.get(lvl)
            if e_arr is None or a_arr is None:
                m = np.zeros(n_total, dtype=bool)
            else:
                m = (
                    np.asarray(r.cut_valid_flags, dtype=bool)
                    & ed_ok
                    & np.isfinite(e_arr)
                    & np.isfinite(a_arr)
                )
            per_run_masks[r.run_id] = m
            common_mask &= m

        domains_differ = any(
            not np.array_equal(per_run_masks[r.run_id], per_run_masks[eligible[0].run_id])
            for r in eligible[1:]
        )

        common_indices = np.nonzero(common_mask)[0]
        common_gs = g_vals[common_mask]
        n_common = int(common_gs.size)
        is_contiguous = (
            True
            if n_common <= 1
            else bool(int(common_indices[-1] - common_indices[0] + 1) == n_common)
        )

        if n_common > 0:
            ed_unc_vals = ed.cutoff_errors_by_level[lvl][common_mask]
            ed_unc_fin = ed_unc_vals[np.isfinite(ed_unc_vals)]
            ed_max_u = float(np.max(ed_unc_fin)) if ed_unc_fin.size > 0 else None
            ed_max_n = int(np.max(ed.n_basis[common_mask]))
        else:
            ed_max_u = None
            ed_max_n = None

        methods_out: dict[str, Any] = {}
        for r in eligible:
            m_valid_count = int(np.count_nonzero(per_run_masks[r.run_id]))
            if n_common > 0:
                abs_vals = r.abs_errors_by_level[lvl][common_mask]
                rel_raw = r.rel_errors_pct_by_level[lvl][common_mask]
                rel_vals = rel_raw[np.isfinite(rel_raw)]
                methods_out[r.run_id] = {
                    "display_label": r.display_label,
                    "method_specific_valid_points": m_valid_count,
                    "common_domain_points": n_common,
                    "max_abs_error": float(np.max(abs_vals)),
                    "rms_abs_error": float(math.sqrt(float(np.mean(abs_vals * abs_vals)))),
                    "max_rel_error_pct": float(np.max(rel_vals)) if rel_vals.size > 0 else None,
                    "mean_rel_error_pct": float(np.mean(rel_vals)) if rel_vals.size > 0 else None,
                }
            else:
                methods_out[r.run_id] = {
                    "display_label": r.display_label,
                    "method_specific_valid_points": m_valid_count,
                    "common_domain_points": 0,
                    "max_abs_error": None,
                    "rms_abs_error": None,
                    "max_rel_error_pct": None,
                    "mean_rel_error_pct": None,
                }

        levels_out[str(lvl)] = {
            "domain_scope": "common_domain",
            "compared_run_ids": [r.run_id for r in eligible],
            "total_grid_points": n_total,
            "common_point_count": n_common,
            "common_g_min": float(common_gs[0]) if n_common > 0 else None,
            "common_g_max": float(common_gs[-1]) if n_common > 0 else None,
            "is_contiguous": is_contiguous,
            "domains_differ_across_methods": domains_differ,
            "ed_max_cutoff_uncertainty_on_common_domain": ed_max_u,
            "ed_max_n_basis_on_common_domain": ed_max_n,
            "methods": methods_out,
        }

    return levels_out


def build_validation_summary(data: CachedBenchmarkData) -> dict[str, Any]:
    """Compute concise quantitative CUT-vs-ED and convergence summaries for validation_summary.json."""
    ed = data.ed_reference
    ed_n_counts: dict[str, int] = {}
    for i in range(ed.g_values.size):
        if ed.converged[i]:
            key = str(int(ed.n_basis[i]))
            ed_n_counts[key] = ed_n_counts.get(key, 0) + 1

    ed_max_unc: dict[str, float | None] = {}
    for lvl in data.energy_levels:
        errs = ed.cutoff_errors_by_level[lvl]
        valid_e = errs[ed.converged & np.isfinite(errs)]
        ed_max_unc[str(lvl)] = float(np.max(valid_e)) if valid_e.size > 0 else None

    runs_summary: dict[str, Any] = {}
    for run_id, run in data.run_results.items():
        n_total = int(run.g_values.size)
        n_conv = int(np.count_nonzero(run.cut_valid_flags))
        n_fail = n_total - n_conv
        conv_frac = float(n_conv / n_total) if n_total > 0 else 0.0

        levels_summary: dict[str, Any] = {}
        for lvl in data.energy_levels:
            supported = (run.decoupled_max_level is None) or (lvl <= run.decoupled_max_level)
            if not supported:
                levels_summary[str(lvl)] = {
                    "supported": False,
                    "reason": f"Level n={lvl} is not decoupled by {run.generator_name}.",
                }
                continue

            abs_e = run.abs_errors_by_level[lvl]
            rel_e = run.rel_errors_pct_by_level[lvl]
            common_mask = (
                run.cut_valid_flags
                & ed.converged
                & np.isfinite(abs_e)
            )
            n_common = int(np.count_nonzero(common_mask))
            if n_common > 0:
                abs_vals = abs_e[common_mask]
                rel_vals = rel_e[common_mask & np.isfinite(rel_e)]
                ed_unc_vals = ed.cutoff_errors_by_level[lvl][common_mask]
                ed_unc_finite = ed_unc_vals[np.isfinite(ed_unc_vals)]
                rod_conv_vals = run.rod_finals[common_mask]
                rod_conv_finite = rod_conv_vals[np.isfinite(rod_conv_vals)]

                max_abs = float(np.max(abs_vals))
                rms_abs = float(math.sqrt(float(np.mean(abs_vals * abs_vals))))
                max_rel = float(np.max(rel_vals)) if rel_vals.size > 0 else None
                mean_rel = float(np.mean(rel_vals)) if rel_vals.size > 0 else None
                ed_max_u = float(np.max(ed_unc_finite)) if ed_unc_finite.size > 0 else None
                ed_max_n = int(np.max(ed.n_basis[common_mask]))
                max_rod = float(np.max(rod_conv_finite)) if rod_conv_finite.size > 0 else None
            else:
                max_abs = None
                rms_abs = None
                max_rel = None
                mean_rel = None
                ed_max_u = None
                ed_max_n = None
                max_rod = None

            levels_summary[str(lvl)] = {
                "domain_scope": "method_specific",
                "supported": True,
                "valid_common_points_with_ed": n_common,
                "failed_points": n_fail,
                "convergence_fraction": conv_frac,
                "max_abs_error": max_abs,
                "rms_abs_error": rms_abs,
                "max_rel_error_pct": max_rel,
                "mean_rel_error_pct": mean_rel,
                "max_final_rod_weighted_among_converged": max_rod,
                "ed_max_cutoff_uncertainty_on_common_points": ed_max_u,
                "ed_max_n_basis_on_common_points": ed_max_n,
            }

        runs_summary[run_id] = {
            "run_id": run_id,
            "display_label": run.display_label,
            "generator": run.generator_name,
            "generator_stability": run.generator_stability,
            "truncation": run.truncation_name,
            "truncation_stability": run.truncation_stability,
            "is_experimental": run.is_experimental,
            "variant": run.variant,
            "order": run.order,
            "omax": run.omax_info,
            "symbolic_stats": {
                "num_operators": run.num_operators,
                "num_raw_constants": run.num_raw_constants,
                "num_combined_terms": run.num_combined_terms,
                "build_time_seconds": round(run.build_time_seconds, 6),
                "integration_time_seconds": round(run.integration_time_seconds, 6),
            },
            "convergence": {
                "total_couplings": n_total,
                "converged_count": n_conv,
                "failed_count": n_fail,
                "convergence_fraction": conv_frac,
                "status_counts": dict(run.status_counts),
                "first_unsuccessful_g": run.first_unsuccessful_g,
                "last_converged_g": run.last_converged_g,
                "has_disconnected_convergence": has_disconnected_convergence(run.statuses),
            },
            "levels": levels_summary,
        }

    # Build fair common-domain error comparisons for every multi-method comparison set
    common_comparisons: dict[str, Any] = {}
    primary_runs = [
        r
        for r in data.run_results.values()
        if r.source == "primary_sweep"
        or (r.source == "primary_omax" and r.omax_pair_key is None)
    ]
    if len(primary_runs) >= 2:
        prim_summary = compute_common_domain_summary(primary_runs, ed, data.energy_levels)
        if prim_summary:
            common_comparisons["primary_sweep"] = prim_summary

    omax_pairs: dict[str, list[CachedRunData]] = defaultdict(list)
    for r in data.run_results.values():
        if r.omax_pair_key is not None:
            omax_pairs[r.omax_pair_key].append(r)
    for pair_key, pair_runs in omax_pairs.items():
        if len(pair_runs) >= 2:
            pair_summary = compute_common_domain_summary(pair_runs, ed, data.energy_levels)
            if pair_summary:
                common_comparisons[f"omax_pair:{pair_key}"] = pair_summary

    comp_groups: dict[str, list[CachedRunData]] = defaultdict(list)
    for r in data.run_results.values():
        if r.comparison_group is not None:
            comp_groups[r.comparison_group].append(r)
    for grp_name, grp_runs in comp_groups.items():
        if len(grp_runs) >= 2:
            grp_summary = compute_common_domain_summary(grp_runs, ed, data.energy_levels)
            if grp_summary:
                common_comparisons[f"comparison_group:{grp_name}"] = grp_summary

    for dc in data.direct_comparisons:
        dc_runs = [data.run_results[m] for m in dc.members if m in data.run_results]
        if len(dc_runs) >= 2:
            key = f"direct_comparison:{dc.name}"
            if f"comparison_group:{dc.name}" not in common_comparisons:
                dc_summary = compute_common_domain_summary(dc_runs, ed, data.energy_levels)
                if dc_summary:
                    common_comparisons[key] = dc_summary

    return {
        "schema_version": data.schema_version,
        "output_name": data.output_name,
        "run_uid": data.run_uid,
        "created_utc": data.created_utc,
        "config_fingerprint": data.config_fingerprint,
        "convergence_policy": data.convergence_policy,
        "error_definitions": {
            "abs_error": "|E_n^CUT(g) - E_n^ED(g)|",
            "rel_error_pct": "(|E_n^CUT(g) - E_n^ED(g)| / |E_n^ED(g)|) * 100%",
            "method_specific_vs_common_domain": (
                "Per-run statistics under 'runs' cover each method's own valid coupling domain "
                "and must not be used directly as an accuracy ranking when methods converge on "
                "different coupling domains. Fair cross-method accuracy comparisons are reported "
                "strictly on the shared valid coupling intersection under 'common_domain_comparisons'."
            ),
            "note": (
                "CUT truncation error relative to ED is tracked separately from ED finite-basis "
                "cutoff uncertainty, ODE integration tolerance error, and final residual off-diagonality (ROD)."
            ),
        },
        "ed_reference": {
            "omega": ed.omega,
            "cutoffs_tested": list(ed.cutoffs),
            "max_cutoff": max(ed.cutoffs),
            "tol": ed.tol,
            "total_points": int(ed.g_values.size),
            "converged_count": ed.converged_count,
            "unconverged_count": int(ed.g_values.size) - ed.converged_count,
            "unconverged_couplings": ed.unconverged_couplings,
            "max_cutoff_uncertainty_by_level": ed_max_unc,
            "selected_N_basis_counts": dict(
                sorted(ed_n_counts.items(), key=lambda kv: int(kv[0]))
            ),
        },
        "runs": runs_summary,
        "common_domain_comparisons": common_comparisons,
    }


def save_benchmark_cache(
    data: CachedBenchmarkData,
    *,
    rod_max_stored_points: int = 600,
) -> dict[str, Any]:
    """Save compact compressed NPZ cache, cache_metadata.json, and validation_summary.json.

    Returns a dictionary reporting file sizes and paths.
    """
    out_dir = data.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {
        "g_values": np.asarray(data.ed_reference.g_values, dtype=np.float64),
        "energy_levels": np.asarray(data.energy_levels, dtype=np.int64),
        "ed__converged": np.asarray(data.ed_reference.converged, dtype=bool),
        "ed__n_basis": np.asarray(data.ed_reference.n_basis, dtype=np.int64),
        "ed__verified_through_max": np.asarray(
            data.ed_reference.verified_through_max, dtype=bool
        ),
    }
    for lvl in data.energy_levels:
        arrays[f"ed__E_{lvl}"] = np.asarray(
            data.ed_reference.energies_by_level[lvl], dtype=np.float64
        )
        arrays[f"ed__cutoff_err_{lvl}"] = np.asarray(
            data.ed_reference.cutoff_errors_by_level[lvl], dtype=np.float64
        )

    run_meta_list: list[dict[str, Any]] = []
    for r_idx, (run_id, run) in enumerate(data.run_results.items()):
        prefix = f"r{r_idx}"
        arrays[f"{prefix}__statuses"] = np.asarray(run.statuses, dtype=str)
        arrays[f"{prefix}__termination_reasons"] = np.asarray(
            run.termination_reasons, dtype=str
        )
        arrays[f"{prefix}__valid"] = np.asarray(run.cut_valid_flags, dtype=bool)
        arrays[f"{prefix}__ell_final"] = np.asarray(run.ell_finals, dtype=np.float64)
        arrays[f"{prefix}__rod_final"] = np.asarray(run.rod_finals, dtype=np.float64)
        arrays[f"{prefix}__rod_selected_final"] = np.asarray(
            run.rod_selected_finals, dtype=np.float64
        )
        arrays[f"{prefix}__gen_norm_final"] = np.asarray(
            run.generator_norm_finals, dtype=np.float64
        )
        arrays[f"{prefix}__all_offdiag_final"] = np.asarray(
            run.all_offdiag_finals, dtype=np.float64
        )
        arrays[f"{prefix}__accepted_steps"] = np.asarray(
            run.accepted_steps, dtype=np.int64
        )
        arrays[f"{prefix}__rejected_steps"] = np.asarray(
            run.rejected_steps, dtype=np.int64
        )
        arrays[f"{prefix}__reached_l_max"] = np.asarray(run.reached_l_max, dtype=bool)
        arrays[f"{prefix}__reached_rod_tol"] = np.asarray(
            run.reached_rod_tol, dtype=bool
        )
        arrays[f"{prefix}__reached_div_limit"] = np.asarray(
            run.reached_div_limit, dtype=bool
        )
        arrays[f"{prefix}__is_finite"] = np.asarray(run.is_finite_solution, dtype=bool)

        for lvl in data.energy_levels:
            arrays[f"{prefix}__E_{lvl}"] = np.asarray(
                run.energies_by_level[lvl], dtype=np.float64
            )
            arrays[f"{prefix}__abs_err_{lvl}"] = np.asarray(
                run.abs_errors_by_level[lvl], dtype=np.float64
            )
            arrays[f"{prefix}__rel_err_pct_{lvl}"] = np.asarray(
                run.rel_errors_pct_by_level[lvl], dtype=np.float64
            )

        # Compact offset-packed ROD trajectories (downsampled cleanly to <= rod_max_stored_points)
        rod_gs: list[float] = []
        rod_sts: list[str] = []
        offsets: list[int] = [0]
        ell_chunks: list[np.ndarray] = []
        rod_chunks: list[np.ndarray] = []
        raw_total_pts = 0
        stored_total_pts = 0
        for traj in run.rod_trajectories:
            raw_total_pts += int(traj.ell.shape[0])
            e_ds, r_ds = downsample_rod_trajectory(
                traj.ell, traj.rod_weighted, max_points=rod_max_stored_points
            )
            stored_total_pts += int(e_ds.shape[0])
            rod_gs.append(float(traj.g))
            rod_sts.append(str(traj.status))
            ell_chunks.append(e_ds)
            rod_chunks.append(r_ds)
            offsets.append(offsets[-1] + int(e_ds.shape[0]))

        arrays[f"{prefix}__rod_g"] = np.asarray(rod_gs, dtype=np.float64)
        arrays[f"{prefix}__rod_status"] = np.asarray(rod_sts, dtype=str)
        arrays[f"{prefix}__rod_offsets"] = np.asarray(offsets, dtype=np.int64)
        arrays[f"{prefix}__rod_ell"] = (
            np.concatenate(ell_chunks) if ell_chunks else np.empty(0, dtype=np.float64)
        )
        arrays[f"{prefix}__rod_weighted"] = (
            np.concatenate(rod_chunks) if rod_chunks else np.empty(0, dtype=np.float64)
        )

        run_meta_list.append(
            {
                "cache_index": r_idx,
                "run_id": run_id,
                "display_label": run.display_label,
                "source": run.source,
                "comparison_group": run.comparison_group,
                "omax_pair_key": run.omax_pair_key,
                "generator_name": run.generator_name,
                "generator_type": run.generator_type,
                "generator_stability": run.generator_stability,
                "truncation_name": run.truncation_name,
                "truncation_type": run.truncation_type,
                "truncation_stability": run.truncation_stability,
                "is_experimental": run.is_experimental,
                "order": run.order,
                "variant": run.variant,
                "omax": run.omax_info,
                "decoupled_max_level": run.decoupled_max_level,
                "num_operators": run.num_operators,
                "num_raw_constants": run.num_raw_constants,
                "num_combined_terms": run.num_combined_terms,
                "status_counts": dict(run.status_counts),
                "last_converged_g": run.last_converged_g,
                "first_unsuccessful_g": run.first_unsuccessful_g,
                "build_time_seconds": round(run.build_time_seconds, 6),
                "integration_time_seconds": round(run.integration_time_seconds, 6),
                "rod_trajectories_count": len(run.rod_trajectories),
                "rod_raw_points_total": raw_total_pts,
                "rod_stored_points_total": stored_total_pts,
            }
        )

    # Also store explicit boolean common-domain masks in benchmark_results.npz
    summary_payload = build_validation_summary(data)
    common_mask_keys: list[str] = []
    ed_ref = data.ed_reference
    n_g_total = int(ed_ref.g_values.size)
    for cmp_name, lvl_map in summary_payload.get("common_domain_comparisons", {}).items():
        safe_cmp = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in cmp_name)
        for lvl_str, lvl_info in lvl_map.items():
            lvl_i = int(lvl_str)
            run_ids_cmp = lvl_info.get("compared_run_ids", [])
            mask = ed_ref.converged.copy()
            if lvl_i in ed_ref.energies_by_level:
                mask &= np.isfinite(ed_ref.energies_by_level[lvl_i])
            else:
                mask = np.zeros(n_g_total, dtype=bool)
            for rid in run_ids_cmp:
                r_obj = data.run_results[rid]
                e_arr = r_obj.energies_by_level.get(lvl_i)
                a_arr = r_obj.abs_errors_by_level.get(lvl_i)
                if e_arr is None or a_arr is None:
                    mask &= False
                else:
                    mask &= np.asarray(r_obj.cut_valid_flags, dtype=bool) & np.isfinite(e_arr) & np.isfinite(a_arr)
            key = f"common_mask__{safe_cmp}__L{lvl_i}"
            arrays[key] = mask
            common_mask_keys.append(key)

    npz_path = out_dir / CACHE_NPZ_FILENAME
    np.savez_compressed(npz_path, **arrays)

    metadata_payload: dict[str, Any] = {
        "schema_version": data.schema_version,
        "cache_file": CACHE_NPZ_FILENAME,
        "cache_size_bytes": npz_path.stat().st_size,
        "common_domain_mask_keys": common_mask_keys,
        "run_uid": data.run_uid,
        "created_utc": data.created_utc,
        "output_name": data.output_name,
        "config_fingerprint": data.config_fingerprint,
        "environment": data.metadata.get("environment", {}),
        "model": {
            "omega": data.omega,
            "g_min": data.g_min,
            "g_max": data.g_max,
            "g_step": data.g_step,
            "num_couplings": int(data.ed_reference.g_values.size),
            "energy_levels": list(data.energy_levels),
        },
        "numerical_settings": {
            "rod_convention": data.rod_convention,
            "rod_tol": data.rod_tol,
            "div_limit": data.div_limit,
            "rod_max_stored_points": rod_max_stored_points,
            **data.metadata.get("numerical_settings", {}),
        },
        "ed_settings": {
            "cutoffs": list(data.ed_reference.cutoffs),
            "tol": data.ed_reference.tol,
        },
        "plot_settings": {
            "energy_inset_enabled": data.energy_inset_enabled,
            "energy_inset_g_range": list(data.energy_inset_g_range),
            "convergence_policy": data.convergence_policy,
            "generate_error_plots": data.generate_error_plots,
            "error_y_scale": data.error_y_scale,
            "figure_format": data.figure_format,
            "png_dpi": data.png_dpi,
            "plot_selection": dict(data.plot_selection),
            "error_domain_mode": data.error_domain_mode,
            "figure_count_warning_threshold": data.figure_count_warning_threshold,
            "error_vs_order_couplings": list(data.error_vs_order_couplings),
        },
        "direct_comparisons": [
            {"name": dc.name, "members": list(dc.members)} for dc in data.direct_comparisons
        ],
        "runs": run_meta_list,
    }
    meta_path = out_dir / CACHE_METADATA_FILENAME
    meta_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    summary_path = out_dir / VALIDATION_SUMMARY_FILENAME
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return {
        "npz_path": str(npz_path),
        "npz_size_bytes": npz_path.stat().st_size,
        "metadata_path": str(meta_path),
        "validation_summary_path": str(summary_path),
    }


def _validate_cache_plot_choice(val: Any, allowed: tuple[str, ...], name: str) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{name} must be a string in {list(allowed)}, got {val!r}.")
    norm = val.strip().lower()
    if norm not in allowed:
        raise ValueError(f"Invalid {name} {val!r}. Supported values: {list(allowed)}.")
    return norm


def _normalize_cache_plot_selection(
    raw_sel: Any,
    *,
    legacy_generate_error_plots: bool | None = None,
) -> dict[str, bool]:
    sel = dict(_CACHE_DEFAULT_PLOT_SELECTION)
    if raw_sel is None:
        if legacy_generate_error_plots is False:
            sel["error_vs_g"] = False
            sel["error_vs_order"] = False
        return sel
    if not isinstance(raw_sel, Mapping):
        raise TypeError(f"plot_selection must be a dict/mapping, got {type(raw_sel).__name__}.")
    for k, v in raw_sel.items():
        if k == "convergence_summary":
            raise ValueError(
                "plot_selection key 'convergence_summary' is not supported: convergence_summary "
                "figures have been permanently removed."
            )
        if k not in _CACHE_PLOT_CATEGORIES:
            raise ValueError(
                f"Unknown plot_selection key {k!r}. Supported keys: {list(_CACHE_PLOT_CATEGORIES)}."
            )
        if not isinstance(v, bool):
            raise ValueError(f"plot_selection[{k!r}] must be a bool, got {v!r}.")
        sel[k] = v
    return sel


def load_benchmark_cache(
    results_dir: Path,
    *,
    figures_dir: Path | None = None,
    convergence_policy_override: str | None = None,
    generate_error_plots_override: bool | None = None,
    error_y_scale_override: str | None = None,
    figure_format_override: str | None = None,
    png_dpi_override: int | None = None,
    plot_selection_override: Mapping[str, bool] | None = None,
    error_domain_mode_override: str | None = None,
    figure_count_warning_threshold_override: int | None = None,
    direct_comparisons_override: Sequence[CachedDirectComparison] | None = None,
) -> CachedBenchmarkData:
    """Load a previously saved compressed numerical benchmark cache strictly from disk.

    Raises ``FileNotFoundError`` with a clear user-facing message if the cache files are absent.
    Loads both current and legacy Milestone 8.1/8.2 caches cleanly (ignoring any legacy
    ``plot_convergence_summary`` key).
    """
    res_dir = Path(results_dir)
    npz_path = res_dir / CACHE_NPZ_FILENAME
    meta_path = res_dir / CACHE_METADATA_FILENAME

    if not npz_path.exists() or not meta_path.exists():
        missing = [p.name for p in (npz_path, meta_path) if not p.exists()]
        raise FileNotFoundError(
            f"Cached numerical results ({', '.join(missing)}) not found in '{res_dir}'. "
            f"Run 'python3 scripts/run_benchmark.py' first to execute the CUT and ED calculations "
            f"and generate the numerical cache. The plot-only entrypoint never recomputes results."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    schema = str(meta.get("schema_version", ""))
    if schema != CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported cache schema version {schema!r} in '{meta_path}' "
            f"(expected {CACHE_SCHEMA_VERSION!r}). Re-run 'python3 scripts/run_benchmark.py' to rebuild cache."
        )

    output_name = str(meta["output_name"])
    run_uid = str(meta["run_uid"])
    config_fp = str(meta["config_fingerprint"])
    resolved_fig_dir = (
        Path(figures_dir)
        if figures_dir is not None
        else res_dir.parent.parent / "figures" / output_name
    )

    with np.load(npz_path, allow_pickle=False) as zf:
        g_values = np.array(zf["g_values"], dtype=np.float64)
        energy_levels = tuple(int(x) for x in zf["energy_levels"].tolist())

        ed_energies = {
            lvl: np.array(zf[f"ed__E_{lvl}"], dtype=np.float64) for lvl in energy_levels
        }
        ed_errs = {
            lvl: np.array(zf[f"ed__cutoff_err_{lvl}"], dtype=np.float64)
            for lvl in energy_levels
        }
        ed_data = CachedEDData(
            omega=float(meta["model"]["omega"]),
            cutoffs=tuple(int(c) for c in meta["ed_settings"]["cutoffs"]),
            tol=float(meta["ed_settings"]["tol"]),
            levels=energy_levels,
            g_values=g_values,
            converged=np.array(zf["ed__converged"], dtype=bool),
            n_basis=np.array(zf["ed__n_basis"], dtype=np.int64),
            verified_through_max=np.array(zf["ed__verified_through_max"], dtype=bool),
            energies_by_level=ed_energies,
            cutoff_errors_by_level=ed_errs,
        )

        runs_dict: dict[str, CachedRunData] = {}
        for rmeta in meta["runs"]:
            r_idx = int(rmeta["cache_index"])
            run_id = str(rmeta["run_id"])
            prefix = f"r{r_idx}"

            rod_gs = np.array(zf[f"{prefix}__rod_g"], dtype=np.float64)
            rod_sts = [str(s) for s in zf[f"{prefix}__rod_status"].tolist()]
            rod_offsets = np.array(zf[f"{prefix}__rod_offsets"], dtype=np.int64)
            rod_ell_all = np.array(zf[f"{prefix}__rod_ell"], dtype=np.float64)
            rod_w_all = np.array(zf[f"{prefix}__rod_weighted"], dtype=np.float64)

            trajs: list[CachedRODTrajectory] = []
            for t_i in range(rod_gs.size):
                s_off = int(rod_offsets[t_i])
                e_off = int(rod_offsets[t_i + 1])
                trajs.append(
                    CachedRODTrajectory(
                        g=float(rod_gs[t_i]),
                        status=rod_sts[t_i],
                        ell=rod_ell_all[s_off:e_off].copy(),
                        rod_weighted=rod_w_all[s_off:e_off].copy(),
                    )
                )

            energies = {
                lvl: np.array(zf[f"{prefix}__E_{lvl}"], dtype=np.float64)
                for lvl in energy_levels
            }
            abs_errs = {
                lvl: np.array(zf[f"{prefix}__abs_err_{lvl}"], dtype=np.float64)
                for lvl in energy_levels
            }
            rel_errs = {
                lvl: np.array(zf[f"{prefix}__rel_err_pct_{lvl}"], dtype=np.float64)
                for lvl in energy_levels
            }

            runs_dict[run_id] = CachedRunData(
                run_id=run_id,
                display_label=str(rmeta["display_label"]),
                source=str(rmeta["source"]),
                comparison_group=rmeta["comparison_group"],
                omax_pair_key=rmeta["omax_pair_key"],
                generator_name=str(rmeta["generator_name"]),
                generator_type=str(rmeta["generator_type"]),
                generator_stability=str(rmeta.get("generator_stability", "stable")),
                truncation_name=str(rmeta["truncation_name"]),
                truncation_type=str(rmeta["truncation_type"]),
                truncation_stability=str(rmeta.get("truncation_stability", "stable")),
                is_experimental=bool(rmeta.get("is_experimental", False)),
                order=rmeta["order"],
                variant=str(rmeta["variant"]),
                omax_info=dict(rmeta.get("omax", {"enabled": False})),
                decoupled_max_level=rmeta["decoupled_max_level"],
                num_operators=int(rmeta["num_operators"]),
                num_raw_constants=int(rmeta["num_raw_constants"]),
                num_combined_terms=int(rmeta["num_combined_terms"]),
                g_values=g_values,
                statuses=tuple(str(s) for s in zf[f"{prefix}__statuses"].tolist()),
                termination_reasons=tuple(
                    str(s) for s in zf[f"{prefix}__termination_reasons"].tolist()
                ),
                cut_valid_flags=np.array(zf[f"{prefix}__valid"], dtype=bool),
                ell_finals=np.array(zf[f"{prefix}__ell_final"], dtype=np.float64),
                rod_finals=np.array(zf[f"{prefix}__rod_final"], dtype=np.float64),
                rod_selected_finals=np.array(
                    zf[f"{prefix}__rod_selected_final"], dtype=np.float64
                ),
                generator_norm_finals=np.array(
                    zf[f"{prefix}__gen_norm_final"], dtype=np.float64
                ),
                all_offdiag_finals=np.array(
                    zf[f"{prefix}__all_offdiag_final"], dtype=np.float64
                ),
                accepted_steps=np.array(zf[f"{prefix}__accepted_steps"], dtype=np.int64),
                rejected_steps=np.array(zf[f"{prefix}__rejected_steps"], dtype=np.int64),
                reached_l_max=np.array(zf[f"{prefix}__reached_l_max"], dtype=bool),
                reached_rod_tol=np.array(zf[f"{prefix}__reached_rod_tol"], dtype=bool),
                reached_div_limit=np.array(zf[f"{prefix}__reached_div_limit"], dtype=bool),
                is_finite_solution=np.array(zf[f"{prefix}__is_finite"], dtype=bool),
                energies_by_level=energies,
                abs_errors_by_level=abs_errs,
                rel_errors_pct_by_level=rel_errs,
                rod_trajectories=tuple(trajs),
                status_counts=dict(rmeta["status_counts"]),
                last_converged_g=rmeta["last_converged_g"],
                first_unsuccessful_g=rmeta["first_unsuccessful_g"],
                build_time_seconds=float(rmeta.get("build_time_seconds", 0.0)),
                integration_time_seconds=float(rmeta.get("integration_time_seconds", 0.0)),
                source_run_uid=run_uid,
                source_config_fingerprint=config_fp,
            )

    plot_cfg = meta.get("plot_settings", {})
    conv_policy = _validate_cache_plot_choice(
        convergence_policy_override
        if convergence_policy_override is not None
        else plot_cfg.get("convergence_policy", "all_independent"),
        _CACHE_CONVERGENCE_POLICIES,
        "CONVERGENCE_POLICY",
    )
    error_y_scale = _validate_cache_plot_choice(
        error_y_scale_override
        if error_y_scale_override is not None
        else plot_cfg.get("error_y_scale", "linear"),
        _CACHE_ERROR_Y_SCALES,
        "ERROR_Y_SCALE",
    )
    figure_format = _validate_cache_plot_choice(
        figure_format_override
        if figure_format_override is not None
        else plot_cfg.get("figure_format", "pdf"),
        _CACHE_FIGURE_FORMATS,
        "FIGURE_FORMAT",
    )
    png_dpi_raw = (
        png_dpi_override if png_dpi_override is not None else plot_cfg.get("png_dpi", 300)
    )
    if isinstance(png_dpi_raw, bool) or not isinstance(png_dpi_raw, int) or png_dpi_raw < 72:
        raise ValueError(f"PNG_DPI must be an integer >= 72, got {png_dpi_raw!r}.")
    png_dpi = int(png_dpi_raw)

    error_domain_mode = _validate_cache_plot_choice(
        error_domain_mode_override
        if error_domain_mode_override is not None
        else plot_cfg.get("error_domain_mode", "common"),
        _CACHE_ERROR_DOMAIN_MODES,
        "ERROR_DOMAIN_MODE",
    )

    warn_thr_raw = (
        figure_count_warning_threshold_override
        if figure_count_warning_threshold_override is not None
        else plot_cfg.get("figure_count_warning_threshold", 20)
    )
    if isinstance(warn_thr_raw, bool) or not isinstance(warn_thr_raw, int) or warn_thr_raw < 1:
        raise ValueError(
            f"FIGURE_COUNT_WARNING_THRESHOLD must be an integer >= 1, got {warn_thr_raw!r}."
        )
    warn_thr = int(warn_thr_raw)

    legacy_gen_err = (
        generate_error_plots_override
        if generate_error_plots_override is not None
        else bool(plot_cfg.get("generate_error_plots", True))
    )
    base_sel = _normalize_cache_plot_selection(
        plot_cfg.get("plot_selection", None),
        legacy_generate_error_plots=legacy_gen_err,
    )
    if generate_error_plots_override is False:
        base_sel["error_vs_g"] = False
        base_sel["error_vs_order"] = False
    elif generate_error_plots_override is True:
        base_sel["error_vs_g"] = True
    if plot_selection_override is not None:
        override_norm = _normalize_cache_plot_selection(plot_selection_override)
        for k in plot_selection_override:
            base_sel[k] = override_norm[k]
    gen_err = bool(base_sel["error_vs_g"] or base_sel["error_vs_order"])

    evo_raw = plot_cfg.get("error_vs_order_couplings", _CACHE_DEFAULT_ERROR_VS_ORDER_COUPLINGS)
    error_vs_order_couplings = tuple(float(x) for x in evo_raw)

    if direct_comparisons_override is not None:
        direct_comparisons = tuple(direct_comparisons_override)
    else:
        raw_dcs = meta.get("direct_comparisons", None)
        if isinstance(raw_dcs, Sequence) and not isinstance(raw_dcs, (str, bytes)):
            direct_comparisons = tuple(
                CachedDirectComparison(
                    name=str(dc["name"]),
                    members=tuple(str(m) for m in dc["members"]),
                )
                for dc in raw_dcs
                if isinstance(dc, Mapping) and "name" in dc and "members" in dc
            )
        else:
            direct_comparisons = ()

    return CachedBenchmarkData(
        schema_version=schema,
        run_uid=run_uid,
        created_utc=str(meta["created_utc"]),
        output_name=output_name,
        config_fingerprint=config_fp,
        results_dir=res_dir,
        figures_dir=resolved_fig_dir,
        omega=float(meta["model"]["omega"]),
        g_min=float(meta["model"]["g_min"]),
        g_max=float(meta["model"]["g_max"]),
        g_step=float(meta["model"]["g_step"]),
        energy_levels=energy_levels,
        rod_convention=str(meta["numerical_settings"]["rod_convention"]),
        rod_tol=float(meta["numerical_settings"]["rod_tol"]),
        div_limit=float(meta["numerical_settings"]["div_limit"]),
        energy_inset_enabled=bool(plot_cfg.get("energy_inset_enabled", True)),
        energy_inset_g_range=(
            float(plot_cfg["energy_inset_g_range"][0]),
            float(plot_cfg["energy_inset_g_range"][1]),
        ),
        convergence_policy=conv_policy,
        generate_error_plots=gen_err,
        error_y_scale=error_y_scale,
        figure_format=figure_format,
        png_dpi=png_dpi,
        plot_selection=base_sel,
        error_domain_mode=error_domain_mode,
        figure_count_warning_threshold=warn_thr,
        error_vs_order_couplings=error_vs_order_couplings,
        direct_comparisons=direct_comparisons,
        ed_reference=ed_data,
        run_results=runs_dict,
        metadata=meta,
    )


def _match_shared_coupling_indices(
    grids: Sequence[np.ndarray],
    *,
    tol: float = 1e-12,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compute exact shared coupling intersection across grids WITHOUT interpolation.

    Returns ``(shared_g_values, [idx_array_per_grid])``.
    Raises ``ValueError`` if no exact shared coupling points exist.
    """
    if not grids:
        raise ValueError("Cannot compute coupling intersection of empty grid list.")
    base = np.asarray(grids[0], dtype=np.float64)
    shared_gs: list[float] = []
    matched_per_grid: list[list[int]] = [[] for _ in grids]

    for i0, g0 in enumerate(base):
        found_indices: list[int] = [i0]
        ok = True
        for g_arr in grids[1:]:
            diffs = np.abs(g_arr - g0)
            if diffs.size == 0:
                ok = False
                break
            best = int(np.argmin(diffs))
            if float(diffs[best]) <= tol:
                found_indices.append(best)
            else:
                ok = False
                break
        if ok:
            if not shared_gs or abs(float(g0) - shared_gs[-1]) > tol:
                shared_gs.append(float(g0))
                for k, idx_k in enumerate(found_indices):
                    matched_per_grid[k].append(idx_k)

    if not shared_gs:
        raise ValueError(
            "Incompatible coupling grids: the compared cached runs have ZERO exact shared "
            "coupling values (within 1e-12). Interpolation across incompatible grids is prohibited."
        )

    return (
        np.asarray(shared_gs, dtype=np.float64),
        [np.asarray(idxs, dtype=np.int64) for idxs in matched_per_grid],
    )


def _slice_cached_run(
    run: CachedRunData,
    *,
    new_run_id: str,
    indices: np.ndarray,
    shared_g: np.ndarray,
    energy_levels: Sequence[int],
    source_run_uid: str,
    source_config_fingerprint: str,
) -> CachedRunData:
    """Slice a CachedRunData strictly to exact matched coupling indices (no interpolation)."""
    idx_list = indices.tolist()
    statuses = tuple(run.statuses[i] for i in idx_list)
    reasons = tuple(run.termination_reasons[i] for i in idx_list)
    valid_flags = run.cut_valid_flags[indices].copy()
    status_counts: dict[str, int] = {}
    for st in statuses:
        status_counts[st] = status_counts.get(st, 0) + 1

    conv_gs = [float(shared_g[pos]) for pos, st in enumerate(statuses) if st == POINT_STATUS_CONVERGED]
    fail_gs = [float(shared_g[pos]) for pos, st in enumerate(statuses) if st != POINT_STATUS_CONVERGED]

    energies = {lvl: run.energies_by_level[lvl][indices].copy() for lvl in energy_levels}
    abs_errs = {lvl: run.abs_errors_by_level[lvl][indices].copy() for lvl in energy_levels}
    rel_errs = {lvl: run.rel_errors_pct_by_level[lvl][indices].copy() for lvl in energy_levels}

    return CachedRunData(
        run_id=new_run_id,
        display_label=run.display_label,
        source="comparison_case",
        comparison_group=None,
        omax_pair_key=None,
        generator_name=run.generator_name,
        generator_type=run.generator_type,
        generator_stability=run.generator_stability,
        truncation_name=run.truncation_name,
        truncation_type=run.truncation_type,
        truncation_stability=run.truncation_stability,
        is_experimental=run.is_experimental,
        order=run.order,
        variant=run.variant,
        omax_info=dict(run.omax_info),
        decoupled_max_level=run.decoupled_max_level,
        num_operators=run.num_operators,
        num_raw_constants=run.num_raw_constants,
        num_combined_terms=run.num_combined_terms,
        g_values=shared_g.copy(),
        statuses=statuses,
        termination_reasons=reasons,
        cut_valid_flags=valid_flags,
        ell_finals=run.ell_finals[indices].copy(),
        rod_finals=run.rod_finals[indices].copy(),
        rod_selected_finals=run.rod_selected_finals[indices].copy(),
        generator_norm_finals=run.generator_norm_finals[indices].copy(),
        all_offdiag_finals=run.all_offdiag_finals[indices].copy(),
        accepted_steps=run.accepted_steps[indices].copy(),
        rejected_steps=run.rejected_steps[indices].copy(),
        reached_l_max=run.reached_l_max[indices].copy(),
        reached_rod_tol=run.reached_rod_tol[indices].copy(),
        reached_div_limit=run.reached_div_limit[indices].copy(),
        is_finite_solution=run.is_finite_solution[indices].copy(),
        energies_by_level=energies,
        abs_errors_by_level=abs_errs,
        rel_errors_pct_by_level=rel_errs,
        rod_trajectories=run.rod_trajectories,
        status_counts=status_counts,
        last_converged_g=conv_gs[-1] if conv_gs else None,
        first_unsuccessful_g=fail_gs[0] if fail_gs else None,
        build_time_seconds=run.build_time_seconds,
        integration_time_seconds=run.integration_time_seconds,
        source_run_uid=source_run_uid or run.source_run_uid,
        source_config_fingerprint=source_config_fingerprint or run.source_config_fingerprint,
    )


def build_direct_comparison_dataset(
    name: str,
    members: Sequence[tuple[CachedBenchmarkData, str]],
    *,
    figures_dir: Path,
    energy_levels: Sequence[int] | None = None,
    error_y_scale: str = "linear",
    figure_format: str = "pdf",
    png_dpi: int = 300,
    error_domain_mode: str = "common",
    convergence_policy: str = "all_independent",
    plot_selection: Mapping[str, bool] | None = None,
    figure_count_warning_threshold: int = 20,
) -> CachedBenchmarkData:
    """Validate compatibility and assemble a plot-ready direct comparison dataset from cached runs.

    Supports combining runs from a single cache OR across multiple independent caches without
    recomputing CUT or ED and without interpolating across coupling grids.

    Strictly validates:
      1. At least 2 valid members exist.
      2. Identical physical model and frequency ``omega`` (within ``1e-12``).
      3. Non-empty compatible ``energy_levels`` supported by all ``Reduced(qp)`` members.
      4. Non-empty exact shared coupling intersection (within ``1e-12``, no interpolation).
      5. Compatible ED reference energies across caches on all shared converged coupling points.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Direct comparison 'name' must be a non-empty string.")
    clean_name = name.strip()
    if len(members) < 2:
        raise ValueError(
            f"Direct comparison {clean_name!r} requires at least 2 members, got {len(members)}."
        )

    norm_scale = _validate_cache_plot_choice(error_y_scale, _CACHE_ERROR_Y_SCALES, "ERROR_Y_SCALE")
    norm_fmt = _validate_cache_plot_choice(figure_format, _CACHE_FIGURE_FORMATS, "FIGURE_FORMAT")
    norm_dom = _validate_cache_plot_choice(
        error_domain_mode, _CACHE_ERROR_DOMAIN_MODES, "ERROR_DOMAIN_MODE"
    )
    norm_pol = _validate_cache_plot_choice(
        convergence_policy, _CACHE_CONVERGENCE_POLICIES, "CONVERGENCE_POLICY"
    )
    if isinstance(png_dpi, bool) or not isinstance(png_dpi, int) or png_dpi < 72:
        raise ValueError(f"PNG_DPI must be an integer >= 72, got {png_dpi!r}.")

    resolved_runs: list[tuple[CachedBenchmarkData, str, CachedRunData]] = []
    for ds, run_id in members:
        if run_id not in ds.run_results:
            raise ValueError(
                f"Direct comparison {clean_name!r}: run_id {run_id!r} not found in cached dataset "
                f"{ds.output_name!r} (available: {list(ds.run_results.keys())})."
            )
        resolved_runs.append((ds, run_id, ds.run_results[run_id]))

    # 1. Model & omega compatibility
    base_ds = resolved_runs[0][0]
    base_omega = float(base_ds.omega)
    base_model_name = str(base_ds.metadata.get("model", {}).get("name", "QuarticOscillatorModel"))
    for ds, rid, _ in resolved_runs[1:]:
        m_name = str(ds.metadata.get("model", {}).get("name", "QuarticOscillatorModel"))
        if m_name != base_model_name:
            raise ValueError(
                f"Incompatible physical models in direct comparison {clean_name!r}: "
                f"{base_model_name!r} vs {m_name!r} (member {rid!r})."
            )
        if not math.isclose(float(ds.omega), base_omega, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"Incompatible frequency omega in direct comparison {clean_name!r}: "
                f"omega={base_omega} vs omega={ds.omega} (member {rid!r} from {ds.output_name!r})."
            )

    # 2. Energy level compatibility + Reduced(qp) support validation
    common_levels = sorted(set.intersection(*(set(ds.energy_levels) for ds, _, _ in resolved_runs)))
    if energy_levels is not None:
        req_levels = tuple(int(lvl) for lvl in energy_levels)
        missing_lvls = [lvl for lvl in req_levels if lvl not in common_levels]
        if missing_lvls:
            raise ValueError(
                f"Incompatible energy levels in direct comparison {clean_name!r}: requested "
                f"levels {missing_lvls} are absent from at least one cached dataset "
                f"(common levels: {common_levels})."
            )
        selected_levels = req_levels
    else:
        if not common_levels:
            raise ValueError(
                f"Incompatible energy levels in direct comparison {clean_name!r}: "
                f"cached datasets share no common energy levels."
            )
        selected_levels = tuple(common_levels)

    max_req_level = max(selected_levels)
    for ds, rid, run in resolved_runs:
        if run.decoupled_max_level is not None and max_req_level > run.decoupled_max_level:
            raise ValueError(
                f"Incompatible level support in direct comparison {clean_name!r}: member {rid!r} "
                f"({run.generator_name}) only decouples Fock levels 0..{run.decoupled_max_level}, "
                f"which does not support requested energy levels {selected_levels}."
            )

    # 3. Exact shared coupling intersection (NO interpolation)
    grids = [run.g_values for _, _, run in resolved_runs]
    shared_g, idx_per_member = _match_shared_coupling_indices(grids, tol=1e-12)
    n_shared = int(shared_g.size)

    # 4. ED reference compatibility across datasets on shared coupling points
    base_ed = base_ds.ed_reference
    base_idx = idx_per_member[0]
    ed_conv = base_ed.converged[base_idx].copy()
    ed_n_basis = base_ed.n_basis[base_idx].copy()
    ed_ver = base_ed.verified_through_max[base_idx].copy()
    ed_energies = {lvl: base_ed.energies_by_level[lvl][base_idx].copy() for lvl in selected_levels}
    ed_errs = {lvl: base_ed.cutoff_errors_by_level[lvl][base_idx].copy() for lvl in selected_levels}

    for (ds, rid, _), idxs in zip(resolved_runs[1:], idx_per_member[1:]):
        other_ed = ds.ed_reference
        tol_check = max(1e-7, 100.0 * max(float(base_ed.tol), float(other_ed.tol)))
        other_conv = other_ed.converged[idxs]
        both_conv = ed_conv & other_conv
        for lvl in selected_levels:
            e_a = ed_energies[lvl]
            e_b = other_ed.energies_by_level[lvl][idxs]
            mask = both_conv & np.isfinite(e_a) & np.isfinite(e_b)
            if np.any(mask):
                max_diff = float(np.max(np.abs(e_a[mask] - e_b[mask])))
                if max_diff > tol_check:
                    raise ValueError(
                        f"Incompatible ED reference energies in direct comparison {clean_name!r} "
                        f"for level E_{lvl} between {base_ds.output_name!r} and {ds.output_name!r} "
                        f"(member {rid!r}): max |E_ED_a - E_ED_b| = {max_diff:.3e} > tol {tol_check:.3e}."
                    )
        # Retain ED points where both caches agree/converge
        ed_conv = ed_conv & other_conv
        ed_n_basis = np.maximum(ed_n_basis, other_ed.n_basis[idxs])
        ed_ver = ed_ver & other_ed.verified_through_max[idxs]
        for lvl in selected_levels:
            ed_energies[lvl] = np.where(ed_conv, ed_energies[lvl], np.nan)
            ed_errs[lvl] = np.maximum(ed_errs[lvl], other_ed.cutoff_errors_by_level[lvl][idxs])

    shared_ed = CachedEDData(
        omega=base_omega,
        cutoffs=base_ed.cutoffs,
        tol=max(float(ds.ed_reference.tol) for ds, _, _ in resolved_runs),
        levels=selected_levels,
        g_values=shared_g,
        converged=ed_conv,
        n_basis=ed_n_basis,
        verified_through_max=ed_ver,
        energies_by_level=ed_energies,
        cutoff_errors_by_level=ed_errs,
    )

    # 5. Assemble sliced runs with preserved source provenance
    sliced_runs: dict[str, CachedRunData] = {}
    member_ids: list[str] = []
    source_uids: list[str] = []
    source_fps: list[str] = []
    for (ds, rid, run), idxs in zip(resolved_runs, idx_per_member):
        out_id = rid
        if out_id in sliced_runs:
            out_id = f"{ds.output_name}__{rid}"
        sliced = _slice_cached_run(
            run,
            new_run_id=out_id,
            indices=idxs,
            shared_g=shared_g,
            energy_levels=selected_levels,
            source_run_uid=ds.run_uid,
            source_config_fingerprint=ds.config_fingerprint,
        )
        sliced_runs[out_id] = sliced
        member_ids.append(out_id)
        if ds.run_uid not in source_uids:
            source_uids.append(ds.run_uid)
        if ds.config_fingerprint not in source_fps:
            source_fps.append(ds.config_fingerprint)

    default_cmp_selection = {
        "energy": False,
        "error_vs_g": False,
        "error_vs_order": False,
        "rod": False,
        "direct_comparisons": True,
    }
    if plot_selection is not None:
        sel = _normalize_cache_plot_selection(plot_selection)
    else:
        sel = default_cmp_selection

    g_step = float(shared_g[1] - shared_g[0]) if n_shared >= 2 else 0.0
    return CachedBenchmarkData(
        schema_version=CACHE_SCHEMA_VERSION,
        run_uid="+".join(source_uids),
        created_utc=base_ds.created_utc,
        output_name=clean_name,
        config_fingerprint="+".join(source_fps),
        results_dir=base_ds.results_dir,
        figures_dir=Path(figures_dir),
        omega=base_omega,
        g_min=float(shared_g[0]),
        g_max=float(shared_g[-1]),
        g_step=g_step,
        energy_levels=selected_levels,
        rod_convention=base_ds.rod_convention,
        rod_tol=base_ds.rod_tol,
        div_limit=base_ds.div_limit,
        energy_inset_enabled=False,
        energy_inset_g_range=(float(shared_g[0]), float(shared_g[-1])),
        convergence_policy=norm_pol,
        generate_error_plots=bool(sel["error_vs_g"] or sel["direct_comparisons"]),
        error_y_scale=norm_scale,
        figure_format=norm_fmt,
        png_dpi=png_dpi,
        plot_selection=sel,
        error_domain_mode=norm_dom,
        figure_count_warning_threshold=figure_count_warning_threshold,
        direct_comparisons=(CachedDirectComparison(name=clean_name, members=tuple(member_ids)),),
        ed_reference=shared_ed,
        run_results=sliced_runs,
        metadata={
            "direct_comparison_sources": [
                {
                    "member_id": mid,
                    "source_output_name": ds.output_name,
                    "source_run_uid": ds.run_uid,
                    "source_config_fingerprint": ds.config_fingerprint,
                    "source_run_id": rid,
                }
                for mid, (ds, rid, _) in zip(member_ids, resolved_runs)
            ],
            "shared_coupling_count": n_shared,
        },
    )
