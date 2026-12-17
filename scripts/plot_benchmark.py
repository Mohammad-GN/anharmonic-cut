#!/usr/bin/env python3
"""Plot-only entrypoint: regenerate publication-quality LaTeX figures strictly from cached results.

This script NEVER builds symbolic flow equations, NEVER runs DeepCUT ODE integration,
and NEVER invokes Exact Diagonalization. It reads compact numerical caches
(``benchmark_results.npz`` and ``cache_metadata.json``) produced by
``scripts/run_benchmark.py`` and generates figures in ONE selected format (PDF or PNG).

Usage:
    python3 scripts/plot_benchmark.py
    python3 scripts/plot_benchmark.py --results-dir results/milestone81_validation --figure-format pdf
    python3 scripts/plot_benchmark.py --results-dir results/milestone81_validation --figure-format png --error-y-scale log
    python3 scripts/plot_benchmark.py --direct-compare custom_cmp results/cacheA:run1 results/cacheB:run2 --figures-dir figures/custom_cmp
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Mapping, Sequence

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from anharmonic_cut.benchmark.cache import (  # noqa: E402
    CachedBenchmarkData,
    build_direct_comparison_dataset,
    load_benchmark_cache,
)
from anharmonic_cut.benchmark.config import (  # noqa: E402
    SUPPORTED_CONVERGENCE_POLICIES,
    SUPPORTED_ERROR_Y_SCALES,
    SUPPORTED_FIGURE_FORMATS,
    compute_config_fingerprint,
    load_config_module,
    validate_and_resolve_config,
)
from anharmonic_cut.benchmark.plotter import (  # noqa: E402
    BenchmarkPlotter,
    format_figure_plan,
)


def regenerate_plots_from_cache(
    *,
    results_dir: Path,
    figures_dir: Path | None = None,
    config_path: Path | None = None,
    convergence_policy: str | None = None,
    no_error_plots: bool = False,
    error_y_scale: str | None = None,
    figure_format: str | None = None,
    png_dpi: int | None = None,
    use_tex: bool | None = None,
    plot_style: Mapping[str, object] | None = None,
    plot_selection: Mapping[str, bool] | None = None,
    warning_threshold: int | None = None,
    update_manifest: bool = True,
) -> tuple[CachedBenchmarkData, list[Path], str | None]:
    """Load saved numerical cache and regenerate figures without any recomputation.

    Returns ``(cached_data, generated_figure_paths, config_mismatch_notice)``.
    """
    cached = load_benchmark_cache(
        results_dir=results_dir,
        figures_dir=figures_dir,
        convergence_policy_override=convergence_policy,
        generate_error_plots_override=False if no_error_plots else None,
        error_y_scale_override=error_y_scale,
        figure_format_override=figure_format,
        png_dpi_override=png_dpi,
        use_tex_override=use_tex,
        plot_style_override=plot_style,
        plot_selection_override=plot_selection,
        figure_count_warning_threshold_override=warning_threshold,
    )

    mismatch_notice: str | None = None
    if config_path is not None and config_path.exists():
        try:
            raw_cfg = load_config_module(config_path)
            resolved = validate_and_resolve_config(raw_cfg)
            current_fp = compute_config_fingerprint(resolved.raw_config_snapshot)
            if current_fp != cached.config_fingerprint:
                mismatch_notice = (
                    f"NOTICE: Configuration in '{config_path.name}' (fingerprint {current_fp[:12]}) "
                    f"differs from the cached results in '{results_dir}' "
                    f"(fingerprint {cached.config_fingerprint[:12]}, created {cached.created_utc}). "
                    f"Plotting the cached configuration (runs: {list(cached.run_results.keys())}); "
                    f"re-run 'python3 scripts/run_benchmark.py' to compute the updated configuration."
                )
        except Exception as exc:
            mismatch_notice = (
                f"NOTICE: Current configuration file '{config_path.name}' could not be validated "
                f"({exc}). Plotting the previously cached results in '{results_dir}' "
                f"(fingerprint {cached.config_fingerprint[:12]}, created {cached.created_utc})."
            )

    plotter = BenchmarkPlotter()
    figs = plotter.plot_all(cached, update_manifest=update_manifest)
    return cached, figs, mismatch_notice


def regenerate_direct_comparison_from_caches(
    *,
    comparison_name: str,
    member_specs: Sequence[str],
    default_results_dir: Path | None,
    figures_dir: Path,
    error_y_scale: str = "linear",
    figure_format: str = "pdf",
    png_dpi: int = 300,
    use_tex: bool = True,
    plot_style: Mapping[str, object] | None = None,
    convergence_policy: str = "all_independent",
    warning_threshold: int = 20,
) -> tuple[CachedBenchmarkData, list[Path]]:
    """Build and plot a validated direct comparison across one or more existing caches."""
    loaded_caches: dict[Path, CachedBenchmarkData] = {}
    members: list[tuple[CachedBenchmarkData, str]] = []

    for spec in member_specs:
        if ":" in spec:
            raw_dir, run_id = spec.rsplit(":", 1)
            cache_dir = Path(raw_dir)
            if not cache_dir.is_absolute():
                cache_dir = (PACKAGE_ROOT / cache_dir).resolve()
        else:
            if default_results_dir is None:
                raise ValueError(
                    f"Member {spec!r} omits cache path; provide '<results_dir>:<run_id>' "
                    f"or pass --results-dir."
                )
            cache_dir = default_results_dir.resolve()
            run_id = spec

        if cache_dir not in loaded_caches:
            loaded_caches[cache_dir] = load_benchmark_cache(cache_dir)
        members.append((loaded_caches[cache_dir], run_id.strip()))

    cmp_data = build_direct_comparison_dataset(
        comparison_name,
        members,
        figures_dir=figures_dir,
        error_y_scale=error_y_scale,
        figure_format=figure_format,
        png_dpi=png_dpi,
        use_tex=use_tex,
        plot_style=plot_style,
        convergence_policy=convergence_policy,
        figure_count_warning_threshold=warning_threshold,
    )
    plotter = BenchmarkPlotter()
    figs = plotter.plot_all(cmp_data, update_manifest=False)
    return cmp_data, figs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate publication-quality LaTeX figures strictly from cached numerical results "
            "(never recomputes symbolic equations, DeepCUT flows, or ED)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PACKAGE_ROOT / "benchmark_config.py",
        help="Path to Python configuration file used to locate OUTPUT_NAME (default: benchmark_config.py).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Explicit path to a cached results/<OUTPUT_NAME> directory (bypasses OUTPUT_NAME lookup).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Optional explicit output directory for generated figures.",
    )
    parser.add_argument(
        "--figure-format",
        choices=list(SUPPORTED_FIGURE_FORMATS),
        default=None,
        help="Single output format to generate ('pdf' or 'png'). Never generates both in one run.",
    )
    parser.add_argument(
        "--png-dpi",
        type=int,
        default=None,
        help="Resolution in DPI when --figure-format png is selected (default: 300).",
    )
    parser.add_argument(
        "--error-y-scale",
        choices=list(SUPPORTED_ERROR_Y_SCALES),
        default=None,
        help="Y-axis scaling for absolute error plots ('linear' or 'log').",
    )
    parser.add_argument(
        "--convergence-policy",
        choices=list(SUPPORTED_CONVERGENCE_POLICIES),
        default=None,
        help="Optional plot-time override for convergence presentation policy.",
    )
    tex_group = parser.add_mutually_exclusive_group()
    tex_group.add_argument(
        "--use-tex",
        dest="use_tex",
        action="store_true",
        default=None,
        help="Enable real LaTeX rendering (default).",
    )
    tex_group.add_argument(
        "--no-tex",
        dest="use_tex",
        action="store_false",
        help="Disable LaTeX rendering and use Matplotlib mathtext.",
    )
    parser.add_argument(
        "--no-error-plots",
        action="store_true",
        help="Skip generating absolute error figures.",
    )
    parser.add_argument(
        "--no-energy",
        action="store_true",
        help="Skip primary energy E_n(g) figures.",
    )
    parser.add_argument(
        "--no-error-vs-g",
        action="store_true",
        help="Skip absolute error-vs-g figures.",
    )
    parser.add_argument(
        "--no-rod",
        action="store_true",
        help="Skip ROD(ell) figures.",
    )
    parser.add_argument(
        "--no-direct-comparisons",
        action="store_true",
        help="Skip direct comparison figures.",
    )
    parser.add_argument(
        "--warning-threshold",
        type=int,
        default=None,
        help="Warn if total planned figures exceed this count.",
    )
    parser.add_argument(
        "--direct-compare",
        nargs="+",
        metavar="ARG",
        default=None,
        help=(
            "Build a direct comparison strictly from cached runs without recomputation: "
            "--direct-compare <group_name> <cache_dir:run_id> <cache_dir:run_id> [...]"
        ),
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()

    # Cross-cache / explicit direct comparison mode
    if args.direct_compare is not None:
        if len(args.direct_compare) < 3:
            print(
                "ERROR: --direct-compare requires a group name and at least 2 member specs "
                "(e.g. --direct-compare my_cmp results/dirA:run1 results/dirB:run2).",
                file=sys.stderr,
            )
            return 2
        cmp_name = args.direct_compare[0]
        member_specs = args.direct_compare[1:]
        fig_dir = (
            args.figures_dir.resolve()
            if args.figures_dir is not None
            else (PACKAGE_ROOT / "figures" / cmp_name)
        )
        try:
            cmp_data, figs = regenerate_direct_comparison_from_caches(
                comparison_name=cmp_name,
                member_specs=member_specs,
                default_results_dir=args.results_dir,
                figures_dir=fig_dir,
                error_y_scale=args.error_y_scale or "linear",
                figure_format=args.figure_format or "pdf",
                png_dpi=args.png_dpi or 300,
                use_tex=True if args.use_tex is None else args.use_tex,
                convergence_policy=args.convergence_policy or "all_independent",
                warning_threshold=args.warning_threshold or 20,
            )
        except (FileNotFoundError, ValueError, TypeError, RuntimeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        elapsed = time.perf_counter() - t0
        plan = BenchmarkPlotter().plan_figures(cmp_data)
        print(format_figure_plan(plan))
        print(
            f"Generated {len(figs)} direct-comparison {cmp_data.figure_format.upper()} figure(s) "
            f"in {cmp_data.figures_dir} ({elapsed:.2f}s, plot-only):"
        )
        for p in figs:
            print(f"  - {p.name}")
        return 0

    # Standard single-cache plot regeneration mode
    plot_sel_override: dict[str, bool] = {}
    if args.no_energy:
        plot_sel_override["energy"] = False
    if args.no_error_vs_g or args.no_error_plots:
        plot_sel_override["error_vs_g"] = False
    if args.no_rod:
        plot_sel_override["rod"] = False
    if args.no_direct_comparisons:
        plot_sel_override["direct_comparisons"] = False

    err_scale_eff = args.error_y_scale
    fig_fmt_eff = args.figure_format
    png_dpi_eff = args.png_dpi
    use_tex_eff = args.use_tex
    plot_style_eff = None
    conv_policy_eff = args.convergence_policy
    warn_thr_eff = args.warning_threshold

    if args.results_dir is not None:
        results_dir = args.results_dir.resolve()
        config_for_check = args.config if args.config.exists() else None
    else:
        raw_cfg = load_config_module(args.config)
        output_name = str(raw_cfg.get("OUTPUT_NAME", "mku_benchmark")).strip()
        if not output_name:
            print("ERROR: OUTPUT_NAME in configuration file must be non-empty.", file=sys.stderr)
            return 2
        results_dir = PACKAGE_ROOT / "results" / output_name
        config_for_check = args.config
        if err_scale_eff is None and "ERROR_Y_SCALE" in raw_cfg:
            err_scale_eff = str(raw_cfg["ERROR_Y_SCALE"])
        if fig_fmt_eff is None and "FIGURE_FORMAT" in raw_cfg:
            fig_fmt_eff = str(raw_cfg["FIGURE_FORMAT"])
        if png_dpi_eff is None and "PNG_DPI" in raw_cfg:
            png_dpi_eff = int(raw_cfg["PNG_DPI"])
        if use_tex_eff is None and "USE_TEX" in raw_cfg:
            use_tex_eff = bool(raw_cfg["USE_TEX"])
        if "PLOT_STYLE" in raw_cfg and isinstance(raw_cfg["PLOT_STYLE"], Mapping):
            plot_style_eff = dict(raw_cfg["PLOT_STYLE"])
        if conv_policy_eff is None and "CONVERGENCE_POLICY" in raw_cfg:
            conv_policy_eff = str(raw_cfg["CONVERGENCE_POLICY"])
        if warn_thr_eff is None and "FIGURE_COUNT_WARNING_THRESHOLD" in raw_cfg:
            warn_thr_eff = int(raw_cfg["FIGURE_COUNT_WARNING_THRESHOLD"])
        if "PLOT_SELECTION" in raw_cfg and isinstance(raw_cfg["PLOT_SELECTION"], Mapping):
            merged_sel = dict(raw_cfg["PLOT_SELECTION"])
            merged_sel.update(plot_sel_override)
            plot_sel_override = merged_sel

    try:
        cached_preview = load_benchmark_cache(
            results_dir=results_dir,
            figures_dir=args.figures_dir,
            convergence_policy_override=conv_policy_eff,
            generate_error_plots_override=False if args.no_error_plots else None,
            error_y_scale_override=err_scale_eff,
            figure_format_override=fig_fmt_eff,
            png_dpi_override=png_dpi_eff,
            use_tex_override=use_tex_eff,
            plot_style_override=plot_style_eff,
            plot_selection_override=plot_sel_override if plot_sel_override else None,
            figure_count_warning_threshold_override=warn_thr_eff,
        )
        plan = BenchmarkPlotter().plan_figures(cached_preview)
        print(format_figure_plan(plan))

        cached, figs, mismatch_notice = regenerate_plots_from_cache(
            results_dir=results_dir,
            figures_dir=args.figures_dir,
            config_path=config_for_check,
            convergence_policy=conv_policy_eff,
            no_error_plots=args.no_error_plots,
            error_y_scale=err_scale_eff,
            figure_format=fig_fmt_eff,
            png_dpi=png_dpi_eff,
            use_tex=use_tex_eff,
            plot_style=plot_style_eff,
            plot_selection=plot_sel_override if plot_sel_override else None,
            warning_threshold=warn_thr_eff,
            update_manifest=(args.figures_dir is None),
        )
    except (FileNotFoundError, ValueError, TypeError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - t0
    print(f"Loaded cached benchmark '{cached.output_name}' (run_uid={cached.run_uid})")
    print(f"  Cache created     : {cached.created_utc}")
    print(f"  Config fingerprint: {cached.config_fingerprint[:16]}...")
    print(
        f"  Figure format     : {cached.figure_format.upper()}"
        + (f" (dpi={cached.png_dpi})" if cached.figure_format == "png" else "")
    )
    print(f"  LaTeX rendering   : {'enabled' if cached.use_tex else 'disabled'}")
    print(f"  Error y-scale     : {cached.error_y_scale} (absolute error only)")
    print(f"  Convergence policy: {cached.convergence_policy}")
    print(f"  Cached runs       : {', '.join(cached.run_results.keys())}")
    if mismatch_notice:
        print(f"  {mismatch_notice}")
    print(f"Regenerated {len(figs)} figure file(s) in {cached.figures_dir} ({elapsed:.2f}s, plot-only):")
    for p in figs:
        print(f"  - {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
