#!/usr/bin/env python3
"""Run a configurable CUT benchmark from ``benchmark_config.py``, cache results, and plot figures.

Usage:
    python3 scripts/run_benchmark.py
    python3 scripts/run_benchmark.py --config path/to/custom_config.py
    python3 scripts/run_benchmark.py --no-plots
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from anharmonic_cut.benchmark import (  # noqa: E402
    BenchmarkPlotter,
    BenchmarkRunner,
    format_figure_plan,
    load_config_module,
    validate_and_resolve_config,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run configurable CUT benchmark, save compressed cache, and generate figures."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PACKAGE_ROOT / "benchmark_config.py",
        help="Path to Python configuration file (default: benchmark_config.py).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Run numerical calculations and exports without generating figures.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help=(
            "Explicitly allow overwriting an existing results/<OUTPUT_NAME> directory "
            "that belongs to a different configuration fingerprint (default: False)."
        ),
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    raw_cfg = load_config_module(args.config)
    cfg = validate_and_resolve_config(raw_cfg)

    experimental_runs = [r for r in cfg.runs if r.is_experimental]
    if experimental_runs:
        print("NOTE: Experimental generator/truncation configurations detected:")
        for r in experimental_runs:
            print(
                f"  - {r.run_id}: generator={r.generator.name} ({r.generator_stability}), "
                f"truncation={r.truncation.name} ({r.truncation_stability})"
            )

    runner = BenchmarkRunner(package_root=PACKAGE_ROOT)
    try:
        result = runner.run(cfg, overwrite=args.overwrite)
    except FileExistsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    calc_elapsed = time.perf_counter() - t0

    print(f"Benchmark '{cfg.output_name}' completed at {result.executed_utc} ({calc_elapsed:.2f}s)")
    print(f"  Config fingerprint: {result.config_fingerprint[:16]}...")
    print(f"  Backend           : {cfg.computational_backend}")
    print(f"  Coupling grid     : {len(cfg.g_values)} points in [{cfg.g_min}, {cfg.g_max}] (dg={cfg.g_step})")
    print(f"  Convergence policy: {cfg.convergence_policy}")
    print(
        f"  ED reference      : {result.ed_reference.converged_count}/{len(cfg.g_values)} converged "
        f"(cutoffs={list(cfg.ed_cutoffs)}, tol={cfg.ed_tol:.0e})"
    )
    for run_id, res in result.run_results.items():
        val = result.raw_reconstruction[run_id]
        exp_tag = " [experimental]" if res.spec.is_experimental else ""
        print(
            f"  {run_id:<24} | {res.system.generator_name:<18} | {res.system.num_operators:>2} ops, "
            f"{res.system.num_combined_terms:>4} terms | {res.status_counts} | "
            f"raw_ok={val['exact_rational_match']}{exp_tag}"
        )

    npz_kb = result.cache_info.get("npz_size_bytes", 0) / 1024.0
    print(f"  Numerical cache   : benchmark_results.npz ({npz_kb:.1f} KiB)")

    if not args.no_plots:
        t_plot = time.perf_counter()
        plotter = BenchmarkPlotter()
        plan = plotter.plan_figures(result)
        print(format_figure_plan(plan))
        figs = plotter.plot_all(result)
        plot_elapsed = time.perf_counter() - t_plot
        print(
            f"Generated {len(figs)} {cfg.figure_format.upper()} figure file(s) "
            f"in {result.figures_dir} ({plot_elapsed:.2f}s)"
        )
    print(f"Results written to {result.results_dir} (SAVE_PLOT_DATA={cfg.save_plot_data})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
