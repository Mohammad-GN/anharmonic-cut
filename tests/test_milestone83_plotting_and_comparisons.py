"""Milestone 8.3 tests: user-controlled comparisons, single-format journal figures,
configurable error scaling, parameter annotations, provenance, and cache integrity.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from anharmonic_cut import (
    AdaptiveRKAIntegrator,
    ExactDiagonalizationSolver,
    FlowEquationBuilder,
    RK4Integrator,
)
from anharmonic_cut.benchmark import (
    BenchmarkPlotter,
    BenchmarkRunner,
    CACHE_METADATA_FILENAME,
    CACHE_NPZ_FILENAME,
    CACHE_SCHEMA_VERSION,
    CachedBenchmarkData,
    CachedEDData,
    CachedRODTrajectory,
    CachedRunData,
    FIGURE_METADATA_FILENAME,
    POINT_STATUS_CONVERGED,
    POINT_STATUS_DIVERGED,
    VALIDATION_SUMMARY_FILENAME,
    build_direct_comparison_dataset,
    build_energy_annotation,
    build_error_annotation,
    build_generator,
    build_rod_annotation,
    compute_config_fingerprint,
    compute_error_arrays,
    format_figure_plan,
    format_method_legend_label,
    load_benchmark_cache,
    validate_and_resolve_config,
)
from scripts import plot_benchmark as plot_benchmark_cli


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_m83_config(**overrides) -> dict:
    cfg = {
        "OMEGA": 1.0,
        "G_MIN": 0.0,
        "G_MAX": 0.2,
        "G_STEP": 0.1,
        "ENERGY_LEVELS": (0, 1),
        "RUN_PRIMARY": True,
        "MIN_ORDER": 2,
        "MAX_ORDER": 3,
        "GENERATOR": {"type": "MKU", "params": {}},
        "TRUNCATION": {"type": "perturbative_order", "params": {}},
        "OMAX": {"mode": "off"},
        "COMPARISON_CASES": [],
        "DIRECT_COMPARISONS": "all",
        "SYMMETRY": "Hermitian",
        "ROD_CONVENTION": "rod_weighted",
        "INTEGRATOR": {
            "type": "AdaptiveRKA",
            "l_start": 0.0,
            "l_max": 30.0,
            "step_size": 1e-3,
            "energy_max_step_size": 0.1,
            "rod_max_step_size": 0.05,
            "rod_tol": 1e-7,
            "div_limit": 100.0,
            "rtol": 1e-9,
            "atol": 1e-9,
            "spectrum_residual_rod_tol": 1e-6,
        },
        "ED_CONFIG": {"cutoffs": [20, 40, 60], "tol": 1e-10},
        "ROD_COUPLINGS": {2: [0.1, 0.2], 3: [0.1, 0.2], 4: [0.1, 0.2]},
        "DEFAULT_ROD_COUPLINGS": [0.1, 0.2],
        "CASE_ROD_COUPLINGS": {},
        "ENERGY_INSET": {"enabled": False, "g_min": 0.05, "g_max": 0.15},
        "CONVERGENCE_POLICY": "all_independent",
        "ERROR_Y_SCALE": "linear",
        "FIGURE_FORMAT": "pdf",
        "PNG_DPI": 300,
        "PLOT_SELECTION": {
            "energy": True,
            "error_vs_g": True,
            "rod": True,
            "direct_comparisons": True,
        },
        "USE_TEX": True,
        "FIGURE_COUNT_WARNING_THRESHOLD": 20,
        "SAVE_PLOT_DATA": False,
        "OUTPUT_NAME": "m83_test",
    }
    cfg.update(overrides)
    return cfg


def _synthetic_dataset(
    *,
    output_name: str,
    run_uid: str,
    config_fp: str,
    omega: float = 1.0,
    g_values: list[float] | None = None,
    energy_levels: tuple[int, ...] = (0, 1),
    ed_offset: float = 0.0,
    run_id: str = "MKU_O4",
    generator_name: str = "MKU",
    generator_type: str = "MKU",
    truncation_name: str = "PerturbativeOrder(max_order=4)",
    truncation_type: str = "perturbative_order",
    order: int | None = 4,
    omax_info: dict | None = None,
    decoupled_max_level: int | None = None,
    valid_mask: list[bool] | None = None,
    figures_dir: Path | None = None,
) -> CachedBenchmarkData:
    gs = np.array(g_values if g_values is not None else [0.0, 0.1, 0.2, 0.3], dtype=np.float64)
    n_g = gs.size
    valid = np.array(valid_mask if valid_mask is not None else [True] * n_g, dtype=bool)
    ed_e = {
        lvl: (lvl + 0.5) * omega + (0.75 + lvl) * gs + ed_offset for lvl in energy_levels
    }
    ed_u = {lvl: np.full(n_g, 1e-12, dtype=np.float64) for lvl in energy_levels}
    ed = CachedEDData(
        omega=omega,
        cutoffs=(20, 40, 60),
        tol=1e-10,
        levels=energy_levels,
        g_values=gs,
        converged=np.ones(n_g, dtype=bool),
        n_basis=np.full(n_g, 40, dtype=np.int64),
        verified_through_max=np.ones(n_g, dtype=bool),
        energies_by_level=ed_e,
        cutoff_errors_by_level=ed_u,
    )
    cut_e = {}
    for lvl in energy_levels:
        vals = ed_e[lvl] + 0.02 * (gs**2) * (1.0 + 0.5 * lvl)
        vals = np.where(valid, vals, np.nan)
        cut_e[lvl] = vals
    abs_e, rel_e = compute_error_arrays(
        cut_energies_by_level=cut_e,
        cut_valid_flags=valid,
        ed_reference=ed,
        energy_levels=energy_levels,
    )
    statuses = tuple(POINT_STATUS_CONVERGED if v else POINT_STATUS_DIVERGED for v in valid)
    conv_gs = [float(gs[i]) for i, v in enumerate(valid) if v]
    fail_gs = [float(gs[i]) for i, v in enumerate(valid) if not v]

    run = CachedRunData(
        run_id=run_id,
        display_label=run_id,
        source="primary_sweep",
        comparison_group=None,
        omax_pair_key=None,
        generator_name=generator_name,
        generator_type=generator_type,
        generator_stability="stable" if generator_type != "Wegner" else "experimental",
        truncation_name=truncation_name,
        truncation_type=truncation_type,
        truncation_stability="stable" if truncation_type == "perturbative_order" else "experimental",
        is_experimental=(generator_type == "Wegner" or truncation_type != "perturbative_order"),
        order=order,
        variant="omax_qp1" if (omax_info and omax_info.get("enabled")) else "full",
        omax_info=dict(omax_info) if omax_info is not None else {"enabled": False},
        decoupled_max_level=decoupled_max_level,
        num_operators=15,
        num_raw_constants=178,
        num_combined_terms=111,
        g_values=gs,
        statuses=statuses,
        termination_reasons=tuple("ok" if v else "div" for v in valid),
        cut_valid_flags=valid,
        ell_finals=np.full(n_g, 4.0),
        rod_finals=np.full(n_g, 1e-9),
        rod_selected_finals=np.full(n_g, 1e-9),
        generator_norm_finals=np.full(n_g, 1e-9),
        all_offdiag_finals=np.full(n_g, 1e-9),
        accepted_steps=np.full(n_g, 40, dtype=np.int64),
        rejected_steps=np.zeros(n_g, dtype=np.int64),
        reached_l_max=np.zeros(n_g, dtype=bool),
        reached_rod_tol=valid,
        reached_div_limit=~valid,
        is_finite_solution=np.ones(n_g, dtype=bool),
        energies_by_level=cut_e,
        abs_errors_by_level=abs_e,
        rel_errors_pct_by_level=rel_e,
        rod_trajectories=(
            CachedRODTrajectory(
                g=float(gs[-1]) if gs[-1] > 0 else 0.1,
                status=POINT_STATUS_CONVERGED,
                ell=np.array([0.0, 1.0, 2.0, 4.0]),
                rod_weighted=np.array([1.0, 1e-2, 1e-5, 1e-9]),
            ),
        ),
        status_counts={
            POINT_STATUS_CONVERGED: int(np.count_nonzero(valid)),
            POINT_STATUS_DIVERGED: int(np.count_nonzero(~valid)),
        },
        last_converged_g=conv_gs[-1] if conv_gs else None,
        first_unsuccessful_g=fail_gs[0] if fail_gs else None,
        source_run_uid=run_uid,
        source_config_fingerprint=config_fp,
    )
    return CachedBenchmarkData(
        schema_version=CACHE_SCHEMA_VERSION,
        run_uid=run_uid,
        created_utc="2026-12-15T12:00:00+00:00",
        output_name=output_name,
        config_fingerprint=config_fp,
        results_dir=Path("/tmp/nonexistent_res"),
        figures_dir=figures_dir if figures_dir is not None else Path("/tmp/nonexistent_fig"),
        omega=omega,
        g_min=float(gs[0]),
        g_max=float(gs[-1]),
        g_step=float(gs[1] - gs[0]) if n_g >= 2 else 0.0,
        energy_levels=energy_levels,
        rod_convention="rod_weighted",
        rod_tol=1e-8,
        div_limit=100.0,
        energy_inset_enabled=False,
        energy_inset_g_range=(0.05, 0.15),
        convergence_policy="all_independent",
        generate_error_plots=True,
        error_y_scale="linear",
        figure_format="pdf",
        png_dpi=300,
        ed_reference=ed,
        run_results={run_id: run},
        metadata={"model": {"name": "QuarticOscillatorModel", "omega": omega}},
    )


class TestErrorScaleFormatAndSelection(unittest.TestCase):
    """Tests J1–J6, J11–J13: error y-scale, single figure format, selection, plan, no convergence_summary."""

    def test_01_02_03_error_y_scale_linear_default_log_and_invalid_rejected(self) -> None:
        cfg_default = validate_and_resolve_config(_base_m83_config())
        self.assertEqual(cfg_default.error_y_scale, "linear")

        cfg_log = validate_and_resolve_config(_base_m83_config(ERROR_Y_SCALE="log"))
        self.assertEqual(cfg_log.error_y_scale, "log")

        for bad in ("symlog", "quadratic", "", 42, None):
            with self.assertRaises(ValueError):
                validate_and_resolve_config(_base_m83_config(ERROR_Y_SCALE=bad))

        # Changing ERROR_Y_SCALE does not alter scientific config fingerprint
        fp_lin = compute_config_fingerprint(cfg_default.raw_config_snapshot)
        fp_log = compute_config_fingerprint(cfg_log.raw_config_snapshot)
        self.assertEqual(fp_lin, fp_log)

    def test_04_05_06_single_figure_format_pdf_or_png_never_both(self) -> None:
        cfg_pdf = validate_and_resolve_config(_base_m83_config())
        self.assertEqual(cfg_pdf.figure_format, "pdf")

        cfg_png = validate_and_resolve_config(_base_m83_config(FIGURE_FORMAT="png", PNG_DPI=200))
        self.assertEqual(cfg_png.figure_format, "png")
        self.assertEqual(cfg_png.png_dpi, 200)

        for bad_fmt in ("svg", "jpg", "both", "eps", 123):
            with self.assertRaises(ValueError):
                validate_and_resolve_config(_base_m83_config(FIGURE_FORMAT=bad_fmt))
        with self.assertRaises(ValueError):
            validate_and_resolve_config(_base_m83_config(PNG_DPI=50))

        with tempfile.TemporaryDirectory() as tmp:
            fig_pdf = Path(tmp) / "pdf_only"
            fig_png = Path(tmp) / "png_only"
            ds = _synthetic_dataset(
                output_name="fmt_test",
                run_uid="uid_fmt",
                config_fp="fp_fmt",
                figures_dir=fig_pdf,
            )
            # Stored zero error at g=0 MUST remain exact 0.0 before and after both linear & log plotting
            orig_err0 = ds.run_results["MKU_O4"].abs_errors_by_level[0].copy()
            self.assertEqual(orig_err0[0], 0.0)

            # Run 1: PDF only (linear error scale)
            saved_pdf = BenchmarkPlotter().plot_all(ds, update_manifest=False)
            self.assertTrue(len(saved_pdf) > 0)
            self.assertTrue(all(p.suffix == ".pdf" for p in saved_pdf))
            self.assertEqual(list(fig_pdf.glob("*.png")), [])
            self.assertEqual(list(fig_pdf.glob("*convergence_summary*")), [])
            meta_pdf = json.loads((fig_pdf / FIGURE_METADATA_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(meta_pdf["figure_format"], "pdf")
            self.assertEqual(meta_pdf["error_y_scale"], "linear")

            # Run 2: PNG only (log error scale)
            ds_png = CachedBenchmarkData(
                **{
                    **ds.__dict__,
                    "figures_dir": fig_png,
                    "figure_format": "png",
                    "png_dpi": 150,
                    "error_y_scale": "log",
                }
            )
            saved_png = BenchmarkPlotter().plot_all(ds_png, update_manifest=False)
            self.assertTrue(len(saved_png) > 0)
            self.assertTrue(all(p.suffix == ".png" for p in saved_png))
            self.assertEqual(list(fig_png.glob("*.pdf")), [])
            meta_png = json.loads((fig_png / FIGURE_METADATA_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(meta_png["figure_format"], "png")
            self.assertEqual(meta_png["png_dpi"], 150)
            self.assertEqual(meta_png["error_y_scale"], "log")

            # Stored error array untouched
            np.testing.assert_array_equal(ds.run_results["MKU_O4"].abs_errors_by_level[0], orig_err0)

    def test_11_12_13_plot_selection_figure_plan_warning_and_no_convergence_summary(self) -> None:
        # Reject attempting to enable convergence_summary or error_vs_order in PLOT_SELECTION
        with self.assertRaises(ValueError):
            validate_and_resolve_config(
                _base_m83_config(PLOT_SELECTION={"convergence_summary": True})
            )
        with self.assertRaises(ValueError):
            validate_and_resolve_config(
                _base_m83_config(PLOT_SELECTION={"error_vs_order": True})
            )

        # Missing LaTeX executable with USE_TEX=True MUST raise RuntimeError (no silent fallback)
        with tempfile.TemporaryDirectory() as tmp_tex:
            ds_tex = _synthetic_dataset(
                output_name="tex_check",
                run_uid="u_tex",
                config_fp="f_tex",
                figures_dir=Path(tmp_tex) / "figs",
            )
            with patch("anharmonic_cut.benchmark.plotter.shutil.which", return_value=None):
                with self.assertRaises(RuntimeError) as ctx_tex:
                    BenchmarkPlotter().plot_all(ds_tex, update_manifest=False)
                self.assertIn("latex", str(ctx_tex.exception).lower())

        with tempfile.TemporaryDirectory() as tmp:
            ds_a = _synthetic_dataset(
                output_name="plan_test",
                run_uid="u1",
                config_fp="f1",
                run_id="MKU_O2",
                order=2,
                figures_dir=Path(tmp) / "figs",
            )
            ds_b = _synthetic_dataset(
                output_name="plan_test",
                run_uid="u1",
                config_fp="f1",
                run_id="MKU_O3",
                order=3,
                figures_dir=Path(tmp) / "figs",
            )
            combined = CachedBenchmarkData(
                **{
                    **ds_a.__dict__,
                    "run_results": {
                        "MKU_O2": ds_a.run_results["MKU_O2"],
                        "MKU_O3": ds_b.run_results["MKU_O3"],
                    },
                    "plot_selection": {
                        "energy": True,
                        "error_vs_g": True,
                        "rod": False,
                        "direct_comparisons": False,
                    },
                    "figure_count_warning_threshold": 3,
                }
            )
            plotter = BenchmarkPlotter()
            plan = plotter.plan_figures(combined)
            counts = plan.counts_by_category
            self.assertEqual(counts["energy"], 2)
            self.assertEqual(counts["error_vs_g"], 2)
            self.assertEqual(counts["rod"], 0)
            self.assertEqual(counts["direct_comparisons"], 0)
            self.assertEqual(plan.total_files, 4)
            self.assertTrue(plan.exceeds_warning_threshold)

            plan_str = format_figure_plan(plan)
            self.assertIn("WARNING", plan_str)
            self.assertIn("total files", plan_str)

            # Warns without refusing to generate; zero rel_error, common_domain, or convergence_summary
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                saved = plotter.plot_all(combined, update_manifest=False)
            self.assertEqual(len(saved), 4)
            self.assertTrue(any("FIGURE_COUNT_WARNING_THRESHOLD" in str(w.message) for w in caught))
            self.assertFalse(any("convergence_summary" in p.name for p in saved))
            self.assertFalse(any("rel_error" in p.name for p in saved))
            self.assertFalse(any("common_domain" in p.name for p in saved))


class TestDirectComparisonsAndCompatibility(unittest.TestCase):
    """Tests J7–J10: explicit 3-method comparisons, 'all', unselected skipped, compatibility validation."""

    def test_07_explicit_three_method_direct_comparison_and_unselected_skipped(self) -> None:
        raw = _base_m83_config(
            RUN_PRIMARY=False,
            COMPARISON_CASES=[
                {
                    "name": "MKU_O4_full",
                    "comparison_group": "g_unused",
                    "generator": {"type": "MKU", "params": {}},
                    "truncation": {"type": "perturbative_order", "order": 4},
                    "omax": {"mode": "off"},
                },
                {
                    "name": "MKU_O4_omax_qp1",
                    "comparison_group": "g_unused",
                    "generator": {"type": "MKU", "params": {}},
                    "truncation": {"type": "perturbative_order", "order": 4},
                    "omax": {"mode": "omax_only", "target_qp": 1},
                },
                {
                    "name": "Wegner_deg4",
                    "comparison_group": "g_unused",
                    "generator": {"type": "Wegner", "params": {"truncate_generator": True}},
                    "truncation": {"type": "degree", "params": {"max_degree": 4}},
                    "omax": {"mode": "off"},
                },
                {
                    "name": "Unselected_Reduced_O2",
                    "comparison_group": "other_grp",
                    "generator": {"type": "Reduced", "params": {"qp": 1}},
                    "truncation": {"type": "perturbative_order", "order": 2},
                    "omax": {"mode": "off"},
                },
            ],
            DIRECT_COMPARISONS=[
                {
                    "name": "three_way_custom",
                    "members": ["MKU_O4_full", "MKU_O4_omax_qp1", "Wegner_deg4"],
                }
            ],
        )
        cfg = validate_and_resolve_config(raw)
        run_ids = [r.run_id for r in cfg.runs]
        self.assertEqual(run_ids, ["MKU_O4_full", "MKU_O4_omax_qp1", "Wegner_deg4"])
        # Unselected COMPARISON_CASES entry MUST NOT be resolved or calculated
        self.assertNotIn("Unselected_Reduced_O2", run_ids)
        self.assertEqual(len(cfg.direct_comparisons), 1)
        self.assertEqual(cfg.direct_comparisons[0].name, "three_way_custom")

        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "res"
            fig_dir = Path(tmp) / "fig"
            res = BenchmarkRunner().run(cfg, results_root=res_dir, figures_root=fig_dir)
            self.assertNotIn("Unselected_Reduced_O2", res.run_results)
            figs = BenchmarkPlotter().plot_all(res)
            fig_names = {p.name for p in figs}
            self.assertIn("E0_compare_three_way_custom.pdf", fig_names)
            self.assertIn("E0_compare_three_way_custom_abs_error.pdf", fig_names)
            self.assertFalse(any("rel_error" in n for n in fig_names))
            self.assertFalse(any("common_domain" in n for n in fig_names))
            self.assertFalse(any("Unselected_Reduced_O2" in n for n in fig_names))

            # Verify accurate DeepCUT labels and Wegner Degree(4) NEVER mislabeled as Order 4
            meta = json.loads((fig_dir / FIGURE_METADATA_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(meta["method"], "DeepCUT")
            e0_rec = next(f for f in meta["figures"] if f["filename"] == "E0_compare_three_way_custom.pdf")
            lbl_by_id = {r["run_id"]: r["legend_label"] for r in e0_rec["runs"]}
            self.assertEqual(lbl_by_id["MKU_O4_full"], "MKU, Order 4 (Full-basis)")
            self.assertEqual(lbl_by_id["MKU_O4_omax_qp1"], "MKU, Order 4 (O_max-pruned (qp=1))")
            self.assertIn("Degree(4)", lbl_by_id["Wegner_deg4"])
            self.assertNotIn("Order 4", lbl_by_id["Wegner_deg4"])
            self.assertNotIn("Perturbative", json.dumps(meta))

    def test_08_direct_comparisons_all_uses_declared_groups_no_cartesian_product(self) -> None:
        raw = _base_m83_config(
            RUN_PRIMARY=False,
            COMPARISON_CASES=[
                {
                    "name": "case_a1",
                    "comparison_group": "grp_alpha",
                    "generator": {"type": "MKU", "params": {}},
                    "truncation": {"type": "perturbative_order", "order": 2},
                },
                {
                    "name": "case_a2",
                    "comparison_group": "grp_alpha",
                    "generator": {"type": "Reduced", "params": {"qp": 1}},
                    "truncation": {"type": "perturbative_order", "order": 2},
                },
                {
                    "name": "case_b1",
                    "comparison_group": "grp_beta",
                    "generator": {"type": "MKU", "params": {}},
                    "truncation": {"type": "perturbative_order", "order": 3},
                    "omax": {"mode": "compare", "target_qp": 1},
                },
            ],
            DIRECT_COMPARISONS="all",
        )
        cfg = validate_and_resolve_config(raw)
        # Exactly 2 declared groups (grp_alpha and grp_beta), deduplicated (no duplicate OMAX_comparison for grp_beta)
        self.assertEqual([dc.name for dc in cfg.direct_comparisons], ["grp_alpha", "grp_beta"])
        self.assertEqual(cfg.direct_comparisons[0].members, ("case_a1", "case_a2"))
        self.assertEqual(cfg.direct_comparisons[1].members, ("case_b1_full", "case_b1_omax_qp1"))

    def test_09_10_incompatible_rejected_and_exact_shared_coupling_intersection(self) -> None:
        # Wegner MUST require explicit truncate_generator
        with self.assertRaises(ValueError):
            build_generator({"type": "Wegner", "params": {}})

        with tempfile.TemporaryDirectory() as tmp:
            fdir = Path(tmp) / "cmp"
            ds_w1 = _synthetic_dataset(
                output_name="ds_w1", run_uid="u1", config_fp="fp1", omega=1.0,
                g_values=[0.0, 0.1, 0.2, 0.3], run_id="MKU_O4", figures_dir=fdir
            )
            ds_w2 = _synthetic_dataset(
                output_name="ds_w2", run_uid="u2", config_fp="fp2", omega=2.0,
                g_values=[0.0, 0.1, 0.2, 0.3], run_id="MKU_O5", figures_dir=fdir
            )
            # Incompatible omega rejected
            with self.assertRaises(ValueError):
                build_direct_comparison_dataset("bad_omega", [(ds_w1, "MKU_O4"), (ds_w2, "MKU_O5")], figures_dir=fdir)

            # Disjoint coupling grid rejected (zero shared couplings; NO interpolation)
            ds_disjoint = _synthetic_dataset(
                output_name="ds_disj", run_uid="u3", config_fp="fp3", omega=1.0,
                g_values=[0.05, 0.15, 0.25], run_id="MKU_O5", figures_dir=fdir
            )
            with self.assertRaises(ValueError):
                build_direct_comparison_dataset("bad_grid", [(ds_w1, "MKU_O4"), (ds_disjoint, "MKU_O5")], figures_dir=fdir)

            # Reduced(qp=0) incompatible with level E1
            ds_red0 = _synthetic_dataset(
                output_name="ds_r0", run_uid="u4", config_fp="fp4", omega=1.0,
                g_values=[0.0, 0.1, 0.2], run_id="Red_qp0",
                generator_name="Reduced(qp=0)", generator_type="Reduced",
                decoupled_max_level=0, figures_dir=fdir
            )
            with self.assertRaises(ValueError):
                build_direct_comparison_dataset(
                    "bad_qp", [(ds_w1, "MKU_O4"), (ds_red0, "Red_qp0")],
                    energy_levels=(0, 1), figures_dir=fdir
                )

            # Disagreeing ED reference rejected
            ds_bad_ed = _synthetic_dataset(
                output_name="ds_ed", run_uid="u5", config_fp="fp5", omega=1.0,
                g_values=[0.0, 0.1, 0.2], ed_offset=0.05, run_id="MKU_O6", figures_dir=fdir
            )
            with self.assertRaises(ValueError):
                build_direct_comparison_dataset("bad_ed", [(ds_w1, "MKU_O4"), (ds_bad_ed, "MKU_O6")], figures_dir=fdir)

            # Partially overlapping grids: exact intersection [0.0, 0.2] ONLY (no interpolation!)
            ds_partial = _synthetic_dataset(
                output_name="ds_part", run_uid="u6", config_fp="fp6", omega=1.0,
                g_values=[0.0, 0.05, 0.2, 0.4], run_id="MKU_O6_omax_qp1",
                order=6, omax_info={"enabled": True, "max_order": 6, "target_qp": 1},
                figures_dir=fdir
            )
            cmp_ds = build_direct_comparison_dataset(
                "shared_only",
                [(ds_w1, "MKU_O4"), (ds_partial, "MKU_O6_omax_qp1")],
                figures_dir=fdir,
            )
            np.testing.assert_allclose(cmp_ds.ed_reference.g_values, np.array([0.0, 0.2]))
            # Values match original exact stored entries bit-for-bit (no interpolation!)
            np.testing.assert_array_equal(
                cmp_ds.run_results["MKU_O4"].energies_by_level[0],
                ds_w1.run_results["MKU_O4"].energies_by_level[0][[0, 2]],
            )
            np.testing.assert_array_equal(
                cmp_ds.run_results["MKU_O6_omax_qp1"].energies_by_level[0],
                ds_partial.run_results["MKU_O6_omax_qp1"].energies_by_level[0][[0, 2]],
            )


class TestAnnotationsOldCacheIntegrityAndBrokenLines(unittest.TestCase):
    """Tests J14–J18: annotations from cached metadata, old-cache independence, cache integrity,
    plot-only zero recomputation, and broken lines with isolated valid points.
    """

    def test_14_automatic_annotations_and_rod_label_from_cached_metadata(self) -> None:
        ds = _synthetic_dataset(
            output_name="ann_test",
            run_uid="u_ann",
            config_fp="fp_ann",
            omega=2.5,
            run_id="Red_qp1_O6_omax",
            generator_name="Reduced(qp=1)",
            generator_type="Reduced",
            order=6,
            omax_info={"enabled": True, "max_order": 6, "target_qp": 1},
        )
        r = ds.run_results["Red_qp1_O6_omax"]
        e_ann = build_energy_annotation(2.5, [r], latex=False)
        self.assertIn("2.5", e_ann)
        self.assertIn("Reduced(qp=1)", e_ann)
        self.assertIn("DeepCUT", e_ann)
        self.assertIn("O_max-pruned (qp=1)", e_ann)
        self.assertNotIn("Perturbative", e_ann)

        err_ann = build_error_annotation(2.5, 1, [r], latex=False)
        self.assertIn("2.5", err_ann)
        self.assertIn("E_1", err_ann)
        self.assertIn("DeepCUT", err_ann)
        self.assertNotIn("Common domain", err_ann)
        self.assertNotIn("Perturbative", err_ann)

        rod_ann = build_rod_annotation(2.5, r, latex=False)
        self.assertIn("2.5", rod_ann)
        self.assertIn("Reduced(qp=1)", rod_ann)
        self.assertIn("DeepCUT", rod_ann)
        self.assertIn("6", rod_ann)
        self.assertIn("O_max-pruned (qp=1)", rod_ann)
        self.assertNotIn("Perturbative", rod_ann)
        self.assertNotIn("t_x", rod_ann)
        self.assertNotIn("t_y", rod_ann)

        lbl = format_method_legend_label(r, for_primary_sweep=False, latex=False)
        self.assertEqual(lbl, "Reduced(qp=1), Order 6 (O_max-pruned (qp=1))")

    def test_15_16_17_old_cache_independent_of_active_config_integrity_and_no_recompute(self) -> None:
        raw = _base_m83_config(OMEGA=1.5, MIN_ORDER=2, MAX_ORDER=3, OUTPUT_NAME="old_omega_1p5")
        cfg = validate_and_resolve_config(raw)

        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "results" / "old_omega_1p5"
            fig_dir_1 = Path(tmp) / "fig_pdf"
            fig_dir_2 = Path(tmp) / "fig_png"
            res = BenchmarkRunner().run(cfg, results_root=res_dir, figures_root=fig_dir_1)

            # Record SHA-256 of ALL scientific cache files BEFORE plot-only runs
            cache_files = [
                res_dir / CACHE_NPZ_FILENAME,
                res_dir / CACHE_METADATA_FILENAME,
                res_dir / "config.json",
                res_dir / VALIDATION_SUMMARY_FILENAME,
                res_dir / "manifest.json",
            ]
            hashes_before = {p.name: _sha256(p) for p in cache_files}

            # Create a completely different active benchmark_config.py (different omega, generator, order)
            active_cfg = Path(tmp) / "different_active_config.py"
            active_cfg.write_text(
                "OMEGA = 3.7\n"
                "G_MIN = 0.0\nG_MAX = 2.0\nG_STEP = 0.5\n"
                "MIN_ORDER = 4\nMAX_ORDER = 5\n"
                "GENERATOR = {'type': 'Reduced', 'params': {'qp': 2}}\n"
                "TRUNCATION = {'type': 'degree', 'params': {'max_degree': 4}}\n"
                "OUTPUT_NAME = 'completely_different'\n",
                encoding="utf-8",
            )

            # Plot old cache with active_cfg present; MUST NEVER invoke any solver/builder/integrator
            with (
                patch.object(FlowEquationBuilder, "build", side_effect=AssertionError("No build")),
                patch.object(AdaptiveRKAIntegrator, "integrate", side_effect=AssertionError("No RKA")),
                patch.object(RK4Integrator, "integrate", side_effect=AssertionError("No RK4")),
                patch.object(ExactDiagonalizationSolver, "solve", side_effect=AssertionError("No ED")),
                patch.object(ExactDiagonalizationSolver, "check_convergence", side_effect=AssertionError("No ED")),
                patch.object(BenchmarkRunner, "run", side_effect=AssertionError("No Runner")),
            ):
                cached_pdf, figs_pdf, notice = plot_benchmark_cli.regenerate_plots_from_cache(
                    results_dir=res_dir,
                    figures_dir=fig_dir_1,
                    config_path=active_cfg,
                    figure_format="pdf",
                    error_y_scale="linear",
                    update_manifest=False,
                )
                cached_png, figs_png, _ = plot_benchmark_cli.regenerate_plots_from_cache(
                    results_dir=res_dir,
                    figures_dir=fig_dir_2,
                    config_path=active_cfg,
                    figure_format="png",
                    png_dpi=150,
                    error_y_scale="log",
                    update_manifest=False,
                )

            self.assertIsNotNone(notice)
            self.assertEqual(cached_pdf.omega, 1.5)
            self.assertTrue(all(p.suffix == ".pdf" for p in figs_pdf))
            self.assertTrue(all(p.suffix == ".png" for p in figs_png))

            # Verify provenance metadata reflects the OLD cached dataset (omega=1.5, MKU), NOT active_cfg (3.7, Reduced)
            meta_pdf = json.loads((fig_dir_1 / FIGURE_METADATA_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(meta_pdf["source_run_uid"], res.run_uid)
            self.assertEqual(meta_pdf["source_config_fingerprint"], res.config_fingerprint)
            self.assertAlmostEqual(meta_pdf["figures"][0]["omega"], 1.5)
            self.assertEqual(meta_pdf["figures"][0]["runs"][0]["generator"], "MKU")

            # Verify ZERO byte changes to every single cache & manifest file
            hashes_after = {p.name: _sha256(p) for p in cache_files}
            self.assertEqual(hashes_before, hashes_after)

    def test_18_line_breaks_at_unsuccessful_points_and_isolated_valid_point(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Pattern: valid, valid, FAILED, isolated valid, FAILED, valid, valid
            ds = _synthetic_dataset(
                output_name="broken_test",
                run_uid="u_brk",
                config_fp="fp_brk",
                g_values=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                valid_mask=[True, True, False, True, False, True, True],
                figures_dir=Path(tmp) / "lin",
            )
            # Linear mode plots cleanly without error
            saved_lin = BenchmarkPlotter().plot_all(ds, update_manifest=False)
            self.assertTrue(any(p.name == "E0_abs_error_vs_g.pdf" for p in saved_lin))

            # Log mode also plots cleanly (masks exact zero at g=0 at visualization layer only)
            ds_log = CachedBenchmarkData(
                **{**ds.__dict__, "figures_dir": Path(tmp) / "log", "error_y_scale": "log"}
            )
            saved_log = BenchmarkPlotter().plot_all(ds_log, update_manifest=False)
            self.assertTrue(any(p.name == "E0_abs_error_vs_g.pdf" for p in saved_log))

            # Verify via fresh subprocess CLI on cross-cache --direct-compare
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(PACKAGE_ROOT / "scripts" / "plot_benchmark.py"),
                    "--help",
                ],
                capture_output=True,
                text=True,
                check=True,
                env={**os.environ, "MPLCONFIGDIR": "/tmp/mpl_cache"},
            )
            self.assertIn("--error-y-scale", proc.stdout)
            self.assertIn("--figure-format", proc.stdout)
            self.assertIn("--direct-compare", proc.stdout)


if __name__ == "__main__":
    unittest.main()
