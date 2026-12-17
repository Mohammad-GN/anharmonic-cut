"""Milestone 8 tests: Scientific validation, convergence diagnostics, NPZ cache, and plot separation.

Covers all 20 required validation items from Milestone 8 (Part J):
1. Reduced generator with missing 'qp' is rejected.
2. Reduced generator with qp=1 supports E0 and E1.
3. Reduced generator with insufficient 'qp' rejects unsupported energy levels.
4. Correct classification of ROD convergence.
5. Reaching l_max is not classified as convergence unless physical convergence is satisfied.
6. Failed coupling points remain explicit in stored results.
7. Plotting breaks lines at failed coupling points.
8. Optional stop_after_first_failure presentation policy.
9. Omax 'all' resolves to the configured order range.
10. Omax target sector validation.
11. Correct absolute and relative error calculations.
12. Error summaries exclude invalid energies.
13. ED cutoff uncertainty is stored separately from CUT error.
14. Compressed cache preserves all numerical information needed for plots.
15. Plot-only entrypoint reads the cache without constructing flow equations.
16. Plot-only entrypoint never calls the integrator or ED solver.
17. Plot regeneration reproduces expected figures from the saved numerical cache.
18. Cache metadata identifies the exact configuration/run.
19. Representative Wegner algebra, Fock-matrix, and coefficient checks.
20. Representative truncation boundary and closure checks.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from anharmonic_cut import (
    AdaptiveRKAIntegrator,
    BandWidthTruncation,
    CommutatorEngine,
    CompositeTruncation,
    CUTSpectrumCalculator,
    DegreeTruncation,
    EffectiveHamiltonian,
    ExactDiagonalizationSolver,
    FlowConfig,
    FlowEquationBuilder,
    FlowStatus,
    HermitianSymmetry,
    IdentitySymmetry,
    MKUGenerator,
    NoTruncation,
    OperatorExpression,
    ParticleNumberTruncation,
    PerturbativeOrderTruncation,
    QuarticOscillatorModel,
    ReducedGenerator,
    RK4Integrator,
    RODConvention,
    WegnerGenerator,
)
from anharmonic_cut.benchmark import (
    BenchmarkPlotter,
    BenchmarkRunner,
    CACHE_METADATA_FILENAME,
    CACHE_NPZ_FILENAME,
    CACHE_SCHEMA_VERSION,
    CachedBenchmarkData,
    CachedEDData,
    CachedRunData,
    GENERATOR_STABILITY,
    POINT_STATUS_CONVERGED,
    POINT_STATUS_DIVERGED,
    POINT_STATUS_INTEGRATOR_FAILED,
    POINT_STATUS_INVALID_SPECTRUM,
    POINT_STATUS_L_MAX_REACHED,
    POINT_STATUS_NON_FINITE,
    TRUNCATION_STABILITY,
    VALIDATION_SUMMARY_FILENAME,
    apply_convergence_policy,
    build_generator,
    build_validation_summary,
    check_output_directory_safety,
    classify_flow_point,
    compute_common_domain_summary,
    compute_common_plot_mask,
    compute_config_fingerprint,
    compute_error_arrays,
    contiguous_valid_segments,
    inspect_existing_output_directory,
    load_benchmark_cache,
    validate_and_resolve_config,
)

# Import plot-only entrypoint function for strict separation tests
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import plot_benchmark as plot_benchmark_cli  # noqa: E402


def _base_config(**overrides: object) -> dict[str, object]:
    cfg: dict[str, object] = {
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
        "OMAX": {"mode": "off", "target_qp": 1, "orders": "all"},
        "COMPARISON_CASES": [],
        "SYMMETRY": "Hermitian",
        "ROD_CONVENTION": "rod_weighted",
        "CONVERGENCE_POLICY": "all_independent",
        "ERROR_ANALYSIS": {
            "generate_error_plots": True,
            "plot_convergence_summary": True,
        },
        "INTEGRATOR": {
            "type": "AdaptiveRKA",
            "l_start": 0.0,
            "l_max": 25.0,
            "step_size": 1e-3,
            "energy_max_step_size": 0.1,
            "rod_max_step_size": 0.1,
            "rod_tol": 1e-8,
            "div_limit": 100.0,
            "rtol": 1e-10,
            "atol": 1e-10,
            "spectrum_residual_rod_tol": 1e-6,
        },
        "ED_CONFIG": {"cutoffs": [20, 40, 60], "tol": 1e-10},
        "DEFAULT_ROD_COUPLINGS": [0.1, 0.2],
        "ENERGY_INSET": {"enabled": False, "g_min": 0.05, "g_max": 0.15},
        "SAVE_PLOT_DATA": False,
        "OUTPUT_NAME": "m8_test",
    }
    cfg.update(overrides)
    return cfg


class TestReducedAndOmaxValidation(unittest.TestCase):
    """Tests 1, 2, 3, 9, 10: Strict Reduced qp, Omax 'all', and target sector validation."""

    def test_01_reduced_missing_qp_is_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            build_generator({"type": "Reduced", "params": {}})
        self.assertIn("qp", str(ctx.exception))

        with self.assertRaises(ValueError):
            validate_and_resolve_config(
                _base_config(GENERATOR={"type": "Reduced", "params": {}})
            )

    def test_02_reduced_qp1_supports_e0_and_e1(self) -> None:
        cfg = validate_and_resolve_config(
            _base_config(
                MIN_ORDER=2,
                MAX_ORDER=2,
                ENERGY_LEVELS=(0, 1),
                GENERATOR={"type": "Reduced", "params": {"qp": 1}},
            )
        )
        self.assertEqual(cfg.runs[0].decoupled_max_level, 1)
        with tempfile.TemporaryDirectory() as tmp:
            res = BenchmarkRunner().run(
                cfg,
                results_root=Path(tmp) / "res",
                figures_root=Path(tmp) / "fig",
            )
            r = res.run_results["Reduced_qp1_O2"]
            self.assertTrue(all(r.cut_valid_flags))
            self.assertTrue(np.all(np.isfinite(r.energies_by_level[0])))
            self.assertTrue(np.all(np.isfinite(r.energies_by_level[1])))

    def test_03_reduced_insufficient_qp_rejects_unsupported_levels(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            validate_and_resolve_config(
                _base_config(
                    ENERGY_LEVELS=(0, 1),
                    GENERATOR={"type": "Reduced", "params": {"qp": 0}},
                )
            )
        self.assertIn("qp=0", str(ctx.exception))

        # Also rejected inside COMPARISON_CASES
        with self.assertRaises(ValueError):
            validate_and_resolve_config(
                _base_config(
                    RUN_PRIMARY=False,
                    ENERGY_LEVELS=(0, 1),
                    COMPARISON_CASES=[
                        {
                            "name": "bad_red",
                            "comparison_group": "g1",
                            "generator": {"type": "Reduced", "params": {"qp": 0}},
                            "truncation": {"type": "perturbative_order", "order": 2},
                        }
                    ],
                )
            )

    def test_09_omax_all_resolves_to_configured_order_range(self) -> None:
        cfg = validate_and_resolve_config(
            _base_config(
                MIN_ORDER=2,
                MAX_ORDER=5,
                OMAX={"mode": "compare", "target_qp": 1, "orders": "all"},
            )
        )
        run_ids = [r.run_id for r in cfg.runs]
        self.assertEqual(
            run_ids,
            [
                "MKU_O2",
                "MKU_O2_omax_qp1",
                "MKU_O3",
                "MKU_O3_omax_qp1",
                "MKU_O4",
                "MKU_O4_omax_qp1",
                "MKU_O5",
                "MKU_O5_omax_qp1",
            ],
        )

        # Also verify 'orders': 'all' inside a named comparison case
        cfg_case = validate_and_resolve_config(
            _base_config(
                RUN_PRIMARY=False,
                MIN_ORDER=2,
                MAX_ORDER=4,
                COMPARISON_CASES=[
                    {
                        "name": "MKU_sweep",
                        "label": "MKU",
                        "comparison_group": "sweep_grp",
                        "orders": "all",
                        "generator": {"type": "MKU", "params": {}},
                        "truncation": {"type": "perturbative_order", "params": {}},
                        "omax": {"mode": "omax_only", "target_qp": 1, "orders": "all"},
                    }
                ],
            )
        )
        self.assertEqual(
            [r.run_id for r in cfg_case.runs],
            ["MKU_sweep_O2", "MKU_sweep_O3", "MKU_sweep_O4"],
        )
        self.assertTrue(all(r.omax.enabled for r in cfg_case.runs))

    def test_10_omax_target_sector_validation(self) -> None:
        # target_qp=0 is insufficient for ENERGY_LEVELS=(0, 1)
        with self.assertRaises(ValueError) as ctx:
            validate_and_resolve_config(
                _base_config(
                    ENERGY_LEVELS=(0, 1),
                    OMAX={"mode": "omax_only", "target_qp": 0, "orders": [2]},
                )
            )
        self.assertIn("target_qp=0", str(ctx.exception))

        # Omitting both target_qp and target_monomials must also fail loudly
        with self.assertRaises(ValueError):
            validate_and_resolve_config(
                _base_config(
                    ENERGY_LEVELS=(0, 1),
                    OMAX={"mode": "omax_only", "orders": [2]},
                )
            )


class TestConvergenceClassificationAndPolicies(unittest.TestCase):
    """Tests 4, 5, 6, 7, 8: Status taxonomy, l_max rejection, broken lines, and policies."""

    def test_04_and_05_convergence_classification_and_lmax_not_converged(self) -> None:
        model = QuarticOscillatorModel(omega=1)
        sys_o2 = FlowEquationBuilder().build(
            model, MKUGenerator(), PerturbativeOrderTruncation(2), HermitianSymmetry()
        )
        rka = AdaptiveRKAIntegrator()
        spec_calc = CUTSpectrumCalculator(residual_rod_tol=1e-6, rod_convention=RODConvention.WEIGHTED)

        # Case A: True ROD convergence
        cfg_ok = FlowConfig(
            l_max=30.0, step_size=1e-3, max_step_size=0.1, rod_tol=1e-8, div_limit=100.0
        )
        res_ok = rka.integrate_at_coupling(sys_o2, g=0.2, omega=1.0, config=cfg_ok)
        eff_ok = EffectiveHamiltonian.from_flow_result(sys_o2, res_ok)
        cut_ok = spec_calc.extract(eff_ok, levels=(0, 1))
        cls_ok = classify_flow_point(res_ok, eff_ok, cut_ok, cfg_ok)
        self.assertEqual(cls_ok.status, POINT_STATUS_CONVERGED)
        self.assertTrue(cls_ok.is_valid)
        self.assertTrue(cls_ok.reached_rod_tol)
        self.assertFalse(cls_ok.reached_l_max)

        # Case B: Reaching l_max before rod_tol must NEVER be classified as converged
        cfg_short = FlowConfig(
            l_max=0.2, step_size=1e-3, max_step_size=0.05, rod_tol=1e-8, div_limit=100.0
        )
        res_short = rka.integrate_at_coupling(sys_o2, g=0.2, omega=1.0, config=cfg_short)
        eff_short = EffectiveHamiltonian.from_flow_result(sys_o2, res_short)
        cut_short = spec_calc.extract(eff_short, levels=(0, 1))
        cls_short = classify_flow_point(res_short, eff_short, cut_short, cfg_short)
        self.assertEqual(res_short.status, FlowStatus.MAX_ELL_REACHED)
        self.assertEqual(cls_short.status, POINT_STATUS_L_MAX_REACHED)
        self.assertFalse(cls_short.is_valid)
        self.assertTrue(cls_short.reached_l_max)
        self.assertFalse(cls_short.reached_rod_tol)

        # Case C: Divergence on O4 at g=1.5
        sys_o4 = FlowEquationBuilder().build(
            model, MKUGenerator(), PerturbativeOrderTruncation(4), HermitianSymmetry()
        )
        res_div = rka.integrate_at_coupling(sys_o4, g=1.5, omega=1.0, config=cfg_ok)
        eff_div = EffectiveHamiltonian.from_flow_result(sys_o4, res_div)
        cut_div = spec_calc.extract(eff_div, levels=(0, 1))
        cls_div = classify_flow_point(res_div, eff_div, cut_div, cfg_ok)
        self.assertEqual(cls_div.status, POINT_STATUS_DIVERGED)
        self.assertFalse(cls_div.is_valid)
        self.assertTrue(cls_div.reached_div_limit)

    def test_06_failed_points_explicit_and_excluded_from_valid_energies(self) -> None:
        # Force l_max_reached on g > 0 while g = 0 converges immediately
        raw = _base_config(
            G_MIN=0.0,
            G_MAX=0.2,
            G_STEP=0.1,
            MIN_ORDER=2,
            MAX_ORDER=2,
            INTEGRATOR={
                "type": "AdaptiveRKA",
                "l_start": 0.0,
                "l_max": 0.15,
                "step_size": 1e-3,
                "energy_max_step_size": 0.05,
                "rod_max_step_size": 0.05,
                "rod_tol": 1e-8,
                "div_limit": 100.0,
                "rtol": 1e-10,
                "atol": 1e-10,
                "spectrum_residual_rod_tol": 1e-6,
            },
        )
        cfg = validate_and_resolve_config(raw)
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "res"
            res = BenchmarkRunner().run(cfg, results_root=res_dir, figures_root=Path(tmp) / "fig")
            r = res.run_results["MKU_O2"]
            self.assertEqual(r.statuses[0], POINT_STATUS_CONVERGED)
            self.assertEqual(r.statuses[1], POINT_STATUS_L_MAX_REACHED)
            self.assertEqual(r.statuses[2], POINT_STATUS_L_MAX_REACHED)
            self.assertTrue(np.isfinite(r.energies_by_level[0][0]))
            self.assertTrue(np.isnan(r.energies_by_level[0][1]))
            self.assertTrue(np.isnan(r.energies_by_level[0][2]))
            # Reload from NPZ cache and confirm explicit statuses & reasons survive
            cached = load_benchmark_cache(res_dir)
            cr = cached.run_results["MKU_O2"]
            self.assertEqual(cr.statuses, (POINT_STATUS_CONVERGED, POINT_STATUS_L_MAX_REACHED, POINT_STATUS_L_MAX_REACHED))
            self.assertTrue(cr.reached_l_max[1])
            self.assertIn("l_max", cr.termination_reasons[1])

    def test_07_and_08_broken_line_segments_and_convergence_policies(self) -> None:
        gs = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64)
        vals = np.array([0.5, 0.7, np.nan, np.nan, 0.95, 1.02, 1.08], dtype=np.float64)
        statuses = [
            POINT_STATUS_CONVERGED,
            POINT_STATUS_CONVERGED,
            POINT_STATUS_DIVERGED,
            POINT_STATUS_DIVERGED,
            POINT_STATUS_CONVERGED,
            POINT_STATUS_CONVERGED,
            POINT_STATUS_CONVERGED,
        ]

        # Policy 1: all_independent keeps both regions as TWO separate segments (never bridged)
        f_all = apply_convergence_policy(vals, statuses, "all_independent")
        segs_all = contiguous_valid_segments(gs, f_all)
        self.assertEqual(len(segs_all), 2)
        np.testing.assert_allclose(segs_all[0][0], [0.0, 0.5])
        np.testing.assert_allclose(segs_all[1][0], [2.0, 2.5, 3.0])

        # Policy 2: stop_after_first_failure hides post-failure points cleanly
        f_stop = apply_convergence_policy(vals, statuses, "stop_after_first_failure")
        segs_stop = contiguous_valid_segments(gs, f_stop)
        self.assertEqual(len(segs_stop), 1)
        np.testing.assert_allclose(segs_stop[0][0], [0.0, 0.5])
        self.assertTrue(np.all(np.isnan(f_stop[2:])))
        # Original array and statuses are untouched
        self.assertEqual(statuses[4], POINT_STATUS_CONVERGED)


class TestErrorAnalysisCacheAndPlotSeparation(unittest.TestCase):
    """Tests 11–18: Error metrics, separate ED uncertainty, NPZ cache, and strict plot-only separation."""

    def test_11_12_13_error_calculations_and_validation_summary(self) -> None:
        gs = np.array([0.0, 0.1, 0.2], dtype=np.float64)
        ed = CachedEDData(
            omega=1.0,
            cutoffs=(20, 40, 60),
            tol=1e-10,
            levels=(0, 1),
            g_values=gs,
            converged=np.array([True, True, True]),
            n_basis=np.array([20, 40, 60], dtype=np.int64),
            verified_through_max=np.array([True, True, True]),
            energies_by_level={
                0: np.array([0.5, 0.6, 0.7]),
                1: np.array([1.5, 2.0, 2.5]),
            },
            cutoff_errors_by_level={
                0: np.array([0.0, 1e-12, 2e-12]),
                1: np.array([0.0, 3e-12, 5e-12]),
            },
        )
        # Point 2 is diverged -> must be excluded from error arrays and summary
        cut_e = {
            0: np.array([0.5, 0.61, 999.0]),
            1: np.array([1.5, 2.04, 999.0]),
        }
        valid = np.array([True, True, False])
        abs_e, rel_e = compute_error_arrays(
            cut_energies_by_level=cut_e,
            cut_valid_flags=valid,
            ed_reference=ed,
            energy_levels=(0, 1),
        )
        self.assertAlmostEqual(abs_e[0][0], 0.0, places=15)
        self.assertAlmostEqual(abs_e[0][1], 0.01, places=15)
        self.assertTrue(np.isnan(abs_e[0][2]))
        self.assertAlmostEqual(rel_e[0][1], (0.01 / 0.6) * 100.0, places=12)
        self.assertAlmostEqual(rel_e[1][1], (0.04 / 2.0) * 100.0, places=12)
        self.assertTrue(np.isnan(rel_e[1][2]))

        run = CachedRunData(
            run_id="demo_O4",
            display_label="Order 4",
            source="primary_sweep",
            comparison_group=None,
            omax_pair_key=None,
            generator_name="MKU",
            generator_type="MKU",
            generator_stability="stable",
            truncation_name="PerturbativeOrder(max_order=4)",
            truncation_type="perturbative_order",
            truncation_stability="stable",
            is_experimental=False,
            order=4,
            variant="full",
            omax_info={"enabled": False},
            decoupled_max_level=None,
            num_operators=15,
            num_raw_constants=178,
            num_combined_terms=111,
            g_values=gs,
            statuses=(POINT_STATUS_CONVERGED, POINT_STATUS_CONVERGED, POINT_STATUS_DIVERGED),
            termination_reasons=("ok", "ok", "div"),
            cut_valid_flags=valid,
            ell_finals=np.array([0.0, 5.0, 0.2]),
            rod_finals=np.array([0.0, 8e-9, 101.0]),
            rod_selected_finals=np.array([0.0, 8e-9, 101.0]),
            generator_norm_finals=np.array([0.0, 8e-9, 101.0]),
            all_offdiag_finals=np.array([0.0, 8e-9, 101.0]),
            accepted_steps=np.array([0, 100, 50], dtype=np.int64),
            rejected_steps=np.array([0, 0, 1], dtype=np.int64),
            reached_l_max=np.array([False, False, False]),
            reached_rod_tol=np.array([True, True, False]),
            reached_div_limit=np.array([False, False, True]),
            is_finite_solution=np.array([True, True, True]),
            energies_by_level={0: np.array([0.5, 0.61, np.nan]), 1: np.array([1.5, 2.04, np.nan])},
            abs_errors_by_level=abs_e,
            rel_errors_pct_by_level=rel_e,
            rod_trajectories=(),
            status_counts={POINT_STATUS_CONVERGED: 2, POINT_STATUS_DIVERGED: 1},
            last_converged_g=0.1,
            first_unsuccessful_g=0.2,
        )
        cdata = CachedBenchmarkData(
            schema_version=CACHE_SCHEMA_VERSION,
            run_uid="uid_test",
            created_utc="2026-12-15T00:00:00+00:00",
            output_name="test",
            config_fingerprint="abc123",
            results_dir=Path("/tmp"),
            figures_dir=Path("/tmp"),
            omega=1.0,
            g_min=0.0,
            g_max=0.2,
            g_step=0.1,
            energy_levels=(0, 1),
            rod_convention="rod_weighted",
            rod_tol=1e-8,
            div_limit=100.0,
            energy_inset_enabled=False,
            energy_inset_g_range=(0.05, 0.15),
            convergence_policy="all_independent",
            generate_error_plots=True,
            ed_reference=ed,
            run_results={"demo_O4": run},
            metadata={},
        )
        summary = build_validation_summary(cdata)
        lvl0 = summary["runs"]["demo_O4"]["levels"]["0"]
        self.assertEqual(lvl0["valid_common_points_with_ed"], 2)
        self.assertEqual(lvl0["failed_points"], 1)
        self.assertAlmostEqual(lvl0["max_abs_error"], 0.01, places=15)
        self.assertAlmostEqual(lvl0["rms_abs_error"], math.sqrt(0.01**2 / 2.0), places=15)
        # ED cutoff uncertainty is stored separately from CUT error
        self.assertAlmostEqual(lvl0["ed_max_cutoff_uncertainty_on_common_points"], 1e-12, places=15)
        self.assertEqual(lvl0["ed_max_n_basis_on_common_points"], 40)

    def test_14_15_16_17_18_cache_roundtrip_metadata_and_plot_only_no_recompute(self) -> None:
        raw = _base_config(MIN_ORDER=2, MAX_ORDER=3, SAVE_PLOT_DATA=False)
        cfg = validate_and_resolve_config(raw)

        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "results"
            fig_dir = Path(tmp) / "figures"
            fig_regen_dir = Path(tmp) / "figures_regen"

            res = BenchmarkRunner().run(cfg, results_root=res_dir, figures_root=fig_dir)

            # Verify compact cache files exist even with SAVE_PLOT_DATA=False
            self.assertTrue((res_dir / CACHE_NPZ_FILENAME).exists())
            self.assertTrue((res_dir / CACHE_METADATA_FILENAME).exists())
            self.assertTrue((res_dir / VALIDATION_SUMMARY_FILENAME).exists())
            self.assertFalse((res_dir / "energy_curves.csv").exists())
            self.assertFalse((res_dir / "rod_curves.csv").exists())

            # Test 18: Cache metadata identifies schema, run_uid, and exact config fingerprint
            meta = json.loads((res_dir / CACHE_METADATA_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(meta["schema_version"], CACHE_SCHEMA_VERSION)
            self.assertEqual(meta["config_fingerprint"], compute_config_fingerprint(cfg.raw_config_snapshot))
            self.assertEqual(meta["run_uid"], res.run_uid)

            # Test 14: Exact numerical roundtrip from compressed NPZ cache
            loaded = load_benchmark_cache(res_dir, figures_dir=fig_regen_dir)
            for run_id, orig in res.run_results.items():
                cr = loaded.run_results[run_id]
                self.assertEqual(cr.statuses, orig.statuses)
                np.testing.assert_allclose(cr.ell_finals, orig.ell_finals, equal_nan=True)
                np.testing.assert_allclose(cr.rod_finals, orig.rod_finals, equal_nan=True)
                for lvl in (0, 1):
                    np.testing.assert_allclose(
                        cr.energies_by_level[lvl], orig.energies_by_level[lvl], equal_nan=True
                    )
                    np.testing.assert_allclose(
                        cr.abs_errors_by_level[lvl], orig.abs_errors_by_level[lvl], equal_nan=True
                    )
                    np.testing.assert_allclose(
                        cr.rel_errors_pct_by_level[lvl], orig.rel_errors_pct_by_level[lvl], equal_nan=True
                    )
                self.assertEqual(len(cr.rod_trajectories), len(orig.rod_trajectories))

            # Test 15, 16, 17: Plot-only entrypoint MUST NEVER call builder, integrator, ED, or runner
            with (
                patch.object(FlowEquationBuilder, "build", side_effect=AssertionError("Builder must NOT be called!")) as m_build,
                patch.object(AdaptiveRKAIntegrator, "integrate", side_effect=AssertionError("RKA must NOT be called!")) as m_rka,
                patch.object(RK4Integrator, "integrate", side_effect=AssertionError("RK4 must NOT be called!")) as m_rk4,
                patch.object(ExactDiagonalizationSolver, "solve", side_effect=AssertionError("ED.solve must NOT be called!")) as m_ed1,
                patch.object(ExactDiagonalizationSolver, "check_convergence", side_effect=AssertionError("ED.check_convergence must NOT be called!")) as m_ed2,
                patch.object(BenchmarkRunner, "run", side_effect=AssertionError("BenchmarkRunner.run must NOT be called!")) as m_run,
            ):
                cached_out, figs, mismatch = plot_benchmark_cli.regenerate_plots_from_cache(
                    results_dir=res_dir,
                    figures_dir=fig_regen_dir,
                    config_path=None,
                )
                m_build.assert_not_called()
                m_rka.assert_not_called()
                m_rk4.assert_not_called()
                m_ed1.assert_not_called()
                m_ed2.assert_not_called()
                m_run.assert_not_called()
                self.assertIsNone(mismatch)
                self.assertEqual(cached_out.config_fingerprint, res.config_fingerprint)

            fig_names = {p.name for p in figs}
            for stem in (
                "E0_vs_g",
                "E1_vs_g",
                "E0_abs_error_vs_g",
                "E1_abs_error_vs_g",
                "ROD_MKU_O2_vs_ell",
                "ROD_MKU_O3_vs_ell",
            ):
                self.assertIn(f"{stem}.pdf", fig_names)
                self.assertNotIn(f"{stem}.png", fig_names)
            self.assertFalse(any("convergence_summary" in n for n in fig_names))
            self.assertFalse(any("rel_error" in n for n in fig_names))
            self.assertFalse(any("common_domain" in n for n in fig_names))

            # Test 18b: Config mismatch notice when user edits config without re-running
            alt_cfg = Path(tmp) / "edited_cfg.py"
            alt_cfg.write_text(
                "OMEGA = 1.0\nG_MIN = 0.0\nG_MAX = 0.2\nG_STEP = 0.1\n"
                "MIN_ORDER = 2\nMAX_ORDER = 4\nOUTPUT_NAME = 'm8_test'\n",
                encoding="utf-8",
            )
            _, _, notice = plot_benchmark_cli.regenerate_plots_from_cache(
                results_dir=res_dir,
                figures_dir=fig_regen_dir,
                config_path=alt_cfg,
            )
            self.assertIsNotNone(notice)
            assert notice is not None
            self.assertIn("differs from the cached results", notice)

            # Missing cache must raise informative FileNotFoundError (no silent recompute)
            with self.assertRaises(FileNotFoundError) as ctx:
                load_benchmark_cache(Path(tmp) / "missing_cache_dir")
            self.assertIn("run_benchmark.py", str(ctx.exception))


class TestWegnerAndTruncationScientificAudit(unittest.TestCase):
    """Tests 19 & 20: Independent Wegner Fock-matrix checks and truncation boundary/closure checks."""

    def test_19_wegner_fock_matrix_consistency_and_experimental_flag(self) -> None:
        model = QuarticOscillatorModel(omega=1)
        g_frac = Fraction(1, 5)
        h_bare = model.hamiltonian_expression(g=g_frac)

        # Build independent extended 50x50 Fock-space matrix representation
        dim = 50
        interior = 10
        a = np.zeros((dim, dim), dtype=np.float64)
        for n in range(1, dim):
            a[n - 1, n] = math.sqrt(n)
        adag = a.T

        def to_mat(expr: OperatorExpression) -> np.ndarray:
            out = np.zeros((dim, dim), dtype=np.float64)
            p_a = [np.eye(dim)]
            p_ad = [np.eye(dim)]
            max_p = max((max(m.m, m.n) for m in expr.terms), default=0)
            for _ in range(max_p):
                p_ad.append(p_ad[-1] @ adag)
                p_a.append(p_a[-1] @ a)
            for mon, c in expr.terms.items():
                out += float(c) * (p_ad[mon.m] @ p_a[mon.n])
            return out

        H_mat = to_mat(h_bare)
        Hd_mat = np.diag(np.diag(H_mat))
        Hnd_mat = H_mat - Hd_mat
        eta_mat = Hd_mat @ Hnd_mat - Hnd_mat @ Hd_mat
        dH_mat = eta_mat @ H_mat - H_mat @ eta_mat

        eta_expr = WegnerGenerator(truncate_generator=False).apply(h_bare)
        self.assertTrue(eta_expr.is_anti_hermitian())
        self.assertLess(
            np.max(np.abs(to_mat(eta_expr)[:interior, :interior] - eta_mat[:interior, :interior])),
            1e-11,
        )

        # Degree(8) full_eta must reproduce exact bare [[H_d, H_nd], H] on interior Fock block
        builder = FlowEquationBuilder()
        sys_d8 = builder.build(
            model, WegnerGenerator(truncate_generator=False), DegreeTruncation(8), HermitianSymmetry()
        )
        y0 = sys_d8.initial_values_exact(g_frac)
        rhs_comb = sys_d8.evaluate_rhs_exact(y0)
        self.assertEqual(rhs_comb, sys_d8.evaluate_rhs_raw_exact(y0))
        self.assertEqual(rhs_comb, sys_d8.evaluate_rhs_two_stage_exact(y0))

        sym = HermitianSymmetry()
        dH_expr = OperatorExpression.zero()
        for op in sys_d8.basis:
            if rhs_comb[op.index] != 0:
                dH_expr = dH_expr + sym.inflate(op.monomial) * rhs_comb[op.index]
        self.assertLess(
            np.max(np.abs(to_mat(dH_expr)[:interior, :interior] - dH_mat[:interior, :interior])),
            1e-9,
        )

        # Stability classification marks Wegner as experimental
        self.assertEqual(GENERATOR_STABILITY["Wegner"], "experimental")
        cfg_w = validate_and_resolve_config(
            _base_config(
                MIN_ORDER=2,
                MAX_ORDER=2,
                GENERATOR={"type": "Wegner", "params": {"truncate_generator": True}},
            )
        )
        self.assertTrue(cfg_w.runs[0].is_experimental)
        self.assertEqual(cfg_w.runs[0].generator_stability, "experimental")

    def test_20_truncation_boundary_closure_and_stability_classifications(self) -> None:
        model = QuarticOscillatorModel(omega=1)
        builder = FlowEquationBuilder()
        sym = HermitianSymmetry()

        # DegreeTruncation(4) closes on 6 bare ops with max_degree <= 4
        sys_d4 = builder.build(model, MKUGenerator(), DegreeTruncation(4), sym)
        self.assertEqual(sys_d4.num_operators, 6)
        self.assertTrue(all(op.monomial.degree <= 4 for op in sys_d4.basis))

        # ParticleNumberTruncation(max_n=4) == (max_cre=4, max_ann=4)
        sys_pn1 = builder.build(model, MKUGenerator(), ParticleNumberTruncation(max_n=4), sym)
        sys_pn2 = builder.build(
            model, MKUGenerator(), ParticleNumberTruncation(max_cre=4, max_ann=4), sym
        )
        self.assertEqual(sys_pn1.num_operators, sys_pn2.num_operators)
        self.assertEqual(sys_pn1.num_combined_terms, sys_pn2.num_combined_terms)

        # CompositeTruncation acts as exact intersection (PO(4) + Band(2) enforces band <= 2)
        sys_comp = builder.build(
            model,
            MKUGenerator(),
            CompositeTruncation([PerturbativeOrderTruncation(4), BandWidthTruncation(2)]),
            sym,
        )
        self.assertTrue(all(op.monomial.band <= 2 for op in sys_comp.basis))
        self.assertTrue(all(op.min_order <= 4 for op in sys_comp.basis))

        # Non-closing standalone schemes are rejected
        for bad_trunc in (
            BandWidthTruncation(4),
            NoTruncation(),
            ParticleNumberTruncation(max_cre=4),
        ):
            self.assertFalse(bad_trunc.is_finite_closing)
            with self.assertRaises(ValueError):
                builder.build(model, MKUGenerator(), bad_trunc, sym)

        # Stability registry reflects audited tiers
        self.assertEqual(TRUNCATION_STABILITY["perturbative_order"], "stable")
        self.assertEqual(TRUNCATION_STABILITY["degree"], "experimental")
        self.assertEqual(TRUNCATION_STABILITY["particle_number"], "experimental")
        self.assertEqual(TRUNCATION_STABILITY["composite"], "experimental")
        self.assertEqual(TRUNCATION_STABILITY["bandwidth"], "invalid_standalone")
        self.assertEqual(TRUNCATION_STABILITY["none"], "invalid_standalone")


class TestMilestone81RunIntegrityAndCommonDomain(unittest.TestCase):
    """Milestone 8.1 regression tests: overwrite protection, provenance, and common-domain errors."""

    def test_existing_results_cannot_be_silently_overwritten_by_different_config(self) -> None:
        cfg_a = validate_and_resolve_config(_base_config(MIN_ORDER=2, MAX_ORDER=2, OUTPUT_NAME="shared_dir"))
        cfg_b = validate_and_resolve_config(_base_config(MIN_ORDER=3, MAX_ORDER=3, OUTPUT_NAME="shared_dir"))

        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "res"
            fig_dir = Path(tmp) / "fig"

            res_a = BenchmarkRunner().run(cfg_a, results_root=res_dir, figures_root=fig_dir)
            orig_config_text = (res_dir / "config.json").read_text(encoding="utf-8")
            orig_npz_bytes = (res_dir / CACHE_NPZ_FILENAME).read_bytes()

            # Provenance helper identifies existing run accurately
            prov = inspect_existing_output_directory(res_dir)
            self.assertTrue(prov["has_existing_run"])
            self.assertEqual(prov["config_fingerprint"], res_a.config_fingerprint)
            self.assertEqual(prov["runs"], ["MKU_O2"])

            # Attempting to run a different config into the same dir MUST fail BEFORE any computation
            with (
                patch.object(FlowEquationBuilder, "build", side_effect=AssertionError("Must fail before build!")) as m_b,
                patch.object(ExactDiagonalizationSolver, "check_convergence", side_effect=AssertionError("Must fail before ED!")) as m_ed,
            ):
                with self.assertRaises(FileExistsError) as ctx:
                    BenchmarkRunner().run(cfg_b, results_root=res_dir, figures_root=fig_dir, overwrite=False)
                m_b.assert_not_called()
                m_ed.assert_not_called()
            self.assertIn("--overwrite", str(ctx.exception))

            # Existing files must remain 100% untouched
            self.assertEqual((res_dir / "config.json").read_text(encoding="utf-8"), orig_config_text)
            self.assertEqual((res_dir / CACHE_NPZ_FILENAME).read_bytes(), orig_npz_bytes)

            # Explicit overwrite=True succeeds cleanly
            res_b = BenchmarkRunner().run(cfg_b, results_root=res_dir, figures_root=fig_dir, overwrite=True)
            self.assertIn("MKU_O3", res_b.run_results)
            prov_b = inspect_existing_output_directory(res_dir)
            self.assertEqual(prov_b["config_fingerprint"], res_b.config_fingerprint)

    def test_legacy_config_json_only_directory_is_protected_from_silent_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            legacy_dir = Path(tmp) / "legacy_run"
            legacy_dir.mkdir()
            (legacy_dir / "config.json").write_text(
                json.dumps({"output_name": "legacy", "resolved_runs": [{"run_id": "Old_O2"}]}),
                encoding="utf-8",
            )
            prov = inspect_existing_output_directory(legacy_dir)
            self.assertTrue(prov["has_existing_run"])
            self.assertEqual(prov["fingerprint_source"], "config.json")
            self.assertEqual(prov["runs"], ["Old_O2"])

            # Legacy Milestone 7 directory without numerical cache MUST be rejected even with matching fingerprint
            with self.assertRaises(FileExistsError) as ctx_leg:
                check_output_directory_safety(legacy_dir, prov["config_fingerprint"], overwrite=False)
            self.assertIn("legacy", str(ctx_leg.exception).lower())

            with self.assertRaises(FileExistsError):
                check_output_directory_safety(legacy_dir, "different_fingerprint_hex", overwrite=False)

    def test_same_fingerprint_and_unreadable_metadata_are_rejected_without_overwrite(self) -> None:
        cfg_a = validate_and_resolve_config(_base_config(MIN_ORDER=2, MAX_ORDER=2, OUTPUT_NAME="immut_dir"))

        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "res"
            fig_dir = Path(tmp) / "fig"
            res_a = BenchmarkRunner().run(cfg_a, results_root=res_dir, figures_root=fig_dir)
            orig_manifest = (res_dir / "manifest.json").read_text(encoding="utf-8")

            # Case 2: SAME configuration fingerprint MUST also be rejected when overwrite=False
            with (
                patch.object(FlowEquationBuilder, "build", side_effect=AssertionError("Must fail before build!")) as m_b,
                patch.object(ExactDiagonalizationSolver, "check_convergence", side_effect=AssertionError("Must fail before ED!")) as m_ed,
            ):
                with self.assertRaises(FileExistsError) as ctx_same:
                    BenchmarkRunner().run(cfg_a, results_root=res_dir, figures_root=fig_dir, overwrite=False)
                m_b.assert_not_called()
                m_ed.assert_not_called()
            self.assertIn("SAME configuration fingerprint", str(ctx_same.exception))
            self.assertEqual((res_dir / "manifest.json").read_text(encoding="utf-8"), orig_manifest)

            # Case 3: Corrupted / unreadable provenance metadata MUST be rejected when overwrite=False
            bad_dir = Path(tmp) / "corrupted_res"
            bad_dir.mkdir()
            (bad_dir / CACHE_METADATA_FILENAME).write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(FileExistsError) as ctx_bad:
                check_output_directory_safety(bad_dir, res_a.config_fingerprint, overwrite=False)
            self.assertIn("could not be verified", str(ctx_bad.exception))

    def test_fresh_process_plot_benchmark_cli_and_npz_common_domain_masks(self) -> None:
        cfg = validate_and_resolve_config(_base_config(MIN_ORDER=2, MAX_ORDER=3, OUTPUT_NAME="subproc_plot"))
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "res"
            fig_dir = Path(tmp) / "fig_fresh"
            BenchmarkRunner().run(cfg, results_root=res_dir, figures_root=Path(tmp) / "fig_init")

            # Verify explicit common-domain boolean mask stored in benchmark_results.npz
            with np.load(res_dir / CACHE_NPZ_FILENAME, allow_pickle=False) as zf:
                self.assertIn("common_mask__primary_sweep__L0", zf.files)
                self.assertIn("common_mask__primary_sweep__L1", zf.files)
                self.assertTrue(np.all(zf["common_mask__primary_sweep__L0"]))

            # Run scripts/plot_benchmark.py in a genuinely fresh Python subprocess
            script_path = Path(__file__).resolve().parents[1] / "scripts" / "plot_benchmark.py"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(script_path),
                    "--results-dir",
                    str(res_dir),
                    "--figures-dir",
                    str(fig_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("plot-only", proc.stdout)
            self.assertTrue((fig_dir / "E0_abs_error_vs_g.pdf").exists())
            self.assertFalse((fig_dir / "E0_abs_error_vs_g.png").exists())
            self.assertFalse((fig_dir / "E0_rel_error_vs_g.pdf").exists())
            self.assertFalse((fig_dir / "E0_common_domain_abs_error_vs_g.pdf").exists())
            self.assertFalse((fig_dir / "convergence_summary.pdf").exists())
            self.assertFalse((fig_dir / "convergence_summary.png").exists())

    def test_common_domain_error_statistics_and_plots_differ_from_method_specific(self) -> None:
        gs = np.array([0.0, 0.1, 0.2, 0.3], dtype=np.float64)
        ed = CachedEDData(
            omega=1.0,
            cutoffs=(20, 40, 60),
            tol=1e-10,
            levels=(0, 1),
            g_values=gs,
            converged=np.array([True, True, True, True]),
            n_basis=np.array([20, 40, 40, 60], dtype=np.int64),
            verified_through_max=np.array([True, True, True, True]),
            energies_by_level={
                0: np.array([0.5, 0.6, 0.7, 0.8]),
                1: np.array([1.5, 2.0, 2.5, 3.0]),
            },
            cutoff_errors_by_level={
                0: np.array([0.0, 1e-12, 2e-12, 3e-12]),
                1: np.array([0.0, 2e-12, 3e-12, 4e-12]),
            },
        )

        # Method A converges only on [0.0, 0.1] (2 pts), fails on [0.2, 0.3]
        # Method B converges on all 4 pts [0.0, 0.1, 0.2, 0.3], with much larger error at g=0.3
        def _make_run(rid: str, e0: list[float], e1: list[float], valid_mask: list[bool]) -> CachedRunData:
            val_arr = np.array(valid_mask, dtype=bool)
            e_map = {0: np.array(e0, dtype=np.float64), 1: np.array(e1, dtype=np.float64)}
            abs_e, rel_e = compute_error_arrays(
                cut_energies_by_level=e_map,
                cut_valid_flags=val_arr,
                ed_reference=ed,
                energy_levels=(0, 1),
            )
            sts = tuple(POINT_STATUS_CONVERGED if v else POINT_STATUS_DIVERGED for v in valid_mask)
            return CachedRunData(
                run_id=rid,
                display_label=rid,
                source="primary_sweep",
                comparison_group=None,
                omax_pair_key=None,
                generator_name="MKU",
                generator_type="MKU",
                generator_stability="stable",
                truncation_name="PerturbativeOrder",
                truncation_type="perturbative_order",
                truncation_stability="stable",
                is_experimental=False,
                order=4 if rid == "Method_A" else 5,
                variant="full",
                omax_info={"enabled": False},
                decoupled_max_level=None,
                num_operators=15,
                num_raw_constants=100,
                num_combined_terms=50,
                g_values=gs,
                statuses=sts,
                termination_reasons=tuple("ok" if v else "div" for v in valid_mask),
                cut_valid_flags=val_arr,
                ell_finals=np.array([0.0, 5.0, 5.0, 5.0]),
                rod_finals=np.array([0.0, 1e-9, 1e-9, 1e-9]),
                rod_selected_finals=np.array([0.0, 1e-9, 1e-9, 1e-9]),
                generator_norm_finals=np.array([0.0, 1e-9, 1e-9, 1e-9]),
                all_offdiag_finals=np.array([0.0, 1e-9, 1e-9, 1e-9]),
                accepted_steps=np.array([0, 50, 50, 50], dtype=np.int64),
                rejected_steps=np.array([0, 0, 0, 0], dtype=np.int64),
                reached_l_max=np.zeros(4, dtype=bool),
                reached_rod_tol=val_arr,
                reached_div_limit=~val_arr,
                is_finite_solution=np.ones(4, dtype=bool),
                energies_by_level=e_map,
                abs_errors_by_level=abs_e,
                rel_errors_pct_by_level=rel_e,
                rod_trajectories=(),
                status_counts={POINT_STATUS_CONVERGED: int(np.count_nonzero(val_arr))},
                last_converged_g=float(gs[np.nonzero(val_arr)[0][-1]]),
                first_unsuccessful_g=None if np.all(val_arr) else float(gs[np.nonzero(~val_arr)[0][0]]),
            )

        run_a = _make_run("Method_A", [0.5, 0.62, np.nan, np.nan], [1.5, 2.04, np.nan, np.nan], [True, True, False, False])
        run_b = _make_run("Method_B", [0.5, 0.605, 0.75, 0.90], [1.5, 2.01, 2.60, 3.20], [True, True, True, True])

        common = compute_common_domain_summary([run_a, run_b], ed, (0, 1))
        c0 = common["0"]
        self.assertEqual(c0["domain_scope"], "common_domain")
        self.assertEqual(c0["common_point_count"], 2)
        self.assertAlmostEqual(c0["common_g_min"], 0.0)
        self.assertAlmostEqual(c0["common_g_max"], 0.1)
        self.assertTrue(c0["domains_differ_across_methods"])
        # On the common domain [0.0, 0.1], Method B is MORE accurate (0.005 vs 0.02),
        # even though Method B's method-specific max error at g=0.3 is 0.10!
        self.assertAlmostEqual(c0["methods"]["Method_A"]["max_abs_error"], 0.02, places=12)
        self.assertAlmostEqual(c0["methods"]["Method_B"]["max_abs_error"], 0.005, places=12)

        # Verify plot mask & common-domain error plots are generated
        mask0, differs = compute_common_plot_mask([run_a, run_b], ed, 0, "all_independent")
        self.assertTrue(differs)
        np.testing.assert_array_equal(mask0, np.array([True, True, False, False]))

        with tempfile.TemporaryDirectory() as tmp:
            cdata = CachedBenchmarkData(
                schema_version=CACHE_SCHEMA_VERSION,
                run_uid="cd_test",
                created_utc="2026-12-15T00:00:00+00:00",
                output_name="cd_test",
                config_fingerprint="deadbeef",
                results_dir=Path(tmp) / "res",
                figures_dir=Path(tmp) / "fig",
                omega=1.0,
                g_min=0.0,
                g_max=0.3,
                g_step=0.1,
                energy_levels=(0, 1),
                rod_convention="rod_weighted",
                rod_tol=1e-8,
                div_limit=100.0,
                energy_inset_enabled=False,
                energy_inset_g_range=(0.05, 0.15),
                convergence_policy="all_independent",
                generate_error_plots=True,
                ed_reference=ed,
                run_results={"Method_A": run_a, "Method_B": run_b},
                metadata={},
            )
            summary = build_validation_summary(cdata)
            self.assertEqual(summary["runs"]["Method_B"]["levels"]["0"]["domain_scope"], "method_specific")
            self.assertAlmostEqual(summary["runs"]["Method_B"]["levels"]["0"]["max_abs_error"], 0.10, places=12)
            self.assertIn("primary_sweep", summary["common_domain_comparisons"])
            self.assertAlmostEqual(
                summary["common_domain_comparisons"]["primary_sweep"]["0"]["methods"]["Method_B"]["max_abs_error"],
                0.005,
                places=12,
            )

            figs = BenchmarkPlotter().plot_all(cdata)
            names = {p.name for p in figs}
            for stem in (
                "E0_abs_error_vs_g",
                "E1_abs_error_vs_g",
            ):
                self.assertIn(f"{stem}.pdf", names)
                self.assertNotIn(f"{stem}.png", names)
            self.assertFalse(any("rel_error" in n for n in names))
            self.assertFalse(any("common_domain" in n for n in names))


if __name__ == "__main__":
    unittest.main()
