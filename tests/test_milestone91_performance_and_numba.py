"""Milestone 9.1 tests: Python optimizations, RHS caching safety, optional Numba backend,
lazy import / missing dependency handling, and Python-vs-Numba numerical parity.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from anharmonic_cut import (
    AdaptiveRKAIntegrator,
    CUTSpectrumCalculator,
    DeepCUTOmaxPruner,
    DegreeTruncation,
    FlowConfig,
    FlowEquationBuilder,
    MKUGenerator,
    PerturbativeOrderTruncation,
    QuarticOscillatorModel,
    RK4Integrator,
    RODCalculator,
    RODConvention,
    ReducedGenerator,
    WegnerGenerator,
)
from anharmonic_cut.benchmark import (
    BenchmarkRunner,
    CACHE_METADATA_FILENAME,
    load_benchmark_cache,
    validate_and_resolve_config,
)
from anharmonic_cut.integrator import (
    SUPPORTED_COMPUTATIONAL_BACKENDS,
    get_compiled_rhs,
    validate_computational_backend,
)

try:
    import numba as _NUMBA_MOD  # noqa: F401

    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


class TestBackendSelectionLazyImportAndRHSCache(unittest.TestCase):
    """Tests for backend validation, lazy Numba import, missing dependency error, and RHS cache safety."""

    def test_backend_validation_and_defaults(self) -> None:
        self.assertEqual(SUPPORTED_COMPUTATIONAL_BACKENDS, ("python", "numba"))
        self.assertEqual(validate_computational_backend("python"), "python")
        self.assertEqual(validate_computational_backend("NUMBA"), "numba")
        for bad in ("cython", "jax", "", 123, None):
            with self.assertRaises(ValueError):
                validate_computational_backend(bad)  # type: ignore[arg-type]

        # Default backend in integrators and config is "python"
        self.assertEqual(AdaptiveRKAIntegrator().backend, "python")
        self.assertEqual(RK4Integrator().backend, "python")
        cfg = validate_and_resolve_config({"MIN_ORDER": 2, "MAX_ORDER": 2, "G_MIN": 0.0, "G_MAX": 0.1, "G_STEP": 0.1})
        self.assertEqual(cfg.computational_backend, "python")
        self.assertEqual(cfg.integrator.backend, "python")

    def test_importing_package_and_running_python_backend_never_imports_numba(self) -> None:
        code = (
            "import sys; "
            "from anharmonic_cut import QuarticOscillatorModel, MKUGenerator, "
            "PerturbativeOrderTruncation, FlowEquationBuilder, AdaptiveRKAIntegrator, FlowConfig; "
            "s = FlowEquationBuilder().build(QuarticOscillatorModel(1), MKUGenerator(), PerturbativeOrderTruncation(2)); "
            "AdaptiveRKAIntegrator(backend='python').integrate(s, s.initial_values_float(0.1, 1.0), FlowConfig(l_max=5.0)); "
            "assert 'numba' not in sys.modules, 'numba must NOT be imported for python backend!'; "
            "print('LAZY_IMPORT_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(PACKAGE_ROOT),
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "MPLCONFIGDIR": "/tmp/mpl_cache"},
        )
        self.assertIn("LAZY_IMPORT_OK", proc.stdout)

    def test_missing_numba_raises_clear_error_without_silent_fallback(self) -> None:
        with patch.dict(sys.modules, {"numba": None}):
            with self.assertRaises(ImportError) as ctx_rka:
                AdaptiveRKAIntegrator(backend="numba")
            self.assertIn("numba", str(ctx_rka.exception).lower())
            self.assertIn("python", str(ctx_rka.exception).lower())

            with self.assertRaises(ImportError) as ctx_rk4:
                RK4Integrator(backend="numba")
            self.assertIn("numba", str(ctx_rk4.exception).lower())

            with self.assertRaises(ImportError):
                validate_and_resolve_config(
                    {
                        "COMPUTATIONAL_BACKEND": "numba",
                        "MIN_ORDER": 2,
                        "MAX_ORDER": 2,
                        "G_MIN": 0.0,
                        "G_MAX": 0.1,
                        "G_STEP": 0.1,
                    }
                )

    def test_compiled_rhs_cache_reuses_same_system_and_isolates_distinct_systems(self) -> None:
        model = QuarticOscillatorModel(omega=1)
        builder = FlowEquationBuilder()
        sys_mku_o4 = builder.build(model, MKUGenerator(), PerturbativeOrderTruncation(4))
        sys_mku_o4_pruned = DeepCUTOmaxPruner(4, target_qp=1).prune(sys_mku_o4).pruned_system
        sys_red_o4 = builder.build(model, ReducedGenerator(qp=1), PerturbativeOrderTruncation(4))
        sys_weg = builder.build(model, WegnerGenerator(truncate_generator=True), DegreeTruncation(4))

        rhs1 = get_compiled_rhs(sys_mku_o4)
        rhs2 = get_compiled_rhs(sys_mku_o4)
        self.assertIs(rhs1, rhs2)

        rhs_pruned = get_compiled_rhs(sys_mku_o4_pruned)
        rhs_red = get_compiled_rhs(sys_red_o4)
        rhs_weg = get_compiled_rhs(sys_weg)

        self.assertIsNot(rhs1, rhs_pruned)
        self.assertIsNot(rhs1, rhs_red)
        self.assertIsNot(rhs1, rhs_weg)
        self.assertEqual(rhs1.num_operators, 15)
        self.assertEqual(rhs_pruned.num_operators, 9)
        self.assertEqual(rhs_weg.polynomial_degree, 3)


@unittest.skipUnless(HAS_NUMBA, "Optional numba dependency is not installed.")
class TestPythonVsNumbaNumericalParity(unittest.TestCase):
    """Comprehensive Python vs Numba parity across bilinear, cubic, Omax, Reduced, RK4, and RKA."""

    @classmethod
    def setUpClass(cls) -> None:
        model = QuarticOscillatorModel(omega=1)
        builder = FlowEquationBuilder()
        cls.sys_mku_o4 = builder.build(model, MKUGenerator(), PerturbativeOrderTruncation(4))
        cls.sys_mku_o4_omax = DeepCUTOmaxPruner(4, target_qp=1).prune(cls.sys_mku_o4).pruned_system
        cls.sys_red_o4 = builder.build(model, ReducedGenerator(qp=1), PerturbativeOrderTruncation(4))
        cls.sys_weg_deg4 = builder.build(
            model, WegnerGenerator(truncate_generator=True), DegreeTruncation(4)
        )
        cls.spec_calc = CUTSpectrumCalculator()

    def _assert_flow_parity(
        self,
        sys_obj,
        g: float,
        integrator_py,
        integrator_nb,
        cfg: FlowConfig,
        *,
        y_tol: float = 1e-12,
        e_tol: float = 1e-12,
        ell_tol: float = 1e-5,
    ) -> None:
        rod_c = RODCalculator(sys_obj)
        y0 = sys_obj.initial_values_float(g=g, omega=1.0)
        res_py = integrator_py.integrate(sys_obj, y0, config=cfg, rod_calculator=rod_c)
        res_nb = integrator_nb.integrate(sys_obj, y0, config=cfg, rod_calculator=rod_c)

        self.assertEqual(res_nb.status, res_py.status)
        self.assertEqual(res_nb.accepted_steps, res_py.accepted_steps)
        self.assertEqual(res_nb.rejected_steps, res_py.rejected_steps)

        if res_py.converged:
            np.testing.assert_allclose(res_nb.final_coefficients, res_py.final_coefficients, atol=y_tol, rtol=1e-12)
            self.assertLessEqual(abs(res_nb.final_ell - res_py.final_ell), ell_tol)
            self.assertAlmostEqual(
                res_nb.final_rod.rod_weighted, res_py.final_rod.rod_weighted, delta=1e-11
            )
            self.assertAlmostEqual(
                res_nb.final_rod.generator_norm_weighted,
                res_py.final_rod.generator_norm_weighted,
                delta=1e-11,
            )
            ep = self.spec_calc.extract_from_flow_result(sys_obj, res_py, levels=(0, 1))
            en = self.spec_calc.extract_from_flow_result(sys_obj, res_nb, levels=(0, 1))
            self.assertEqual(en.valid, ep.valid)
            if ep.valid and ep.energies and en.energies:
                for lvl_i in range(len(ep.energies)):
                    self.assertLessEqual(abs(en.energies[lvl_i] - ep.energies[lvl_i]), e_tol)

        if cfg.record_history:
            self.assertEqual(res_nb.ell_values.shape, res_py.ell_values.shape)
            # ROD minimum value & location parity
            i_py = int(np.argmin(res_py.rod_weighted_history))
            i_nb = int(np.argmin(res_nb.rod_weighted_history))
            self.assertLessEqual(
                abs(float(res_nb.ell_values[i_nb]) - float(res_py.ell_values[i_py])),
                1e-4,
            )
            self.assertLessEqual(
                abs(float(res_nb.rod_weighted_history[i_nb]) - float(res_py.rod_weighted_history[i_py])),
                1e-9,
            )
            if cfg.record_coefficients:
                self.assertIsNotNone(res_nb.coefficients_history)
                assert res_nb.coefficients_history is not None and res_py.coefficients_history is not None
                self.assertEqual(res_nb.coefficients_history.shape, res_py.coefficients_history.shape)
            if cfg.record_order_resolved:
                self.assertEqual(
                    set(res_nb.rod_weighted_by_order_history.keys()),
                    set(res_py.rod_weighted_by_order_history.keys()),
                )

    def test_rka_parity_mku_omax_reduced_and_cubic_wegner(self) -> None:
        rka_py = AdaptiveRKAIntegrator(backend="python")
        rka_nb = AdaptiveRKAIntegrator(backend="numba")
        cfg_final = FlowConfig(
            l_max=60.0,
            step_size=1e-3,
            max_step_size=0.1,
            rod_tol=1e-8,
            div_limit=100.0,
            rtol=1e-10,
            atol=1e-10,
            record_history=False,
        )
        cfg_traj = FlowConfig(
            l_max=60.0,
            step_size=1e-3,
            max_step_size=0.05,
            rod_tol=1e-8,
            div_limit=100.0,
            rtol=1e-10,
            atol=1e-10,
            record_history=True,
            record_stride=1,
            record_coefficients=True,
            record_order_resolved=True,
        )

        # Converged + boundary diverging couplings
        for g in (0.0, 0.2, 1.0, 1.3, 1.35):
            self._assert_flow_parity(self.sys_mku_o4, g, rka_py, rka_nb, cfg_final)
        self._assert_flow_parity(self.sys_mku_o4, 1.0, rka_py, rka_nb, cfg_traj)
        self._assert_flow_parity(self.sys_mku_o4, 1.35, rka_py, rka_nb, cfg_traj)

        # DeepCUT Omax pruned + Reduced(qp=1)
        self._assert_flow_parity(self.sys_mku_o4_omax, 0.5, rka_py, rka_nb, cfg_traj)
        self._assert_flow_parity(self.sys_red_o4, 0.5, rka_py, rka_nb, cfg_traj)

        # Cubic Wegner Degree(4) under BOTH WEIGHTED and GENERATOR_NORM conventions
        self._assert_flow_parity(self.sys_weg_deg4, 0.5, rka_py, rka_nb, cfg_traj)
        cfg_weg_gn = FlowConfig(
            l_max=60.0,
            step_size=1e-3,
            max_step_size=0.1,
            rod_convention=RODConvention.GENERATOR_NORM,
            rod_tol=1e-8,
            div_limit=100.0,
            rtol=1e-10,
            atol=1e-10,
            record_history=True,
        )
        self._assert_flow_parity(self.sys_weg_deg4, 0.5, rka_py, rka_nb, cfg_weg_gn)

    def test_rk4_parity_bilinear_and_cubic(self) -> None:
        rk4_py = RK4Integrator(backend="python")
        rk4_nb = RK4Integrator(backend="numba")
        cfg = FlowConfig(
            l_max=5.0,
            step_size=1e-2,
            rod_convention=RODConvention.REPRESENTATIVE,
            rod_tol=1e-8,
            div_limit=100.0,
            record_history=True,
            record_stride=2,
            record_coefficients=True,
            record_order_resolved=True,
        )
        self._assert_flow_parity(self.sys_mku_o4, 0.25, rk4_py, rk4_nb, cfg, y_tol=1e-13, ell_tol=1e-13)
        self._assert_flow_parity(self.sys_weg_deg4, 0.25, rk4_py, rk4_nb, cfg, y_tol=1e-13, ell_tol=1e-13)

    def test_benchmark_runner_end_to_end_python_vs_numba_parity(self) -> None:
        base_raw = {
            "OMEGA": 1.0,
            "G_MIN": 0.0,
            "G_MAX": 0.4,
            "G_STEP": 0.2,
            "ENERGY_LEVELS": (0, 1),
            "RUN_PRIMARY": True,
            "MIN_ORDER": 2,
            "MAX_ORDER": 4,
            "GENERATOR": {"type": "MKU", "params": {}},
            "TRUNCATION": {"type": "perturbative_order", "params": {}},
            "OMAX": {"mode": "off"},
            "INTEGRATOR": {
                "type": "AdaptiveRKA",
                "l_max": 30.0,
                "step_size": 1e-3,
                "energy_max_step_size": 0.1,
                "rod_max_step_size": 0.05,
                "rod_tol": 1e-8,
                "div_limit": 100.0,
                "rtol": 1e-10,
                "atol": 1e-10,
            },
            "ED_CONFIG": {"cutoffs": [20, 40, 60], "tol": 1e-10},
            "ROD_COUPLINGS": {2: [0.2], 3: [0.2], 4: [0.2]},
            "OUTPUT_NAME": "m91_parity",
        }
        cfg_py = validate_and_resolve_config({**base_raw, "COMPUTATIONAL_BACKEND": "python"})
        cfg_nb = validate_and_resolve_config({**base_raw, "COMPUTATIONAL_BACKEND": "numba"})

        with tempfile.TemporaryDirectory() as tmp:
            res_py_dir = Path(tmp) / "res_py"
            res_nb_dir = Path(tmp) / "res_nb"
            BenchmarkRunner().run(cfg_py, results_root=res_py_dir, figures_root=Path(tmp) / "fig_py")
            BenchmarkRunner().run(cfg_nb, results_root=res_nb_dir, figures_root=Path(tmp) / "fig_nb")

            meta_nb = json.loads((res_nb_dir / CACHE_METADATA_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(meta_nb["numerical_settings"]["computational_backend"], "numba")

            c_py = load_benchmark_cache(res_py_dir)
            c_nb = load_benchmark_cache(res_nb_dir)
            for run_id in c_py.run_results:
                rp = c_py.run_results[run_id]
                rn = c_nb.run_results[run_id]
                self.assertEqual(rn.statuses, rp.statuses)
                for lvl in (0, 1):
                    np.testing.assert_allclose(rn.energies_by_level[lvl], rp.energies_by_level[lvl], atol=1e-13)
                    np.testing.assert_allclose(rn.abs_errors_by_level[lvl], rp.abs_errors_by_level[lvl], atol=1e-13)


if __name__ == "__main__":
    unittest.main()
