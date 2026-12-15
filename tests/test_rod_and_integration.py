"""Milestone 4 validation tests: RODCalculator, RK4Integrator, AdaptiveRKAIntegrator,
trajectory comparison against ROD.py and aqo4o.py, symmetry preservation, Wegner cubic
integration, and all convergence/divergence/stopping criteria.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import unittest

import numpy as np

from anharmonic_cut import (
    AdaptiveRKAIntegrator,
    CompiledFlowRHS,
    DeepCUTOmaxPruner,
    DegreeTruncation,
    FlowConfig,
    FlowEquationBuilder,
    FlowStatus,
    HermitianSymmetry,
    IdentitySymmetry,
    MKUGenerator,
    PerturbativeOrderTruncation,
    QuarticOscillatorModel,
    RK4Integrator,
    RODCalculator,
    RODConvention,
    ReducedGenerator,
    WegnerGenerator,
)
from tests.test_baseline_cut import AQO4O_PATH, ROD_PATH


def _load_reference_functions(script_path: Path, func_names: list[str]) -> dict[str, object]:
    """Load multiple pure functions (stripping @njit) from a reference script into one
    shared namespace without executing top-level plotting or driver code.
    """
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))
    wanted = set(func_names)
    selected_nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            node.decorator_list = []
            selected_nodes.append(node)
    found = {n.name for n in selected_nodes if isinstance(n, ast.FunctionDef)}
    missing = wanted - found
    if missing:
        raise KeyError(f"Functions {sorted(missing)} not found in {script_path}")

    module = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, object] = {"np": np}
    exec(compile(module, filename=str(script_path), mode="exec"), namespace)
    return namespace


class TestRODCalculatorAndCompiledRHS(unittest.TestCase):
    def setUp(self) -> None:
        self.model = QuarticOscillatorModel(omega=1)
        self.builder = FlowEquationBuilder()
        self.sys_o4 = self.builder.build(
            self.model, MKUGenerator(), PerturbativeOrderTruncation(4)
        )

    def test_rod_weighted_rep_sqrt2_and_order_resolved_pythagorean_identity(self) -> None:
        rod_calc = RODCalculator(self.sys_o4)
        self.assertEqual(rod_calc.active_indices, (3, 4, 5, 7, 8, 10, 11, 13, 14))
        self.assertEqual(rod_calc.active_weights, (2.0,) * 9)
        self.assertEqual(rod_calc.tracked_orders, (1, 2, 3, 4))

        y = np.array([0.1 * (i + 1) for i in range(15)], dtype=np.float64)
        snap = rod_calc.compute(y)

        # Exact sqrt(2) relationship for Hermitian off-diagonal representatives
        self.assertAlmostEqual(snap.rod_weighted, math.sqrt(2.0) * snap.rod_rep, places=14)
        self.assertAlmostEqual(snap.generator_norm_weighted, snap.rod_weighted, places=14)
        self.assertAlmostEqual(snap.generator_norm_rep, snap.rod_rep, places=14)

        # Pythagorean sum of individual contributions equals total ROD
        indiv_w_sq = sum(v * v for v in snap.individual_weighted.values())
        indiv_r_sq = sum(v * v for v in snap.individual_rep.values())
        self.assertAlmostEqual(math.sqrt(indiv_w_sq), snap.rod_weighted, places=14)
        self.assertAlmostEqual(math.sqrt(indiv_r_sq), snap.rod_rep, places=14)

        # Pythagorean sum of order-resolved RODs equals total ROD
        ord_w_sq = sum(v * v for v in snap.rod_weighted_by_order.values())
        ord_r_sq = sum(v * v for v in snap.rod_rep_by_order.values())
        self.assertAlmostEqual(math.sqrt(ord_w_sq), snap.rod_weighted, places=14)
        self.assertAlmostEqual(math.sqrt(ord_r_sq), snap.rod_rep, places=14)
        for m in (1, 2, 3, 4):
            self.assertAlmostEqual(
                snap.rod_weighted_by_order[m],
                math.sqrt(2.0) * snap.rod_rep_by_order[m],
                places=14,
            )

        # Fast monitor matches snapshot
        self.assertAlmostEqual(
            rod_calc.compute_monitor(y, RODConvention.WEIGHTED), snap.rod_weighted, places=14
        )
        self.assertAlmostEqual(
            rod_calc.compute_monitor(y, RODConvention.REPRESENTATIVE), snap.rod_rep, places=14
        )

    def test_reduced_generator_targets_only_its_active_subset(self) -> None:
        sys_red0 = self.builder.build(
            self.model, ReducedGenerator(qp=0), PerturbativeOrderTruncation(2)
        )
        rod_calc = RODCalculator(sys_red0)
        # Only monomials with m > n and n == 0 should be active in ROD
        for idx in rod_calc.active_indices:
            mon = sys_red0.basis[idx].monomial
            self.assertGreater(mon.m, mon.n)
            self.assertEqual(mon.n, 0)
        # Verify an inactive off-diagonal term like (3, 1) does NOT contribute to Reduced(0) ROD
        y = np.zeros(sys_red0.num_operators, dtype=np.float64)
        idx_31 = sys_red0.index_of(self.sys_o4.basis[4].monomial)
        y[idx_31] = 5.0
        snap = rod_calc.compute(y)
        self.assertEqual(snap.rod_weighted, 0.0)
        self.assertEqual(snap.rod_rep, 0.0)

    def test_wegner_distinguishes_offdiag_hamiltonian_rod_from_generator_norm(self) -> None:
        sys_w = self.builder.build(
            self.model, WegnerGenerator(truncate_generator=True), DegreeTruncation(4)
        )
        rod_calc = RODCalculator(sys_w)
        y0 = np.array(sys_w.initial_values_float(g=0.5), dtype=np.float64)
        snap = rod_calc.compute(y0)

        # Off-diagonal Hamiltonian ROD satisfies sqrt(2) relation
        self.assertAlmostEqual(snap.rod_weighted, math.sqrt(2.0) * snap.rod_rep, places=14)
        # Wegner generator norm ||eta_W|| = ||[H_d, H_nd]|| is quadratic in h and STRICTLY distinct
        self.assertNotAlmostEqual(snap.generator_norm_weighted, snap.rod_weighted, places=3)
        self.assertAlmostEqual(
            snap.generator_norm_weighted, math.sqrt(2.0) * snap.generator_norm_rep, places=14
        )
        # Vectorized eta evaluation matches system.evaluate_eta_float exactly
        eta_vec = rod_calc.evaluate_wegner_eta(y0)
        eta_ref = np.array(sys_w.evaluate_eta_float(y0.tolist()), dtype=np.float64)
        self.assertLess(float(np.max(np.abs(eta_vec - eta_ref))), 1e-14)

    def test_compiled_rhs_matches_float_evaluation_for_bilinear_and_cubic(self) -> None:
        for sys in (
            self.sys_o4,
            self.builder.build(self.model, WegnerGenerator(True), DegreeTruncation(4)),
            self.builder.build(self.model, WegnerGenerator(False), DegreeTruncation(4)),
            self.builder.build(self.model, WegnerGenerator(True), PerturbativeOrderTruncation(2)),
        ):
            compiled = CompiledFlowRHS(sys)
            y = np.linspace(0.2, 1.3, sys.num_operators, dtype=np.float64)
            v_fast = compiled(y)
            v_ref = np.array(sys.evaluate_rhs_float(y.tolist()), dtype=np.float64)
            self.assertLess(float(np.max(np.abs(v_fast - v_ref))), 1e-12)


class TestReferenceValidationAgainstRODAndAqo4o(unittest.TestCase):
    def setUp(self) -> None:
        self.model = QuarticOscillatorModel(omega=1)
        self.gen = MKUGenerator()
        self.builder = FlowEquationBuilder()
        self.rk4 = RK4Integrator()
        self.rka = AdaptiveRKAIntegrator()

        self.sys_o1_ss = self.builder.build(self.model, self.gen, DegreeTruncation(4))
        self.sys_o2 = self.builder.build(self.model, self.gen, PerturbativeOrderTruncation(2))
        self.sys_o3 = self.builder.build(self.model, self.gen, PerturbativeOrderTruncation(3))
        self.sys_o4 = self.builder.build(self.model, self.gen, PerturbativeOrderTruncation(4))

    def test_reproduce_ROD_py_trajectories_orders_1_to_4(self) -> None:
        """Compare RK4 ROD trajectories verbatim against ROD.py for Orders 1-4 using
        identical initial conditions, step size (1e-4), l_max, and rod_rep stopping criterion.
        """
        rod_ns = _load_reference_functions(
            ROD_PATH,
            [
                "f1", "f2", "f3", "f4",
                "runge_kutta_4_O1",
                "runge_kutta_4_O2",
                "runge_kutta_4_O3",
                "runge_kutta_4_O4",
            ],
        )

        # Representative g values matching ROD.py (including exact step size h_step = 1e-4)
        cases = [
            ("O1", self.sys_o1_ss, rod_ns["runge_kutta_4_O1"], 2.0, 20.0, 1e-4),
            ("O2", self.sys_o2, rod_ns["runge_kutta_4_O2"], 2.0, 20.0, 1e-4),
            ("O3", self.sys_o3, rod_ns["runge_kutta_4_O3"], 2.0, 5.0, 1e-4),
            ("O4", self.sys_o4, rod_ns["runge_kutta_4_O4"], 1.0, 8.0, 1e-4),
        ]

        for label, sys, ref_fn, g, lf, h_step in cases:
            ref_l, ref_rod = ref_fn(0.0, lf, h_step, g)  # type: ignore[operator]
            cfg = FlowConfig(
                l_start=0.0,
                l_max=lf,
                step_size=h_step,
                rod_convention=RODConvention.REPRESENTATIVE,
                rod_tol=1e-8,
                min_ell=0.0,
                div_limit=float("inf"),
                record_history=True,
                record_stride=1,
                record_coefficients=False,
                record_order_resolved=False,
            )
            res = self.rk4.integrate_at_coupling(sys, g=g, config=cfg)

            self.assertEqual(res.status, FlowStatus.CONVERGED, f"{label} should converge")
            self.assertEqual(len(res.ell_values), len(ref_l), f"{label} step count mismatch")
            # ROD.py computes l_vals[i] = l + h_step iteratively (~4e-12 cumulative float drift over 40k steps),
            # whereas RK4Integrator uses l_start + i * step_size (exact, matching aqo4o.py).
            self.assertLess(float(np.max(np.abs(res.ell_values - ref_l))), 1e-11)
            self.assertLess(
                float(np.max(np.abs(res.rod_rep_history - ref_rod))),
                1e-13,
                f"{label} rod_rep trajectory differs from ROD.py",
            )
            # Exact sqrt(2) relationship across the entire trajectory
            self.assertLess(
                float(np.max(np.abs(res.rod_weighted_history - math.sqrt(2.0) * res.rod_rep_history))),
                1e-13,
            )

    def test_compare_coefficient_trajectories_against_aqo4o_py(self) -> None:
        """Compare final coefficients h(l_stop), stopping ell, and status verbatim against
        aqo4o.py for Orders 2, 3, and 4 using identical step=1e-3, tol=1e-8, div_limit=1e2.
        """
        aqo_ns = _load_reference_functions(
            AQO4O_PATH, ["f2", "f3", "f4", "rod_value", "runge_kutta_4th"]
        )
        run_ref = aqo_ns["runge_kutta_4th"]

        cases = [
            ("O2", self.sys_o2, aqo_ns["f2"], np.array([3, 4, 5, 7, 8], dtype=np.int64), 1.0),
            ("O3", self.sys_o3, aqo_ns["f3"], np.array([3, 4, 5, 7, 8, 10, 11], dtype=np.int64), 1.0),
            ("O4", self.sys_o4, aqo_ns["f4"], np.array([3, 4, 5, 7, 8, 10, 11, 13, 14], dtype=np.int64), 0.8),
            ("O4_g1.2", self.sys_o4, aqo_ns["f4"], np.array([3, 4, 5, 7, 8, 10, 11, 13, 14], dtype=np.int64), 1.2),
            ("O4_div", self.sys_o4, aqo_ns["f4"], np.array([3, 4, 5, 7, 8, 10, 11, 13, 14], dtype=np.int64), 1.5),
        ]

        for label, sys, f_ref, idx_ref, g in cases:
            y0 = np.array(sys.initial_values_float(g=g), dtype=np.float64)
            ref_l, ref_y, ref_rod, ref_status = run_ref(  # type: ignore[operator]
                f_ref, 0.0, y0, 1e-3, 100.0, idx_ref, 1e-8, 1e2
            )

            cfg = FlowConfig(
                l_start=0.0,
                l_max=100.0,
                step_size=1e-3,
                rod_convention=RODConvention.REPRESENTATIVE,
                rod_tol=1e-8,
                min_ell=0.0,
                div_limit=1e2,
            )
            res = self.rk4.integrate(sys, y0, config=cfg)

            if ref_status == 1:
                self.assertEqual(res.status, FlowStatus.CONVERGED, label)
                self.assertAlmostEqual(res.final_ell, ref_l, places=12)
                self.assertLess(float(np.max(np.abs(res.final_coefficients - ref_y))), 1e-12)
                self.assertAlmostEqual(res.final_rod.rod_rep, ref_rod, places=12)
                self.assertAlmostEqual(
                    res.final_rod.rod_weighted, math.sqrt(2.0) * ref_rod, places=12
                )
            elif ref_status == -1:
                self.assertEqual(res.status, FlowStatus.DIVERGED, label)
                self.assertAlmostEqual(res.final_ell, ref_l, places=12)

    def test_rk4_and_adaptive_rka_agreement(self) -> None:
        """Compare fixed-step RK4 and adaptive step-doubling RKA for identical configurations."""
        for label, sys, g in (
            ("O1_ss", self.sys_o1_ss, 1.0),
            ("O2", self.sys_o2, 1.0),
            ("O3", self.sys_o3, 1.0),
            ("O4", self.sys_o4, 0.8),
        ):
            cfg_rk4 = FlowConfig(
                l_max=20.0,
                step_size=2e-4,
                rod_convention=RODConvention.WEIGHTED,
                rod_tol=1e-9,
                div_limit=1e2,
                record_history=False,
            )
            cfg_rka = FlowConfig(
                l_max=20.0,
                step_size=1e-2,
                rod_convention=RODConvention.WEIGHTED,
                rod_tol=1e-9,
                div_limit=1e2,
                rtol=1e-11,
                atol=1e-11,
            )
            res_rk4 = self.rk4.integrate_at_coupling(sys, g=g, config=cfg_rk4)
            res_rka = self.rka.integrate_at_coupling(sys, g=g, config=cfg_rka)

            self.assertEqual(res_rk4.status, FlowStatus.CONVERGED, label)
            self.assertEqual(res_rka.status, FlowStatus.CONVERGED, label)
            # Final coefficients at convergence agree tightly (< 1e-8)
            self.assertLess(
                float(np.max(np.abs(res_rk4.final_coefficients - res_rka.final_coefficients))),
                1e-8,
                f"RK4 vs RKA coefficient mismatch for {label}",
            )
            # RKA should require dramatically fewer accepted steps than fixed-step RK4
            self.assertLess(res_rka.accepted_steps, res_rk4.accepted_steps)

            # Compare at an exact common intermediate point l = 1.0
            cfg_mid_rk4 = FlowConfig(l_max=1.0, step_size=2e-4, rod_tol=0.0, record_history=False)
            cfg_mid_rka = FlowConfig(
                l_max=1.0, step_size=1e-2, rod_tol=0.0, rtol=1e-11, atol=1e-11, clamp_final_step=True
            )
            mid_rk4 = self.rk4.integrate_at_coupling(sys, g=g, config=cfg_mid_rk4)
            mid_rka = self.rka.integrate_at_coupling(sys, g=g, config=cfg_mid_rka)
            self.assertAlmostEqual(mid_rk4.final_ell, 1.0, places=12)
            self.assertAlmostEqual(mid_rka.final_ell, 1.0, places=12)
            self.assertLess(
                float(np.max(np.abs(mid_rk4.final_coefficients - mid_rka.final_coefficients))),
                1e-9,
            )


class TestSymmetryPreservationWegnerAndStoppingCriteria(unittest.TestCase):
    def setUp(self) -> None:
        self.model = QuarticOscillatorModel(omega=1)
        self.builder = FlowEquationBuilder()
        self.rk4 = RK4Integrator()
        self.rka = AdaptiveRKAIntegrator()

    def test_hermitian_and_identity_symmetry_integration_invariance(self) -> None:
        """Integrate MKU, Reduced(1), and Wegner under BOTH HermitianSymmetry and
        IdentitySymmetry, verifying exact Hermiticity h_{m,n}(l) == h_{n,m}(l) and
        exact orbit-weighted ROD invariance along the entire flow.
        """
        sym_h = HermitianSymmetry()
        sym_id = IdentitySymmetry()

        configs = [
            ("MKU_O2", MKUGenerator(), PerturbativeOrderTruncation(2), 0.5, 1.5),
            ("Reduced1_O2", ReducedGenerator(qp=1), PerturbativeOrderTruncation(2), 0.4, 1.5),
            ("Wegner_D4", WegnerGenerator(True), DegreeTruncation(4), 0.3, 0.5),
        ]

        for label, gen, trunc, g, l_max in configs:
            sys_h = self.builder.build(self.model, gen, trunc, sym_h)
            sys_id = self.builder.build(self.model, gen, trunc, sym_id)
            cfg = FlowConfig(
                l_max=l_max,
                step_size=1e-3,
                rod_convention=RODConvention.WEIGHTED,
                rod_tol=0.0,  # integrate to exact l_max for direct step-for-step comparison
                record_stride=10,
            )
            res_h = self.rk4.integrate_at_coupling(sys_h, g=g, config=cfg)
            res_id = self.rk4.integrate_at_coupling(sys_id, g=g, config=cfg)

            self.assertEqual(len(res_h.ell_values), len(res_id.ell_values), label)
            # Orbit-weighted ROD must be IDENTICAL in both representations!
            self.assertLess(
                float(np.max(np.abs(res_h.rod_weighted_history - res_id.rod_weighted_history))),
                1e-12,
                f"Weighted ROD not invariant across symmetries for {label}",
            )
            # In IdentitySymmetry, verify h_{m,n}(l) == h_{n,m}(l) and equals Hermitian h_{rep}(l)
            assert res_h.coefficients_history is not None
            assert res_id.coefficients_history is not None
            for op in sys_id.basis:
                rep = sym_h.canonical_representative(op.monomial)
                k_h = sys_h.index_of(rep)
                self.assertLess(
                    float(
                        np.max(
                            np.abs(
                                res_id.coefficients_history[:, op.index]
                                - res_h.coefficients_history[:, k_h]
                            )
                        )
                    ),
                    1e-12,
                    f"Hermiticity/symmetry violation on {op.monomial} in {label}",
                )

    def test_cubic_wegner_integration_convergence_and_rka_agreement(self) -> None:
        """Test cubic Wegner flow integration with both RK4 and AdaptiveRKA across
        truncated-eta and full-eta conventions, verifying monotonic decay and distinct ||eta_W||.
        """
        for trunc_eta in (True, False):
            sys_w = self.builder.build(
                self.model, WegnerGenerator(truncate_generator=trunc_eta), DegreeTruncation(4)
            )
            cfg_rk4 = FlowConfig(
                l_max=10.0,
                step_size=1e-4,
                rod_convention=RODConvention.WEIGHTED,
                rod_tol=1e-8,
                div_limit=1e3,
                record_stride=50,
            )
            cfg_rka = FlowConfig(
                l_max=10.0,
                step_size=1e-3,
                rod_convention=RODConvention.WEIGHTED,
                rod_tol=1e-8,
                div_limit=1e3,
                rtol=1e-11,
                atol=1e-11,
            )
            res_rk4 = self.rk4.integrate_at_coupling(sys_w, g=0.5, config=cfg_rk4)
            res_rka = self.rka.integrate_at_coupling(sys_w, g=0.5, config=cfg_rka)

            self.assertEqual(res_rk4.status, FlowStatus.CONVERGED)
            self.assertEqual(res_rka.status, FlowStatus.CONVERGED)
            self.assertLess(res_rk4.final_rod.rod_weighted, 1e-8)
            self.assertLess(res_rk4.final_rod.generator_norm_weighted, 1e-6)
            # Initial generator norm and off-diagonal Hamiltonian ROD must be distinct
            self.assertNotAlmostEqual(
                res_rk4.rod_weighted_history[0],
                res_rk4.generator_norm_weighted_history[0],
                places=2,
            )
            # RK4 (dt=1e-4) and RKA agree closely on converged cubic Wegner coefficients
            self.assertLess(
                float(np.max(np.abs(res_rk4.final_coefficients - res_rka.final_coefficients))),
                1e-7,
            )

        # Also test DeepCUT Omax-pruned system integration at perturbative coupling (g = 0.2)
        # and verify it diverges at strong coupling (g = 0.5) where dropped higher-order feedback matters
        sys_o4 = self.builder.build(
            self.model, MKUGenerator(), PerturbativeOrderTruncation(4)
        )
        pruned = DeepCUTOmaxPruner(4, target_qp=1).prune(sys_o4).pruned_system
        res_pruned_conv = self.rka.integrate_at_coupling(
            pruned, g=0.2, config=FlowConfig(l_max=20.0, step_size=1e-2, rod_tol=1e-8)
        )
        self.assertEqual(res_pruned_conv.status, FlowStatus.CONVERGED)
        res_pruned_div = self.rka.integrate_at_coupling(
            pruned, g=0.5, config=FlowConfig(l_max=20.0, step_size=1e-2, rod_tol=1e-8)
        )
        self.assertEqual(res_pruned_div.status, FlowStatus.DIVERGED)

    def test_all_stopping_conditions_and_rod_convention_consistency(self) -> None:
        sys_o4 = self.builder.build(
            self.model, MKUGenerator(), PerturbativeOrderTruncation(4)
        )

        # 1. Weighted vs Representative stopping tolerance consistency:
        # Since rod_weighted = sqrt(2) * rod_rep, stopping at rod_weighted < 1e-8 requires
        # rod_rep < 1e-8 / sqrt(2), so final_ell(weighted) >= final_ell(rep).
        cfg_w = FlowConfig(
            l_max=20.0, step_size=1e-3, rod_convention=RODConvention.WEIGHTED, rod_tol=1e-8
        )
        cfg_r = FlowConfig(
            l_max=20.0, step_size=1e-3, rod_convention=RODConvention.REPRESENTATIVE, rod_tol=1e-8
        )
        res_w = self.rk4.integrate_at_coupling(sys_o4, g=0.8, config=cfg_w)
        res_r = self.rk4.integrate_at_coupling(sys_o4, g=0.8, config=cfg_r)
        self.assertEqual(res_w.status, FlowStatus.CONVERGED)
        self.assertEqual(res_r.status, FlowStatus.CONVERGED)
        self.assertLess(res_w.final_rod.rod_weighted, 1e-8)
        self.assertLess(res_r.final_rod.rod_rep, 1e-8)
        self.assertGreater(res_r.final_rod.rod_weighted, 1e-8)  # still > 1e-8 by factor ~sqrt(2)!
        self.assertGreater(res_w.final_ell, res_r.final_ell)

        # 2. min_ell guard prevents premature convergence before min_ell
        cfg_min = FlowConfig(
            l_max=20.0, step_size=1e-3, rod_tol=1e-8, min_ell=6.0
        )
        res_min = self.rk4.integrate_at_coupling(sys_o4, g=0.8, config=cfg_min)
        self.assertEqual(res_min.status, FlowStatus.CONVERGED)
        self.assertGreaterEqual(res_min.final_ell, 6.0)

        # 3. MAX_ELL_REACHED when l_max is too short to reach rod_tol
        cfg_short = FlowConfig(l_max=0.5, step_size=1e-3, rod_tol=1e-8)
        res_short_rk4 = self.rk4.integrate_at_coupling(sys_o4, g=0.8, config=cfg_short)
        res_short_rka = self.rka.integrate_at_coupling(sys_o4, g=0.8, config=cfg_short)
        self.assertEqual(res_short_rk4.status, FlowStatus.MAX_ELL_REACHED)
        self.assertEqual(res_short_rka.status, FlowStatus.MAX_ELL_REACHED)
        self.assertAlmostEqual(res_short_rk4.final_ell, 0.5, places=12)
        self.assertAlmostEqual(res_short_rka.final_ell, 0.5, places=12)

        # 4. DIVERGED for Order 4 at g = 1.5 on BOTH RK4 and AdaptiveRKA
        cfg_div = FlowConfig(l_max=8.0, step_size=1e-3, rod_tol=1e-8, div_limit=1e2)
        res_div_rk4 = self.rk4.integrate_at_coupling(sys_o4, g=1.5, config=cfg_div)
        res_div_rka = self.rka.integrate_at_coupling(sys_o4, g=1.5, config=cfg_div)
        self.assertEqual(res_div_rk4.status, FlowStatus.DIVERGED)
        self.assertEqual(res_div_rka.status, FlowStatus.DIVERGED)
        self.assertLess(res_div_rk4.final_ell, 1.0)
        self.assertLess(res_div_rka.final_ell, 1.0)

        # 5. STEP_FAILED when max_step_attempts is exhausted cleanly (never silent!)
        cfg_fail = FlowConfig(
            l_max=5.0,
            step_size=5.0,
            rtol=1e-14,
            atol=1e-14,
            max_step_attempts=1,
        )
        res_fail = self.rka.integrate_at_coupling(sys_o4, g=0.8, config=cfg_fail)
        self.assertEqual(res_fail.status, FlowStatus.STEP_FAILED)
        self.assertGreaterEqual(res_fail.rejected_steps, 1)

        # 6. g = 0 is already diagonal -> immediate CONVERGED at l = 0 with 0 steps
        res_zero = self.rk4.integrate_at_coupling(sys_o4, g=0.0, config=cfg_w)
        self.assertEqual(res_zero.status, FlowStatus.CONVERGED)
        self.assertEqual(res_zero.accepted_steps, 0)
        self.assertEqual(res_zero.final_ell, 0.0)
        self.assertEqual(res_zero.final_rod.rod_weighted, 0.0)


if __name__ == "__main__":
    unittest.main()
