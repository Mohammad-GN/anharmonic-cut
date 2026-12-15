"""Milestone 5 tests: Effective Hamiltonian, CUT spectrum extraction, independent ED, and comparison.

Covers all 10 required validation categories:
1. Exact harmonic oscillator energies at g = 0.
2. Energy extraction from analytically constructed diagonal Hamiltonians (index-based, integrator-free).
3. Exact Fock-space matrix elements of x^4 (and contrast with naive truncated X_N^4).
4. Hermiticity of the ED Hamiltonian matrix.
5. ED Fock-space cutoff convergence and monotonic Rayleigh-Ritz stabilization.
6. Agreement of both ED and CUT with first-order (and second-order) perturbation theory at weak g.
7. CUT energy extraction for MKU and Wegner (plus HermitianSymmetry vs IdentitySymmetry invariance).
8. Low-energy extraction and block decoupling for Reduced(qp).
9. CUT-vs-ED comparisons across perturbative orders 1..4 and multiple coupling strengths.
10. Safe handling of non-converged / diverged / high-residual CUT flows without misleading energies.
"""

from __future__ import annotations

from fractions import Fraction
import math
import unittest

import numpy as np

from anharmonic_cut import (
    AdaptiveRKAIntegrator,
    BasisOperator,
    BosonicMonomial,
    CUTSpectrumCalculator,
    DegreeTruncation,
    EffectiveHamiltonian,
    ExactDiagonalizationSolver,
    FlowConfig,
    FlowEquationBuilder,
    FlowEquationSystem,
    FlowStatus,
    HermitianSymmetry,
    IdentitySymmetry,
    MKUGenerator,
    PerturbativeOrderTruncation,
    QuarticOscillatorModel,
    RODConvention,
    ReducedGenerator,
    SpectrumComparator,
    WegnerGenerator,
)


def _fast_rka_config(
    *,
    l_max: float = 20.0,
    rod_tol: float = 1e-8,
    rod_convention: RODConvention = RODConvention.WEIGHTED,
    div_limit: float = 100.0,
) -> FlowConfig:
    return FlowConfig(
        l_start=0.0,
        l_max=l_max,
        step_size=1e-3,
        rod_convention=rod_convention,
        rod_tol=rod_tol,
        div_limit=div_limit,
        rtol=1e-10,
        atol=1e-10,
        record_history=False,
        record_coefficients=False,
        record_order_resolved=False,
    )


class TestHarmonicOscillatorAndAnalyticalDiagonal(unittest.TestCase):
    """Tests 1 & 2: g = 0 exact harmonic oscillator and analytical diagonal extraction."""

    def test_exact_harmonic_oscillator_energies_g_zero(self) -> None:
        ed = ExactDiagonalizationSolver()
        calc = CUTSpectrumCalculator(residual_rod_tol=1e-12, rod_convention=RODConvention.WEIGHTED)
        integrator = AdaptiveRKAIntegrator()

        for omega in (1.0, 2.5):
            levels = (0, 1, 2, 3, 4, 5)
            expected = tuple(omega * (n + 0.5) for n in levels)

            # Independent ED
            ed_res = ed.solve_converged(
                omega=omega,
                g=0.0,
                levels=levels,
                initial_cutoff=20,
                cutoff_step=10,
                max_cutoff=60,
                tol=1e-14,
            )
            self.assertTrue(ed_res.converged)
            self.assertLessEqual(ed_res.max_error, 1e-14)
            for n, e_ed, e_exp in zip(levels, ed_res.energies, expected):
                self.assertAlmostEqual(e_ed, e_exp, places=13, msg=f"ED failed at omega={omega}, n={n}")

            # CUT (MKU O4 under HermitianSymmetry)
            model = QuarticOscillatorModel(omega=Fraction(omega).limit_denominator(10))
            system = FlowEquationBuilder().build(
                model=model,
                generator=MKUGenerator(),
                truncation=PerturbativeOrderTruncation(4),
                symmetry=HermitianSymmetry(),
            )
            flow_res = integrator.integrate_at_coupling(
                system, g=0.0, omega=omega, config=_fast_rka_config(rod_tol=1e-12)
            )
            self.assertIs(flow_res.status, FlowStatus.CONVERGED)
            self.assertEqual(flow_res.final_ell, 0.0)
            cut_res = calc.extract_from_flow_result(system, flow_res, levels=levels)
            self.assertTrue(cut_res.valid)
            self.assertIsNotNone(cut_res.energies)
            assert cut_res.energies is not None
            for n, e_cut, e_exp in zip(levels, cut_res.energies, expected):
                self.assertAlmostEqual(e_cut, e_exp, places=13, msg=f"CUT failed at omega={omega}, n={n}")

    def test_analytical_diagonal_hamiltonian_shuffled_basis_ordering(self) -> None:
        """Verify diagonal identification uses explicit op.index and monomial.is_diagonal,
        NOT any assumption about basis ordering, and works without any numerical integrator.
        """
        # Deliberately place diagonal operators at shuffled, non-contiguous indices,
        # interleaved with off-diagonal operators (whose coefficients are 0).
        shuffled_basis = (
            BasisOperator(0, BosonicMonomial(2, 0), min_order=1, orbit_weight=2, in_generator=True),
            BasisOperator(1, BosonicMonomial(3, 3), min_order=2, orbit_weight=1, in_generator=False),
            BasisOperator(2, BosonicMonomial(4, 0), min_order=1, orbit_weight=2, in_generator=True),
            BasisOperator(3, BosonicMonomial(1, 1), min_order=0, orbit_weight=1, in_generator=False),
            BasisOperator(4, BosonicMonomial(0, 0), min_order=0, orbit_weight=1, in_generator=False),
            BasisOperator(5, BosonicMonomial(4, 4), min_order=3, orbit_weight=1, in_generator=False),
            BasisOperator(6, BosonicMonomial(2, 2), min_order=1, orbit_weight=1, in_generator=False),
        )
        synthetic_system = FlowEquationSystem(
            basis=shuffled_basis,
            raw_constants=(),
            combined_terms=(),
            generator_name="MKU",
            truncation_name="SyntheticDiagonal",
            symmetry_name="HermitianSymmetry",
        )

        # Assign exact distinct coefficients to k = 0, 1, 2, 3, 4; off-diagonal = 0
        c0, c1, c2, c3, c4 = 0.75, 1.25, 0.3, -0.05, 0.01
        coeffs = np.array([0.0, c3, 0.0, c1, c0, c4, c2], dtype=np.float64)

        eff_h = EffectiveHamiltonian(synthetic_system, coeffs)
        self.assertEqual(dict(eff_h.diagonal_indices), {0: 4, 1: 3, 2: 6, 3: 1, 4: 5})
        self.assertEqual(eff_h.rod.rod_weighted, 0.0)
        self.assertEqual(eff_h.residual_all_offdiag_weighted, 0.0)

        calc = CUTSpectrumCalculator(residual_rod_tol=1e-12)
        levels = (0, 1, 2, 3, 4, 5, 6)
        cut_res = calc.extract(eff_h, levels=levels)
        self.assertTrue(cut_res.valid)
        assert cut_res.energies is not None

        for n, e_val in zip(levels, cut_res.energies):
            expected = (
                c0
                + c1 * math.perm(n, 1)
                + (c2 * math.perm(n, 2) if n >= 2 else 0.0)
                + (c3 * math.perm(n, 3) if n >= 3 else 0.0)
                + (c4 * math.perm(n, 4) if n >= 4 else 0.0)
            )
            self.assertAlmostEqual(e_val, expected, places=13)

        # Cross-check against full Fock matrix diagonal
        mat = eff_h.to_fock_matrix(7)
        np.testing.assert_allclose(mat, np.diag(cut_res.energies), atol=1e-13)


class TestIndependentExactDiagonalization(unittest.TestCase):
    """Tests 3, 4, & 5: x^4 matrix elements, Hermiticity, and ED cutoff convergence."""

    @staticmethod
    def _position_matrix(omega: float, dim: int) -> np.ndarray:
        """Build truncated position operator matrix X_dim = (a + a†) / sqrt(2 omega)."""
        x = np.zeros((dim, dim), dtype=np.float64)
        scale = 1.0 / math.sqrt(2.0 * omega)
        for n in range(dim - 1):
            val = scale * math.sqrt(float(n + 1))
            x[n, n + 1] = val
            x[n + 1, n] = val
        return x

    def test_exact_projected_x4_matrix_elements_and_boundary_accuracy(self) -> None:
        for omega in (1.0, 1.75):
            n_fock = 12
            x4_exact = ExactDiagonalizationSolver.build_x4_matrix(omega, n_fock)

            # Exact projection P_N x^4 P_N equals the top-left NxN block of (X_{N+4})^4
            x_padded = self._position_matrix(omega, n_fock + 4)
            x4_padded = np.linalg.matrix_power(x_padded, 4)[:n_fock, :n_fock]
            np.testing.assert_allclose(x4_exact, x4_padded, rtol=1e-13, atol=1e-13)

            # In contrast, naive (X_N)^4 omits intermediate states |N>, |N+1> on boundary rows
            x_trunc = self._position_matrix(omega, n_fock)
            x4_naive = np.linalg.matrix_power(x_trunc, 4)
            boundary_diff = abs(x4_exact[n_fock - 1, n_fock - 1] - x4_naive[n_fock - 1, n_fock - 1])
            self.assertGreater(
                boundary_diff,
                1.0,
                msg="Naive (X_N)^4 must differ substantially from exact projected P_N x^4 P_N on boundary row.",
            )

            # Also independently verify against QuarticOscillatorModel's algebraic normal-ordered V
            model = QuarticOscillatorModel(omega=Fraction(omega).limit_denominator(100))
            system = FlowEquationBuilder().build(
                model=model,
                generator=MKUGenerator(),
                truncation=PerturbativeOrderTruncation(1),
                symmetry=HermitianSymmetry(),
            )
            y0 = system.initial_values_float(g=1.0, omega=omega)
            h_from_algebra = EffectiveHamiltonian(system, y0).to_fock_matrix(n_fock)
            h_from_ed = ExactDiagonalizationSolver.build_hamiltonian_matrix(omega, 1.0, n_fock)
            np.testing.assert_allclose(h_from_ed, h_from_algebra, rtol=1e-13, atol=1e-13)

    def test_ed_hamiltonian_hermiticity(self) -> None:
        for omega, g, n_fock in ((1.0, 0.0, 15), (1.0, 0.5, 30), (2.2, 1.3, 25)):
            h_mat = ExactDiagonalizationSolver.build_hamiltonian_matrix(omega, g, n_fock)
            np.testing.assert_array_equal(h_mat, h_mat.T)
            self.assertTrue(np.all(np.isfinite(h_mat)))

    def test_ed_cutoff_convergence_and_variational_monotonicity(self) -> None:
        ed = ExactDiagonalizationSolver()
        cutoffs = (12, 24, 40, 60, 80, 100)
        conv = ed.check_convergence(omega=1.0, g=0.5, cutoffs=cutoffs, num_levels=4, tol=1e-10)

        self.assertTrue(conv.converged)
        self.assertEqual(conv.n_fock, 100)
        self.assertEqual(conv.tested_cutoffs, cutoffs)
        self.assertLessEqual(conv.max_error, 1e-10)

        # Rayleigh-Ritz variational monotonicity (up to float64 eigvalsh roundoff ~ eps * ||H||_2 ~ 1e-11)
        for idx in range(len(conv.history) - 1):
            e_prev = conv.history[idx].energies
            e_next = conv.history[idx + 1].energies
            for level, (ep, en) in enumerate(zip(e_prev, e_next)):
                self.assertLessEqual(
                    en,
                    ep + 1e-11,
                    msg=f"Eigenvalue E_{level} increased from N={conv.history[idx].n_fock} to {conv.history[idx+1].n_fock}.",
                )

        # Adaptive solve_converged should also converge cleanly
        auto_conv = ed.solve_converged(
            omega=1.0, g=1.0, num_levels=4, initial_cutoff=30, cutoff_step=20, max_cutoff=200, tol=1e-10
        )
        self.assertTrue(auto_conv.converged)
        self.assertLessEqual(auto_conv.max_error, 1e-10)
        self.assertEqual(len(auto_conv.per_level_errors), 4)

        # Too-small max_cutoff reports converged=False honestly
        unconv = ed.solve_converged(
            omega=1.0, g=1.0, num_levels=4, initial_cutoff=8, cutoff_step=4, max_cutoff=12, tol=1e-10
        )
        self.assertFalse(unconv.converged)
        self.assertGreater(unconv.max_error, 1e-10)


class TestPerturbationTheoryAndGenerators(unittest.TestCase):
    """Tests 6, 7, & 8: Weak-coupling PT, MKU & Wegner extraction, symmetry invariance, Reduced(qp)."""

    def test_weak_coupling_first_and_second_order_perturbation_theory(self) -> None:
        """Verify both ED and CUT match E_n = omega(n+1/2) + 3g/(4 omega^2)(2n^2+2n+1) + O(g^2)
        and second-order shifts E_0^(2) = -21/8, E_1^(2) = -165/8 at omega = 1.
        """
        ed = ExactDiagonalizationSolver()
        model = QuarticOscillatorModel(omega=Fraction(1, 1))
        integrator = AdaptiveRKAIntegrator()
        calc = CUTSpectrumCalculator(residual_rod_tol=1e-9, rod_convention=RODConvention.WEIGHTED)

        builder = FlowEquationBuilder()
        sys_o1 = builder.build(
            model, MKUGenerator(), PerturbativeOrderTruncation(1), symmetry=HermitianSymmetry()
        )
        sys_o4 = builder.build(
            model, MKUGenerator(), PerturbativeOrderTruncation(4), symmetry=HermitianSymmetry()
        )

        g = 1e-4
        levels = (0, 1, 2, 3)
        ed_res = ed.solve_converged(omega=1.0, g=g, levels=levels, initial_cutoff=20, cutoff_step=10, tol=1e-14)
        self.assertTrue(ed_res.converged)

        flow_o1 = integrator.integrate_at_coupling(sys_o1, g=g, config=_fast_rka_config(rod_tol=1e-11))
        flow_o4 = integrator.integrate_at_coupling(sys_o4, g=g, config=_fast_rka_config(rod_tol=1e-11))
        cut_o1 = calc.extract_from_flow_result(sys_o1, flow_o1, levels=levels)
        cut_o4 = calc.extract_from_flow_result(sys_o4, flow_o4, levels=levels)
        self.assertTrue(cut_o1.valid and cut_o4.valid)
        assert cut_o1.energies is not None and cut_o4.energies is not None

        for n, e_ed, e_o1, e_o4 in zip(levels, ed_res.energies, cut_o1.energies, cut_o4.energies):
            e_pt1 = (n + 0.5) + 0.75 * g * (2 * n * n + 2 * n + 1)
            # O1 CUT reproduces exact first-order PT
            self.assertAlmostEqual(e_o1, e_pt1, places=12)
            # Both ED and O4 CUT agree with first-order PT to O(g^2)
            self.assertLess(abs(e_ed - e_pt1), 2e-6 * (n + 1) ** 3)
            self.assertLess(abs(e_o4 - e_pt1), 2e-6 * (n + 1) ** 3)
            # O4 CUT agrees with ED to O(g^5) ~ 1e-13+ (limited here by numerical tol ~ 1e-11)
            self.assertLess(abs(e_o4 - e_ed), 1e-10)

        # Exact second-order Rayleigh-Schrodinger coefficients at omega = 1
        e0_pt2 = 0.5 + 0.75 * g - (21.0 / 8.0) * g * g
        e1_pt2 = 1.5 + 3.75 * g - (165.0 / 8.0) * g * g
        self.assertLess(abs(ed_res.energies[0] - e0_pt2), 1e-10)
        self.assertLess(abs(ed_res.energies[1] - e1_pt2), 1e-9)
        self.assertLess(abs(cut_o4.energies[0] - e0_pt2), 1e-10)
        self.assertLess(abs(cut_o4.energies[1] - e1_pt2), 1e-9)

    def test_mku_and_wegner_extraction_and_symmetry_invariance(self) -> None:
        """Verify CUT energy extraction for both MKU and Wegner, and prove HermitianSymmetry
        and IdentitySymmetry yield identical physical energies and orbit-weighted ROD.
        """
        model = QuarticOscillatorModel(omega=Fraction(1, 1))
        ed = ExactDiagonalizationSolver()
        integrator = AdaptiveRKAIntegrator()
        calc = CUTSpectrumCalculator(residual_rod_tol=1e-7, rod_convention=RODConvention.WEIGHTED)

        g = 0.1
        levels = (0, 1, 2, 3)
        ed_res = ed.solve_converged(omega=1.0, g=g, levels=levels, tol=1e-12)
        self.assertTrue(ed_res.converged)

        builder = FlowEquationBuilder()
        for generator, truncation in (
            (MKUGenerator(), PerturbativeOrderTruncation(2)),
            (WegnerGenerator(truncate_generator=True), DegreeTruncation(4)),
        ):
            sys_herm = builder.build(
                model, generator, truncation, symmetry=HermitianSymmetry()
            )
            sys_id = builder.build(
                model, generator, truncation, symmetry=IdentitySymmetry()
            )

            cfg = _fast_rka_config(l_max=30.0, rod_tol=1e-9, rod_convention=RODConvention.WEIGHTED)
            res_herm = integrator.integrate_at_coupling(sys_herm, g=g, config=cfg)
            res_id = integrator.integrate_at_coupling(sys_id, g=g, config=cfg)
            self.assertIs(res_herm.status, FlowStatus.CONVERGED)
            self.assertIs(res_id.status, FlowStatus.CONVERGED)

            spec_herm = calc.extract_from_flow_result(sys_herm, res_herm, levels=levels)
            spec_id = calc.extract_from_flow_result(sys_id, res_id, levels=levels)
            self.assertTrue(spec_herm.valid and spec_id.valid)
            assert spec_herm.energies is not None and spec_id.energies is not None

            # Representation invariance of physical energies
            for n, eh, ei in zip(levels, spec_herm.energies, spec_id.energies):
                self.assertAlmostEqual(
                    eh,
                    ei,
                    places=8,
                    msg=f"Symmetry mismatch for {generator.name}/{truncation.name} at level n={n}",
                )

            # Both closely track ED at g = 0.1
            self.assertLess(abs(spec_herm.energies[0] - ed_res.energies[0]), 2e-2)

    def test_reduced_generator_decoupling_and_level_restrictions(self) -> None:
        """Verify Reduced(qp) extracts ONLY levels 0..qp, rejects n > qp, and decouples
        precisely Fock states |0>..|qp> in the projected Fock matrix of H_eff.
        """
        model = QuarticOscillatorModel(omega=Fraction(1, 1))
        ed = ExactDiagonalizationSolver()
        integrator = AdaptiveRKAIntegrator()
        calc = CUTSpectrumCalculator(residual_rod_tol=1e-6, rod_convention=RODConvention.WEIGHTED)
        comparator = SpectrumComparator(ed_solver=ed, spectrum_calculator=calc)

        g = 0.1
        ed_res = ed.solve_converged(omega=1.0, g=g, levels=(0, 1, 2, 3), tol=1e-12)
        self.assertTrue(ed_res.converged)

        for qp in (0, 1, 2):
            system = FlowEquationBuilder().build(
                model=model,
                generator=ReducedGenerator(qp),
                truncation=PerturbativeOrderTruncation(4),
                symmetry=HermitianSymmetry(),
            )

            flow_res = integrator.integrate_at_coupling(
                system, g=g, config=_fast_rka_config(l_max=20.0, rod_tol=1e-8)
            )
            self.assertIs(flow_res.status, FlowStatus.CONVERGED)

            eff_h = EffectiveHamiltonian.from_flow_result(system, flow_res)
            self.assertEqual(eff_h.decoupled_max_level, qp)

            # Default levels = 0..qp only
            cut_res = calc.extract(eff_h)
            self.assertTrue(cut_res.valid)
            self.assertEqual(cut_res.levels, tuple(range(qp + 1)))
            assert cut_res.energies is not None

            # Requesting an undecoupled level n > qp must raise ValueError
            with self.assertRaises(ValueError):
                calc.extract(eff_h, levels=tuple(range(qp + 2)))

            # Verify Fock matrix decoupling: rows/cols 0..qp have ~0 off-diagonal elements,
            # while higher-sector block (s > qp) retains nonzero off-diagonal couplings!
            fock_mat = eff_h.to_fock_matrix(dim=12)
            for s in range(qp + 1):
                off_row = [abs(fock_mat[s, col]) for col in range(12) if col != s]
                self.assertLess(
                    max(off_row),
                    1e-6,
                    msg=f"Reduced(qp={qp}) failed to decouple Fock state |{s}>.",
                )
            higher_block = fock_mat[qp + 1 :, qp + 1 :].copy()
            np.fill_diagonal(higher_block, 0.0)
            self.assertGreater(
                float(np.max(np.abs(higher_block))),
                1e-2,
                msg=f"Higher sector (s > {qp}) should remain coupled under Reduced(qp={qp}).",
            )
            self.assertGreater(eff_h.residual_all_offdiag_weighted, 5e-4)
            self.assertGreater(eff_h.residual_all_offdiag_weighted, 1e4 * eff_h.rod.rod_weighted)

            # Comparison report contains ONLY decoupled levels 0..qp and closely matches ED
            report = comparator.compare(cut_res, ed_res)
            self.assertTrue(report.cut_valid)
            self.assertEqual(
                tuple(row.level for row in report.level_comparisons),
                tuple(range(qp + 1)),
            )
            for row in report.level_comparisons:
                self.assertLess(row.abs_error, 5e-3)


class TestCUTvsEDComparisonsAndRejection(unittest.TestCase):
    """Tests 9 & 10: Multi-order CUT-vs-ED comparisons and non-converged flow handling."""

    def test_cut_vs_ed_across_orders_1_to_4_and_couplings(self) -> None:
        model = QuarticOscillatorModel(omega=Fraction(1, 1))
        comparator = SpectrumComparator(
            ed_solver=ExactDiagonalizationSolver(),
            spectrum_calculator=CUTSpectrumCalculator(
                residual_rod_tol=1e-6, rod_convention=RODConvention.WEIGHTED
            ),
        )
        cfg = _fast_rka_config(l_max=20.0, rod_tol=1e-8)

        # At weak coupling g = 0.05, ground-state error improves monotonically from O1 -> O2 -> O3 -> O4
        g_weak = 0.05
        e0_errors_by_order: dict[int, float] = {}
        for order in (1, 2, 3, 4):
            reports = comparator.sweep_couplings(
                model=model,
                generator=MKUGenerator(),
                truncation=PerturbativeOrderTruncation(order),
                g_values=(g_weak,),
                levels=(0, 1, 2),
                symmetry=HermitianSymmetry(),
                integrator=AdaptiveRKAIntegrator(),
                flow_config=cfg,
                ed_tol=1e-10,
            )
            rep = reports[0]
            self.assertTrue(rep.cut_valid, msg=f"O{order} unexpectedly failed at g={g_weak}")
            self.assertTrue(rep.ed_converged)
            self.assertEqual(rep.symmetry_name, "HermitianSymmetry")
            self.assertIs(rep.rod_convention, RODConvention.WEIGHTED)
            self.assertIsNotNone(rep.ed_max_cutoff_error)
            assert rep.ed_max_cutoff_error is not None
            self.assertLessEqual(rep.ed_max_cutoff_error, 1e-10)
            e0_errors_by_order[order] = rep.by_level()[0].abs_error

        self.assertGreater(e0_errors_by_order[1], e0_errors_by_order[2])
        self.assertGreater(e0_errors_by_order[2], e0_errors_by_order[3])
        self.assertGreater(e0_errors_by_order[3], e0_errors_by_order[4])
        self.assertLess(e0_errors_by_order[4], 1e-5)

        # Across multiple couplings (weak to moderate) for O4, error grows with coupling
        g_list = (0.05, 0.25, 0.5, 1.0)
        o4_reports = comparator.sweep_couplings(
            model=model,
            generator=MKUGenerator(),
            truncation=PerturbativeOrderTruncation(4),
            g_values=g_list,
            levels=(0, 1),
            symmetry=HermitianSymmetry(),
            integrator=AdaptiveRKAIntegrator(),
            flow_config=cfg,
            ed_tol=1e-10,
        )
        for rep in o4_reports:
            self.assertTrue(rep.cut_valid, msg=f"O4 should converge at g={rep.g}")
            self.assertTrue(rep.ed_converged)
            # ED cutoff error is tracked separately and stays <= 1e-10
            for row in rep.level_comparisons:
                self.assertIsNotNone(row.ed_cutoff_error)
                assert row.ed_cutoff_error is not None
                self.assertLessEqual(row.ed_cutoff_error, 1e-10)
                self.assertAlmostEqual(row.rel_error, row.abs_error / abs(row.e_ed), places=13)

        # Error at moderate coupling (g=1.0) exceeds weak coupling (g=0.05)
        self.assertGreater(
            o4_reports[-1].by_level()[0].abs_error,
            o4_reports[0].by_level()[0].abs_error,
        )
        # Readable formatted table smoke test
        table = o4_reports[0].format_table()
        self.assertIn("ED Cut Err", table)
        self.assertIn("HermitianSymmetry", table)

    def test_non_converged_diverged_and_high_residual_flows_rejected_cleanly(self) -> None:
        model = QuarticOscillatorModel(omega=Fraction(1, 1))
        system = FlowEquationBuilder().build(
            model=model,
            generator=MKUGenerator(),
            truncation=PerturbativeOrderTruncation(4),
            symmetry=HermitianSymmetry(),
        )
        integrator = AdaptiveRKAIntegrator()
        ed = ExactDiagonalizationSolver()
        calc = CUTSpectrumCalculator(residual_rod_tol=1e-6, rod_convention=RODConvention.WEIGHTED)
        comparator = SpectrumComparator(ed_solver=ed, spectrum_calculator=calc)

        # Case 1: Diverged flow (MKU O4 at g = 1.5 exceeds observed divergence threshold ~1.322)
        div_flow = integrator.integrate_at_coupling(
            system, g=1.5, config=_fast_rka_config(l_max=20.0, rod_tol=1e-8)
        )
        self.assertIs(div_flow.status, FlowStatus.DIVERGED)

        div_cut = calc.extract_from_flow_result(system, div_flow, levels=(0, 1))
        self.assertFalse(div_cut.valid)
        self.assertIsNone(div_cut.energies)
        self.assertIsNotNone(div_cut.rejection_reason)
        self.assertIn("diverged", div_cut.rejection_reason.lower())
        with self.assertRaises(RuntimeError):
            div_cut.energy_map()
        with self.assertRaises(RuntimeError):
            calc.extract_from_flow_result(system, div_flow, levels=(0, 1), strict=True)

        ed_15 = ed.solve_converged(omega=1.0, g=1.5, levels=(0, 1), tol=1e-10)
        div_report = comparator.compare(div_cut, ed_15)
        self.assertFalse(div_report.cut_valid)
        self.assertEqual(div_report.level_comparisons, ())
        self.assertIsNone(div_report.max_abs_error)
        self.assertIsNone(div_report.max_rel_error)
        self.assertIn("REJECTED", div_report.format_table())

        # Case 2: Unfinished flow hitting short l_max (FlowStatus.MAX_ELL_REACHED)
        short_flow = integrator.integrate_at_coupling(
            system, g=0.5, config=_fast_rka_config(l_max=0.05, rod_tol=1e-8)
        )
        self.assertIs(short_flow.status, FlowStatus.MAX_ELL_REACHED)
        short_cut = calc.extract_from_flow_result(system, short_flow, levels=(0, 1))
        self.assertFalse(short_cut.valid)
        self.assertIsNone(short_cut.energies)
        self.assertIn("max_ell_reached", short_cut.rejection_reason.lower())

        # Case 3: Unflowed / high-residual Hamiltonian (flow_status=None, large off-diagonal terms)
        y0_raw = system.initial_values_float(g=0.5)
        raw_eff = EffectiveHamiltonian(system, y0_raw)
        raw_cut = calc.extract(raw_eff, levels=(0, 1))
        self.assertFalse(raw_cut.valid)
        self.assertIsNone(raw_cut.energies)
        self.assertIn("exceeds tolerance", raw_cut.rejection_reason.lower())

        # Case 4: Non-finite coefficients
        nan_coeffs = np.array(y0_raw, dtype=np.float64)
        nan_coeffs[0] = math.nan
        nan_eff = EffectiveHamiltonian(system, nan_coeffs)
        nan_cut = calc.extract(nan_eff, levels=(0, 1))
        self.assertFalse(nan_cut.valid)
        self.assertIsNone(nan_cut.energies)
        self.assertIn("non-finite", nan_cut.rejection_reason.lower())


class TestFifthOrderMKUFlowAndExtraction(unittest.TestCase):
    """Targeted validation tests for MKU fifth-order flow generation, raw reconstruction, and extraction."""

    def test_fifth_order_mku_flow_generation_and_exact_raw_reconstruction(self) -> None:
        model = QuarticOscillatorModel(omega=Fraction(1, 1))
        builder = FlowEquationBuilder()
        sys5 = builder.build(
            model=model,
            generator=MKUGenerator(),
            truncation=PerturbativeOrderTruncation(5),
            symmetry=HermitianSymmetry(),
        )
        self.assertIsInstance(sys5, FlowEquationSystem)
        self.assertEqual(sys5.num_operators, 18)
        self.assertEqual(sys5.num_raw_constants, 295)
        self.assertEqual(sys5.num_combined_terms, 176)
        self.assertEqual(
            sys5.raw_counts_by_order(),
            {1: 3, 2: 33, 3: 58, 4: 84, 5: 117},
        )
        # Mielke band preservation holds at O5 (all basis ops have band <= 4, degree <= 12)
        for op in sys5.basis:
            self.assertLessEqual(op.monomial.band, 4)
            self.assertLessEqual(op.monomial.degree, 12)

        # Verify exact rational reconstruction of combined ODEs from ordered raw D_{kij}
        reconstructed: dict[tuple[int, int, int], Fraction] = {}
        for c in sys5.raw_constants:
            g0, g1 = (c.i, c.j) if c.i <= c.j else (c.j, c.i)
            key = (c.k, g0, g1)
            reconstructed[key] = reconstructed.get(key, Fraction(0)) + c.coeff
        reconstructed_nonzero = {k: v for k, v in reconstructed.items() if v != 0}
        self.assertEqual(reconstructed_nonzero, sys5.combined_terms_dict())

        # Exact RHS consistency between raw D_{kij} and combined terms at rational test point
        h_test = tuple(Fraction(k + 1, 7) for k in range(sys5.num_operators))
        self.assertEqual(sys5.evaluate_rhs_raw_exact(h_test), sys5.evaluate_rhs_exact(h_test))

        # Representation invariance against IdentitySymmetry at O5
        sys5_id = builder.build(
            model=model,
            generator=MKUGenerator(),
            truncation=PerturbativeOrderTruncation(5),
            symmetry=IdentitySymmetry(),
        )
        y0_herm = sys5.initial_values_exact(Fraction(1, 4))
        y0_id = sys5_id.initial_values_exact(Fraction(1, 4))
        rhs_herm = sys5.evaluate_rhs_exact(y0_herm)
        rhs_id = sys5_id.evaluate_rhs_exact(y0_id)
        for op in sys5.basis:
            self.assertEqual(rhs_herm[op.index], rhs_id[sys5_id.index_of(op.monomial)])

    def test_fifth_order_mku_energy_extraction_weak_and_strong_coupling(self) -> None:
        model = QuarticOscillatorModel(omega=Fraction(1, 1))
        builder = FlowEquationBuilder()
        sys4 = builder.build(
            model, MKUGenerator(), PerturbativeOrderTruncation(4), symmetry=HermitianSymmetry()
        )
        sys5 = builder.build(
            model, MKUGenerator(), PerturbativeOrderTruncation(5), symmetry=HermitianSymmetry()
        )
        integrator = AdaptiveRKAIntegrator()
        ed = ExactDiagonalizationSolver()
        calc = CUTSpectrumCalculator(residual_rod_tol=1e-6, rod_convention=RODConvention.WEIGHTED)
        cfg = _fast_rka_config(l_max=30.0, rod_tol=1e-8)

        # Weak coupling g = 0.05: O5 converges and improves on O4 for E0 and E1
        ed_weak = ed.check_convergence(
            omega=1.0, g=0.05, cutoffs=(20, 40, 60, 80, 100, 120), levels=(0, 1), tol=1e-10
        )
        self.assertTrue(ed_weak.converged)
        cut4_weak = calc.extract_from_flow_result(
            sys4, integrator.integrate_at_coupling(sys4, g=0.05, config=cfg), levels=(0, 1)
        )
        cut5_weak = calc.extract_from_flow_result(
            sys5, integrator.integrate_at_coupling(sys5, g=0.05, config=cfg), levels=(0, 1)
        )
        self.assertTrue(cut4_weak.valid and cut5_weak.valid)
        assert cut4_weak.energies is not None and cut5_weak.energies is not None
        self.assertLess(
            abs(cut5_weak.energies[0] - ed_weak.energies[0]),
            abs(cut4_weak.energies[0] - ed_weak.energies[0]),
        )
        self.assertLess(abs(cut5_weak.energies[0] - ed_weak.energies[0]), 2e-8)
        self.assertLess(abs(cut5_weak.energies[1] - ed_weak.energies[1]), 2e-7)

        # Strong couplings g = 1.5 and g = 4.0 (where O4 diverges): O5 converges cleanly
        for g_strong in (1.5, 4.0):
            ed_strong = ed.check_convergence(
                omega=1.0, g=g_strong, cutoffs=(20, 40, 60, 80, 100, 120), levels=(0, 1), tol=1e-10
            )
            self.assertTrue(ed_strong.converged)
            flow5 = integrator.integrate_at_coupling(sys5, g=g_strong, config=cfg)
            self.assertIs(flow5.status, FlowStatus.CONVERGED)
            cut5 = calc.extract_from_flow_result(sys5, flow5, levels=(0, 1))
            self.assertTrue(cut5.valid)
            assert cut5.energies is not None
            # E0 stays within ~1% of ED even at g = 4.0
            rel_e0 = abs(cut5.energies[0] - ed_strong.energies[0]) / ed_strong.energies[0]
            self.assertLess(rel_e0, 0.015)


if __name__ == "__main__":
    unittest.main()
