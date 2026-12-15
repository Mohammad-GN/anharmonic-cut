"""Milestone 3 unit tests: ReducedGenerator, WegnerGenerator, additional truncation schemes,
DeepCUTOmaxPruner, independent generator/truncation combinations, and finite-Fock-matrix cross-checks.
"""

from __future__ import annotations

from fractions import Fraction
import math
import random
import unittest

import numpy as np

from anharmonic_cut import (
    BandWidthTruncation,
    BosonicMonomial,
    CommutatorEngine,
    CompositeTruncation,
    DeepCUTOmaxPruner,
    DegreeTruncation,
    FlowEquationBuilder,
    FlowEquationSystem,
    HermitianSymmetry,
    IdentitySymmetry,
    MKUGenerator,
    NoTruncation,
    OperatorExpression,
    ParticleNumberTruncation,
    PerturbativeOrderTruncation,
    QuarticOscillatorModel,
    ReducedGenerator,
    WegnerFlowEquationSystem,
    WegnerGenerator,
)
from tests.test_baseline_cut import ROD_PATH, _load_reference_ode_function


def _monomial_fock_matrix(monomial: BosonicMonomial, dim: int) -> np.ndarray:
    """Exact matrix representation of (a†)^m a^n in the truncated Fock basis {|0>, ..., |dim-1>}."""
    m, n = monomial.m, monomial.n
    mat = np.zeros((dim, dim), dtype=np.float64)
    for s in range(n, dim):
        s_prime = s - n + m
        if 0 <= s_prime < dim:
            val = math.sqrt(
                (math.factorial(s) / math.factorial(s - n))
                * (math.factorial(s_prime) / math.factorial(s_prime - m))
            )
            mat[s_prime, s] = val
    return mat


def _expression_fock_matrix(expr: OperatorExpression, dim: int) -> np.ndarray:
    mat = np.zeros((dim, dim), dtype=np.float64)
    for monomial, coeff in expr.terms.items():
        mat += float(coeff) * _monomial_fock_matrix(monomial, dim)
    return mat


class TestReducedGenerator(unittest.TestCase):
    def test_signs_anti_hermiticity_and_validation(self) -> None:
        with self.assertRaises(ValueError):
            ReducedGenerator(-1)
        with self.assertRaises(ValueError):
            ReducedGenerator(True)

        gen0 = ReducedGenerator(qp=0)
        self.assertTrue(gen0.is_linear)
        self.assertEqual(gen0.qp, 0)
        self.assertEqual(gen0.sign(BosonicMonomial(2, 0)), 1)
        self.assertEqual(gen0.sign(BosonicMonomial(0, 2)), -1)
        self.assertEqual(gen0.sign(BosonicMonomial(3, 1)), 0)
        self.assertEqual(gen0.sign(BosonicMonomial(1, 3)), 0)
        self.assertEqual(gen0.sign(BosonicMonomial(2, 2)), 0)

        model = QuarticOscillatorModel(omega=1, g=Fraction(3, 5))
        h0 = model.hamiltonian_expression()
        comm = CommutatorEngine()

        for qp in (0, 1, 2, 3):
            gen = ReducedGenerator(qp=qp)
            eta = gen.apply(h0)
            self.assertTrue(eta.is_anti_hermitian())
            dh = comm.commutator(eta, h0)
            self.assertTrue(dh.is_hermitian())
            self.assertTrue(dh.has_even_parity())

    def test_fock_space_decoupling_theorem_for_qp_0_1_2(self) -> None:
        """Verify in a finite Fock matrix that vanishing of active ReducedGenerator(qp) terms
        decouples Fock states |0>, ..., |qp> completely while leaving higher states coupled.
        """
        sym = HermitianSymmetry()
        dim = 12
        # Construct a general Hermitian Hamiltonian containing monomials up to degree 8
        reps = [
            BosonicMonomial(0, 0),
            BosonicMonomial(1, 1),
            BosonicMonomial(2, 2),
            BosonicMonomial(2, 0),
            BosonicMonomial(3, 1),
            BosonicMonomial(4, 0),
            BosonicMonomial(3, 3),
            BosonicMonomial(4, 2),
            BosonicMonomial(5, 1),
            BosonicMonomial(5, 3),
            BosonicMonomial(6, 2),
        ]

        for qp in (0, 1, 2):
            gen = ReducedGenerator(qp=qp)
            # Fixed-point effective Hamiltonian: all terms active in ReducedGenerator(qp) set to 0,
            # while all inactive off-diagonal terms (min(m,n) > qp) and diagonal terms remain nonzero.
            h_eff = OperatorExpression.zero()
            inactive_offdiag_count = 0
            for idx, rep in enumerate(reps):
                if gen.contributes(rep):
                    continue
                if not rep.is_diagonal:
                    inactive_offdiag_count += 1
                h_eff = h_eff + Fraction(idx + 1, 3) * sym.inflate(rep)

            self.assertGreater(inactive_offdiag_count, 0)
            mat = _expression_fock_matrix(h_eff, dim)
            # Symmetric matrix check
            self.assertLess(float(np.max(np.abs(mat - mat.T))), 1e-13)

            # States |0>, ..., |qp> MUST have zero off-diagonal matrix elements to ALL other states
            for s in range(qp + 1):
                for s_prime in range(dim):
                    if s_prime != s:
                        self.assertAlmostEqual(mat[s_prime, s], 0.0, places=13)
                        self.assertAlmostEqual(mat[s, s_prime], 0.0, places=13)

            # Higher block (s > qp, s' > qp) MUST retain nonzero off-diagonal couplings
            higher_block = mat[qp + 1 :, qp + 1 :].copy()
            np.fill_diagonal(higher_block, 0.0)
            self.assertGreater(float(np.max(np.abs(higher_block))), 1e-3)

            # Minimality check: restoring ANY single active term breaks decoupling of |0..qp>
            for rep in reps:
                if not gen.contributes(rep):
                    continue
                perturbed = _expression_fock_matrix(sym.inflate(rep), dim)
                max_leak = max(
                    abs(perturbed[s_prime, s])
                    for s in range(qp + 1)
                    for s_prime in range(dim)
                    if s_prime != s
                )
                self.assertGreater(
                    max_leak,
                    1e-3,
                    f"Active term {rep} did not couple target subspace 0..{qp}",
                )

    def test_reduced_qp0_breaks_band_width_4_and_qp1_excludes_4_2(self) -> None:
        model = QuarticOscillatorModel(omega=1)
        builder = FlowEquationBuilder()

        # qp = 0 at Order 2 generates band-6 (6, 0) because (3, 1) is NOT in eta
        sys_red0_o2 = builder.build(
            model, ReducedGenerator(qp=0), PerturbativeOrderTruncation(max_order=2)
        )
        self.assertIsInstance(sys_red0_o2, FlowEquationSystem)
        monomials_0 = {op.monomial for op in sys_red0_o2.basis}
        self.assertIn(BosonicMonomial(6, 0), monomials_0)
        # (3, 1) must NOT be in generator for qp = 0
        self.assertFalse(sys_red0_o2.basis[sys_red0_o2.index_of(BosonicMonomial(3, 1))].in_generator)
        self.assertTrue(sys_red0_o2.basis[sys_red0_o2.index_of(BosonicMonomial(2, 0))].in_generator)
        self.assertTrue(sys_red0_o2.basis[sys_red0_o2.index_of(BosonicMonomial(4, 0))].in_generator)

        # qp = 1 at Order 2: (4, 2) has min=2 > 1 (not in generator), (5, 1) has min=1 <= 1 (in generator)
        sys_red1_o2 = builder.build(
            model, ReducedGenerator(qp=1), PerturbativeOrderTruncation(max_order=2)
        )
        self.assertFalse(sys_red1_o2.basis[sys_red1_o2.index_of(BosonicMonomial(4, 2))].in_generator)
        self.assertTrue(sys_red1_o2.basis[sys_red1_o2.index_of(BosonicMonomial(5, 1))].in_generator)


class TestWegnerGenerator(unittest.TestCase):
    def test_wegner_operator_commutator_matches_finite_fock_matrix(self) -> None:
        """Compare algebraic eta_W = [H_d, H_nd] and [eta_W, H] against direct finite-Fock-space
        matrix commutators on a padded Fock basis (eliminating boundary truncation error on low states).
        """
        g = Fraction(7, 10)
        model = QuarticOscillatorModel(omega=1, g=g)
        h0 = model.hamiltonian_expression()
        gen = WegnerGenerator()
        comm = CommutatorEngine()

        eta_w = gen.apply(h0)
        self.assertTrue(eta_w.is_anti_hermitian())
        self.assertTrue(eta_w.has_even_parity())

        dh_w = comm.commutator(eta_w, h0)
        self.assertTrue(dh_w.is_hermitian())
        self.assertTrue(dh_w.has_even_parity())

        # Independent finite Fock matrix computation in padded dimension 32, comparing top-left 10x10 block
        pad_dim = 32
        check_dim = 10
        h_mat = _expression_fock_matrix(h0, pad_dim)
        hd_mat = np.diag(np.diag(h_mat))
        hnd_mat = h_mat - hd_mat

        eta_mat_direct = hd_mat @ hnd_mat - hnd_mat @ hd_mat
        dh_mat_direct = eta_mat_direct @ h_mat - h_mat @ eta_mat_direct

        eta_mat_alg = _expression_fock_matrix(eta_w, pad_dim)
        dh_mat_alg = _expression_fock_matrix(dh_w, pad_dim)

        self.assertLess(
            float(np.max(np.abs(eta_mat_alg[:check_dim, :check_dim] - eta_mat_direct[:check_dim, :check_dim]))),
            1e-10,
        )
        self.assertLess(
            float(np.max(np.abs(dh_mat_alg[:check_dim, :check_dim] - dh_mat_direct[:check_dim, :check_dim]))),
            1e-9,
        )

        # Also cross-check MKU [eta_MKU, H] against direct Fock matrix commutator
        eta_mku = MKUGenerator().apply(h0)
        dh_mku = comm.commutator(eta_mku, h0)
        idx = np.arange(pad_dim)
        sgn_mat = np.sign(idx[:, None] - idx[None, :]).astype(np.float64)
        eta_mku_direct = sgn_mat * h_mat
        dh_mku_direct = eta_mku_direct @ h_mat - h_mat @ eta_mku_direct
        dh_mku_alg = _expression_fock_matrix(dh_mku, pad_dim)
        self.assertLess(
            float(np.max(np.abs(dh_mku_alg[:check_dim, :check_dim] - dh_mku_direct[:check_dim, :check_dim]))),
            1e-10,
        )

    def test_wegner_cubic_structure_and_intermediate_truncation_conventions(self) -> None:
        model = QuarticOscillatorModel(omega=1)
        builder = FlowEquationBuilder()
        sym = HermitianSymmetry()
        comm = CommutatorEngine()

        # DegreeTruncation(4): compare truncate_generator=True vs False
        sys_trunc = builder.build(
            model, WegnerGenerator(truncate_generator=True), DegreeTruncation(4)
        )
        sys_full = builder.build(
            model, WegnerGenerator(truncate_generator=False), DegreeTruncation(4)
        )
        self.assertIsInstance(sys_trunc, WegnerFlowEquationSystem)
        self.assertIsInstance(sys_full, WegnerFlowEquationSystem)
        assert isinstance(sys_trunc, WegnerFlowEquationSystem)
        assert isinstance(sys_full, WegnerFlowEquationSystem)

        self.assertEqual(sys_trunc.polynomial_degree, 3)
        self.assertEqual(sys_full.polynomial_degree, 3)
        self.assertEqual(sys_trunc.num_operators, 6)
        self.assertEqual(sys_full.num_operators, 6)

        # Truncated eta drops degree-6 intermediates (4,2) and (5,1); full eta keeps all 5 generator terms
        self.assertEqual(sys_trunc.num_generator_operators, 3)
        self.assertEqual(sys_full.num_generator_operators, 5)
        full_gen_mons = {op.monomial for op in sys_full.generator_basis}
        self.assertIn(BosonicMonomial(4, 2), full_gen_mons)
        self.assertIn(BosonicMonomial(5, 1), full_gen_mons)

        # Verify exact equality across combined cubic, raw cubic, two-stage, AND direct operator commutator
        h_vec = [Fraction(i + 2, 5) for i in range(6)]
        h_expr = sym.unfold_coefficients(
            {sys_trunc.basis[i].monomial: h_vec[i] for i in range(6)}
        )

        for sys_w in (sys_trunc, sys_full):
            rhs_comb = sys_w.evaluate_rhs_exact(h_vec)
            rhs_raw = sys_w.evaluate_rhs_raw_exact(h_vec)
            rhs_2stage = sys_w.evaluate_rhs_two_stage_exact(h_vec)
            self.assertEqual(rhs_comb, rhs_raw)
            self.assertEqual(rhs_comb, rhs_2stage)

            # Direct operator computation
            eta_direct = comm.commutator(h_expr.diagonal_part(), h_expr.off_diagonal_part())
            if sys_w.truncate_generator:
                eta_direct = OperatorExpression(
                    {m: c for m, c in eta_direct.terms.items() if m.degree <= 4}
                )
            self.assertTrue(eta_direct.is_anti_hermitian())
            dh_direct = sym.fold_expression(comm.commutator(eta_direct, h_expr))
            expected_rhs = tuple(dh_direct.get(op.monomial, Fraction(0)) for op in sys_w.basis)
            self.assertEqual(rhs_comb, expected_rhs)

        # The two conventions must produce genuinely distinct cubic ODEs on degree-4 H
        self.assertNotEqual(
            sys_trunc.evaluate_rhs_exact(h_vec), sys_full.evaluate_rhs_exact(h_vec)
        )

    def test_wegner_perturbative_order_1_decay_rates_and_order_2_band_breaking(self) -> None:
        model = QuarticOscillatorModel(omega=1)
        builder = FlowEquationBuilder()

        # Order 1: dh_3/dl = -4 h_1^2 h_3, dh_4/dl = -4 h_1^2 h_4, dh_5/dl = -16 h_1^2 h_5 (Thesis Eq. 2.19)
        sys_w1 = builder.build(
            model, WegnerGenerator(), PerturbativeOrderTruncation(max_order=1)
        )
        assert isinstance(sys_w1, WegnerFlowEquationSystem)
        self.assertEqual(sys_w1.num_operators, 6)
        self.assertEqual(sys_w1.num_combined_terms, 3)
        cubic_map = {(t.k, t.indices): t.coeff for t in sys_w1.combined_cubic_terms}
        self.assertEqual(
            cubic_map,
            {
                (3, (1, 1, 3)): Fraction(-4),
                (4, (1, 1, 4)): Fraction(-4),
                (5, (1, 1, 5)): Fraction(-16),
            },
        )

        # Order 2: breaks band width 4 (generates (6, 0) with net coefficient -8 h_1 h_4 h_5)
        sys_w2 = builder.build(
            model, WegnerGenerator(), PerturbativeOrderTruncation(max_order=2)
        )
        assert isinstance(sys_w2, WegnerFlowEquationSystem)
        self.assertIn(BosonicMonomial(6, 0), {op.monomial for op in sys_w2.basis})
        k60 = sys_w2.index_of(BosonicMonomial(6, 0))
        cubic_map_2 = {(t.k, t.indices): t.coeff for t in sys_w2.combined_cubic_terms}
        self.assertEqual(cubic_map_2[(k60, (1, 4, 5))], Fraction(-8))

        # Order-stratified two-stage evaluation matches exact combined & raw cubic evaluation
        h2 = [Fraction(i + 1, 3) for i in range(sys_w2.num_operators)]
        self.assertEqual(sys_w2.evaluate_rhs_exact(h2), sys_w2.evaluate_rhs_raw_exact(h2))
        self.assertEqual(sys_w2.evaluate_rhs_exact(h2), sys_w2.evaluate_rhs_two_stage_exact(h2))

    def test_wegner_hermitian_and_identity_symmetry_equivalence(self) -> None:
        model = QuarticOscillatorModel(omega=1)
        builder = FlowEquationBuilder()
        sym_h = HermitianSymmetry()

        sys_h = builder.build(model, WegnerGenerator(True), DegreeTruncation(4), sym_h)
        sys_id = builder.build(model, WegnerGenerator(True), DegreeTruncation(4), IdentitySymmetry())
        self.assertEqual(sys_h.num_operators, 6)
        self.assertEqual(sys_id.num_operators, 9)

        h_herm = [Fraction(i + 3, 7) for i in range(sys_h.num_operators)]
        herm_map = {op.monomial: h_herm[op.index] for op in sys_h.basis}
        h_id = [herm_map[sym_h.canonical_representative(op.monomial)] for op in sys_id.basis]

        dh_herm = sys_h.evaluate_rhs_exact(h_herm)
        dh_id = sys_id.evaluate_rhs_exact(h_id)
        for op in sys_id.basis:
            rep = sym_h.canonical_representative(op.monomial)
            self.assertEqual(dh_id[op.index], dh_herm[sys_h.index_of(rep)])


class TestAdditionalTruncationSchemes(unittest.TestCase):
    def setUp(self) -> None:
        self.model = QuarticOscillatorModel(omega=1)
        self.builder = FlowEquationBuilder()

    def test_degree_truncation_4_matches_thesis_eq_2_69_and_ROD_f1(self) -> None:
        sys_d4 = self.builder.build(self.model, MKUGenerator(), DegreeTruncation(max_degree=4))
        self.assertIsInstance(sys_d4, FlowEquationSystem)
        self.assertFalse(sys_d4.is_perturbative)
        self.assertEqual(sys_d4.num_operators, 6)
        self.assertEqual(sys_d4.num_combined_terms, 20)

        f1_rod = _load_reference_ode_function(ROD_PATH, "f1")
        rng = random.Random(42)
        for _ in range(10):
            h_vec = [rng.uniform(-2.0, 2.0) for _ in range(6)]
            auto_rhs = np.array(sys_d4.evaluate_rhs_float(h_vec), dtype=np.float64)
            rod_rhs = np.asarray(f1_rod(0.0, np.array(h_vec, dtype=np.float64)), dtype=np.float64)
            self.assertLess(float(np.max(np.abs(auto_rhs - rod_rhs))), 1e-11)

    def test_degree_truncation_10_differs_from_perturbative_order_4_by_103_terms(self) -> None:
        sys_d10 = self.builder.build(self.model, MKUGenerator(), DegreeTruncation(max_degree=10))
        sys_o4 = self.builder.build(
            self.model, MKUGenerator(), PerturbativeOrderTruncation(max_order=4)
        )
        self.assertEqual(
            [op.monomial for op in sys_d10.basis],
            [op.monomial for op in sys_o4.basis],
        )
        self.assertEqual(sys_o4.num_combined_terms, 111)
        self.assertEqual(sys_d10.num_combined_terms, 214)
        self.assertEqual(sys_d10.num_combined_terms - sys_o4.num_combined_terms, 103)

    def test_particle_number_truncation_and_hermiticity(self) -> None:
        # max_n = 3 drops (4, 0) from H(0), leaving {(0,0), (1,1), (2,2), (2,0), (3,1), (3,3)}
        trunc = ParticleNumberTruncation(max_n=3)
        self.assertTrue(trunc.is_finite_closing)
        sys_n3 = self.builder.build(self.model, MKUGenerator(), trunc)
        for op in sys_n3.basis:
            self.assertLessEqual(max(op.monomial.m, op.monomial.n), 3)
        self.assertNotIn(BosonicMonomial(4, 0), {op.monomial for op in sys_n3.basis})
        self.assertIn(BosonicMonomial(3, 3), {op.monomial for op in sys_n3.basis})

        # Explicit allowed blocks
        blocks = [(0, 0), (1, 1), (2, 0), (2, 2)]
        sys_blk = self.builder.build(
            self.model, MKUGenerator(), ParticleNumberTruncation(allowed_blocks=blocks)
        )
        self.assertEqual(
            {op.monomial for op in sys_blk.basis},
            {BosonicMonomial(0, 0), BosonicMonomial(1, 1), BosonicMonomial(2, 0), BosonicMonomial(2, 2)},
        )

        # Asymmetric max_cre=3, max_ann=2 under HermitianSymmetry respects orbit-wise Hermiticity
        asym = ParticleNumberTruncation(max_cre=3, max_ann=2)
        sys_asym = self.builder.build(self.model, MKUGenerator(), asym, HermitianSymmetry())
        for op in sys_asym.basis:
            self.assertLessEqual(max(op.monomial.m, op.monomial.n), 2)

        # One-sided bound is NOT finite-closing and must be rejected standalone
        one_sided = ParticleNumberTruncation(max_cre=3)
        self.assertFalse(one_sided.is_finite_closing)
        with self.assertRaises(ValueError):
            self.builder.build(self.model, MKUGenerator(), one_sided)

    def test_bandwidth_no_truncation_and_composite_truncation(self) -> None:
        # Standalone NoTruncation and BandWidthTruncation do not close finitely on quartic oscillator
        with self.assertRaises(ValueError):
            self.builder.build(self.model, MKUGenerator(), NoTruncation())
        with self.assertRaises(ValueError):
            self.builder.build(self.model, MKUGenerator(), BandWidthTruncation(4))

        # NoTruncation is neutral inside CompositeTruncation
        sys_comp_neutral = self.builder.build(
            self.model,
            MKUGenerator(),
            CompositeTruncation([NoTruncation(), PerturbativeOrderTruncation(2)]),
        )
        sys_o2 = self.builder.build(self.model, MKUGenerator(), PerturbativeOrderTruncation(2))
        self.assertEqual(sys_comp_neutral.combined_terms, sys_o2.combined_terms)

        # BandWidthTruncation(4) is lossless for MKU Order 4
        sys_mku_band4 = self.builder.build(
            self.model,
            MKUGenerator(),
            CompositeTruncation([PerturbativeOrderTruncation(4), BandWidthTruncation(4)]),
        )
        sys_mku_o4 = self.builder.build(self.model, MKUGenerator(), PerturbativeOrderTruncation(4))
        self.assertEqual(sys_mku_band4.num_operators, 15)
        self.assertEqual(sys_mku_band4.num_combined_terms, 111)
        self.assertEqual(sys_mku_band4.combined_terms, sys_mku_o4.combined_terms)

        # BandWidthTruncation(4) genuinely removes (6, 0) for ReducedGenerator(0) and WegnerGenerator
        for gen in (ReducedGenerator(qp=0), WegnerGenerator(truncate_generator=True)):
            sys_unbanded = self.builder.build(self.model, gen, PerturbativeOrderTruncation(2))
            sys_banded = self.builder.build(
                self.model,
                gen,
                CompositeTruncation([PerturbativeOrderTruncation(2), BandWidthTruncation(4)]),
            )
            self.assertIn(BosonicMonomial(6, 0), {op.monomial for op in sys_unbanded.basis})
            self.assertNotIn(BosonicMonomial(6, 0), {op.monomial for op in sys_banded.basis})
            self.assertTrue(all(op.monomial.band <= 4 for op in sys_banded.basis))


class TestDeepCUTOmaxPruner(unittest.TestCase):
    def setUp(self) -> None:
        self.model = QuarticOscillatorModel(omega=1)
        self.builder = FlowEquationBuilder()
        self.sys_mku_o4 = self.builder.build(
            self.model, MKUGenerator(), PerturbativeOrderTruncation(max_order=4)
        )

    def test_fixed_point_omax_on_fourth_order_mku(self) -> None:
        cases = [
            (0, (4, 2, 2, 3, 2, 3, 2, 2, 1, 2, 1, 1, 0, 0, 0), (0, 1, 2, 3, 4, 5, 6, 7), 27),
            (1, (4, 4, 2, 3, 3, 3, 2, 2, 3, 2, 2, 1, 0, 0, 0), (0, 1, 2, 3, 4, 5, 6, 7, 8), 38),
            (2, (4, 4, 4, 3, 3, 3, 2, 3, 3, 2, 2, 3, 0, 0, 0), (0, 1, 2, 3, 4, 5, 6, 7, 8, 11), 53),
        ]
        for qp, exp_omax, exp_kept, exp_terms in cases:
            pruner = DeepCUTOmaxPruner(max_order=4, target_qp=qp)
            res = pruner.prune(self.sys_mku_o4)
            self.assertEqual(res.omax_values, exp_omax)
            self.assertEqual(res.kept_old_indices, exp_kept)
            self.assertEqual(res.pruned_system.num_operators, len(exp_kept))
            self.assertEqual(res.pruned_system.num_combined_terms, exp_terms)
            self.assertIsInstance(res.pruned_system, FlowEquationSystem)
            assert isinstance(res.pruned_system, FlowEquationSystem)

            # Raw and combined RHS stay identically consistent after compaction
            h = [Fraction(i + 2, 5) for i in range(res.pruned_system.num_operators)]
            self.assertEqual(
                res.pruned_system.evaluate_rhs_exact(h),
                res.pruned_system.evaluate_rhs_raw_exact(h),
            )

        # Explicit target_monomials matches target_qp = 1
        res_qp1 = DeepCUTOmaxPruner(max_order=4, target_qp=1).prune(self.sys_mku_o4)
        res_explicit = DeepCUTOmaxPruner(
            max_order=4,
            target_monomials=[BosonicMonomial(0, 0), BosonicMonomial(1, 1)],
        ).prune(self.sys_mku_o4)
        self.assertEqual(res_qp1.omax_values, res_explicit.omax_values)
        self.assertEqual(res_qp1.kept_old_indices, res_explicit.kept_old_indices)

    def test_omax_pruning_preserves_exact_perturbative_taylor_flow_through_g4(self) -> None:
        """Pure-algebraic proof of DeepCUT exactness (without numerical ODE integration):
        expand h_k(l) = sum_{p=0}^4 h_{k,p}(l) g^p and compute exact formal flow derivatives
        d^r h_k / dl^r |_{l=0} for r = 1..4 in truncated power-series arithmetic mod g^5.
        Verify that the 9-operator O_max-pruned system produces IDENTICAL O(g^0..g^4)
        derivatives for target operators h_0 and h_1 as the full 15-operator Order-4 system!
        """
        max_g = 4

        def poly_mul(p1: list[Fraction], p2: list[Fraction]) -> list[Fraction]:
            out = [Fraction(0)] * (max_g + 1)
            for a in range(max_g + 1):
                if p1[a] == 0:
                    continue
                for b in range(max_g + 1 - a):
                    if p2[b] != 0:
                        out[a + b] += p1[a] * p2[b]
            return out

        def formal_flow_derivatives(system: FlowEquationSystem, steps: int = 4) -> list[list[list[Fraction]]]:
            # Compute Taylor coefficients y^(r) = (1/r!) d^r h / dl^r |_{l=0} as polynomials in g mod g^5
            n = system.num_operators
            # r = 0: bare initial values as g-polynomials
            y0: list[list[Fraction]] = []
            for op in system.basis:
                p = [Fraction(0)] * (max_g + 1)
                p[0] = op.h0_unit_coeff
                p[1] = op.v_unit_coeff
                y0.append(p)

            series: list[list[list[Fraction]]] = [y0]
            for r in range(steps):
                # (r+1) * y^(r+1)_k = sum_{t} c_t * sum_{s=0}^r y^(s)_{g0} * y^(r-s)_{g1}
                nxt = [[Fraction(0)] * (max_g + 1) for _ in range(n)]
                inv_r1 = Fraction(1, r + 1)
                for term in system.combined_terms:
                    for s in range(r + 1):
                        prod = poly_mul(series[s][term.g0], series[r - s][term.g1])
                        for gp in range(max_g + 1):
                            if prod[gp] != 0:
                                nxt[term.k][gp] += term.coeff * inv_r1 * prod[gp]
                series.append(nxt)
            return series

        pruned_res = DeepCUTOmaxPruner(max_order=4, target_qp=1).prune(self.sys_mku_o4)
        assert isinstance(pruned_res.pruned_system, FlowEquationSystem)

        full_series = formal_flow_derivatives(self.sys_mku_o4, steps=4)
        pruned_series = formal_flow_derivatives(pruned_res.pruned_system, steps=4)

        for r in range(5):
            # Target operators h_0 and h_1 must match identically through O(g^4) at every flow derivative!
            self.assertEqual(full_series[r][0], pruned_series[r][0])
            self.assertEqual(full_series[r][1], pruned_series[r][1])

    def test_omax_on_reduced_wegner_and_invalid_nonperturbative_rejection(self) -> None:
        # ReducedGenerator(1) + Order 4
        sys_red = self.builder.build(
            self.model, ReducedGenerator(qp=1), PerturbativeOrderTruncation(4)
        )
        res_red = DeepCUTOmaxPruner(max_order=4, target_qp=1).prune(sys_red)
        self.assertLess(res_red.pruned_system.num_operators, sys_red.num_operators)
        self.assertLess(res_red.pruned_system.num_combined_terms, sys_red.num_combined_terms)

        # WegnerGenerator + Order 2
        sys_w2 = self.builder.build(
            self.model, WegnerGenerator(), PerturbativeOrderTruncation(2)
        )
        res_w2 = DeepCUTOmaxPruner(max_order=2, target_qp=0).prune(sys_w2)
        self.assertIsInstance(res_w2.pruned_system, WegnerFlowEquationSystem)
        assert isinstance(res_w2.pruned_system, WegnerFlowEquationSystem)
        self.assertLess(res_w2.pruned_system.num_operators, sys_w2.num_operators)

        h = [Fraction(i + 1, 4) for i in range(res_w2.pruned_system.num_operators)]
        self.assertEqual(
            res_w2.pruned_system.evaluate_rhs_exact(h),
            res_w2.pruned_system.evaluate_rhs_raw_exact(h),
        )
        self.assertEqual(
            res_w2.pruned_system.evaluate_rhs_exact(h),
            res_w2.pruned_system.evaluate_rhs_two_stage_exact(h),
        )

        # Reject non-perturbative DegreeTruncation system
        sys_deg = self.builder.build(self.model, MKUGenerator(), DegreeTruncation(4))
        with self.assertRaises(ValueError):
            DeepCUTOmaxPruner(max_order=4, target_qp=1).prune(sys_deg)


if __name__ == "__main__":
    unittest.main()
