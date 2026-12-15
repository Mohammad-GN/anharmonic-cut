"""Milestone 1 unit tests: bosonic algebra, normal ordering, commutators, symmetries, and Appendix A tables."""

from __future__ import annotations

import random
import unittest
from collections import defaultdict
from fractions import Fraction

from anharmonic_cut.algebra import (
    BosonicAlgebra,
    BosonicMonomial,
    CommutatorEngine,
    ElementaryOp,
    HermitianSymmetry,
    IdentitySymmetry,
    OperatorExpression,
    OperatorWord,
)
from tests.reference_data import APPENDIX_A_BY_ORDER, THESIS_TABLE_2_2_BASIS


class TestBosonicMonomialAndWord(unittest.TestCase):
    def test_monomial_properties_and_validation(self) -> None:
        m = BosonicMonomial(3, 1)
        self.assertEqual(m.cre, 3)
        self.assertEqual(m.ann, 1)
        self.assertEqual(m.degree, 4)
        self.assertEqual(m.delta_n, 2)
        self.assertEqual(m.band, 2)
        self.assertEqual(m.parity, 0)
        self.assertFalse(m.is_identity)
        self.assertFalse(m.is_diagonal)
        self.assertEqual(m.adjoint(), BosonicMonomial(1, 3))
        self.assertEqual(m.adjoint().adjoint(), m)
        self.assertEqual(str(m), "a†^3 a")

        ident = BosonicMonomial(0, 0)
        self.assertTrue(ident.is_identity)
        self.assertTrue(ident.is_diagonal)
        self.assertEqual(str(ident), "1")

        with self.assertRaises(ValueError):
            BosonicMonomial(-1, 0)
        with self.assertRaises(ValueError):
            BosonicMonomial(0, -2)
        with self.assertRaises(TypeError):
            BosonicMonomial(1.0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BosonicMonomial(True, 0)

    def test_operator_word_operations(self) -> None:
        w = OperatorWord.from_string("a a† a† a")
        self.assertEqual(w.degree, 4)
        self.assertFalse(w.is_normal_ordered())
        self.assertEqual(w.adjoint(), OperatorWord.from_string("a† a a a†"))
        with self.assertRaises(ValueError):
            w.to_monomial()

        normal = OperatorWord.from_string("a† a† a")
        self.assertTrue(normal.is_normal_ordered())
        self.assertEqual(normal.to_monomial(), BosonicMonomial(2, 1))
        self.assertEqual(BosonicMonomial(2, 1).to_word(), normal)

        empty = OperatorWord.from_string("1")
        self.assertTrue(empty.is_identity)
        self.assertTrue(empty.is_normal_ordered())
        self.assertEqual(empty.to_monomial(), BosonicMonomial(0, 0))


class TestOperatorExpression(unittest.TestCase):
    def test_exact_fraction_enforcement_and_zero_pruning(self) -> None:
        expr = OperatorExpression(
            {
                BosonicMonomial(1, 1): Fraction(3, 2),
                BosonicMonomial(2, 0): 0,
            }
        )
        self.assertEqual(len(expr), 1)
        self.assertEqual(expr.coeff(BosonicMonomial(1, 1)), Fraction(3, 2))
        self.assertEqual(expr.coeff(BosonicMonomial(2, 0)), Fraction(0))
        self.assertTrue((expr - expr).is_zero)
        self.assertEqual(0 * expr, OperatorExpression.zero())

        with self.assertRaises(TypeError):
            OperatorExpression({BosonicMonomial(0, 0): 0.5})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            OperatorExpression({BosonicMonomial(0, 0): True})

    def test_hermiticity_and_decompositions(self) -> None:
        herm = OperatorExpression(
            {
                BosonicMonomial(1, 1): 2,
                BosonicMonomial(3, 1): Fraction(1, 3),
                BosonicMonomial(1, 3): Fraction(1, 3),
            }
        )
        self.assertTrue(herm.is_hermitian())
        self.assertFalse(herm.is_anti_hermitian())
        self.assertTrue(herm.has_even_parity())
        self.assertEqual(herm.diagonal_part() + herm.off_diagonal_part(), herm)

        anti = OperatorExpression(
            {
                BosonicMonomial(2, 0): Fraction(5, 4),
                BosonicMonomial(0, 2): Fraction(-5, 4),
            }
        )
        self.assertTrue(anti.is_anti_hermitian())
        self.assertFalse(anti.is_hermitian())


class TestBosonicMultiplicationAndNormalOrdering(unittest.TestCase):
    def setUp(self) -> None:
        self.algebra = BosonicAlgebra()

    def test_canonical_commutation_relation(self) -> None:
        # a * a† = a† a + 1  =>  a a† - a† a = 1
        a_adag = self.algebra.normal_order_word(OperatorWord.from_string("a a†"))
        adag_a = self.algebra.normal_order_word(OperatorWord.from_string("a† a"))
        self.assertEqual(
            a_adag,
            OperatorExpression({BosonicMonomial(1, 1): 1, BosonicMonomial(0, 0): 1}),
        )
        self.assertEqual(a_adag - adag_a, OperatorExpression.identity())

    def test_weyl_product_matches_swap_normal_ordering(self) -> None:
        # Exhaustive check for all pairs with m1+n1 <= 4 and m2+n2 <= 4 (225 pairs).
        monomials = [
            BosonicMonomial(m, n)
            for m in range(5)
            for n in range(5)
            if m + n <= 4
        ]
        for lhs in monomials:
            for rhs in monomials:
                weyl = self.algebra.multiply_monomials(lhs, rhs)
                swapped = self.algebra.multiply_via_word_normal_ordering(lhs, rhs)
                self.assertEqual(
                    weyl,
                    swapped,
                    f"Mismatch between Weyl and swap normal ordering for ({lhs}) * ({rhs})",
                )

    def test_random_raw_words_normal_ordering_consistency(self) -> None:
        # Verify that splitting any random word w = w1 * w2 satisfies
        # NO(w1 * w2) == NO(w1) * NO(w2).
        rng = random.Random(2026)
        ops_pool = (ElementaryOp.CREATION, ElementaryOp.ANNIHILATION)
        for _ in range(60):
            length = rng.randint(2, 8)
            ops = tuple(rng.choice(ops_pool) for _ in range(length))
            split = rng.randint(1, length - 1)
            w_full = OperatorWord(ops)
            w_left = OperatorWord(ops[:split])
            w_right = OperatorWord(ops[split:])

            direct = self.algebra.normal_order_word(w_full)
            factored = self.algebra.multiply(
                self.algebra.normal_order_word(w_left),
                self.algebra.normal_order_word(w_right),
            )
            self.assertEqual(direct, factored)

    def test_known_analytical_bosonic_identities(self) -> None:
        # a^2 (a†)^2 = (a†)^2 a^2 + 4 a† a + 2
        prod = self.algebra.multiply_monomials(BosonicMonomial(0, 2), BosonicMonomial(2, 0))
        expected = OperatorExpression(
            {BosonicMonomial(2, 2): 1, BosonicMonomial(1, 1): 4, BosonicMonomial(0, 0): 2}
        )
        self.assertEqual(prod, expected)

        # (a† a)^2 = a†^2 a^2 + a† a
        n_op = OperatorExpression.from_monomial(BosonicMonomial(1, 1))
        n2 = self.algebra.power(n_op, 2)
        self.assertEqual(
            n2,
            OperatorExpression({BosonicMonomial(2, 2): 1, BosonicMonomial(1, 1): 1}),
        )

        # (a† a)^3 = a†^3 a^3 + 3 a†^2 a^2 + a† a  (Stirling numbers S(3, k) = 1, 3, 1)
        n3 = self.algebra.power(n_op, 3)
        self.assertEqual(
            n3,
            OperatorExpression(
                {BosonicMonomial(3, 3): 1, BosonicMonomial(2, 2): 3, BosonicMonomial(1, 1): 1}
            ),
        )

    def test_associativity_and_adjoint_product_rule(self) -> None:
        e1 = OperatorExpression({BosonicMonomial(2, 0): Fraction(1, 2), BosonicMonomial(1, 1): 3})
        e2 = OperatorExpression({BosonicMonomial(0, 2): 2, BosonicMonomial(3, 1): Fraction(-1, 3)})
        e3 = OperatorExpression({BosonicMonomial(2, 2): 1, BosonicMonomial(0, 1): Fraction(4, 5)})

        left_assoc = self.algebra.multiply(self.algebra.multiply(e1, e2), e3)
        right_assoc = self.algebra.multiply(e1, self.algebra.multiply(e2, e3))
        self.assertEqual(left_assoc, right_assoc)

        self.assertEqual(
            self.algebra.multiply(e1, e2).adjoint(),
            self.algebra.multiply(e2.adjoint(), e1.adjoint()),
        )

    def test_automatic_oscillator_hamiltonian_normal_ordering(self) -> None:
        # Thesis Eqs. (2.61)-(2.66): H = 1/2 p^2 + 1/2 x^2 + g x^4, omega = 1.
        # x = (a + a†)/sqrt(2), p = -i(a - a†)/sqrt(2)
        # => x^2 = 1/2 (a + a†)^2,  p^2 = -1/2 (a - a†)^2,  x^4 = 1/4 (a + a†)^4.
        a = OperatorExpression.annihilation()
        adag = OperatorExpression.creation()

        x2 = Fraction(1, 2) * self.algebra.power(a + adag, 2)
        p2 = Fraction(-1, 2) * self.algebra.power(a - adag, 2)
        h_harmonic = Fraction(1, 2) * p2 + Fraction(1, 2) * x2
        self.assertEqual(
            h_harmonic,
            OperatorExpression({BosonicMonomial(1, 1): 1, BosonicMonomial(0, 0): Fraction(1, 2)}),
        )

        x4 = Fraction(1, 4) * self.algebra.power(a + adag, 4)
        expected_x4 = OperatorExpression(
            {
                BosonicMonomial(0, 0): Fraction(3, 4),
                BosonicMonomial(1, 1): Fraction(3, 1),
                BosonicMonomial(2, 2): Fraction(3, 2),
                BosonicMonomial(2, 0): Fraction(3, 2),
                BosonicMonomial(0, 2): Fraction(3, 2),
                BosonicMonomial(3, 1): Fraction(1, 1),
                BosonicMonomial(1, 3): Fraction(1, 1),
                BosonicMonomial(4, 0): Fraction(1, 4),
                BosonicMonomial(0, 4): Fraction(1, 4),
            }
        )
        self.assertEqual(x4, expected_x4)
        self.assertTrue(x4.is_hermitian())
        self.assertTrue(x4.has_even_parity())


class TestCommutatorEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.algebra = BosonicAlgebra()
        self.comm = CommutatorEngine(self.algebra)

    def test_canonical_and_elementary_commutators(self) -> None:
        a = OperatorExpression.annihilation()
        adag = OperatorExpression.creation()

        # [a, a†] = 1 and [a†, a] = -1
        self.assertEqual(self.comm.commutator(a, adag), OperatorExpression.identity())
        self.assertEqual(self.comm.commutator(adag, a), OperatorExpression.identity(-1))

        # [a + a†, a - a†] = -2  (matches [x, p] = (-i/2)(-2) = i)
        self.assertEqual(self.comm.commutator(a + adag, a - adag), OperatorExpression.identity(-2))

        # [a^2, (a†)^2] = 4 a† a + 2
        self.assertEqual(
            self.comm.commutator_monomials(BosonicMonomial(0, 2), BosonicMonomial(2, 0)),
            OperatorExpression({BosonicMonomial(1, 1): 4, BosonicMonomial(0, 0): 2}),
        )

        # [a† a, (a†)^m a^n] = (m - n) (a†)^m a^n
        n_op = BosonicMonomial(1, 1)
        for m in range(6):
            for n in range(6):
                mon = BosonicMonomial(m, n)
                expected = OperatorExpression.from_monomial(mon, m - n)
                self.assertEqual(self.comm.commutator_monomials(n_op, mon), expected)

    def test_commutator_matches_product_difference(self) -> None:
        monomials = [
            BosonicMonomial(m, n)
            for m in range(6)
            for n in range(6)
            if m + n <= 5
        ]
        for lhs in monomials:
            e_lhs = OperatorExpression.from_monomial(lhs)
            for rhs in monomials:
                e_rhs = OperatorExpression.from_monomial(rhs)
                self.assertEqual(
                    self.comm.commutator(e_lhs, e_rhs),
                    self.comm.commutator_from_products(e_lhs, e_rhs),
                )

    def test_lie_algebra_axioms_and_hermiticity(self) -> None:
        sym = HermitianSymmetry()
        x = sym.inflate(BosonicMonomial(3, 1)) + Fraction(1, 2) * sym.inflate(BosonicMonomial(2, 2))
        y = sym.inflate_anti_hermitian(BosonicMonomial(4, 0)) + sym.inflate_anti_hermitian(BosonicMonomial(2, 0))
        z = sym.inflate(BosonicMonomial(4, 2)) + Fraction(3, 4) * sym.inflate(BosonicMonomial(1, 1))

        # Antisymmetry
        self.assertEqual(self.comm.commutator(x, y), -self.comm.commutator(y, x))

        # Leibniz rule: [X, Y*Z] = [X, Y]*Z + Y*[X, Z]
        lhs_leibniz = self.comm.commutator(x, self.algebra.multiply(y, z))
        rhs_leibniz = self.algebra.multiply(self.comm.commutator(x, y), z) + self.algebra.multiply(
            y, self.comm.commutator(x, z)
        )
        self.assertEqual(lhs_leibniz, rhs_leibniz)

        # Jacobi identity: [[X, Y], Z] + [[Y, Z], X] + [[Z, X], Y] = 0
        jacobi = (
            self.comm.nested_commutator([x, y, z])
            + self.comm.nested_commutator([y, z, x])
            + self.comm.nested_commutator([z, x, y])
        )
        self.assertTrue(jacobi.is_zero)

        # Hermiticity of CUT flow: eta† = -eta, H† = H => [eta, H]† = [eta, H]
        self.assertTrue(y.is_anti_hermitian())
        self.assertTrue(x.is_hermitian())
        flow = self.comm.commutator(y, x)
        self.assertTrue(flow.is_hermitian())
        self.assertTrue(flow.has_even_parity())

        # Wegner anti-Hermiticity: [H_d, H_nd]† = -[H_d, H_nd]
        hd = x.diagonal_part()
        hnd = x.off_diagonal_part()
        eta_w = self.comm.commutator(hd, hnd)
        self.assertTrue(eta_w.is_anti_hermitian())

    def test_mku_band_preservation_cancellation(self) -> None:
        # Individually, [B_{4,0}, A_{3,1}] contains -4*(a†^6 + a^6) (band 6 > 4),
        # while [B_{3,1}, A_{4,0}] contains +4*(a†^6 + a^6). Their sum cancels identically.
        sym = HermitianSymmetry()
        a4 = sym.inflate(BosonicMonomial(3, 1))
        a5 = sym.inflate(BosonicMonomial(4, 0))
        b4 = sym.inflate_anti_hermitian(BosonicMonomial(3, 1))
        b5 = sym.inflate_anti_hermitian(BosonicMonomial(4, 0))

        c_54 = self.comm.commutator(b5, a4)
        c_45 = self.comm.commutator(b4, a5)

        self.assertEqual(c_54.coeff(BosonicMonomial(6, 0)), Fraction(-4))
        self.assertEqual(c_45.coeff(BosonicMonomial(6, 0)), Fraction(4))

        combined = c_54 + c_45
        self.assertEqual(combined.coeff(BosonicMonomial(6, 0)), Fraction(0))
        self.assertEqual(combined.coeff(BosonicMonomial(0, 6)), Fraction(0))
        self.assertLessEqual(combined.max_band, 4)


class TestSymmetryHandling(unittest.TestCase):
    def test_hermitian_symmetry_orbits_and_weights(self) -> None:
        sym = HermitianSymmetry()
        self.assertEqual(sym.group_order, 2)

        diag = BosonicMonomial(2, 2)
        self.assertTrue(sym.is_canonical(diag))
        self.assertEqual(sym.canonical_representative(diag), diag)
        self.assertEqual(sym.stabilizer_size(diag), 2)
        self.assertEqual(sym.orbit_weight(diag), 1)
        self.assertEqual(sym.orbit(diag), (diag,))
        self.assertEqual(sym.inflate(diag), OperatorExpression.from_monomial(diag))
        self.assertTrue(sym.inflate_anti_hermitian(diag).is_zero)

        off = BosonicMonomial(4, 2)
        off_conj = BosonicMonomial(2, 4)
        self.assertTrue(sym.is_canonical(off))
        self.assertFalse(sym.is_canonical(off_conj))
        self.assertEqual(sym.canonical_representative(off_conj), off)
        self.assertEqual(sym.stabilizer_size(off), 1)
        self.assertEqual(sym.orbit_weight(off), 2)
        self.assertEqual(sym.orbit(off_conj), (off, off_conj))
        self.assertEqual(
            sym.inflate(off),
            OperatorExpression({off: 1, off_conj: 1}),
        )
        self.assertEqual(
            sym.inflate_anti_hermitian(off),
            OperatorExpression({off: 1, off_conj: -1}),
        )

    def test_fold_and_unfold_roundtrips(self) -> None:
        sym = HermitianSymmetry()
        coeffs = {
            BosonicMonomial(0, 0): Fraction(1, 2),
            BosonicMonomial(2, 2): Fraction(3, 2),
            BosonicMonomial(4, 0): Fraction(1, 4),
        }
        expr = sym.unfold_coefficients(coeffs)
        self.assertTrue(expr.is_hermitian())
        self.assertEqual(sym.fold_expression(expr), coeffs)

        # Breaking Hermiticity must raise ValueError on fold_expression
        broken = OperatorExpression({BosonicMonomial(2, 0): 1, BosonicMonomial(0, 2): 2})
        with self.assertRaises(ValueError):
            sym.fold_expression(broken)

        # Anti-Hermitian fold/unfold roundtrip
        anti_coeffs = {BosonicMonomial(2, 0): Fraction(3, 2), BosonicMonomial(4, 0): Fraction(1, 4)}
        anti_expr = sym.unfold_anti_hermitian(anti_coeffs)
        self.assertTrue(anti_expr.is_anti_hermitian())
        self.assertEqual(sym.fold_anti_hermitian(anti_expr), anti_coeffs)

    def test_identity_symmetry_matches_hermitian_algebra(self) -> None:
        herm_sym = HermitianSymmetry()
        id_sym = IdentitySymmetry()
        comm = CommutatorEngine()

        self.assertEqual(id_sym.group_order, 1)
        self.assertEqual(id_sym.orbit_weight(BosonicMonomial(4, 2)), 1)

        # Build the same Hermitian H and anti-Hermitian eta in both representations and compare [eta, H]
        reps = [BosonicMonomial(1, 1), BosonicMonomial(2, 2), BosonicMonomial(2, 0), BosonicMonomial(3, 1)]
        h_coeffs = {r: Fraction(idx + 1, 2) for idx, r in enumerate(reps)}
        h_expr = herm_sym.unfold_coefficients(h_coeffs)
        eta_expr = herm_sym.unfold_anti_hermitian(
            {r: c for r, c in h_coeffs.items() if not r.is_diagonal}
        )

        # Unsymmetrized (IdentitySymmetry) coefficient folding
        id_h = id_sym.fold_expression(h_expr)
        reconstructed_h = id_sym.unfold_coefficients(id_h)
        self.assertEqual(reconstructed_h, h_expr)

        # Verify total weighted L2 norm invariance on off-diagonal terms
        weighted_norm_sq_herm = sum(
            herm_sym.orbit_weight(r) * (c ** 2)
            for r, c in h_coeffs.items()
            if not r.is_diagonal
        )
        weighted_norm_sq_id = sum(
            id_sym.orbit_weight(m) * (c ** 2)
            for m, c in id_h.items()
            if not m.is_diagonal
        )
        self.assertEqual(weighted_norm_sq_herm, weighted_norm_sq_id)

        # Commutator evaluated from unfolded expressions matches exact folded coefficients
        res = comm.commutator(eta_expr, h_expr)
        folded_res = herm_sym.fold_expression(res)
        self.assertEqual(herm_sym.unfold_coefficients(folded_res), res)


class TestSuppliedAppendixACoefficientTables(unittest.TestCase):
    """Validate Milestone 1 CommutatorEngine + HermitianSymmetry against all 178 entries
    of Appendix A (Tables 4.1, 4.2, 4.3, 4.4) from the supplied reference PDF.

    Note: The reference table below is used strictly as a test oracle; nothing in the
    anharmonic_cut library hardcodes any structure constant.
    """

    def test_all_178_raw_structure_constants_match_appendix_a(self) -> None:
        sym = HermitianSymmetry()
        comm = CommutatorEngine()

        reps = [mon for mon, _ in THESIS_TABLE_2_2_BASIS]
        omins = [o for _, o in THESIS_TABLE_2_2_BASIS]
        rep_to_idx = {mon: idx for idx, mon in enumerate(reps)}

        basis_ops = [sym.inflate(mon) for mon in reps]
        gen_ops = [sym.inflate_anti_hermitian(mon) for mon in reps]

        computed_by_order: dict[int, dict[tuple[int, int, int], Fraction]] = {
            1: {},
            2: {},
            3: {},
            4: {},
        }
        symmetrized_out_of_basis: dict[tuple[BosonicMonomial, int, int], Fraction] = defaultdict(
            Fraction
        )

        for i in range(len(THESIS_TABLE_2_2_BASIS)):
            if gen_ops[i].is_zero:
                continue
            for j in range(len(THESIS_TABLE_2_2_BASIS)):
                pair_order = omins[i] + omins[j]
                if pair_order < 1 or pair_order > 4:
                    continue
                result = comm.commutator(gen_ops[i], basis_ops[j])
                folded = sym.fold_expression(result)
                for rep, coeff in folded.items():
                    if rep in rep_to_idx:
                        k = rep_to_idx[rep]
                        computed_by_order[pair_order][(k, i, j)] = coeff
                    else:
                        symmetrized_out_of_basis[(rep, min(i, j), max(i, j))] += coeff

        # Verify ALL transient out-of-basis (band > 4) terms cancel identically at orders 1..4
        nonzero_out = {key: val for key, val in symmetrized_out_of_basis.items() if val != 0}
        self.assertEqual(nonzero_out, {})

        expected_counts = {1: 3, 2: 33, 3: 58, 4: 84}

        for order in (1, 2, 3, 4):
            expected_dict = {
                (k, i, j): Fraction(val, 1) for k, i, j, val in APPENDIX_A_BY_ORDER[order]
            }
            self.assertEqual(len(expected_dict), expected_counts[order])
            self.assertEqual(
                computed_by_order[order],
                expected_dict,
                f"Structure constant mismatch at perturbative order O_{order}",
            )

        # Verify total combined unique nonzero bilinear terms = 111
        combined: dict[tuple[int, int, int], Fraction] = defaultdict(Fraction)
        for order_dict in computed_by_order.values():
            for (k, i, j), val in order_dict.items():
                combined[(k, min(i, j), max(i, j))] += val
        nonzero_combined = {key: val for key, val in combined.items() if val != 0}
        self.assertEqual(len(nonzero_combined), 111)


if __name__ == "__main__":
    unittest.main()
