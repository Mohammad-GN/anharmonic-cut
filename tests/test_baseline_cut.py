"""Milestone 2 validation tests: QuarticOscillatorModel, MKUGenerator,
PerturbativeOrderTruncation, FlowEquationBuilder, and full validation against
Appendix A (Tables 4.1-4.4), aqo4o.py, and ROD.py.
"""

from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path
import random
import unittest

import numpy as np

from anharmonic_cut import (
    BosonicMonomial,
    CommutatorEngine,
    FlowEquationBuilder,
    HermitianSymmetry,
    IdentitySymmetry,
    MKUGenerator,
    OperatorExpression,
    PerturbativeOrderTruncation,
    QuarticOscillatorModel,
)
from tests.reference_data import APPENDIX_A_BY_ORDER, THESIS_TABLE_2_2_BASIS

AHO4_ROOT = Path(__file__).resolve().parents[2]
AQO4O_PATH = AHO4_ROOT / "aqo4o.py"
ROD_PATH = AHO4_ROOT / "ROD.py"


def _load_reference_ode_function(script_path: Path, func_name: str):
    """Safely extract a single pure ODE function (stripping @njit) from a reference script
    without executing top-level script code or modifying the script.
    """
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))
    target_node = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            node.decorator_list = []
            target_node = node
            break
    if target_node is None:
        raise KeyError(f"Function {func_name!r} not found in {script_path}")

    module = ast.Module(body=[target_node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, object] = {"np": np}
    exec(compile(module, filename=str(script_path), mode="exec"), namespace)
    return namespace[func_name]


class TestQuarticOscillatorModel(unittest.TestCase):
    def test_automatic_hamiltonian_omega_1_matches_thesis_equations(self) -> None:
        model = QuarticOscillatorModel(omega=1)

        # H_0 = a† a + 1/2
        self.assertEqual(
            model.harmonic_expression(),
            OperatorExpression({BosonicMonomial(1, 1): 1, BosonicMonomial(0, 0): Fraction(1, 2)}),
        )
        # Bare terms and minimal perturbative orders (Thesis Table 2.2)
        bare = model.bare_terms()
        expected_monomials_orders = [
            (BosonicMonomial(0, 0), 0),
            (BosonicMonomial(1, 1), 0),
            (BosonicMonomial(2, 2), 1),
            (BosonicMonomial(2, 0), 1),
            (BosonicMonomial(3, 1), 1),
            (BosonicMonomial(4, 0), 1),
        ]
        self.assertEqual([(t.monomial, t.min_order) for t in bare], expected_monomials_orders)

        # Verify analytical initial coefficients for several exact values of g
        for g in (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(39, 10)):
            coeffs = model.initial_coefficients_exact(g=g)
            self.assertEqual(coeffs[BosonicMonomial(0, 0)], Fraction(1, 2) + Fraction(3, 4) * g)
            self.assertEqual(coeffs[BosonicMonomial(1, 1)], Fraction(1, 1) + 3 * g)
            self.assertEqual(coeffs[BosonicMonomial(2, 2)], Fraction(3, 2) * g)
            self.assertEqual(coeffs[BosonicMonomial(2, 0)], Fraction(3, 2) * g)
            self.assertEqual(coeffs[BosonicMonomial(3, 1)], g)
            self.assertEqual(coeffs[BosonicMonomial(4, 0)], Fraction(1, 4) * g)

            h_expr = model.hamiltonian_expression(g=g)
            self.assertTrue(h_expr.is_hermitian())
            self.assertTrue(h_expr.has_even_parity())

        # Verify Thesis Table 2.1 initial values at g = 3.9
        table_2_1_init = model.initial_coefficients_float(g=3.9)
        expected_table_2_1 = {
            BosonicMonomial(0, 0): 3.425,
            BosonicMonomial(1, 1): 12.7,
            BosonicMonomial(2, 2): 5.85,
            BosonicMonomial(2, 0): 5.85,
            BosonicMonomial(3, 1): 3.9,
            BosonicMonomial(4, 0): 0.975,
        }
        for mon, val in expected_table_2_1.items():
            self.assertAlmostEqual(table_2_1_init[mon], val, places=12)

    def test_configurable_omega_scaling(self) -> None:
        # H = omega*(a†a + 1/2) + (g / omega^2) * (1/4)(a + a†)^4
        omega = Fraction(3, 2)
        g = Fraction(2, 5)
        model = QuarticOscillatorModel(omega=omega, g=g)
        coeffs = model.initial_coefficients_exact()

        inv_w2 = Fraction(1, 1) / (omega ** 2)
        self.assertEqual(coeffs[BosonicMonomial(0, 0)], omega * Fraction(1, 2) + Fraction(3, 4) * g * inv_w2)
        self.assertEqual(coeffs[BosonicMonomial(1, 1)], omega + 3 * g * inv_w2)
        self.assertEqual(coeffs[BosonicMonomial(2, 2)], Fraction(3, 2) * g * inv_w2)
        self.assertEqual(coeffs[BosonicMonomial(2, 0)], Fraction(3, 2) * g * inv_w2)
        self.assertEqual(coeffs[BosonicMonomial(3, 1)], g * inv_w2)
        self.assertEqual(coeffs[BosonicMonomial(4, 0)], Fraction(1, 4) * g * inv_w2)

        # Float omega works seamlessly for numerical initial coefficients while keeping exact unit algebra
        model_float = QuarticOscillatorModel(omega=1.5, g=0.4)
        float_coeffs = model_float.initial_coefficients_float()
        for mon, exact_val in coeffs.items():
            self.assertAlmostEqual(float_coeffs[mon], float(exact_val), places=14)

    def test_parameter_validation(self) -> None:
        with self.assertRaises(ValueError):
            QuarticOscillatorModel(omega=0)
        with self.assertRaises(ValueError):
            QuarticOscillatorModel(omega=-1)
        with self.assertRaises(ValueError):
            QuarticOscillatorModel(omega=1, g=-0.1)
        with self.assertRaises(ValueError):
            QuarticOscillatorModel(omega=float("nan"))
        with self.assertRaises(TypeError):
            QuarticOscillatorModel(omega=True)


class TestMKUGenerator(unittest.TestCase):
    def test_sign_and_anti_hermiticity_on_oscillator_hamiltonian(self) -> None:
        gen = MKUGenerator()
        self.assertTrue(gen.is_linear)
        self.assertEqual(gen.sign(BosonicMonomial(2, 0)), 1)
        self.assertEqual(gen.sign(BosonicMonomial(2, 2)), 0)
        self.assertEqual(gen.sign(BosonicMonomial(0, 2)), -1)

        model = QuarticOscillatorModel(omega=1, g=Fraction(4, 5))
        h0 = model.hamiltonian_expression()
        eta0 = gen.apply(h0)

        self.assertTrue(h0.is_hermitian())
        self.assertTrue(eta0.is_anti_hermitian())

        # Matches Thesis Eq. (2.68): h3*(a†^2 - a^2) + h4*(a†^3 a - a† a^3) + h5*(a†^4 - a^4)
        g = Fraction(4, 5)
        expected_eta0 = OperatorExpression(
            {
                BosonicMonomial(2, 0): Fraction(3, 2) * g,
                BosonicMonomial(0, 2): -Fraction(3, 2) * g,
                BosonicMonomial(3, 1): g,
                BosonicMonomial(1, 3): -g,
                BosonicMonomial(4, 0): Fraction(1, 4) * g,
                BosonicMonomial(0, 4): -Fraction(1, 4) * g,
            }
        )
        self.assertEqual(eta0, expected_eta0)

        # [eta(0), H(0)] must be strictly Hermitian and have even parity
        comm = CommutatorEngine()
        dh0 = comm.commutator(eta0, h0)
        self.assertTrue(dh0.is_hermitian())
        self.assertTrue(dh0.has_even_parity())


class TestBaselineFourthOrderMKUFlowEquations(unittest.TestCase):
    def setUp(self) -> None:
        self.model = QuarticOscillatorModel(omega=1)
        self.gen = MKUGenerator()
        self.builder = FlowEquationBuilder()
        self.system_o4 = self.builder.build(
            self.model, self.gen, PerturbativeOrderTruncation(max_order=4)
        )

    def test_basis_and_perturbative_order_assignments_match_thesis_table_2_2(self) -> None:
        self.assertEqual(self.system_o4.num_operators, 15)

        expected = THESIS_TABLE_2_2_BASIS
        actual = [(op.monomial, op.min_order) for op in self.system_o4.basis]
        self.assertEqual(actual, expected)

        # Verify generator indices match aqo4o.py IDX_O4 = [3, 4, 5, 7, 8, 10, 11, 13, 14]
        self.assertEqual(self.system_o4.generator_indices, (3, 4, 5, 7, 8, 10, 11, 13, 14))
        self.assertEqual(self.system_o4.diagonal_indices, (0, 1, 2, 6, 9, 12))

        # Verify orbit weights under HermitianSymmetry
        for op in self.system_o4.basis:
            expected_weight = 1 if op.monomial.is_diagonal else 2
            self.assertEqual(op.orbit_weight, expected_weight)
            self.assertEqual(op.in_generator, not op.monomial.is_diagonal)

        # Verify initial values at g = 1 for all 15 operators (0 for generated ops k >= 6)
        init_g1 = self.system_o4.initial_values_exact(g=1)
        expected_init_g1 = (
            Fraction(5, 4),
            Fraction(4, 1),
            Fraction(3, 2),
            Fraction(3, 2),
            Fraction(1, 1),
            Fraction(1, 4),
            Fraction(0), Fraction(0), Fraction(0),
            Fraction(0), Fraction(0), Fraction(0),
            Fraction(0), Fraction(0), Fraction(0),
        )
        self.assertEqual(init_g1, expected_init_g1)

    def test_all_178_raw_constants_and_111_combined_terms_match_appendix_a(self) -> None:
        # Per-order raw counts
        self.assertEqual(
            self.system_o4.raw_counts_by_order(),
            {1: 3, 2: 33, 3: 58, 4: 84},
        )
        self.assertEqual(self.system_o4.num_raw_constants, 178)
        self.assertEqual(self.system_o4.num_combined_terms, 111)

        # Exact entry-by-entry comparison against all 4 Appendix A tables
        for order, rows in APPENDIX_A_BY_ORDER.items():
            expected_dict = {(k, i, j): Fraction(val, 1) for k, i, j, val in rows}
            actual_dict = self.system_o4.raw_constants_by_order(order)
            self.assertEqual(
                actual_dict,
                expected_dict,
                f"Generated raw structure constants mismatch Appendix A at O_{order}",
            )

        # Exact equivalence between raw evaluation and combined evaluation
        h_exact = [Fraction(idx + 3, 7) for idx in range(15)]
        self.assertEqual(
            self.system_o4.evaluate_rhs_exact(h_exact),
            self.system_o4.evaluate_rhs_raw_exact(h_exact),
        )

    def test_generated_orders_2_3_4_match_aqo4o_and_ROD_scripts(self) -> None:
        self.assertTrue(AQO4O_PATH.is_file(), f"Reference file missing: {AQO4O_PATH}")
        self.assertTrue(ROD_PATH.is_file(), f"Reference file missing: {ROD_PATH}")

        rng = random.Random(1337)
        for max_order, expected_dim, func_name in ((2, 9, "f2"), (3, 12, "f3"), (4, 15, "f4")):
            sys_m = self.builder.build(
                self.model, self.gen, PerturbativeOrderTruncation(max_order=max_order)
            )
            self.assertEqual(sys_m.num_operators, expected_dim)

            f_aqo = _load_reference_ode_function(AQO4O_PATH, func_name)
            f_rod = _load_reference_ode_function(ROD_PATH, func_name)

            for _ in range(10):
                h_vec = [rng.uniform(-2.0, 2.0) for _ in range(expected_dim)]
                h_arr = np.array(h_vec, dtype=np.float64)

                auto_rhs = np.array(sys_m.evaluate_rhs_float(h_vec), dtype=np.float64)
                aqo_rhs = np.asarray(f_aqo(0.0, h_arr), dtype=np.float64)
                rod_rhs = np.asarray(f_rod(0.0, h_arr), dtype=np.float64)

                self.assertLess(
                    float(np.max(np.abs(auto_rhs - aqo_rhs))),
                    1e-11,
                    f"Order {max_order} RHS differs from aqo4o.py:{func_name}",
                )
                self.assertLess(
                    float(np.max(np.abs(auto_rhs - rod_rhs))),
                    1e-11,
                    f"Order {max_order} RHS differs from ROD.py:{func_name}",
                )

    def test_order_1_perturbative_has_only_3_terms(self) -> None:
        # Pure O_1 perturbative truncation has ONLY 3 terms (-2 h1 h3, -2 h1 h4, -4 h1 h5),
        # distinct from the degree-4 self-similar scheme (f1 in ROD.py, 21 combined terms).
        sys_o1 = self.builder.build(
            self.model, self.gen, PerturbativeOrderTruncation(max_order=1)
        )
        self.assertEqual(sys_o1.num_operators, 6)
        self.assertEqual(sys_o1.num_raw_constants, 3)
        self.assertEqual(sys_o1.num_combined_terms, 3)
        self.assertEqual(
            sys_o1.raw_constants_dict(),
            {
                (3, 3, 1): Fraction(-2),
                (4, 4, 1): Fraction(-2),
                (5, 5, 1): Fraction(-4),
            },
        )

    def test_perturbative_order_4_distinct_from_all_degree_10_pairs(self) -> None:
        # Verify that keeping ALL pairs among the exact same 15 degree<=10 operators
        # would add 103 extra combined bilinear terms with O_min(i) + O_min(j) in {5, 6, 7, 8}.
        sym = HermitianSymmetry()
        comm = CommutatorEngine()
        reps = [op.monomial for op in self.system_o4.basis]
        omins = [op.min_order for op in self.system_o4.basis]
        rep_to_idx = {r: idx for idx, r in enumerate(reps)}

        inflated = [sym.inflate(r) for r in reps]
        etas = [self.gen.apply(a) for a in inflated]

        extra_combined: dict[tuple[int, int, int], Fraction] = {}
        for i in range(15):
            if etas[i].is_zero:
                continue
            for j in range(15):
                if omins[i] + omins[j] <= 4:
                    continue
                c = comm.commutator(etas[i], inflated[j])
                folded = sym.fold_expression(c)
                for rep_k, coeff in folded.items():
                    if rep_k in rep_to_idx:
                        key = (rep_to_idx[rep_k], min(i, j), max(i, j))
                        extra_combined[key] = extra_combined.get(key, Fraction(0)) + coeff

        nonzero_extra = {k: v for k, v in extra_combined.items() if v != 0}
        self.assertEqual(len(nonzero_extra), 103)

    def test_hermitian_and_identity_symmetry_yield_identical_exact_flow(self) -> None:
        # Build Order-4 flow system with IdentitySymmetry (unsymmetrized basis: 24 monomials)
        # and verify identical exact dh_k/dl on any Hermitian-symmetric state vector.
        sys_unsym = self.builder.build(
            self.model,
            self.gen,
            PerturbativeOrderTruncation(max_order=4),
            symmetry=IdentitySymmetry(),
        )
        # 6 diagonal + 9 off-diagonal pairs * 2 = 24 monomials
        self.assertEqual(sys_unsym.num_operators, 24)

        h_herm = [Fraction(idx + 2, 5) for idx in range(self.system_o4.num_operators)]
        herm_map = {op.monomial: h_herm[op.index] for op in self.system_o4.basis}
        sym_h = HermitianSymmetry()
        h_unsym = [
            herm_map[sym_h.canonical_representative(op.monomial)]
            for op in sys_unsym.basis
        ]

        dh_herm = self.system_o4.evaluate_rhs_exact(h_herm)
        dh_unsym = sys_unsym.evaluate_rhs_exact(h_unsym)

        for op in sys_unsym.basis:
            rep = sym_h.canonical_representative(op.monomial)
            k_herm = self.system_o4.index_of(rep)
            self.assertEqual(
                dh_unsym[op.index],
                dh_herm[k_herm],
                f"Unsymmetrized flow mismatch for {op.monomial}",
            )


if __name__ == "__main__":
    unittest.main()
