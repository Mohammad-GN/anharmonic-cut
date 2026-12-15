"""Single-mode quartic anharmonic oscillator Hamiltonian model.

Constructs
    H = p^2 / 2 + omega^2 x^2 / 2 + g x^4
automatically from canonical ladder operators
    x = (a + a†) / sqrt(2*omega),    p = -i * sqrt(omega/2) * (a - a†)
using BosonicAlgebra normal ordering, without hardcoding any normal-ordered
Hamiltonian coefficients.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

from anharmonic_cut.algebra import (
    BosonicAlgebra,
    BosonicMonomial,
    HermitianSymmetry,
    OperatorExpression,
    Symmetry,
)
from anharmonic_cut.algebra.expression import ExactScalar, to_exact_fraction

RealParam = Union[int, Fraction, float]


@dataclass(frozen=True, slots=True)
class BareOperatorTerm:
    """Canonical bare Hamiltonian operator term with its exact algebraic structure.

    For H(0) = omega * H_{0,unit} + (g / omega^2) * V_{unit}, stores:
    - ``h0_unit_coeff``: exact rational coefficient in H_{0,unit} (order 0 in g),
    - ``v_unit_coeff``: exact rational coefficient in V_{unit} (order 1 in g),
    - ``min_order``: minimal perturbative order in g (0 if h0_unit_coeff != 0 else 1).
    """

    monomial: BosonicMonomial
    h0_unit_coeff: Fraction
    v_unit_coeff: Fraction
    min_order: int

    def evaluate_exact(self, g: ExactScalar, omega: ExactScalar = Fraction(1, 1)) -> Fraction:
        g_frac = to_exact_fraction(g)
        w_frac = to_exact_fraction(omega)
        if w_frac <= 0:
            raise ValueError(f"omega must be strictly positive, got {omega!r}.")
        return self.h0_unit_coeff * w_frac + self.v_unit_coeff * g_frac / (w_frac ** 2)

    def evaluate_float(self, g: float, omega: float = 1.0) -> float:
        w_val = float(omega)
        g_val = float(g)
        if not math.isfinite(w_val) or w_val <= 0.0:
            raise ValueError(f"omega must be finite and strictly positive, got {omega!r}.")
        return float(self.h0_unit_coeff) * w_val + float(self.v_unit_coeff) * g_val / (w_val * w_val)


class QuarticOscillatorModel:
    """Single-mode quartic anharmonic oscillator: H = p^2/2 + omega^2 x^2/2 + g x^4.

    Parameters
    ----------
    omega:
        Harmonic frequency (> 0). Defaults to exact ``Fraction(1, 1)`` (natural units
        hbar = m = omega = 1). Accepts ``int``, ``Fraction``, or ``float``.
    g:
        Optional default quartic anharmonicity coupling (>= 0). Can be omitted when
        constructing symbolic flow equations (which are independent of g and omega),
        or provided for direct evaluation of H(0).
    algebra:
        Optional BosonicAlgebra instance used to expand and normal-order x^2, p^2, x^4.
    """

    def __init__(
        self,
        omega: RealParam = Fraction(1, 1),
        g: RealParam | None = None,
        algebra: BosonicAlgebra | None = None,
    ) -> None:
        if isinstance(omega, bool) or not isinstance(omega, (int, Fraction, float)):
            raise TypeError(f"Frequency omega must be a real number, got {type(omega).__name__}.")
        if isinstance(omega, float) and not math.isfinite(omega):
            raise ValueError(f"Frequency omega must be finite, got {omega!r}.")
        if omega <= 0:
            raise ValueError(f"Harmonic frequency omega must be strictly positive, got {omega!r}.")
        self._omega: RealParam = to_exact_fraction(omega) if isinstance(omega, (int, Fraction)) else omega

        if g is not None:
            if isinstance(g, bool) or not isinstance(g, (int, Fraction, float)):
                raise TypeError(f"Coupling g must be a real number, got {type(g).__name__}.")
            if isinstance(g, float) and not math.isfinite(g):
                raise ValueError(f"Coupling g must be finite, got {g!r}.")
            if g < 0:
                raise ValueError(f"Quartic coupling g must be non-negative, got {g!r}.")
        self._g: RealParam | None = (
            to_exact_fraction(g) if isinstance(g, (int, Fraction)) else g
        )

        self._algebra = algebra if algebra is not None else BosonicAlgebra()

        # Automatically build exact dimensionless normal-ordered building blocks from
        #   x = (a + a†) / sqrt(2*omega),   p = -i * sqrt(omega/2) * (a - a†):
        #   H_0 = p^2/2 + omega^2 x^2/2 = omega * [ -(1/4)(a - a†)^2 + (1/4)(a + a†)^2 ]
        #   V   = x^4                   = (1 / omega^2) * [ (1/4)(a + a†)^4 ]
        a = OperatorExpression.annihilation()
        a_dag = OperatorExpression.creation()

        p_sq_unit_half = Fraction(-1, 4) * self._algebra.power(a - a_dag, 2)
        x_sq_unit_half = Fraction(1, 4) * self._algebra.power(a + a_dag, 2)
        self._h0_unit_expr: OperatorExpression = p_sq_unit_half + x_sq_unit_half
        self._v_unit_expr: OperatorExpression = Fraction(1, 4) * self._algebra.power(a + a_dag, 4)

    @property
    def omega(self) -> RealParam:
        return self._omega

    @property
    def g(self) -> RealParam | None:
        return self._g

    @property
    def algebra(self) -> BosonicAlgebra:
        return self._algebra

    @property
    def harmonic_unit_expression(self) -> OperatorExpression:
        """Exact normal-ordered H_{0,unit} = (p^2/2 + omega^2 x^2/2) / omega = a† a + 1/2."""
        return self._h0_unit_expr

    @property
    def perturbation_unit_expression(self) -> OperatorExpression:
        """Exact normal-ordered V_{unit} = omega^2 * x^4 = (1/4)(a + a†)^4."""
        return self._v_unit_expr

    def harmonic_expression(self) -> OperatorExpression:
        """Exact normal-ordered H_0 = omega * H_{0,unit} (requires exact rational omega)."""
        w_frac = to_exact_fraction(self._omega)  # type: ignore[arg-type]
        return w_frac * self._h0_unit_expr

    def perturbation_expression(self) -> OperatorExpression:
        """Exact normal-ordered V = x^4 = (1 / omega^2) * V_{unit} (requires exact rational omega)."""
        w_frac = to_exact_fraction(self._omega)  # type: ignore[arg-type]
        return (Fraction(1, 1) / (w_frac ** 2)) * self._v_unit_expr

    def hamiltonian_expression(self, g: ExactScalar | None = None) -> OperatorExpression:
        """Exact normal-ordered bare Hamiltonian H(0) = H_0 + g * V for exact rational omega and g."""
        g_val = self._resolve_g(g)
        g_frac = to_exact_fraction(g_val)  # type: ignore[arg-type]
        if g_frac < 0:
            raise ValueError(f"Quartic coupling g must be non-negative, got {g_frac!r}.")
        return self.harmonic_expression() + g_frac * self.perturbation_expression()

    def bare_terms(self, symmetry: Symmetry | None = None) -> tuple[BareOperatorTerm, ...]:
        """Return canonical bare operator terms with exact unit coefficients and minimal orders O_min.

        Sorted naturally by ``(min_order, band, degree, m, n)``.
        """
        sym = symmetry if symmetry is not None else HermitianSymmetry()
        h0_folded = sym.fold_expression(self._h0_unit_expr)
        v_folded = sym.fold_expression(self._v_unit_expr)

        all_reps = set(h0_folded.keys()) | set(v_folded.keys())
        terms: list[BareOperatorTerm] = []
        for rep in all_reps:
            c0 = h0_folded.get(rep, Fraction(0))
            c1 = v_folded.get(rep, Fraction(0))
            if c0 == 0 and c1 == 0:
                continue
            min_ord = 0 if c0 != 0 else 1
            terms.append(
                BareOperatorTerm(
                    monomial=rep,
                    h0_unit_coeff=c0,
                    v_unit_coeff=c1,
                    min_order=min_ord,
                )
            )

        terms.sort(
            key=lambda t: (t.min_order, t.monomial.band, t.monomial.degree, t.monomial.m, t.monomial.n)
        )
        return tuple(terms)

    def initial_coefficients_exact(
        self, g: ExactScalar | None = None, symmetry: Symmetry | None = None
    ) -> dict[BosonicMonomial, Fraction]:
        """Exact rational initial coefficients h_k(0) keyed by canonical BosonicMonomial."""
        g_val = self._resolve_g(g)
        g_frac = to_exact_fraction(g_val)  # type: ignore[arg-type]
        w_frac = to_exact_fraction(self._omega)  # type: ignore[arg-type]
        if g_frac < 0:
            raise ValueError(f"Quartic coupling g must be non-negative, got {g_frac!r}.")
        return {
            term.monomial: term.evaluate_exact(g_frac, w_frac)
            for term in self.bare_terms(symmetry)
        }

    def initial_coefficients_float(
        self, g: RealParam | None = None, symmetry: Symmetry | None = None
    ) -> dict[BosonicMonomial, float]:
        """Floating-point initial coefficients h_k(0) keyed by canonical BosonicMonomial."""
        g_val = self._resolve_g(g)
        if float(g_val) < 0.0:
            raise ValueError(f"Quartic coupling g must be non-negative, got {g_val!r}.")
        return {
            term.monomial: term.evaluate_float(float(g_val), float(self._omega))
            for term in self.bare_terms(symmetry)
        }

    def _resolve_g(self, g: RealParam | None) -> RealParam:
        val = self._g if g is None else g
        if val is None:
            raise ValueError("Coupling g must be specified either on the model or as an argument.")
        if isinstance(val, bool) or not isinstance(val, (int, Fraction, float)):
            raise TypeError(f"Coupling g must be a real number, got {type(val).__name__}.")
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError(f"Coupling g must be finite, got {val!r}.")
        return val
