"""Automatic canonical bosonic commutator engine."""

from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from typing import Sequence

from anharmonic_cut.algebra.bosonic import BosonicAlgebra
from anharmonic_cut.algebra.expression import OperatorExpression
from anharmonic_cut.algebra.monomial import BosonicMonomial


class CommutatorEngine:
    """Computes exact normal-ordered commutators [A, B] for single-mode bosons.

    Uses the exact Weyl contraction identity (with the r = 0 normal-ordered
    product term cancelling identically between A*B and B*A):
        [(a†)^m1 a^n1, (a†)^m2 a^n2]
          = sum_{r=1}^{min(n1, m2)} r! C(n1, r) C(m2, r) (a†)^{m1+m2-r} a^{n1+n2-r}
          - sum_{r=1}^{min(n2, m1)} r! C(n2, r) C(m1, r) (a†)^{m1+m2-r} a^{n1+n2-r}.
    """

    def __init__(self, algebra: BosonicAlgebra | None = None) -> None:
        self._algebra = algebra if algebra is not None else BosonicAlgebra()

    @property
    def algebra(self) -> BosonicAlgebra:
        return self._algebra

    @staticmethod
    def commutator_monomials(lhs: BosonicMonomial, rhs: BosonicMonomial) -> OperatorExpression:
        """Exact normal-ordered commutator [(a†)^m1 a^n1, (a†)^m2 a^n2]."""
        if not isinstance(lhs, BosonicMonomial) or not isinstance(rhs, BosonicMonomial):
            raise TypeError("commutator_monomials expects two BosonicMonomial instances.")
        if lhs == rhs:
            return OperatorExpression.zero()

        m1, n1 = lhs.m, lhs.n
        m2, n2 = rhs.m, rhs.n
        max_r_fwd = min(n1, m2)
        max_r_rev = min(n2, m1)
        if max_r_fwd == 0 and max_r_rev == 0:
            return OperatorExpression.zero()

        accumulated: dict[BosonicMonomial, Fraction] = defaultdict(Fraction)
        max_r = max(max_r_fwd, max_r_rev)
        for r in range(1, max_r + 1):
            c_fwd = math.comb(n1, r) * math.comb(m2, r) if r <= max_r_fwd else 0
            c_rev = math.comb(n2, r) * math.comb(m1, r) if r <= max_r_rev else 0
            diff = c_fwd - c_rev
            if diff != 0:
                coeff = math.factorial(r) * diff
                accumulated[BosonicMonomial(m1 + m2 - r, n1 + n2 - r)] += Fraction(coeff, 1)

        return OperatorExpression(accumulated)

    def commutator(self, lhs: OperatorExpression, rhs: OperatorExpression) -> OperatorExpression:
        """Compute exact normal-ordered [lhs, rhs] by bilinearity."""
        if not isinstance(lhs, OperatorExpression) or not isinstance(rhs, OperatorExpression):
            raise TypeError("commutator expects two OperatorExpression instances.")
        if lhs.is_zero or rhs.is_zero:
            return OperatorExpression.zero()

        accumulated: dict[BosonicMonomial, Fraction] = defaultdict(Fraction)
        for m1, c1 in lhs.terms.items():
            for m2, c2 in rhs.terms.items():
                if m1 == m2:
                    continue
                max_r_fwd = min(m1.n, m2.m)
                max_r_rev = min(m2.n, m1.m)
                if max_r_fwd == 0 and max_r_rev == 0:
                    continue
                prod_coeff = c1 * c2
                max_r = max(max_r_fwd, max_r_rev)
                for r in range(1, max_r + 1):
                    cf = math.comb(m1.n, r) * math.comb(m2.m, r) if r <= max_r_fwd else 0
                    cr = math.comb(m2.n, r) * math.comb(m1.m, r) if r <= max_r_rev else 0
                    diff = cf - cr
                    if diff != 0:
                        weight = math.factorial(r) * diff
                        monomial = BosonicMonomial(m1.m + m2.m - r, m1.n + m2.n - r)
                        accumulated[monomial] += prod_coeff * weight

        return OperatorExpression(accumulated)

    def commutator_from_products(
        self, lhs: OperatorExpression, rhs: OperatorExpression
    ) -> OperatorExpression:
        """Reference commutator A*B - B*A computed directly via BosonicAlgebra.multiply."""
        return self._algebra.multiply(lhs, rhs) - self._algebra.multiply(rhs, lhs)

    def nested_commutator(self, operators: Sequence[OperatorExpression]) -> OperatorExpression:
        """Evaluate left-nested commutator [...[[A_0, A_1], A_2], ..., A_{k-1}]."""
        if len(operators) < 2:
            raise ValueError("nested_commutator requires at least two OperatorExpressions.")
        result = self.commutator(operators[0], operators[1])
        for op in operators[2:]:
            if result.is_zero:
                return OperatorExpression.zero()
            result = self.commutator(result, op)
        return result
