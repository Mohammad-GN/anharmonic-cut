"""Canonical single-mode bosonic algebra: multiplication and normal ordering via [a, a†] = 1."""

from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction

from anharmonic_cut.algebra.expression import OperatorExpression
from anharmonic_cut.algebra.monomial import BosonicMonomial, ElementaryOp, OperatorWord


class BosonicAlgebra:
    """Canonical single-mode bosonic multiplication and normal-ordering engine.

    Implements the canonical commutation relation:
        [a, a†] = 1   <=>   a a† = a† a + 1.

    Provides two mathematically equivalent normal-ordering procedures:
    1. ``normal_order_word``: explicit step-by-step canonical swap reduction
       (a a† -> a† a + 1) on arbitrary raw operator words.
    2. ``multiply_monomials``: exact closed-form Weyl normal-ordering formula
       for products of two already normal-ordered monomials:
           (a†)^m1 a^n1 * (a†)^m2 a^n2
             = sum_{r=0}^{min(n1, m2)} r! C(n1, r) C(m2, r) (a†)^{m1+m2-r} a^{n1+n2-r}.
    """

    @staticmethod
    def normal_order_word(word: OperatorWord) -> OperatorExpression:
        """Reduce an arbitrary OperatorWord to normal-ordered form via a a† = a† a + 1."""
        if not isinstance(word, OperatorWord):
            raise TypeError(f"Expected OperatorWord, got {type(word).__name__}.")

        accumulated: dict[BosonicMonomial, Fraction] = defaultdict(Fraction)
        stack: list[tuple[tuple[ElementaryOp, ...], Fraction]] = [(word.ops, Fraction(1))]

        while stack:
            ops, coeff = stack.pop()
            # Scan left-to-right for the first adjacent inversion (a, a†).
            inversion_idx = -1
            for idx in range(len(ops) - 1):
                if (
                    ops[idx] is ElementaryOp.ANNIHILATION
                    and ops[idx + 1] is ElementaryOp.CREATION
                ):
                    inversion_idx = idx
                    break

            if inversion_idx == -1:
                m = sum(1 for op in ops if op is ElementaryOp.CREATION)
                n = len(ops) - m
                accumulated[BosonicMonomial(m, n)] += coeff
            else:
                prefix = ops[:inversion_idx]
                suffix = ops[inversion_idx + 2 :]
                # Branch 1: swap a a† -> a† a
                swapped = prefix + (ElementaryOp.CREATION, ElementaryOp.ANNIHILATION) + suffix
                # Branch 2: contract a a† -> 1
                contracted = prefix + suffix
                stack.append((swapped, coeff))
                stack.append((contracted, coeff))

        return OperatorExpression(accumulated)

    @staticmethod
    def multiply_monomials(lhs: BosonicMonomial, rhs: BosonicMonomial) -> OperatorExpression:
        """Exact normal-ordered product of (a†)^m1 a^n1 and (a†)^m2 a^n2 via the Weyl identity."""
        if not isinstance(lhs, BosonicMonomial) or not isinstance(rhs, BosonicMonomial):
            raise TypeError("multiply_monomials expects two BosonicMonomial instances.")

        m1, n1 = lhs.m, lhs.n
        m2, n2 = rhs.m, rhs.n
        max_contractions = min(n1, m2)

        terms: dict[BosonicMonomial, Fraction] = {}
        for r in range(max_contractions + 1):
            coeff = math.factorial(r) * math.comb(n1, r) * math.comb(m2, r)
            terms[BosonicMonomial(m1 + m2 - r, n1 + n2 - r)] = Fraction(coeff, 1)

        return OperatorExpression(terms)

    def multiply_via_word_normal_ordering(
        self, lhs: BosonicMonomial, rhs: BosonicMonomial
    ) -> OperatorExpression:
        """Reference product by raw word concatenation followed by canonical swap normal ordering."""
        return self.normal_order_word(lhs.to_word() * rhs.to_word())

    def multiply(self, lhs: OperatorExpression, rhs: OperatorExpression) -> OperatorExpression:
        """Exact bilinear normal-ordered product of two OperatorExpressions."""
        if not isinstance(lhs, OperatorExpression) or not isinstance(rhs, OperatorExpression):
            raise TypeError("multiply expects two OperatorExpression instances.")
        if lhs.is_zero or rhs.is_zero:
            return OperatorExpression.zero()

        accumulated: dict[BosonicMonomial, Fraction] = defaultdict(Fraction)
        for m1, c1 in lhs.terms.items():
            for m2, c2 in rhs.terms.items():
                prod_coeff = c1 * c2
                max_r = min(m1.n, m2.m)
                for r in range(max_r + 1):
                    w = math.factorial(r) * math.comb(m1.n, r) * math.comb(m2.m, r)
                    monomial = BosonicMonomial(m1.m + m2.m - r, m1.n + m2.n - r)
                    accumulated[monomial] += prod_coeff * w

        return OperatorExpression(accumulated)

    def power(self, expr: OperatorExpression, exponent: int) -> OperatorExpression:
        """Compute expr^exponent using exact normal-ordered multiplication."""
        if not isinstance(expr, OperatorExpression):
            raise TypeError("power expects an OperatorExpression.")
        if isinstance(exponent, bool) or not isinstance(exponent, int) or exponent < 0:
            raise ValueError(f"Exponent must be a non-negative integer, got {exponent!r}.")
        if exponent == 0:
            return OperatorExpression.identity()
        if exponent == 1:
            return expr
        if expr.is_zero:
            return OperatorExpression.zero()

        result = OperatorExpression.identity()
        base = expr
        exp = exponent
        while exp > 0:
            if exp & 1:
                result = self.multiply(result, base)
            exp >>= 1
            if exp > 0:
                base = self.multiply(base, base)
        return result
