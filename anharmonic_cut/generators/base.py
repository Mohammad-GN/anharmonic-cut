"""Abstract CUT generator interfaces.

Accommodates both linear sign-based generators (MKU, Reduced) and nonlinear
Hamiltonian-dependent generators (Wegner).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from fractions import Fraction

from anharmonic_cut.algebra import BosonicMonomial, OperatorExpression


class Generator(ABC):
    """Abstract base class for Continuous Unitary Transformation generators eta(l)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for this generator."""

    @property
    @abstractmethod
    def is_linear(self) -> bool:
        """True if eta(l) = sum_i h_i(l) * eta_hat[A_i] is linear in Hamiltonian coefficients."""

    @abstractmethod
    def contributes(self, monomial: BosonicMonomial, order: int | None = None) -> bool:
        """Return True iff the given monomial belongs to the active generator eta."""

    @abstractmethod
    def apply(self, expr: OperatorExpression, order: int | None = None) -> OperatorExpression:
        """Construct the generator expression eta[expr] from an OperatorExpression."""


class LinearSignGenerator(Generator):
    """Base class for sign-based quasiparticle/particle-number generators.

    For every normal-ordered monomial (a†)^m a^n, assigns an exact sign in {-1, 0, +1}:
        eta_hat[(a†)^m a^n] = sign(m, n, order) * (a†)^m a^n.

    Anti-Hermiticity of eta[H] for any Hermitian H requires:
        sign(n, m, order) == -sign(m, n, order).
    """

    @property
    def is_linear(self) -> bool:
        return True

    @abstractmethod
    def sign(self, monomial: BosonicMonomial, order: int | None = None) -> int:
        """Return the generator sign in {-1, 0, +1} for ``monomial``."""

    def contributes(self, monomial: BosonicMonomial, order: int | None = None) -> bool:
        return self.sign(monomial, order) != 0

    def apply_to_monomial(
        self, monomial: BosonicMonomial, order: int | None = None
    ) -> OperatorExpression:
        s = self.sign(monomial, order)
        if s == 0:
            return OperatorExpression.zero()
        if s not in (-1, 1):
            raise ValueError(f"LinearSignGenerator.sign must return -1, 0, or +1; got {s!r}.")
        return OperatorExpression.from_monomial(monomial, Fraction(s, 1))

    def apply(self, expr: OperatorExpression, order: int | None = None) -> OperatorExpression:
        """Apply sign(m, n, order) linearly to every monomial in ``expr``."""
        if not isinstance(expr, OperatorExpression):
            raise TypeError(f"Expected OperatorExpression, got {type(expr).__name__}.")
        terms: dict[BosonicMonomial, Fraction] = {}
        for monomial, coeff in expr.terms.items():
            s = self.sign(monomial, order)
            if s != 0:
                if s not in (-1, 1):
                    raise ValueError(
                        f"LinearSignGenerator.sign must return -1, 0, or +1; got {s!r}."
                    )
                terms[monomial] = coeff * s
        return OperatorExpression(terms)
