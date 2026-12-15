"""Discrete symmetry handling for single-mode bosonic operators (Hermitian and Identity).

Each symmetry group G defines:
- ``group_order``: |G|.
- ``stabilizer_size``: |Stab_G(t)| for a monomial t.
- ``orbit_weight``: |G . t| = |G| / |Stab_G(t)|.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from fractions import Fraction
from typing import Mapping

from anharmonic_cut.algebra.expression import ExactScalar, OperatorExpression, to_exact_fraction
from anharmonic_cut.algebra.monomial import BosonicMonomial


class Symmetry(ABC):
    """Abstract symmetry group acting on single-mode bosonic monomials."""

    @property
    @abstractmethod
    def group_order(self) -> int:
        """Order |G| of the discrete symmetry group."""

    @abstractmethod
    def canonical_representative(self, monomial: BosonicMonomial) -> BosonicMonomial:
        """Map a monomial to its unique canonical orbit representative."""

    @abstractmethod
    def is_canonical(self, monomial: BosonicMonomial) -> bool:
        """Return True iff ``monomial`` is the canonical representative of its orbit."""

    @abstractmethod
    def stabilizer_size(self, monomial: BosonicMonomial) -> int:
        """Size of the stabilizer subgroup |Stab_G(monomial)|."""

    def orbit_weight(self, monomial: BosonicMonomial) -> int:
        """Number of distinct monomials in the symmetry orbit: |G| / stabilizer_size."""
        stab = self.stabilizer_size(monomial)
        if self.group_order % stab != 0:
            raise RuntimeError("Invalid group order / stabilizer size ratio.")
        return self.group_order // stab

    @abstractmethod
    def orbit(self, monomial: BosonicMonomial) -> tuple[BosonicMonomial, ...]:
        """Return all distinct monomials in the symmetry orbit of ``monomial``."""

    def inflate(self, representative: BosonicMonomial) -> OperatorExpression:
        """Construct the symmetry-invariant basis operator sum_{M in G . rep} M."""
        if not self.is_canonical(representative):
            raise ValueError(
                f"Monomial {representative} is not a canonical representative under {type(self).__name__}."
            )
        return OperatorExpression({m: Fraction(1) for m in self.orbit(representative)})

    def fold_expression(self, expr: OperatorExpression) -> dict[BosonicMonomial, Fraction]:
        """Extract canonical representative coefficients from a symmetry-invariant OperatorExpression.

        Raises ValueError if ``expr`` violates the symmetry (i.e. orbit elements carry unequal coefficients).
        """
        folded: dict[BosonicMonomial, Fraction] = {}
        visited_reps: set[BosonicMonomial] = set()

        for monomial, coeff in expr.terms.items():
            rep = self.canonical_representative(monomial)
            if rep in visited_reps:
                continue
            visited_reps.add(rep)

            orb = self.orbit(rep)
            for member in orb:
                member_coeff = expr.coeff(member)
                if member_coeff != coeff:
                    raise ValueError(
                        f"OperatorExpression is not invariant under {type(self).__name__}: "
                        f"coeff({monomial})={coeff} != coeff({member})={member_coeff}."
                    )
            folded[rep] = coeff

        return folded

    def unfold_coefficients(
        self, coeffs: Mapping[BosonicMonomial, ExactScalar]
    ) -> OperatorExpression:
        """Reconstruct a full OperatorExpression from canonical representative coefficients."""
        terms: dict[BosonicMonomial, Fraction] = {}
        for rep, raw_coeff in coeffs.items():
            if not self.is_canonical(rep):
                raise ValueError(
                    f"Key {rep} is not a canonical representative under {type(self).__name__}."
                )
            coeff = to_exact_fraction(raw_coeff)
            if coeff == 0:
                continue
            for member in self.orbit(rep):
                terms[member] = coeff
        return OperatorExpression(terms)


class HermitianSymmetry(Symmetry):
    """Hermitian conjugation symmetry G = {id, †} for real symmetric Hamiltonians.

    Canonical representatives satisfy m >= n:
    - Diagonal monomial (m, m): stabilizer_size = 2, orbit_weight = 1,
      inflated basis element A_{m,m} = (a†)^m a^m.
    - Off-diagonal pair (m, n) with m > n: stabilizer_size = 1, orbit_weight = 2,
      inflated basis element A_{m,n} = (a†)^m a^n + (a†)^n a^m.
    """

    @property
    def group_order(self) -> int:
        return 2

    def canonical_representative(self, monomial: BosonicMonomial) -> BosonicMonomial:
        if monomial.m >= monomial.n:
            return monomial
        return monomial.adjoint()

    def is_canonical(self, monomial: BosonicMonomial) -> bool:
        return monomial.m >= monomial.n

    def stabilizer_size(self, monomial: BosonicMonomial) -> int:
        return 2 if monomial.is_diagonal else 1

    def orbit(self, monomial: BosonicMonomial) -> tuple[BosonicMonomial, ...]:
        rep = self.canonical_representative(monomial)
        if rep.is_diagonal:
            return (rep,)
        return (rep, rep.adjoint())

    def inflate_anti_hermitian(self, representative: BosonicMonomial) -> OperatorExpression:
        """Construct anti-Hermitian generator basis operator B_{m,n} = (a†)^m a^n - (a†)^n a^m (m > n)."""
        if not self.is_canonical(representative):
            raise ValueError(
                f"Monomial {representative} is not canonical (requires m >= n)."
            )
        if representative.is_diagonal:
            return OperatorExpression.zero()
        return OperatorExpression(
            {representative: Fraction(1), representative.adjoint(): Fraction(-1)}
        )

    def fold_anti_hermitian(self, expr: OperatorExpression) -> dict[BosonicMonomial, Fraction]:
        """Extract canonical (m > n) coefficients of an anti-Hermitian OperatorExpression."""
        if not expr.is_anti_hermitian():
            raise ValueError("OperatorExpression is not anti-Hermitian (A† != -A).")
        folded: dict[BosonicMonomial, Fraction] = {}
        for monomial, coeff in expr.terms.items():
            if monomial.m > monomial.n:
                folded[monomial] = coeff
        return folded

    def unfold_anti_hermitian(
        self, coeffs: Mapping[BosonicMonomial, ExactScalar]
    ) -> OperatorExpression:
        """Reconstruct an anti-Hermitian OperatorExpression from canonical (m > n) coefficients."""
        terms: dict[BosonicMonomial, Fraction] = {}
        for rep, raw_coeff in coeffs.items():
            if rep.m <= rep.n:
                raise ValueError(
                    f"Anti-Hermitian canonical key must satisfy m > n, got {rep}."
                )
            coeff = to_exact_fraction(raw_coeff)
            if coeff == 0:
                continue
            terms[rep] = coeff
            terms[rep.adjoint()] = -coeff
        return OperatorExpression(terms)


class IdentitySymmetry(Symmetry):
    """Trivial symmetry group G = {id} (unsymmetrized operator basis)."""

    @property
    def group_order(self) -> int:
        return 1

    def canonical_representative(self, monomial: BosonicMonomial) -> BosonicMonomial:
        return monomial

    def is_canonical(self, monomial: BosonicMonomial) -> bool:
        return True

    def stabilizer_size(self, monomial: BosonicMonomial) -> int:
        return 1

    def orbit(self, monomial: BosonicMonomial) -> tuple[BosonicMonomial, ...]:
        return (monomial,)
