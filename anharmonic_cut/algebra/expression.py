"""Exact rational linear combinations of normal-ordered bosonic monomials."""

from __future__ import annotations

from fractions import Fraction
from types import MappingProxyType
from typing import Iterator, Mapping, Union

from anharmonic_cut.algebra.monomial import BosonicMonomial

ExactScalar = Union[int, Fraction]


def to_exact_fraction(value: ExactScalar) -> Fraction:
    """Convert an exact integer or Fraction to Fraction, rejecting floats and bools."""
    if isinstance(value, bool):
        raise TypeError("Boolean values are not valid algebraic coefficients.")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    raise TypeError(
        f"Symbolic algebraic coefficients must be exact int or Fraction, got {type(value).__name__}."
    )


class OperatorExpression:
    """Immutable linear combination of normal-ordered BosonicMonomials over Q.

    Maintains the canonical collection invariant:
    - Each BosonicMonomial appears at most once.
    - Exact zero coefficients are always pruned.
    """

    __slots__ = ("_terms",)

    def __init__(self, terms: Mapping[BosonicMonomial, ExactScalar] | None = None) -> None:
        cleaned: dict[BosonicMonomial, Fraction] = {}
        if terms is not None:
            for monomial, raw_coeff in terms.items():
                if not isinstance(monomial, BosonicMonomial):
                    raise TypeError(
                        f"OperatorExpression keys must be BosonicMonomial, got {type(monomial).__name__}."
                    )
                coeff = to_exact_fraction(raw_coeff)
                if coeff != 0:
                    new_val = cleaned.get(monomial, Fraction(0)) + coeff
                    if new_val == 0:
                        cleaned.pop(monomial, None)
                    else:
                        cleaned[monomial] = new_val
        self._terms: dict[BosonicMonomial, Fraction] = cleaned

    @classmethod
    def zero(cls) -> OperatorExpression:
        return cls()

    @classmethod
    def identity(cls, coeff: ExactScalar = Fraction(1)) -> OperatorExpression:
        return cls({BosonicMonomial(0, 0): coeff})

    @classmethod
    def from_monomial(
        cls, monomial: BosonicMonomial, coeff: ExactScalar = Fraction(1)
    ) -> OperatorExpression:
        return cls({monomial: coeff})

    @classmethod
    def creation(cls, power: int = 1, coeff: ExactScalar = Fraction(1)) -> OperatorExpression:
        return cls({BosonicMonomial(power, 0): coeff})

    @classmethod
    def annihilation(cls, power: int = 1, coeff: ExactScalar = Fraction(1)) -> OperatorExpression:
        return cls({BosonicMonomial(0, power): coeff})

    @property
    def terms(self) -> Mapping[BosonicMonomial, Fraction]:
        """Read-only view of the non-zero monomial -> exact Fraction mapping."""
        return MappingProxyType(self._terms)

    @property
    def is_zero(self) -> bool:
        return len(self._terms) == 0

    @property
    def max_degree(self) -> int:
        if not self._terms:
            return 0
        return max(m.degree for m in self._terms)

    @property
    def max_band(self) -> int:
        if not self._terms:
            return 0
        return max(m.band for m in self._terms)

    def coeff(self, monomial: BosonicMonomial) -> Fraction:
        return self._terms.get(monomial, Fraction(0))

    def monomials(self) -> tuple[BosonicMonomial, ...]:
        return tuple(sorted(self._terms.keys()))

    def __len__(self) -> int:
        return len(self._terms)

    def __bool__(self) -> bool:
        return bool(self._terms)

    def __iter__(self) -> Iterator[tuple[BosonicMonomial, Fraction]]:
        for m in sorted(self._terms.keys()):
            yield m, self._terms[m]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OperatorExpression):
            return NotImplemented
        return self._terms == other._terms

    def __neg__(self) -> OperatorExpression:
        return OperatorExpression({m: -c for m, c in self._terms.items()})

    def __pos__(self) -> OperatorExpression:
        return self

    def __add__(self, other: OperatorExpression) -> OperatorExpression:
        if not isinstance(other, OperatorExpression):
            return NotImplemented
        combined = dict(self._terms)
        for m, c in other._terms.items():
            val = combined.get(m, Fraction(0)) + c
            if val == 0:
                combined.pop(m, None)
            else:
                combined[m] = val
        result = OperatorExpression.__new__(OperatorExpression)
        result._terms = combined
        return result

    def __sub__(self, other: OperatorExpression) -> OperatorExpression:
        if not isinstance(other, OperatorExpression):
            return NotImplemented
        combined = dict(self._terms)
        for m, c in other._terms.items():
            val = combined.get(m, Fraction(0)) - c
            if val == 0:
                combined.pop(m, None)
            else:
                combined[m] = val
        result = OperatorExpression.__new__(OperatorExpression)
        result._terms = combined
        return result

    def scale(self, scalar: ExactScalar) -> OperatorExpression:
        factor = to_exact_fraction(scalar)
        if factor == 0 or not self._terms:
            return OperatorExpression.zero()
        result = OperatorExpression.__new__(OperatorExpression)
        result._terms = {m: c * factor for m, c in self._terms.items()}
        return result

    def __rmul__(self, scalar: ExactScalar) -> OperatorExpression:
        if isinstance(scalar, (int, Fraction)) and not isinstance(scalar, bool):
            return self.scale(scalar)
        return NotImplemented

    def __mul__(self, scalar: ExactScalar) -> OperatorExpression:
        """Scalar multiplication (operator multiplication lives in BosonicAlgebra)."""
        if isinstance(scalar, (int, Fraction)) and not isinstance(scalar, bool):
            return self.scale(scalar)
        return NotImplemented

    def __truediv__(self, scalar: ExactScalar) -> OperatorExpression:
        if isinstance(scalar, (int, Fraction)) and not isinstance(scalar, bool):
            denom = to_exact_fraction(scalar)
            if denom == 0:
                raise ZeroDivisionError("Cannot divide OperatorExpression by zero.")
            return self.scale(Fraction(1, 1) / denom)
        return NotImplemented

    def adjoint(self) -> OperatorExpression:
        """Hermitian conjugate (for real rational coefficients)."""
        result = OperatorExpression.__new__(OperatorExpression)
        result._terms = {m.adjoint(): c for m, c in self._terms.items()}
        return result

    def is_hermitian(self) -> bool:
        return self == self.adjoint()

    def is_anti_hermitian(self) -> bool:
        return self == -self.adjoint()

    def diagonal_part(self) -> OperatorExpression:
        result = OperatorExpression.__new__(OperatorExpression)
        result._terms = {m: c for m, c in self._terms.items() if m.is_diagonal}
        return result

    def off_diagonal_part(self) -> OperatorExpression:
        result = OperatorExpression.__new__(OperatorExpression)
        result._terms = {m: c for m, c in self._terms.items() if not m.is_diagonal}
        return result

    def has_even_parity(self) -> bool:
        return all(m.parity == 0 for m in self._terms)

    def __repr__(self) -> str:
        items = ", ".join(f"{m!r}: {c!r}" for m, c in self)
        return f"OperatorExpression({{{items}}})"

    def __str__(self) -> str:
        if not self._terms:
            return "0"
        ordered = sorted(
            self._terms.items(),
            key=lambda kv: (kv[0].degree, kv[0].band, -kv[0].m, kv[0].n),
        )
        pieces: list[str] = []
        for idx, (monomial, coeff) in enumerate(ordered):
            sign = "-" if coeff < 0 else "+"
            mag = abs(coeff)
            coeff_str = f"{mag.numerator}/{mag.denominator}" if mag.denominator != 1 else str(mag.numerator)
            if monomial.is_identity:
                term_str = coeff_str
            elif mag == 1:
                term_str = str(monomial)
            else:
                term_str = f"({coeff_str})*{monomial}" if mag.denominator != 1 else f"{coeff_str}*{monomial}"

            if idx == 0:
                pieces.append(f"-{term_str}" if sign == "-" else term_str)
            else:
                pieces.append(f" {sign} {term_str}")
        return "".join(pieces)
