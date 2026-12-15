"""Single-mode bosonic operator primitives: elementary operators, raw words, and normal-ordered monomials."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class ElementaryOp(Enum):
    """Elementary single-mode canonical bosonic ladder operator."""

    ANNIHILATION = "a"
    CREATION = "a†"

    def adjoint(self) -> ElementaryOp:
        """Return Hermitian conjugate: (a)† = a†, (a†)† = a."""
        if self is ElementaryOp.ANNIHILATION:
            return ElementaryOp.CREATION
        return ElementaryOp.ANNIHILATION

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class OperatorWord:
    """Raw (not necessarily normal-ordered) product of elementary bosonic operators.

    The empty tuple represents the identity operator ``1``.
    """

    ops: tuple[ElementaryOp, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.ops, tuple) or not all(
            isinstance(op, ElementaryOp) for op in self.ops
        ):
            raise TypeError("OperatorWord.ops must be a tuple of ElementaryOp values.")

    @classmethod
    def identity(cls) -> OperatorWord:
        return cls(())

    @classmethod
    def from_iterable(cls, ops: Iterable[ElementaryOp]) -> OperatorWord:
        return cls(tuple(ops))

    @classmethod
    def from_string(cls, text: str) -> OperatorWord:
        """Parse a compact string such as 'a† a† a' or 'c c a' ('c'/'a†'/'a+' = creation, 'a' = annihilation)."""
        tokens = text.strip().split()
        if not tokens or tokens == ["1"]:
            return cls.identity()
        parsed: list[ElementaryOp] = []
        for tok in tokens:
            if tok in ("a†", "a+", "c", "ad", "a_dag"):
                parsed.append(ElementaryOp.CREATION)
            elif tok == "a":
                parsed.append(ElementaryOp.ANNIHILATION)
            else:
                raise ValueError(f"Unrecognized elementary operator token: {tok!r}")
        return cls(tuple(parsed))

    @property
    def degree(self) -> int:
        return len(self.ops)

    @property
    def is_identity(self) -> bool:
        return len(self.ops) == 0

    def is_normal_ordered(self) -> bool:
        """Return True iff every creation operator appears to the left of every annihilation operator."""
        seen_annihilation = False
        for op in self.ops:
            if op is ElementaryOp.ANNIHILATION:
                seen_annihilation = True
            elif seen_annihilation:
                return False
        return True

    def adjoint(self) -> OperatorWord:
        """Hermitian conjugate reverses operator order and conjugates each factor."""
        return OperatorWord(tuple(op.adjoint() for op in reversed(self.ops)))

    def __mul__(self, other: OperatorWord) -> OperatorWord:
        """Raw operator concatenation prior to normal ordering."""
        if not isinstance(other, OperatorWord):
            return NotImplemented
        return OperatorWord(self.ops + other.ops)

    def to_monomial(self) -> BosonicMonomial:
        """Convert a normal-ordered word into a BosonicMonomial."""
        if not self.is_normal_ordered():
            raise ValueError(f"OperatorWord {self!s} is not normal-ordered.")
        m = sum(1 for op in self.ops if op is ElementaryOp.CREATION)
        n = len(self.ops) - m
        return BosonicMonomial(m, n)

    def __str__(self) -> str:
        if not self.ops:
            return "1"
        return " ".join(str(op) for op in self.ops)


@dataclass(frozen=True, order=True, slots=True)
class BosonicMonomial:
    """Canonical normal-ordered single-mode bosonic monomial (a†)^m a^n.

    In the single-mode canonical bosonic Fock space, every normal-ordered
    monomial is uniquely specified by two non-negative integers (m, n).
    """

    m: int
    n: int

    def __post_init__(self) -> None:
        if isinstance(self.m, bool) or not isinstance(self.m, int):
            raise TypeError(f"Creation power m must be an int, got {type(self.m).__name__}.")
        if isinstance(self.n, bool) or not isinstance(self.n, int):
            raise TypeError(f"Annihilation power n must be an int, got {type(self.n).__name__}.")
        if self.m < 0 or self.n < 0:
            raise ValueError(f"BosonicMonomial powers must be non-negative, got ({self.m}, {self.n}).")

    @property
    def cre(self) -> int:
        """Number of creation operators."""
        return self.m

    @property
    def ann(self) -> int:
        """Number of annihilation operators."""
        return self.n

    @property
    def degree(self) -> int:
        """Total operator degree m + n."""
        return self.m + self.n

    @property
    def delta_n(self) -> int:
        """Net particle-number change m - n."""
        return self.m - self.n

    @property
    def band(self) -> int:
        """Band index |m - n| in the Fock-number basis."""
        return abs(self.m - self.n)

    @property
    def parity(self) -> int:
        """Parity (m + n) mod 2 (0 = even, 1 = odd)."""
        return (self.m + self.n) % 2

    @property
    def is_identity(self) -> bool:
        return self.m == 0 and self.n == 0

    @property
    def is_diagonal(self) -> bool:
        """True iff the monomial conserves boson number (m == n)."""
        return self.m == self.n

    def adjoint(self) -> BosonicMonomial:
        """Hermitian conjugate: ((a†)^m a^n)† = (a†)^n a^m."""
        return BosonicMonomial(self.n, self.m)

    def to_word(self) -> OperatorWord:
        """Expand (a†)^m a^n into an explicit normal-ordered OperatorWord."""
        return OperatorWord(
            (ElementaryOp.CREATION,) * self.m + (ElementaryOp.ANNIHILATION,) * self.n
        )

    def __str__(self) -> str:
        if self.m == 0 and self.n == 0:
            return "1"
        parts: list[str] = []
        if self.m == 1:
            parts.append("a†")
        elif self.m > 1:
            parts.append(f"a†^{self.m}")
        if self.n == 1:
            parts.append("a")
        elif self.n > 1:
            parts.append(f"a^{self.n}")
        return " ".join(parts)
