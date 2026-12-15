"""Reduced (quasiparticle-sector) CUT generator."""

from __future__ import annotations

from anharmonic_cut.algebra import BosonicMonomial
from anharmonic_cut.generators.base import LinearSignGenerator


class ReducedGenerator(LinearSignGenerator):
    """Reduced generator decoupling Fock sectors |0>, |1>, ..., |qp> from higher sectors.

    Derivation in the single-mode normal-ordered bosonic basis:
    A normal-ordered monomial (a†)^m a^n acting on a Fock state |s> vanishes for
    all s < n and maps |s> -> |s + m - n> for s >= n. Therefore:
    - For m > n, it couples a state in P_qp = span{|0>, ..., |qp>} to a higher state
      iff n <= qp.
    - For m < n, its Hermitian conjugate couples a higher state down into P_qp
      iff m <= qp.

    Combining both cases gives the exact normal-ordered reduced generator rule:
        sign(m, n) = +1   if m > n and n <= qp,
                     -1   if m < n and m <= qp,
                      0   otherwise (m == n or min(m, n) > qp).

    Properties:
    - Strictly anti-Hermitian (sign(n, m) == -sign(m, n)) for any Hermitian H.
    - Decouples every Fock state |0>, ..., |qp> cleanly from all other states when
      its active generator coefficients vanish.
    - Unlike MKUGenerator, does NOT preserve the initial band width |m - n| <= M
      in general (e.g., for qp = 0, [a†^4 - a^4, a†^3 a + a† a^3] produces band-6
      terms a†^6 + a^6 because a†^3 a + a† a^3 is excluded from eta).
    """

    def __init__(self, qp: int = 0) -> None:
        if isinstance(qp, bool) or not isinstance(qp, int) or qp < 0:
            raise ValueError(f"ReducedGenerator cutoff qp must be a non-negative integer, got {qp!r}.")
        self._qp = qp

    @property
    def qp(self) -> int:
        return self._qp

    @property
    def name(self) -> str:
        return f"Reduced(qp={self._qp})"

    def sign(self, monomial: BosonicMonomial, order: int | None = None) -> int:
        m, n = monomial.m, monomial.n
        if m == n:
            return 0
        if min(m, n) > self._qp:
            return 0
        return 1 if m > n else -1
