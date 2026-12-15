"""Mielke-Knetter-Uhrig (MKU) particle-conserving CUT generator."""

from __future__ import annotations

from anharmonic_cut.algebra import BosonicMonomial
from anharmonic_cut.generators.base import LinearSignGenerator


class MKUGenerator(LinearSignGenerator):
    """Mielke-Knetter-Uhrig (MKU) particle-number-conserving generator.

    Defined on normal-ordered bosonic monomials (a†)^m a^n by:
        eta_pc = sum_{m, n} sgn(m - n) H_{m:n},
    where
        sgn(m - n) = +1  if m > n,
                      0  if m == n,
                     -1  if m < n.

    Properties:
    - Strictly anti-Hermitian (eta† = -eta) for any Hermitian H, because
      sgn(n - m) = -sgn(m - n).
    - Preserves the band width |m - n| <= M of H(0) along the flow (Mielke's theorem).
    - Decouples all Fock-number sectors |n> from |m> (n != m).
    """

    @property
    def name(self) -> str:
        return "MKU"

    def sign(self, monomial: BosonicMonomial, order: int | None = None) -> int:
        diff = monomial.delta_n
        if diff > 0:
            return 1
        if diff < 0:
            return -1
        return 0
