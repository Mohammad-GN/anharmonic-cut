"""Self-similar operator-degree truncation (sCUT): retain monomials with m + n <= max_degree."""

from __future__ import annotations

from anharmonic_cut.algebra import BosonicMonomial
from anharmonic_cut.truncations.base import TruncationScheme


class DegreeTruncation(TruncationScheme):
    """Self-similar operator-degree truncation (sCUT).

    Retains all normal-ordered bosonic monomials (a†)^m a^n with total degree
    m + n <= max_degree, and evaluates ALL commutators among retained operators,
    discarding only output monomials whose degree exceeds ``max_degree``.

    Properties:
    - At ``max_degree = 4`` with ``MKUGenerator``, closes on the 6 bare Hamiltonian
      operators with 20 combined bilinear ODE terms.
    - At ``max_degree = 10`` with ``MKUGenerator``, this spans the same 15 operators as
      ``PerturbativeOrderTruncation(4)`` but retains 214 combined bilinear terms
      (+103 higher-order terms excluded by perturbative pair-order truncation).
    """

    def __init__(self, max_degree: int) -> None:
        if isinstance(max_degree, bool) or not isinstance(max_degree, int) or max_degree < 0:
            raise ValueError(f"max_degree must be a non-negative integer, got {max_degree!r}.")
        self._max_degree = max_degree

    @property
    def max_degree(self) -> int:
        return self._max_degree

    @property
    def name(self) -> str:
        return f"Degree(max_degree={self._max_degree})"

    @property
    def is_perturbative_expansion(self) -> bool:
        return False

    @property
    def is_finite_closing(self) -> bool:
        return True

    def keep_term(self, monomial: BosonicMonomial, min_order: int) -> bool:
        return monomial.degree <= self._max_degree

    def keep_pair(
        self,
        order_i: int,
        order_j: int,
        monomial_i: BosonicMonomial,
        monomial_j: BosonicMonomial,
    ) -> bool:
        return True
