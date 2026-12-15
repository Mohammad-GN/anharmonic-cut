"""Abstract truncation scheme interface, NoTruncation, and CompositeTruncation.

Defines two algebraic filtering points during flow-equation generation:
- ``keep_pair`` / ``keep_triple``: a-priori interaction filters on commutator inputs.
- ``keep_term``: a-posteriori monomial filter on generated operator terms.

Convention: ``True`` means KEEP and ``False`` means DISCARD.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from anharmonic_cut.algebra import BosonicMonomial


class TruncationScheme(ABC):
    """Abstract base class for CUT operator and commutator truncation rules."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for this truncation scheme."""

    @property
    @abstractmethod
    def is_perturbative_expansion(self) -> bool:
        """True if the flow-equation builder should run order-by-order in O_min (pCUT/deepCUT);
        False for non-perturbative fixed-point expansion (sCUT).
        """

    @property
    @abstractmethod
    def is_finite_closing(self) -> bool:
        """True iff this truncation scheme bounds the generated bosonic operator basis
        to a finite set so that basis discovery terminates on the quartic oscillator.

        Schemes such as ``NoTruncation`` or standalone ``BandWidthTruncation`` do not
        bound the total operator degree m + n and therefore must be composed with a
        finite-closing scheme (e.g., ``DegreeTruncation``, ``PerturbativeOrderTruncation``,
        or bounded ``ParticleNumberTruncation``) for full flow-equation construction.
        """

    @property
    def max_order(self) -> int | None:
        """Maximum perturbative order for expansion schemes, or None if not order-bounded."""
        return None

    @abstractmethod
    def keep_term(self, monomial: BosonicMonomial, min_order: int) -> bool:
        """Return True iff a monomial at ``min_order`` should be retained."""

    @abstractmethod
    def keep_pair(
        self,
        order_i: int,
        order_j: int,
        monomial_i: BosonicMonomial,
        monomial_j: BosonicMonomial,
    ) -> bool:
        """Return True iff the bilinear commutator pair (i, j) should be retained."""

    def keep_triple(
        self,
        order_a: int,
        order_b: int,
        order_c: int,
        monomial_a: BosonicMonomial,
        monomial_b: BosonicMonomial,
        monomial_c: BosonicMonomial,
    ) -> bool:
        """Return True iff the cubic Wegner triple [[A_a, A_b], A_c] should be retained.

        Defaults to ``True`` for non-perturbative schemes whose monomials are already
        filtered by ``keep_term``. Perturbative schemes override this to enforce
        ``order_a + order_b + order_c <= max_order``.
        """
        return True


class NoTruncation(TruncationScheme):
    """Identity truncation rule that keeps every monomial and commutator.

    Mathematically, the untruncated quartic bosonic commutator algebra is infinite-dimensional
    (commuting degree-4 terms generates degree 6, 8, 10, ... ad infinitum). Therefore
    ``NoTruncation`` has ``is_finite_closing = False``: it acts as a neutral element inside
    ``CompositeTruncation`` or for single-step exact commutator checks, and is rejected as a
    standalone full flow-equation expansion on unbounded quartic Hamiltonians.
    """

    @property
    def name(self) -> str:
        return "NoTruncation"

    @property
    def is_perturbative_expansion(self) -> bool:
        return False

    @property
    def is_finite_closing(self) -> bool:
        return False

    def keep_term(self, monomial: BosonicMonomial, min_order: int) -> bool:
        return True

    def keep_pair(
        self,
        order_i: int,
        order_j: int,
        monomial_i: BosonicMonomial,
        monomial_j: BosonicMonomial,
    ) -> bool:
        return True


class CompositeTruncation(TruncationScheme):
    """Logical-AND composition of multiple independent TruncationSchemes.

    A monomial, pair, or triple is kept iff EVERY constituent scheme keeps it.
    - ``is_perturbative_expansion`` is True iff at least one constituent is perturbative;
      ``max_order`` is the minimum ``max_order`` among perturbative constituents.
    - ``is_finite_closing`` is True iff at least one constituent guarantees finite closure.
    """

    def __init__(self, schemes: Sequence[TruncationScheme]) -> None:
        flat: list[TruncationScheme] = []
        for s in schemes:
            if not isinstance(s, TruncationScheme):
                raise TypeError(
                    f"CompositeTruncation requires TruncationScheme instances, got {type(s).__name__}."
                )
            if isinstance(s, CompositeTruncation):
                flat.extend(s.schemes)
            else:
                flat.append(s)
        if not flat:
            raise ValueError("CompositeTruncation requires at least one TruncationScheme.")
        self._schemes: tuple[TruncationScheme, ...] = tuple(flat)

    @property
    def schemes(self) -> tuple[TruncationScheme, ...]:
        return self._schemes

    @property
    def name(self) -> str:
        inner = ", ".join(s.name for s in self._schemes)
        return f"Composite({inner})"

    @property
    def is_perturbative_expansion(self) -> bool:
        return any(s.is_perturbative_expansion for s in self._schemes)

    @property
    def is_finite_closing(self) -> bool:
        return any(s.is_finite_closing for s in self._schemes)

    @property
    def max_order(self) -> int | None:
        orders = [s.max_order for s in self._schemes if s.max_order is not None]
        return min(orders) if orders else None

    def keep_term(self, monomial: BosonicMonomial, min_order: int) -> bool:
        return all(s.keep_term(monomial, min_order) for s in self._schemes)

    def keep_pair(
        self,
        order_i: int,
        order_j: int,
        monomial_i: BosonicMonomial,
        monomial_j: BosonicMonomial,
    ) -> bool:
        return all(
            s.keep_pair(order_i, order_j, monomial_i, monomial_j) for s in self._schemes
        )

    def keep_triple(
        self,
        order_a: int,
        order_b: int,
        order_c: int,
        monomial_a: BosonicMonomial,
        monomial_b: BosonicMonomial,
        monomial_c: BosonicMonomial,
    ) -> bool:
        return all(
            s.keep_triple(order_a, order_b, order_c, monomial_a, monomial_b, monomial_c)
            for s in self._schemes
        )
