"""DeepCUT order-based truncation scheme (O_min(i) + O_min(j) <= max_order)."""

from __future__ import annotations

from anharmonic_cut.algebra import BosonicMonomial
from anharmonic_cut.truncations.base import TruncationScheme


class DeepCUTOrderTruncation(TruncationScheme):
    """DeepCUT order-by-order truncation using minimal coupling orders O_min.

    Retains:
    - Canonical operators with minimal coupling order O_min(A_k) <= max_order.
    - Bilinear pairs [eta[A_i], A_j] with O_min(A_i) + O_min(A_j) <= max_order.
    - Cubic Wegner triples [[A_a, A_b], A_c] with O_min(A_a) + O_min(A_b) + O_min(A_c) <= max_order.

    Important mathematical distinction:
    This scheme defines the full-basis order-M DeepCUT truncation (distinct from pCUT,
    because the resulting truncated nonlinear ODEs are integrated numerically at finite
    coupling g, and distinct from a maximum operator degree cutoff m + n <= d_max).
    """

    def __init__(self, max_order: int = 4) -> None:
        if isinstance(max_order, bool) or not isinstance(max_order, int) or max_order < 0:
            raise ValueError(f"max_order must be a non-negative integer, got {max_order!r}.")
        self._max_order = max_order

    @property
    def name(self) -> str:
        return f"DeepCUTOrder(order={self._max_order})"

    @property
    def is_perturbative_expansion(self) -> bool:
        return True

    @property
    def is_finite_closing(self) -> bool:
        return True

    @property
    def max_order(self) -> int:
        return self._max_order

    def keep_term(self, monomial: BosonicMonomial, min_order: int) -> bool:
        return min_order <= self._max_order

    def keep_pair(
        self,
        order_i: int,
        order_j: int,
        monomial_i: BosonicMonomial,
        monomial_j: BosonicMonomial,
    ) -> bool:
        return (order_i + order_j) <= self._max_order

    def keep_triple(
        self,
        order_a: int,
        order_b: int,
        order_c: int,
        monomial_a: BosonicMonomial,
        monomial_b: BosonicMonomial,
        monomial_c: BosonicMonomial,
    ) -> bool:
        return (order_a + order_b + order_c) <= self._max_order


# Backward-compatible alias for existing imports and tests
PerturbativeOrderTruncation = DeepCUTOrderTruncation
