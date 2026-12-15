"""Particle-number / excitation-block and band-width truncation schemes."""

from __future__ import annotations

from typing import Iterable

from anharmonic_cut.algebra import BosonicMonomial
from anharmonic_cut.truncations.base import TruncationScheme


def _validate_optional_nonneg_int(value: int | None, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer, got {value!r}.")
    return value


class ParticleNumberTruncation(TruncationScheme):
    """Particle-number / excitation-block truncation on creation/annihilation counts (m, n).

    Parameters (at least one must be provided; all specified constraints combine via AND):
    - ``max_n``: symmetric bound requiring ``max(m, n) <= max_n``.
    - ``max_cre``: upper bound requiring ``m <= max_cre``.
    - ``max_ann``: upper bound requiring ``n <= max_ann``.
    - ``allowed_blocks``: explicit collection of allowed ``(m, n)`` pairs. When
      ``symmetrize_blocks=True`` (default), both ``(m, n)`` and ``(n, m)`` are included
      so the block filter is adjoint-symmetric.
    """

    def __init__(
        self,
        *,
        max_n: int | None = None,
        max_cre: int | None = None,
        max_ann: int | None = None,
        allowed_blocks: Iterable[tuple[int, int]] | None = None,
        symmetrize_blocks: bool = True,
    ) -> None:
        self._max_n = _validate_optional_nonneg_int(max_n, "max_n")
        self._max_cre = _validate_optional_nonneg_int(max_cre, "max_cre")
        self._max_ann = _validate_optional_nonneg_int(max_ann, "max_ann")
        if not isinstance(symmetrize_blocks, bool):
            raise TypeError("symmetrize_blocks must be a bool.")

        parsed_blocks: frozenset[tuple[int, int]] | None = None
        if allowed_blocks is not None:
            block_set: set[tuple[int, int]] = set()
            for item in allowed_blocks:
                if not isinstance(item, tuple) or len(item) != 2:
                    raise ValueError(f"Each allowed block must be a (m, n) tuple, got {item!r}.")
                bm = _validate_optional_nonneg_int(item[0], "block m")
                bn = _validate_optional_nonneg_int(item[1], "block n")
                assert bm is not None and bn is not None
                block_set.add((bm, bn))
                if symmetrize_blocks:
                    block_set.add((bn, bm))
            parsed_blocks = frozenset(block_set)
        self._allowed_blocks = parsed_blocks

        if (
            self._max_n is None
            and self._max_cre is None
            and self._max_ann is None
            and self._allowed_blocks is None
        ):
            raise ValueError(
                "ParticleNumberTruncation requires at least one of max_n, max_cre, max_ann, or allowed_blocks."
            )

    @property
    def max_n(self) -> int | None:
        return self._max_n

    @property
    def max_cre(self) -> int | None:
        return self._max_cre

    @property
    def max_ann(self) -> int | None:
        return self._max_ann

    @property
    def allowed_blocks(self) -> frozenset[tuple[int, int]] | None:
        return self._allowed_blocks

    @property
    def name(self) -> str:
        parts: list[str] = []
        if self._max_n is not None:
            parts.append(f"max_n={self._max_n}")
        if self._max_cre is not None:
            parts.append(f"max_cre={self._max_cre}")
        if self._max_ann is not None:
            parts.append(f"max_ann={self._max_ann}")
        if self._allowed_blocks is not None:
            parts.append(f"blocks={len(self._allowed_blocks)}")
        return f"ParticleNumber({', '.join(parts)})"

    @property
    def is_perturbative_expansion(self) -> bool:
        return False

    @property
    def is_finite_closing(self) -> bool:
        return (
            self._allowed_blocks is not None
            or self._max_n is not None
            or (self._max_cre is not None and self._max_ann is not None)
        )

    def keep_term(self, monomial: BosonicMonomial, min_order: int) -> bool:
        m, n = monomial.m, monomial.n
        if self._max_n is not None and max(m, n) > self._max_n:
            return False
        if self._max_cre is not None and m > self._max_cre:
            return False
        if self._max_ann is not None and n > self._max_ann:
            return False
        if self._allowed_blocks is not None and (m, n) not in self._allowed_blocks:
            return False
        return True

    def keep_pair(
        self,
        order_i: int,
        order_j: int,
        monomial_i: BosonicMonomial,
        monomial_j: BosonicMonomial,
    ) -> bool:
        return True


class BandWidthTruncation(TruncationScheme):
    """Band-width truncation retaining monomials with |m - n| <= max_band.

    Mathematical status:
    - Lossless / exact under ``MKUGenerator`` whenever ``max_band >= 4`` on the quartic oscillator
      (by Mielke's band-preservation theorem).
    - Genuine approximation under ``ReducedGenerator`` (e.g. qp = 0) and ``WegnerGenerator``,
      which generate out-of-band terms (|m - n| >= 6) from the quartic Hamiltonian.
    - Does NOT bound the total degree m + n on its own (``is_finite_closing = False``), so it
      must be composed with a finite-closing scheme (e.g. ``DegreeTruncation``,
      ``PerturbativeOrderTruncation``, or bounded ``ParticleNumberTruncation``) via
      ``CompositeTruncation``.
    """

    def __init__(self, max_band: int) -> None:
        if isinstance(max_band, bool) or not isinstance(max_band, int) or max_band < 0:
            raise ValueError(f"max_band must be a non-negative integer, got {max_band!r}.")
        self._max_band = max_band

    @property
    def max_band(self) -> int:
        return self._max_band

    @property
    def name(self) -> str:
        return f"BandWidth(max_band={self._max_band})"

    @property
    def is_perturbative_expansion(self) -> bool:
        return False

    @property
    def is_finite_closing(self) -> bool:
        return False

    def keep_term(self, monomial: BosonicMonomial, min_order: int) -> bool:
        return monomial.band <= self._max_band

    def keep_pair(
        self,
        order_i: int,
        order_j: int,
        monomial_i: BosonicMonomial,
        monomial_j: BosonicMonomial,
    ) -> bool:
        return True
