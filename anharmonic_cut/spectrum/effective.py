"""Effective Hamiltonian representation and CUT Fock-state energy extraction.

For a normal-ordered bosonic effective Hamiltonian

    H_eff = sum_{k >= 0} h_{k,k} (a†)^k a^k + H_offdiag,

the diagonal expectation value in Fock state |n> is

    <n| H_eff |n> = sum_{k = 0}^{n} h_{k,k} * n! / (n - k)!.

When the off-diagonal terms coupling |n> to other Fock states have decayed below the
required residual off-diagonality tolerance, <n| H_eff |n> is the extracted CUT energy
eigenvalue E_n.

Important generator-specific decoupling rules:
- ``MKUGenerator`` and ``WegnerGenerator`` target all off-diagonal operators (m != n),
  so the full diagonalized basis yields energies for any Fock level n >= 0 (within the
  selected CUT truncation approximation).
- ``ReducedGenerator(qp)`` targets ONLY off-diagonal operators with min(m, n) <= qp.
  Consequently, ONLY Fock states |0>, |1>, ..., |qp> are decoupled from the rest of
  Fock space; higher levels n > qp remain coupled and are rejected by
  ``CUTSpectrumCalculator``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from anharmonic_cut.flow.system import BaseFlowEquationSystem
from anharmonic_cut.integrator.base import FlowResult, FlowStatus
from anharmonic_cut.rod.calculator import RODCalculator, RODConvention, RODSnapshot

_REDUCED_GEN_PATTERN = re.compile(r"^Reduced\(qp=(\d+)\)$")


def infer_decoupled_max_level(system: BaseFlowEquationSystem) -> int | None:
    """Infer the maximum decoupled Fock level from a CUT flow system.

    Returns
    -------
    int | None
        ``None`` when all Fock states are targeted (MKU, Wegner), or integer ``qp``
        when ``system`` uses ``Reduced(qp=...)`` (decoupling only |0>, ..., |qp>).
    """
    match = _REDUCED_GEN_PATTERN.match(system.generator_name)
    if match is None:
        return None
    qp = int(match.group(1))
    # Verify consistency against the basis metadata (in_generator flags)
    for op in system.basis:
        if op.monomial.is_diagonal:
            continue
        expected_active = min(op.monomial.m, op.monomial.n) <= qp
        if op.in_generator != expected_active:
            raise ValueError(
                f"Inconsistent Reduced(qp={qp}) generator metadata on basis operator "
                f"index={op.index} ({op.monomial}): expected in_generator={expected_active}, "
                f"got {op.in_generator}."
            )
    return qp


def compute_all_offdiag_norms(
    system: BaseFlowEquationSystem, coefficients: np.ndarray
) -> tuple[float, float]:
    """Compute (weighted, rep) Euclidean norms over ALL off-diagonal (m != n) operators.

    For MKU and Wegner these equal the active generator ROD norms; for Reduced(qp)
    they additionally include the intentionally un-decoupled higher-sector terms
    with min(m, n) > qp.
    """
    sum_w = 0.0
    sum_r = 0.0
    for op in system.basis:
        if op.monomial.is_diagonal:
            continue
        val = float(coefficients[op.index])
        sq = val * val
        sum_r += sq
        sum_w += float(op.orbit_weight) * sq
    return math.sqrt(sum_w), math.sqrt(sum_r)


class EffectiveHamiltonian:
    """Effective normal-ordered bosonic Hamiltonian H_eff(l) decoupled from any integrator.

    Diagonal operators (a†)^k a^k are identified strictly via each ``BasisOperator``'s
    explicit ``index`` and ``monomial.is_diagonal`` property — never by assuming a fixed
    position or ordering of basis elements.
    """

    def __init__(
        self,
        system: BaseFlowEquationSystem,
        coefficients: Sequence[float] | np.ndarray,
        *,
        ell: float | None = None,
        flow_status: FlowStatus | None = None,
        rod_snapshot: RODSnapshot | None = None,
        decoupled_max_level: int | None = None,
        infer_decoupling: bool = True,
    ) -> None:
        arr = np.asarray(coefficients, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != system.num_operators:
            raise ValueError(
                f"Expected 1D coefficient vector of length {system.num_operators}, "
                f"got shape {arr.shape}."
            )

        self._system = system
        self._coefficients = arr.copy()
        self._ell = None if ell is None else float(ell)
        self._flow_status = flow_status

        # Map diagonal operator order k -> (basis_index, coefficient) strictly via op.index
        diag_index_by_k: dict[int, int] = {}
        diag_coeff_by_k: dict[int, float] = {}
        for op in system.basis:
            if not op.monomial.is_diagonal:
                continue
            k = op.monomial.m
            if k in diag_index_by_k:
                raise ValueError(
                    f"Duplicate diagonal operator (a†)^{k} a^{k} in basis "
                    f"(indices {diag_index_by_k[k]} and {op.index})."
                )
            diag_index_by_k[k] = op.index
            diag_coeff_by_k[k] = float(self._coefficients[op.index])

        self._diagonal_indices_by_k: Mapping[int, int] = MappingProxyType(
            dict(sorted(diag_index_by_k.items()))
        )
        self._diagonal_coeffs_by_k: Mapping[int, float] = MappingProxyType(
            dict(sorted(diag_coeff_by_k.items()))
        )

        # Residual off-diagonality diagnostics
        if rod_snapshot is None:
            rod_snapshot = RODCalculator(system).compute(self._coefficients)
        self._rod = rod_snapshot
        all_w, all_r = compute_all_offdiag_norms(system, self._coefficients)
        self._residual_all_offdiag_weighted = all_w
        self._residual_all_offdiag_rep = all_r

        if decoupled_max_level is not None:
            if isinstance(decoupled_max_level, bool) or decoupled_max_level < 0:
                raise ValueError(
                    f"decoupled_max_level must be a non-negative integer or None, "
                    f"got {decoupled_max_level!r}."
                )
            self._decoupled_max_level: int | None = decoupled_max_level
        elif infer_decoupling:
            self._decoupled_max_level = infer_decoupled_max_level(system)
        else:
            self._decoupled_max_level = None

    @classmethod
    def from_flow_result(
        cls,
        system: BaseFlowEquationSystem,
        result: FlowResult,
        *,
        decoupled_max_level: int | None = None,
    ) -> EffectiveHamiltonian:
        """Construct an ``EffectiveHamiltonian`` from a completed ``FlowResult``."""
        return cls(
            system=system,
            coefficients=result.final_coefficients,
            ell=result.final_ell,
            flow_status=result.status,
            rod_snapshot=result.final_rod,
            decoupled_max_level=decoupled_max_level,
        )

    @property
    def system(self) -> BaseFlowEquationSystem:
        return self._system

    @property
    def coefficients(self) -> np.ndarray:
        """Return a copy of the full effective Hamiltonian coefficient vector."""
        return self._coefficients.copy()

    @property
    def ell(self) -> float | None:
        return self._ell

    @property
    def flow_status(self) -> FlowStatus | None:
        return self._flow_status

    @property
    def generator_name(self) -> str:
        return self._system.generator_name

    @property
    def truncation_name(self) -> str:
        return self._system.truncation_name

    @property
    def symmetry_name(self) -> str:
        return self._system.symmetry_name

    @property
    def diagonal_indices(self) -> Mapping[int, int]:
        """Mapping k -> basis index for each diagonal operator (a†)^k a^k."""
        return self._diagonal_indices_by_k

    @property
    def diagonal_coefficients(self) -> Mapping[int, float]:
        """Mapping k -> h_{k,k} for each diagonal operator (a†)^k a^k in the basis."""
        return self._diagonal_coeffs_by_k

    @property
    def max_diagonal_k(self) -> int:
        """Highest diagonal order k present in the effective Hamiltonian basis."""
        return max(self._diagonal_coeffs_by_k.keys(), default=0)

    @property
    def rod(self) -> RODSnapshot:
        """Residual off-diagonality snapshot of the active generator terms."""
        return self._rod

    @property
    def residual_all_offdiag_weighted(self) -> float:
        """Orbit-weighted Euclidean norm over ALL off-diagonal (m != n) terms."""
        return self._residual_all_offdiag_weighted

    @property
    def residual_all_offdiag_rep(self) -> float:
        """Representative Euclidean norm over ALL off-diagonal (m != n) terms."""
        return self._residual_all_offdiag_rep

    @property
    def decoupled_max_level(self) -> int | None:
        """Maximum Fock level decoupled by the generator, or None if all levels are targeted."""
        return self._decoupled_max_level

    @property
    def is_finite(self) -> bool:
        """True iff all Hamiltonian coefficients are finite floating-point numbers."""
        return bool(np.all(np.isfinite(self._coefficients)))

    def is_level_decoupled(self, n: int) -> bool:
        """Return True iff Fock state |n> is targeted for decoupling by this generator."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"Fock level n must be a non-negative integer, got {n!r}.")
        if self._decoupled_max_level is None:
            return True
        return n <= self._decoupled_max_level

    def diagonal_energy(self, n: int) -> float:
        """Evaluate the diagonal expectation value <n| H_eff |n> = sum_{k <= n} h_{k,k} n!/(n-k)!.

        Note: this evaluates the diagonal part directly without enforcing flow convergence
        or decoupling checks. Use ``CUTSpectrumCalculator`` to obtain validated CUT
        eigenvalues.
        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"Fock level n must be a non-negative integer, got {n!r}.")
        total = 0.0
        for k, h_kk in self._diagonal_coeffs_by_k.items():
            if k <= n:
                total += h_kk * float(math.perm(n, k))
        return total

    def diagonal_energies(self, levels: Sequence[int]) -> tuple[float, ...]:
        """Evaluate diagonal expectation values <n| H_eff |n> for all requested levels."""
        return tuple(self.diagonal_energy(n) for n in levels)

    def to_fock_matrix(self, dim: int) -> np.ndarray:
        """Project the full effective Hamiltonian (diagonal + off-diagonal) onto Fock states |0>..|dim-1>.

        Correctly handles both ``HermitianSymmetry`` (where an off-diagonal representative
        with ``orbit_weight == 2`` denotes (a†)^m a^n + (a†)^n a^m) and ``IdentitySymmetry``
        (where ``orbit_weight == 1`` denotes a single monomial (a†)^m a^n).
        """
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"Fock matrix dimension must be an integer >= 1, got {dim!r}.")

        mat = np.zeros((dim, dim), dtype=np.float64)
        for op in self._system.basis:
            coeff = float(self._coefficients[op.index])
            if coeff == 0.0:
                continue
            m, n = op.monomial.m, op.monomial.n
            # Add (a†)^m a^n: maps |j> -> |i = j - n + m> for j >= n and 0 <= i < dim
            j_min = max(n, n - m)
            j_max = min(dim, dim + n - m)
            for j in range(j_min, j_max):
                i = j - n + m
                elem = coeff * math.sqrt(float(math.perm(j, n) * math.perm(i, m)))
                mat[i, j] += elem
                if not op.monomial.is_diagonal and op.orbit_weight == 2:
                    mat[j, i] += elem
        return mat


@dataclass(frozen=True)
class CUTSpectrumResult:
    """Validated result of extracting CUT energy levels from an ``EffectiveHamiltonian``."""

    valid: bool
    levels: tuple[int, ...]
    energies: tuple[float, ...] | None
    flow_status: FlowStatus | None
    final_ell: float | None
    residual_rod_selected: float
    residual_rod_weighted: float
    residual_rod_rep: float
    residual_all_offdiag_weighted: float
    rod_convention: RODConvention
    residual_rod_tol: float
    decoupled_max_level: int | None
    generator_name: str
    truncation_name: str
    symmetry_name: str
    diagonal_coefficients: Mapping[int, float]
    rejection_reason: str | None = None

    def energy_map(self) -> dict[int, float]:
        """Return mapping n -> E_n if valid; raise RuntimeError otherwise."""
        if not self.valid or self.energies is None:
            raise RuntimeError(
                f"Cannot access CUT energies from invalid spectrum result: {self.rejection_reason}"
            )
        return dict(zip(self.levels, self.energies))


class CUTSpectrumCalculator:
    """Extracts and validates Fock-state energy levels from an ``EffectiveHamiltonian``.

    Validation gates (all must pass for ``valid=True``):
    1. All effective Hamiltonian coefficients are finite.
    2. If ``effective_h.flow_status`` is set, it must be ``FlowStatus.CONVERGED``.
    3. The residual off-diagonality of the active generator terms (evaluated in
       ``rod_convention``, defaulting to ``RODConvention.WEIGHTED``) must satisfy
       ``residual_rod <= residual_rod_tol``.
    4. Every requested Fock level ``n`` must be decoupled by the generator (for
       ``Reduced(qp)``, ``n <= qp`` is strictly enforced; requesting ``n > qp`` raises
       ``ValueError``).
    """

    def __init__(
        self,
        *,
        residual_rod_tol: float = 1e-6,
        rod_convention: RODConvention = RODConvention.WEIGHTED,
        default_num_levels: int = 4,
    ) -> None:
        if not math.isfinite(residual_rod_tol) or residual_rod_tol < 0.0:
            raise ValueError(
                f"residual_rod_tol must be finite and >= 0, got {residual_rod_tol!r}."
            )
        if not isinstance(rod_convention, RODConvention):
            raise TypeError(
                f"rod_convention must be a RODConvention, got {type(rod_convention).__name__}."
            )
        if isinstance(default_num_levels, bool) or default_num_levels < 1:
            raise ValueError(
                f"default_num_levels must be an integer >= 1, got {default_num_levels!r}."
            )
        self._residual_rod_tol = float(residual_rod_tol)
        self._rod_convention = rod_convention
        self._default_num_levels = default_num_levels

    @property
    def residual_rod_tol(self) -> float:
        return self._residual_rod_tol

    @property
    def rod_convention(self) -> RODConvention:
        return self._rod_convention

    def _resolve_levels(
        self,
        effective_h: EffectiveHamiltonian,
        levels: Sequence[int] | None,
    ) -> tuple[int, ...]:
        if levels is None:
            if effective_h.decoupled_max_level is not None:
                return tuple(range(effective_h.decoupled_max_level + 1))
            return tuple(range(self._default_num_levels))

        resolved: list[int] = []
        seen: set[int] = set()
        for n in levels:
            if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                raise ValueError(f"Fock level must be a non-negative integer, got {n!r}.")
            if n in seen:
                raise ValueError(f"Duplicate Fock level requested: {n}.")
            if not effective_h.is_level_decoupled(n):
                raise ValueError(
                    f"Fock level n={n} is NOT decoupled by {effective_h.generator_name} "
                    f"(only levels 0..{effective_h.decoupled_max_level} are decoupled)."
                )
            seen.add(n)
            resolved.append(n)
        if not resolved:
            raise ValueError("At least one Fock level must be requested.")
        return tuple(resolved)

    def extract(
        self,
        effective_h: EffectiveHamiltonian,
        levels: Sequence[int] | None = None,
        *,
        strict: bool = False,
    ) -> CUTSpectrumResult:
        """Validate ``effective_h`` and extract CUT energies for the requested levels.

        Parameters
        ----------
        effective_h:
            Effective Hamiltonian (from a numerical flow or analytical construction).
        levels:
            Fock levels to extract. If ``None``: defaults to ``0..qp`` for
            ``Reduced(qp)`` and ``0..(default_num_levels - 1)`` for MKU/Wegner.
        strict:
            If True, raise ``RuntimeError`` when validation fails instead of returning
            ``CUTSpectrumResult(valid=False, energies=None, ...)``.
        """
        resolved_levels = self._resolve_levels(effective_h, levels)

        rod = effective_h.rod
        residual_selected = rod.selected_value(self._rod_convention)

        rejection_reasons: list[str] = []
        if not effective_h.is_finite:
            rejection_reasons.append("Effective Hamiltonian contains non-finite coefficients.")
        if (
            effective_h.flow_status is not None
            and effective_h.flow_status is not FlowStatus.CONVERGED
        ):
            rejection_reasons.append(
                f"Flow did not converge (status={effective_h.flow_status.value}, "
                f"final_ell={effective_h.ell})."
            )
        if not math.isfinite(residual_selected) or residual_selected > self._residual_rod_tol:
            rejection_reasons.append(
                f"Residual {self._rod_convention.value}={residual_selected:.3e} exceeds "
                f"tolerance {self._residual_rod_tol:.3e}."
            )

        if rejection_reasons:
            reason = " ".join(rejection_reasons)
            if strict:
                raise RuntimeError(f"CUT spectrum extraction rejected: {reason}")
            return CUTSpectrumResult(
                valid=False,
                levels=resolved_levels,
                energies=None,
                flow_status=effective_h.flow_status,
                final_ell=effective_h.ell,
                residual_rod_selected=residual_selected,
                residual_rod_weighted=rod.rod_weighted,
                residual_rod_rep=rod.rod_rep,
                residual_all_offdiag_weighted=effective_h.residual_all_offdiag_weighted,
                rod_convention=self._rod_convention,
                residual_rod_tol=self._residual_rod_tol,
                decoupled_max_level=effective_h.decoupled_max_level,
                generator_name=effective_h.generator_name,
                truncation_name=effective_h.truncation_name,
                symmetry_name=effective_h.symmetry_name,
                diagonal_coefficients=effective_h.diagonal_coefficients,
                rejection_reason=reason,
            )

        energies = effective_h.diagonal_energies(resolved_levels)
        return CUTSpectrumResult(
            valid=True,
            levels=resolved_levels,
            energies=energies,
            flow_status=effective_h.flow_status,
            final_ell=effective_h.ell,
            residual_rod_selected=residual_selected,
            residual_rod_weighted=rod.rod_weighted,
            residual_rod_rep=rod.rod_rep,
            residual_all_offdiag_weighted=effective_h.residual_all_offdiag_weighted,
            rod_convention=self._rod_convention,
            residual_rod_tol=self._residual_rod_tol,
            decoupled_max_level=effective_h.decoupled_max_level,
            generator_name=effective_h.generator_name,
            truncation_name=effective_h.truncation_name,
            symmetry_name=effective_h.symmetry_name,
            diagonal_coefficients=effective_h.diagonal_coefficients,
            rejection_reason=None,
        )

    def extract_from_flow_result(
        self,
        system: BaseFlowEquationSystem,
        result: FlowResult,
        levels: Sequence[int] | None = None,
        *,
        strict: bool = False,
        decoupled_max_level: int | None = None,
    ) -> CUTSpectrumResult:
        """Convenience wrapper combining ``EffectiveHamiltonian.from_flow_result`` and ``extract``."""
        effective_h = EffectiveHamiltonian.from_flow_result(
            system, result, decoupled_max_level=decoupled_max_level
        )
        return self.extract(effective_h, levels=levels, strict=strict)
