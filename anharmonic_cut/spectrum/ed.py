"""Independent Fock-space Exact Diagonalization (ED) for the quartic anharmonic oscillator.

This module is completely independent of the CUT bosonic algebra, flow equations,
generators, and truncation schemes. It constructs the exact projected matrix
representation P_N H P_N of

    H = (1/2) p^2 + (1/2) omega^2 x^2 + g x^4

in the truncated bosonic Fock basis {|0>, |1>, ..., |N - 1>} directly from the exact
infinite-space ladder-operator matrix elements:

    <n| H_0 |n>     = omega * (n + 1/2),
    <n| x^4 |n>     = (3 / (4 * omega^2)) * (2 n^2 + 2 n + 1),
    <n+2| x^4 |n>   = (1 / (2 * omega^2)) * (2 n + 3) * sqrt((n + 1)(n + 2)),
    <n+4| x^4 |n>   = (1 / (4 * omega^2)) * sqrt((n + 1)(n + 2)(n + 3)(n + 4)),

with exact symmetry <m| x^4 |n> = <n| x^4 |m>.

Because these matrix elements are evaluated in the full infinite Fock space BEFORE
projecting onto span{|0>, ..., |N - 1>}, they contain NO boundary-clipping error on
rows N - 2 and N - 1 (unlike forming (P_N x P_N)^4, which omits intermediate transitions
through |N> and |N + 1>).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class EDResult:
    """Result of a single fixed-cutoff Exact Diagonalization calculation."""

    omega: float
    g: float
    n_fock: int
    levels: tuple[int, ...]
    energies: tuple[float, ...]

    def energy_map(self) -> dict[int, float]:
        return dict(zip(self.levels, self.energies))


@dataclass(frozen=True)
class EDConvergenceStep:
    """One cutoff step in an ED Fock-space basis convergence sequence."""

    n_fock: int
    energies: tuple[float, ...]
    per_level_diff: tuple[float, ...] | None
    max_diff: float | None


@dataclass(frozen=True)
class EDConvergenceResult:
    """Result of an ED cutoff-convergence study or adaptive cutoff convergence solve."""

    omega: float
    g: float
    levels: tuple[int, ...]
    converged: bool
    tol: float
    n_fock: int
    energies: tuple[float, ...]
    per_level_errors: tuple[float, ...]
    max_error: float
    tested_cutoffs: tuple[int, ...]
    history: tuple[EDConvergenceStep, ...]

    def energy_map(self) -> dict[int, float]:
        return dict(zip(self.levels, self.energies))

    def error_map(self) -> dict[int, float]:
        return dict(zip(self.levels, self.per_level_errors))

    def format_summary(self) -> str:
        status = "CONVERGED" if self.converged else "NOT CONVERGED"
        lines = [
            f"ED ({status}, omega={self.omega}, g={self.g}, N_fock={self.n_fock}, "
            f"tol={self.tol:.1e}, max_cutoff_err={self.max_error:.3e}):"
        ]
        for level, energy, err in zip(self.levels, self.energies, self.per_level_errors):
            lines.append(f"  n={level:>2}: E_{level} = {energy:.15f}  (cutoff_err = {err:.3e})")
        return "\n".join(lines)


class ExactDiagonalizationSolver:
    """Independent Fock-space Exact Diagonalization solver for H = p^2/2 + omega^2 x^2/2 + g x^4."""

    @staticmethod
    def _validate_params(omega: float, g: float) -> tuple[float, float]:
        w = float(omega)
        g_val = float(g)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"omega must be finite and strictly positive, got {omega!r}.")
        if not math.isfinite(g_val) or g_val < 0.0:
            raise ValueError(f"g must be finite and >= 0 for a bounded-below quartic oscillator, got {g!r}.")
        return w, g_val

    @staticmethod
    def _validate_n_fock(n_fock: int) -> int:
        if isinstance(n_fock, bool) or not isinstance(n_fock, int) or n_fock < 1:
            raise ValueError(f"n_fock must be a positive integer, got {n_fock!r}.")
        return n_fock

    @staticmethod
    def _resolve_levels(
        num_levels: int | None,
        levels: Sequence[int] | None,
        n_fock: int | None = None,
    ) -> tuple[int, ...]:
        if num_levels is not None and levels is not None:
            raise ValueError("Specify either num_levels or levels, not both.")
        if levels is not None:
            resolved: list[int] = []
            seen: set[int] = set()
            for n in levels:
                if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                    raise ValueError(f"Fock level must be a non-negative integer, got {n!r}.")
                if n in seen:
                    raise ValueError(f"Duplicate Fock level requested: {n}.")
                seen.add(n)
                resolved.append(n)
            if not resolved:
                raise ValueError("At least one Fock level must be requested.")
            out = tuple(resolved)
        else:
            count = 4 if num_levels is None else num_levels
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError(f"num_levels must be an integer >= 1, got {count!r}.")
            out = tuple(range(count))

        if n_fock is not None and max(out) >= n_fock:
            raise ValueError(
                f"Requested level {max(out)} requires n_fock >= {max(out) + 1}, got n_fock={n_fock}."
            )
        return out

    @classmethod
    def build_x4_matrix(cls, omega: float, n_fock: int) -> np.ndarray:
        """Construct exact projected matrix P_N x^4 P_N in the Fock basis {|0>, ..., |N-1>}.

        All matrix elements are evaluated in the full infinite Fock space before
        projection onto dimension ``n_fock``, eliminating truncation-boundary artifacts.
        """
        w = float(omega)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"omega must be finite and strictly positive, got {omega!r}.")
        n_dim = cls._validate_n_fock(n_fock)

        inv_w2 = 1.0 / (w * w)
        mat = np.zeros((n_dim, n_dim), dtype=np.float64)

        # Diagonal: <n| x^4 |n> = (3 / (4 omega^2)) * (2 n^2 + 2 n + 1)
        idx = np.arange(n_dim, dtype=np.float64)
        diag = (0.75 * inv_w2) * (2.0 * idx * idx + 2.0 * idx + 1.0)
        np.fill_diagonal(mat, diag)

        # Off-diagonal |m - n| = 2:
        # <n+2| x^4 |n> = (1 / (2 omega^2)) * (2 n + 3) * sqrt((n + 1)(n + 2))
        if n_dim > 2:
            n2 = np.arange(n_dim - 2, dtype=np.float64)
            off2 = (0.5 * inv_w2) * (2.0 * n2 + 3.0) * np.sqrt((n2 + 1.0) * (n2 + 2.0))
            rows2 = np.arange(n_dim - 2)
            mat[rows2 + 2, rows2] = off2
            mat[rows2, rows2 + 2] = off2

        # Off-diagonal |m - n| = 4:
        # <n+4| x^4 |n> = (1 / (4 omega^2)) * sqrt((n + 1)(n + 2)(n + 3)(n + 4))
        if n_dim > 4:
            n4 = np.arange(n_dim - 4, dtype=np.float64)
            off4 = (0.25 * inv_w2) * np.sqrt(
                (n4 + 1.0) * (n4 + 2.0) * (n4 + 3.0) * (n4 + 4.0)
            )
            rows4 = np.arange(n_dim - 4)
            mat[rows4 + 4, rows4] = off4
            mat[rows4, rows4 + 4] = off4

        return mat

    @classmethod
    def build_hamiltonian_matrix(cls, omega: float, g: float, n_fock: int) -> np.ndarray:
        """Construct the exact projected real-symmetric Hamiltonian matrix P_N H P_N."""
        w, g_val = cls._validate_params(omega, g)
        n_dim = cls._validate_n_fock(n_fock)

        h_mat = np.zeros((n_dim, n_dim), dtype=np.float64)
        idx = np.arange(n_dim, dtype=np.float64)
        np.fill_diagonal(h_mat, w * (idx + 0.5))

        if g_val != 0.0:
            h_mat += g_val * cls.build_x4_matrix(w, n_dim)
        return h_mat

    def solve(
        self,
        *,
        omega: float = 1.0,
        g: float = 0.0,
        n_fock: int = 80,
        num_levels: int | None = None,
        levels: Sequence[int] | None = None,
    ) -> EDResult:
        """Diagonalize P_N H P_N with ``numpy.linalg.eigvalsh`` and return requested eigenvalues."""
        w, g_val = self._validate_params(omega, g)
        n_dim = self._validate_n_fock(n_fock)
        resolved_levels = self._resolve_levels(num_levels, levels, n_fock=n_dim)

        h_mat = self.build_hamiltonian_matrix(w, g_val, n_dim)
        evals = np.linalg.eigvalsh(h_mat)
        energies = tuple(float(evals[n]) for n in resolved_levels)
        return EDResult(
            omega=w,
            g=g_val,
            n_fock=n_dim,
            levels=resolved_levels,
            energies=energies,
        )

    def check_convergence(
        self,
        *,
        omega: float = 1.0,
        g: float = 0.0,
        cutoffs: Sequence[int],
        num_levels: int | None = None,
        levels: Sequence[int] | None = None,
        tol: float = 1e-10,
    ) -> EDConvergenceResult:
        """Evaluate ED across an explicit strictly increasing sequence of Fock cutoffs."""
        w, g_val = self._validate_params(omega, g)
        if not math.isfinite(tol) or tol < 0.0:
            raise ValueError(f"tol must be finite and >= 0, got {tol!r}.")
        cutoff_list = [self._validate_n_fock(c) for c in cutoffs]
        if len(cutoff_list) < 2:
            raise ValueError("check_convergence requires at least two cutoffs.")
        if any(cutoff_list[i] >= cutoff_list[i + 1] for i in range(len(cutoff_list) - 1)):
            raise ValueError(f"cutoffs must be strictly increasing, got {cutoff_list}.")

        resolved_levels = self._resolve_levels(num_levels, levels, n_fock=cutoff_list[0])

        history: list[EDConvergenceStep] = []
        prev_energies: tuple[float, ...] | None = None
        last_diffs: tuple[float, ...] = ()
        last_max_diff = math.inf
        converged = False

        for n_dim in cutoff_list:
            res = self.solve(omega=w, g=g_val, n_fock=n_dim, levels=resolved_levels)
            if prev_energies is None:
                history.append(
                    EDConvergenceStep(
                        n_fock=n_dim,
                        energies=res.energies,
                        per_level_diff=None,
                        max_diff=None,
                    )
                )
            else:
                diffs = tuple(abs(a - b) for a, b in zip(res.energies, prev_energies))
                max_diff = max(diffs)
                last_diffs = diffs
                last_max_diff = max_diff
                history.append(
                    EDConvergenceStep(
                        n_fock=n_dim,
                        energies=res.energies,
                        per_level_diff=diffs,
                        max_diff=max_diff,
                    )
                )
                converged = max_diff <= tol
            prev_energies = res.energies

        final_step = history[-1]
        return EDConvergenceResult(
            omega=w,
            g=g_val,
            levels=resolved_levels,
            converged=converged,
            tol=float(tol),
            n_fock=final_step.n_fock,
            energies=final_step.energies,
            per_level_errors=last_diffs,
            max_error=last_max_diff,
            tested_cutoffs=tuple(cutoff_list),
            history=tuple(history),
        )

    def solve_converged(
        self,
        *,
        omega: float = 1.0,
        g: float = 0.0,
        num_levels: int | None = None,
        levels: Sequence[int] | None = None,
        initial_cutoff: int = 40,
        cutoff_step: int = 20,
        max_cutoff: int = 400,
        tol: float = 1e-10,
    ) -> EDConvergenceResult:
        """Increase the Fock cutoff until all requested eigenvalues stabilize within ``tol``."""
        w, g_val = self._validate_params(omega, g)
        if not math.isfinite(tol) or tol < 0.0:
            raise ValueError(f"tol must be finite and >= 0, got {tol!r}.")
        n0 = self._validate_n_fock(initial_cutoff)
        step = self._validate_n_fock(cutoff_step)
        n_max = self._validate_n_fock(max_cutoff)

        resolved_levels = self._resolve_levels(num_levels, levels)
        min_required = max(resolved_levels) + 1
        if n0 < min_required:
            n0 = min_required
        if n_max < n0 + step:
            raise ValueError(
                f"max_cutoff ({n_max}) must be >= initial_cutoff + cutoff_step ({n0 + step})."
            )

        history: list[EDConvergenceStep] = []
        tested: list[int] = []
        prev_energies: tuple[float, ...] | None = None
        last_diffs: tuple[float, ...] = ()
        last_max_diff = math.inf
        converged = False

        n_dim = n0
        while True:
            tested.append(n_dim)
            res = self.solve(omega=w, g=g_val, n_fock=n_dim, levels=resolved_levels)
            if prev_energies is None:
                history.append(
                    EDConvergenceStep(
                        n_fock=n_dim,
                        energies=res.energies,
                        per_level_diff=None,
                        max_diff=None,
                    )
                )
            else:
                diffs = tuple(abs(a - b) for a, b in zip(res.energies, prev_energies))
                max_diff = max(diffs)
                last_diffs = diffs
                last_max_diff = max_diff
                history.append(
                    EDConvergenceStep(
                        n_fock=n_dim,
                        energies=res.energies,
                        per_level_diff=diffs,
                        max_diff=max_diff,
                    )
                )
                if max_diff <= tol:
                    converged = True
                    break
            prev_energies = res.energies
            if n_dim >= n_max:
                break
            n_dim = min(n_dim + step, n_max)

        final_step = history[-1]
        return EDConvergenceResult(
            omega=w,
            g=g_val,
            levels=resolved_levels,
            converged=converged,
            tol=float(tol),
            n_fock=final_step.n_fock,
            energies=final_step.energies,
            per_level_errors=last_diffs,
            max_error=last_max_diff,
            tested_cutoffs=tuple(tested),
            history=tuple(history),
        )
