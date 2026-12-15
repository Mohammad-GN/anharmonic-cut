"""Polymorphic vectorized NumPy RHS evaluator for bilinear and higher-order CUT flow systems.

Compiles any ``BaseFlowEquationSystem`` (bilinear MKU/Reduced or cubic Wegner)
purely from ``system.polynomial_terms()`` into compact NumPy index arrays and
coefficient matrices so ODE integrators require zero generator-specific code.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from anharmonic_cut.flow.system import BaseFlowEquationSystem


class CompiledFlowRHS:
    """Fast vectorized evaluator of dh/dl = f(h) for any BaseFlowEquationSystem."""

    def __init__(self, system: BaseFlowEquationSystem) -> None:
        self._num_ops = system.num_operators
        self._polynomial_degree = system.polynomial_degree
        terms = system.polynomial_terms()

        # Group polynomial terms by degree d = len(indices)
        by_degree: dict[int, list] = defaultdict(list)
        for term in terms:
            by_degree[term.degree].append(term)

        self._blocks: list[tuple[int, np.ndarray, tuple[np.ndarray, ...]]] = []
        total_unique = 0
        for deg in sorted(by_degree.keys()):
            deg_terms = by_degree[deg]
            unique_tuples = sorted({t.indices for t in deg_terms})
            tuple_to_col = {tup: col for col, tup in enumerate(unique_tuples)}
            total_unique += len(unique_tuples)

            mat = np.zeros((self._num_ops, len(unique_tuples)), dtype=np.float64)
            for t in deg_terms:
                mat[t.k, tuple_to_col[t.indices]] += float(t.coeff)

            idx_cols = tuple(
                np.array([tup[r] for tup in unique_tuples], dtype=np.int64)
                for r in range(deg)
            )
            self._blocks.append((deg, mat, idx_cols))

        self._num_unique_monomials = total_unique

        # Specialized fast paths for single-degree bilinear (d=2) and cubic (d=3) systems
        self._fast_mode = 0
        self._fast_mat: np.ndarray | None = None
        self._fast_c0: np.ndarray | None = None
        self._fast_c1: np.ndarray | None = None
        self._fast_c2: np.ndarray | None = None

        if len(self._blocks) == 1:
            deg, mat, cols = self._blocks[0]
            if deg == 2:
                self._fast_mode = 2
                self._fast_mat = mat
                self._fast_c0, self._fast_c1 = cols
            elif deg == 3:
                self._fast_mode = 3
                self._fast_mat = mat
                self._fast_c0, self._fast_c1, self._fast_c2 = cols

    @property
    def num_operators(self) -> int:
        return self._num_ops

    @property
    def polynomial_degree(self) -> int:
        return self._polynomial_degree

    @property
    def num_unique_monomials(self) -> int:
        return self._num_unique_monomials

    def __call__(self, y: np.ndarray) -> np.ndarray:
        """Evaluate dh/dl at state vector ``y`` (1D float64 NumPy array)."""
        if self._fast_mode == 2:
            assert self._fast_mat is not None
            assert self._fast_c0 is not None and self._fast_c1 is not None
            return self._fast_mat @ (y[self._fast_c0] * y[self._fast_c1])
        if self._fast_mode == 3:
            assert self._fast_mat is not None
            assert (
                self._fast_c0 is not None
                and self._fast_c1 is not None
                and self._fast_c2 is not None
            )
            return self._fast_mat @ (y[self._fast_c0] * y[self._fast_c1] * y[self._fast_c2])

        out = np.zeros(self._num_ops, dtype=np.float64)
        for deg, mat, cols in self._blocks:
            prod = y[cols[0]].copy()
            for r in range(1, deg):
                prod *= y[cols[r]]
            out += mat @ prod
        return out
