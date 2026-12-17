"""Polymorphic vectorized NumPy RHS evaluator for bilinear and higher-order CUT flow systems.

Compiles any ``BaseFlowEquationSystem`` (bilinear MKU/Reduced or cubic Wegner)
purely from ``system.polynomial_terms()`` into compact NumPy index arrays and
coefficient matrices so ODE integrators require zero generator-specific code.
"""

from __future__ import annotations

from collections import defaultdict
import weakref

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

        # Preallocated work buffers for allocation-free evaluate_into()
        self._prod_buf: np.ndarray = np.empty(0, dtype=np.float64)
        self._tmp_take_buf: np.ndarray = np.empty(0, dtype=np.float64)

        # Sparse term arrays for optional Numba kernels (pure 1D int64/float64 arrays)
        self._sparse_degree = 0
        self._sparse_k = np.empty(0, dtype=np.int64)
        self._sparse_i = np.empty(0, dtype=np.int64)
        self._sparse_j = np.empty(0, dtype=np.int64)
        self._sparse_l = np.empty(0, dtype=np.int64)
        self._sparse_coeffs = np.empty(0, dtype=np.float64)

        if len(self._blocks) == 1:
            deg, mat, cols = self._blocks[0]
            if deg == 2:
                self._fast_mode = 2
                self._fast_mat = np.ascontiguousarray(mat, dtype=np.float64)
                self._fast_c0, self._fast_c1 = cols
                n_col = self._fast_c0.shape[0]
                self._prod_buf = np.empty(n_col, dtype=np.float64)
                self._tmp_take_buf = np.empty(n_col, dtype=np.float64)
                self._sparse_degree = 2
                deg_terms = by_degree[2]
                self._sparse_k = np.array([t.k for t in deg_terms], dtype=np.int64)
                self._sparse_i = np.array([t.indices[0] for t in deg_terms], dtype=np.int64)
                self._sparse_j = np.array([t.indices[1] for t in deg_terms], dtype=np.int64)
                self._sparse_coeffs = np.array([float(t.coeff) for t in deg_terms], dtype=np.float64)
            elif deg == 3:
                self._fast_mode = 3
                self._fast_mat = np.ascontiguousarray(mat, dtype=np.float64)
                self._fast_c0, self._fast_c1, self._fast_c2 = cols
                n_col = self._fast_c0.shape[0]
                self._prod_buf = np.empty(n_col, dtype=np.float64)
                self._tmp_take_buf = np.empty(n_col, dtype=np.float64)
                self._sparse_degree = 3
                deg_terms = by_degree[3]
                self._sparse_k = np.array([t.k for t in deg_terms], dtype=np.int64)
                self._sparse_i = np.array([t.indices[0] for t in deg_terms], dtype=np.int64)
                self._sparse_j = np.array([t.indices[1] for t in deg_terms], dtype=np.int64)
                self._sparse_l = np.array([t.indices[2] for t in deg_terms], dtype=np.int64)
                self._sparse_coeffs = np.array([float(t.coeff) for t in deg_terms], dtype=np.float64)
        elif len(self._blocks) == 0:
            # Trivial zero-RHS system (e.g., O0 or fully diagonal Hamiltonian)
            self._sparse_degree = 2

    @property
    def num_operators(self) -> int:
        return self._num_ops

    @property
    def polynomial_degree(self) -> int:
        return self._polynomial_degree

    @property
    def num_unique_monomials(self) -> int:
        return self._num_unique_monomials

    def evaluate_into(self, y: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Evaluate dh/dl at ``y`` directly into preallocated ``out`` without heap allocations."""
        if self._fast_mode == 2:
            assert self._fast_mat is not None
            assert self._fast_c0 is not None and self._fast_c1 is not None
            np.take(y, self._fast_c0, out=self._prod_buf)
            np.take(y, self._fast_c1, out=self._tmp_take_buf)
            np.multiply(self._prod_buf, self._tmp_take_buf, out=self._prod_buf)
            np.matmul(self._fast_mat, self._prod_buf, out=out)
            return out
        if self._fast_mode == 3:
            assert self._fast_mat is not None
            assert (
                self._fast_c0 is not None
                and self._fast_c1 is not None
                and self._fast_c2 is not None
            )
            np.take(y, self._fast_c0, out=self._prod_buf)
            np.take(y, self._fast_c1, out=self._tmp_take_buf)
            np.multiply(self._prod_buf, self._tmp_take_buf, out=self._prod_buf)
            np.take(y, self._fast_c2, out=self._tmp_take_buf)
            np.multiply(self._prod_buf, self._tmp_take_buf, out=self._prod_buf)
            np.matmul(self._fast_mat, self._prod_buf, out=out)
            return out

        out.fill(0.0)
        for deg, mat, cols in self._blocks:
            prod = y[cols[0]].copy()
            for r in range(1, deg):
                prod *= y[cols[r]]
            out += mat @ prod
        return out

    def __call__(self, y: np.ndarray) -> np.ndarray:
        """Evaluate dh/dl at state vector ``y`` (1D float64 NumPy array)."""
        if self._fast_mode == 2:
            return self._fast_mat @ (y[self._fast_c0] * y[self._fast_c1])  # type: ignore[operator,index]
        if self._fast_mode == 3:
            return self._fast_mat @ (y[self._fast_c0] * y[self._fast_c1] * y[self._fast_c2])  # type: ignore[operator,index]

        out = np.zeros(self._num_ops, dtype=np.float64)
        for deg, mat, cols in self._blocks:
            prod = y[cols[0]].copy()
            for r in range(1, deg):
                prod *= y[cols[r]]
            out += mat @ prod
        return out


# Identity-safe weak cache: entries are keyed strictly by exact BaseFlowEquationSystem object
# identity and automatically released when the system is garbage-collected, so distinct
# systems, generators, truncations, or O_max-pruned variants can never alias each other.
_COMPILED_RHS_CACHE: weakref.WeakKeyDictionary[BaseFlowEquationSystem, CompiledFlowRHS] = (
    weakref.WeakKeyDictionary()
)


def get_compiled_rhs(system: BaseFlowEquationSystem) -> CompiledFlowRHS:
    """Return cached ``CompiledFlowRHS`` for ``system``, compiling once per system instance."""
    cached = _COMPILED_RHS_CACHE.get(system)
    if cached is not None:
        return cached
    compiled = CompiledFlowRHS(system)
    try:
        _COMPILED_RHS_CACHE[system] = compiled
    except TypeError:
        # Fallback if a custom subclass disables weakrefs
        pass
    return compiled
