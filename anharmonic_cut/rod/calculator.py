"""Residual Off-Diagonality (ROD) calculator for CUT flow monitoring.

Mathematical definitions:
1. ``rod_weighted`` (default, symmetry-invariant orbit-weighted norm):
       ROD_weighted(l) = sqrt( sum_{g in Gen} w_g * |h_g(l)|^2 )
   where ``Gen`` is the set of active off-diagonal basis indices targeted by the
   chosen generator, and ``w_g = |G| / stabilizer_size(A_g)`` is the exact symmetry
   orbit weight (w_g = 2 for Hermitian off-diagonal pairs m > n; w_g = 1 in the
   unsymmetrized IdentitySymmetry basis). This norm is strictly invariant under
   symmetry folding.

2. ``rod_rep`` (representative-only unweighted norm):
       ROD_rep(l) = sqrt( sum_{g in Gen} |h_g(l)|^2 ).
   Under HermitianSymmetry, every off-diagonal representative has m > n and w_g = 2,
   so the exact identity
       ROD_weighted(l) = sqrt(2) * ROD_rep(l)
   holds identically at every flow parameter l.

3. Order-resolved RODs (grouped by minimal perturbative order m):
       ROD_weighted^(m)(l) = sqrt( sum_{g in Gen, O_min(g) == m} w_g * |h_g(l)|^2 )
       ROD_rep^(m)(l)      = sqrt( sum_{g in Gen, O_min(g) == m} |h_g(l)|^2 )

4. Wegner generator norm (distinct from off-diagonal Hamiltonian ROD):
   For ``WegnerFlowEquationSystem``, eta_W(l) = [H_d(l), H_nd(l)] = sum_p eta_p(l) B_p
   is quadratic in h(l) (weighted by energy differences), so its norm
       ||eta_W(l)||_weighted = sqrt( sum_p w_p^gen * |eta_p(l)|^2 )
       ||eta_W(l)||_rep      = sqrt( sum_p |eta_p(l)|^2 )
   is NOT identical to the off-diagonal Hamiltonian norm ROD_weighted(l). Both are
   computed and distinguished explicitly. For linear sign generators (MKU, Reduced),
   |eta_g| = |h_g| on Gen, so ||eta|| equals ROD identically.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from anharmonic_cut.flow.system import BaseFlowEquationSystem, WegnerFlowEquationSystem


class RODConvention(Enum):
    """Selectable ROD stopping/monitoring convention."""

    WEIGHTED = "rod_weighted"
    REPRESENTATIVE = "rod_rep"
    GENERATOR_NORM = "generator_norm_weighted"


@dataclass(frozen=True, slots=True)
class RODSnapshot:
    """Complete ROD diagnostic snapshot at a single flow state h(l)."""

    rod_weighted: float
    rod_rep: float
    rod_weighted_by_order: Mapping[int, float]
    rod_rep_by_order: Mapping[int, float]
    individual_weighted: Mapping[int, float]
    individual_rep: Mapping[int, float]
    generator_norm_weighted: float
    generator_norm_rep: float

    def selected_value(self, convention: RODConvention) -> float:
        if convention is RODConvention.WEIGHTED:
            return self.rod_weighted
        if convention is RODConvention.REPRESENTATIVE:
            return self.rod_rep
        if convention is RODConvention.GENERATOR_NORM:
            return self.generator_norm_weighted
        raise ValueError(f"Unknown RODConvention: {convention!r}")


class RODCalculator:
    """Computes orbit-weighted, representative, order-resolved, and generator ROD quantities."""

    def __init__(self, system: BaseFlowEquationSystem) -> None:
        self._system = system
        self._num_ops = system.num_operators

        # Active off-diagonal basis indices targeted by the generator:
        # - MKU: all m != n
        # - Reduced(qp): m != n and min(m, n) <= qp
        # - Wegner: all off-diagonal Hamiltonian terms m != n (H_nd)
        gen_idx = list(system.generator_indices)
        self._gen_indices = np.array(gen_idx, dtype=np.int64)
        self._gen_weights = np.array(
            [float(system.basis[i].orbit_weight) for i in gen_idx], dtype=np.float64
        )
        self._gen_sqrt_weights = np.sqrt(self._gen_weights)
        # Preallocated work buffer for allocation-free compute_monitor()
        self._mon_buf = np.empty(self._gen_indices.shape[0], dtype=np.float64)

        # Group active indices by minimal perturbative order O_min
        order_groups: dict[int, list[int]] = {}
        for pos, op_idx in enumerate(gen_idx):
            ord_val = system.basis[op_idx].min_order
            order_groups.setdefault(ord_val, []).append(pos)

        self._orders: tuple[int, ...] = tuple(sorted(order_groups.keys()))
        self._order_pos_arrays: dict[int, np.ndarray] = {
            ord_val: np.array(positions, dtype=np.int64)
            for ord_val, positions in order_groups.items()
        }

        # Precompile vectorized Wegner eta_p(y) = sum W_{p;a,b} y_a y_b if system is Wegner
        self._is_wegner = isinstance(system, WegnerFlowEquationSystem)
        if self._is_wegner:
            assert isinstance(system, WegnerFlowEquationSystem)
            self._eta_weights = np.array(
                [float(op.orbit_weight) for op in system.generator_basis], dtype=np.float64
            )
            num_eta = system.num_generator_operators
            # Build compact matrix mapping unique (a, b) pairs -> eta_p
            ab_pairs = sorted({(t.a, t.b) for t in system.generator_terms})
            pair_to_col = {ab: col for col, ab in enumerate(ab_pairs)}
            self._w_a = np.array([ab[0] for ab in ab_pairs], dtype=np.int64)
            self._w_b = np.array([ab[1] for ab in ab_pairs], dtype=np.int64)
            w_mat = np.zeros((num_eta, len(ab_pairs)), dtype=np.float64)
            for t in system.generator_terms:
                w_mat[t.p, pair_to_col[(t.a, t.b)]] += float(t.coeff)
            self._w_mat = np.ascontiguousarray(w_mat, dtype=np.float64)
            self._eta_buf = np.empty(num_eta, dtype=np.float64)
            self._w_prod_buf = np.empty(len(ab_pairs), dtype=np.float64)
            self._w_tmp_buf = np.empty(len(ab_pairs), dtype=np.float64)
            # Sparse generator terms for optional Numba Wegner generator-norm monitoring
            self._w_sparse_p = np.array([t.p for t in system.generator_terms], dtype=np.int64)
            self._w_sparse_a = np.array([t.a for t in system.generator_terms], dtype=np.int64)
            self._w_sparse_b = np.array([t.b for t in system.generator_terms], dtype=np.int64)
            self._w_sparse_c = np.array([float(t.coeff) for t in system.generator_terms], dtype=np.float64)
        else:
            self._eta_weights = np.empty(0, dtype=np.float64)
            self._w_a = np.empty(0, dtype=np.int64)
            self._w_b = np.empty(0, dtype=np.int64)
            self._w_mat = np.empty((0, 0), dtype=np.float64)
            self._eta_buf = np.empty(0, dtype=np.float64)
            self._w_prod_buf = np.empty(0, dtype=np.float64)
            self._w_tmp_buf = np.empty(0, dtype=np.float64)
            self._w_sparse_p = np.empty(0, dtype=np.int64)
            self._w_sparse_a = np.empty(0, dtype=np.int64)
            self._w_sparse_b = np.empty(0, dtype=np.int64)
            self._w_sparse_c = np.empty(0, dtype=np.float64)

    @property
    def system(self) -> BaseFlowEquationSystem:
        return self._system

    @property
    def active_indices(self) -> tuple[int, ...]:
        """Basis indices included in Gen for ROD calculation."""
        return tuple(int(i) for i in self._gen_indices)

    @property
    def active_weights(self) -> tuple[float, ...]:
        """Symmetry orbit weights w_g corresponding to active_indices."""
        return tuple(float(w) for w in self._gen_weights)

    @property
    def tracked_orders(self) -> tuple[int, ...]:
        """Minimal orders present among active_indices."""
        return self._orders

    def evaluate_wegner_eta(self, y: np.ndarray) -> np.ndarray:
        """Vectorized evaluation of Wegner eta_p(y) components (Wegner systems only)."""
        if not self._is_wegner:
            raise TypeError("evaluate_wegner_eta is only defined for WegnerFlowEquationSystem.")
        if self._w_mat.shape[1] == 0:
            return np.zeros(self._w_mat.shape[0], dtype=np.float64)
        return self._w_mat @ (y[self._w_a] * y[self._w_b])

    def compute_monitor(
        self, y: np.ndarray, convention: RODConvention = RODConvention.WEIGHTED
    ) -> float:
        """Fast scalar evaluation of the selected ROD monitor inside tight ODE loops."""
        if convention is RODConvention.WEIGHTED:
            if self._gen_indices.size == 0:
                return 0.0
            vals = y[self._gen_indices]
            return math.sqrt(float(self._gen_weights @ (vals * vals)))
        if convention is RODConvention.REPRESENTATIVE:
            if self._gen_indices.size == 0:
                return 0.0
            vals = y[self._gen_indices]
            return math.sqrt(float(vals @ vals))
        if convention is RODConvention.GENERATOR_NORM:
            if self._is_wegner:
                if self._eta_weights.size == 0 or self._w_mat.shape[1] == 0:
                    return 0.0
                eta = self._w_mat @ (y[self._w_a] * y[self._w_b])
                return math.sqrt(float(self._eta_weights @ (eta * eta)))
            return self.compute_monitor(y, RODConvention.WEIGHTED)
        raise ValueError(f"Unknown RODConvention: {convention!r}")

    def compute_fast_totals(self, y: np.ndarray) -> tuple[float, float, float]:
        """Fast evaluation returning (rod_weighted, rod_rep, generator_norm_weighted)."""
        if self._gen_indices.size == 0:
            rod_w = 0.0
            rod_r = 0.0
        else:
            vals = y[self._gen_indices]
            sq = vals * vals
            rod_w = float(math.sqrt(float(np.dot(self._gen_weights, sq))))
            rod_r = float(math.sqrt(float(np.sum(sq))))

        if self._is_wegner:
            if self._eta_weights.size == 0:
                gen_w = 0.0
            else:
                eta = self.evaluate_wegner_eta(y)
                gen_w = float(math.sqrt(float(np.dot(self._eta_weights, eta * eta))))
        else:
            gen_w = rod_w
        return rod_w, rod_r, gen_w

    def compute_order_resolved(
        self, y: np.ndarray
    ) -> tuple[dict[int, float], dict[int, float]]:
        """Compute (rod_weighted_by_order, rod_rep_by_order) dictionaries."""
        if self._gen_indices.size == 0:
            return {}, {}
        vals = y[self._gen_indices]
        sq = vals * vals
        w_sq = self._gen_weights * sq

        weighted_by_ord: dict[int, float] = {}
        rep_by_ord: dict[int, float] = {}
        for ord_val in self._orders:
            pos = self._order_pos_arrays[ord_val]
            weighted_by_ord[ord_val] = float(math.sqrt(float(np.sum(w_sq[pos]))))
            rep_by_ord[ord_val] = float(math.sqrt(float(np.sum(sq[pos]))))
        return weighted_by_ord, rep_by_ord

    def compute(self, y: Sequence[float] | np.ndarray) -> RODSnapshot:
        """Compute complete RODSnapshot including individual, total, order-resolved, and generator norms."""
        arr = np.asarray(y, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != self._num_ops:
            raise ValueError(
                f"Expected 1D state vector of length {self._num_ops}, got shape {arr.shape}."
            )

        if self._gen_indices.size == 0:
            rod_w = 0.0
            rod_r = 0.0
            indiv_w: dict[int, float] = {}
            indiv_r: dict[int, float] = {}
            weighted_by_ord: dict[int, float] = {}
            rep_by_ord: dict[int, float] = {}
        else:
            vals = arr[self._gen_indices]
            abs_vals = np.abs(vals)
            sq = vals * vals
            w_sq = self._gen_weights * sq

            rod_w = float(math.sqrt(float(np.sum(w_sq))))
            rod_r = float(math.sqrt(float(np.sum(sq))))

            indiv_w = {
                int(op_idx): float(self._gen_sqrt_weights[pos] * abs_vals[pos])
                for pos, op_idx in enumerate(self._gen_indices)
            }
            indiv_r = {
                int(op_idx): float(abs_vals[pos])
                for pos, op_idx in enumerate(self._gen_indices)
            }
            weighted_by_ord = {}
            rep_by_ord = {}
            for ord_val in self._orders:
                pos = self._order_pos_arrays[ord_val]
                weighted_by_ord[ord_val] = float(math.sqrt(float(np.sum(w_sq[pos]))))
                rep_by_ord[ord_val] = float(math.sqrt(float(np.sum(sq[pos]))))

        if self._is_wegner:
            if self._eta_weights.size == 0:
                gen_w = 0.0
                gen_r = 0.0
            else:
                eta = self.evaluate_wegner_eta(arr)
                eta_sq = eta * eta
                gen_w = float(math.sqrt(float(np.dot(self._eta_weights, eta_sq))))
                gen_r = float(math.sqrt(float(np.sum(eta_sq))))
        else:
            gen_w = rod_w
            gen_r = rod_r

        return RODSnapshot(
            rod_weighted=rod_w,
            rod_rep=rod_r,
            rod_weighted_by_order=MappingProxyType(weighted_by_ord),
            rod_rep_by_order=MappingProxyType(rep_by_ord),
            individual_weighted=MappingProxyType(indiv_w),
            individual_rep=MappingProxyType(indiv_r),
            generator_norm_weighted=gen_w,
            generator_norm_rep=gen_r,
        )
