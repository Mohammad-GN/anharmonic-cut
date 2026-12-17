"""Optional Numba-accelerated ODE integration dispatcher for CUT flow equations.

This module imports ``numba`` and ``_numba_impl`` LAZILY only when
``COMPUTATIONAL_BACKEND = "numba"`` (or ``backend="numba"``) is explicitly selected.
Numba is NOT a mandatory dependency; if missing, ``require_numba()`` raises a clear
``ImportError`` and never silently falls back to Python.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from anharmonic_cut.flow.system import BaseFlowEquationSystem
from anharmonic_cut.integrator.base import FlowConfig, FlowResult, FlowStatus
from anharmonic_cut.integrator.rhs import CompiledFlowRHS
from anharmonic_cut.rod.calculator import RODCalculator, RODConvention

_STATUS_CODE_TO_ENUM: dict[int, FlowStatus] = {
    0: FlowStatus.CONVERGED,
    1: FlowStatus.DIVERGED,
    2: FlowStatus.MAX_ELL_REACHED,
    3: FlowStatus.STEP_FAILED,
}

_CONVENTION_TO_CODE: dict[RODConvention, int] = {
    RODConvention.WEIGHTED: 0,
    RODConvention.REPRESENTATIVE: 1,
    RODConvention.GENERATOR_NORM: 2,
}


def require_numba() -> Any:
    """Import and return ``numba`` or raise a clear error if unavailable (never falls back)."""
    try:
        import numba  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Computational backend 'numba' was explicitly requested, but Numba is not installed. "
            "Install Numba with 'python3 -m pip install numba', or set "
            "COMPUTATIONAL_BACKEND = 'python' to use the reference Python backend."
        ) from exc
    return numba


def _load_impl() -> Any:
    require_numba()
    from anharmonic_cut.integrator import _numba_impl

    return _numba_impl


def _build_order_resolved_histories(
    rod_calc: RODCalculator,
    y_hist: np.ndarray,
    record_order_resolved: bool,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    if not record_order_resolved or y_hist.shape[0] == 0 or not rod_calc.tracked_orders:
        return {}, {}
    gen_idx = rod_calc._gen_indices
    gen_w = rod_calc._gen_weights
    vals = y_hist[:, gen_idx]
    sq = vals * vals
    w_sq = sq * gen_w[np.newaxis, :]
    ord_w: dict[int, np.ndarray] = {}
    ord_r: dict[int, np.ndarray] = {}
    for ord_val in rod_calc.tracked_orders:
        pos = rod_calc._order_pos_arrays[ord_val]
        ord_w[ord_val] = np.sqrt(np.sum(w_sq[:, pos], axis=1))
        ord_r[ord_val] = np.sqrt(np.sum(sq[:, pos], axis=1))
    return ord_w, ord_r


def run_numba_rka(
    *,
    system: BaseFlowEquationSystem,
    rhs: CompiledFlowRHS,
    rod_calc: RODCalculator,
    y0: np.ndarray,
    cfg: FlowConfig,
    integrator_name: str,
) -> FlowResult:
    """Execute AdaptiveRKA integration using compiled Numba nopython kernels."""
    if rhs._sparse_degree not in (2, 3):
        raise NotImplementedError(
            f"Numba backend supports single-degree bilinear (d=2) and cubic (d=3) flow systems; "
            f"got polynomial structure with sparse_degree={rhs._sparse_degree}."
        )
    impl = _load_impl()
    record_y_hist = bool(cfg.record_coefficients or cfg.record_order_resolved)
    (
        y_final,
        ell_final,
        acc_steps,
        rej_steps,
        status_code,
        h_ell,
        h_rw,
        h_rr,
        h_gw,
        h_y,
    ) = impl.rka_kernel(
        y0,
        rhs._sparse_degree,
        rhs._sparse_k,
        rhs._sparse_i,
        rhs._sparse_j,
        rhs._sparse_l,
        rhs._sparse_coeffs,
        rod_calc._gen_indices,
        rod_calc._gen_weights,
        rod_calc._is_wegner,
        rod_calc._eta_weights,
        rod_calc._w_sparse_p,
        rod_calc._w_sparse_a,
        rod_calc._w_sparse_b,
        rod_calc._w_sparse_c,
        _CONVENTION_TO_CODE[cfg.rod_convention],
        float(cfg.l_start),
        float(cfg.l_max),
        float(cfg.step_size),
        cfg.max_step_size is not None,
        float(cfg.max_step_size) if cfg.max_step_size is not None else 0.0,
        float(cfg.min_step_size),
        bool(cfg.clamp_final_step),
        float(cfg.rod_tol),
        float(cfg.min_ell),
        float(cfg.div_limit),
        float(cfg.rtol),
        float(cfg.atol),
        float(cfg.safety_factor),
        float(cfg.max_step_scale),
        int(cfg.max_step_attempts),
        bool(cfg.record_history),
        int(cfg.record_stride),
        record_y_hist,
    )

    ord_w, ord_r = _build_order_resolved_histories(rod_calc, h_y, cfg.record_order_resolved)
    coeffs_hist = h_y.copy() if (cfg.record_coefficients and h_y.shape[0] > 0) else None

    return FlowResult(
        ell_values=h_ell.copy(),
        coefficients_history=coeffs_hist,
        rod_weighted_history=h_rw.copy(),
        rod_rep_history=h_rr.copy(),
        generator_norm_weighted_history=h_gw.copy(),
        rod_weighted_by_order_history=ord_w,
        rod_rep_by_order_history=ord_r,
        status=_STATUS_CODE_TO_ENUM[int(status_code)],
        accepted_steps=int(acc_steps),
        rejected_steps=int(rej_steps),
        final_ell=float(ell_final),
        final_coefficients=y_final.copy(),
        final_rod=rod_calc.compute(y_final),
        rod_convention=cfg.rod_convention,
        integrator_name=integrator_name,
        generator_name=system.generator_name,
        truncation_name=system.truncation_name,
    )


def run_numba_rk4(
    *,
    system: BaseFlowEquationSystem,
    rhs: CompiledFlowRHS,
    rod_calc: RODCalculator,
    y0: np.ndarray,
    cfg: FlowConfig,
    integrator_name: str,
) -> FlowResult:
    """Execute fixed-step RK4 integration using compiled Numba nopython kernels."""
    if rhs._sparse_degree not in (2, 3):
        raise NotImplementedError(
            f"Numba backend supports single-degree bilinear (d=2) and cubic (d=3) flow systems; "
            f"got polynomial structure with sparse_degree={rhs._sparse_degree}."
        )
    impl = _load_impl()
    span = cfg.l_max - cfg.l_start
    raw_steps = span / cfg.step_size
    rounded = round(raw_steps)
    if abs(raw_steps - rounded) < 1e-12:
        n_full_steps = int(rounded)
        remainder = 0.0
    else:
        n_full_steps = int(np.floor(raw_steps))
        remainder = span - n_full_steps * cfg.step_size
    do_remainder = bool(cfg.clamp_final_step and remainder > 1e-12 * cfg.step_size)

    record_y_hist = bool(cfg.record_coefficients or cfg.record_order_resolved)
    (
        y_final,
        ell_final,
        acc_steps,
        status_code,
        h_ell,
        h_rw,
        h_rr,
        h_gw,
        h_y,
    ) = impl.rk4_kernel(
        y0,
        rhs._sparse_degree,
        rhs._sparse_k,
        rhs._sparse_i,
        rhs._sparse_j,
        rhs._sparse_l,
        rhs._sparse_coeffs,
        rod_calc._gen_indices,
        rod_calc._gen_weights,
        rod_calc._is_wegner,
        rod_calc._eta_weights,
        rod_calc._w_sparse_p,
        rod_calc._w_sparse_a,
        rod_calc._w_sparse_b,
        rod_calc._w_sparse_c,
        _CONVENTION_TO_CODE[cfg.rod_convention],
        float(cfg.l_start),
        float(cfg.l_max),
        float(cfg.step_size),
        int(n_full_steps),
        float(remainder),
        do_remainder,
        float(cfg.rod_tol),
        float(cfg.min_ell),
        float(cfg.div_limit),
        bool(cfg.record_history),
        int(cfg.record_stride),
        record_y_hist,
    )

    ord_w, ord_r = _build_order_resolved_histories(rod_calc, h_y, cfg.record_order_resolved)
    coeffs_hist = h_y.copy() if (cfg.record_coefficients and h_y.shape[0] > 0) else None

    return FlowResult(
        ell_values=h_ell.copy(),
        coefficients_history=coeffs_hist,
        rod_weighted_history=h_rw.copy(),
        rod_rep_history=h_rr.copy(),
        generator_norm_weighted_history=h_gw.copy(),
        rod_weighted_by_order_history=ord_w,
        rod_rep_by_order_history=ord_r,
        status=_STATUS_CODE_TO_ENUM[int(status_code)],
        accepted_steps=int(acc_steps),
        rejected_steps=0,
        final_ell=float(ell_final),
        final_coefficients=y_final.copy(),
        final_rod=rod_calc.compute(y_final),
        rod_convention=cfg.rod_convention,
        integrator_name=integrator_name,
        generator_name=system.generator_name,
        truncation_name=system.truncation_name,
    )
