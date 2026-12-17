"""Classical fixed-step fourth-order Runge-Kutta (RK4) integrator."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from anharmonic_cut.flow.system import BaseFlowEquationSystem
from anharmonic_cut.integrator.base import (
    FlowConfig,
    FlowResult,
    FlowStatus,
    NumericalIntegrator,
    _TrajectoryRecorder,
)
from anharmonic_cut.integrator.rhs import CompiledFlowRHS, get_compiled_rhs
from anharmonic_cut.rod.calculator import RODCalculator


def rk4_step_into(
    rhs: CompiledFlowRHS,
    y: np.ndarray,
    tau: float,
    k1: np.ndarray,
    k2: np.ndarray,
    k3: np.ndarray,
    k4: np.ndarray,
    tmp: np.ndarray,
    out: np.ndarray,
) -> np.ndarray:
    """Advance dy/dl = rhs(y) by one classical RK4 step using preallocated work buffers."""
    half_tau = 0.5 * tau
    rhs.evaluate_into(y, k1)
    np.multiply(k1, half_tau, out=tmp)
    np.add(y, tmp, out=tmp)
    rhs.evaluate_into(tmp, k2)
    np.multiply(k2, half_tau, out=tmp)
    np.add(y, tmp, out=tmp)
    rhs.evaluate_into(tmp, k3)
    np.multiply(k3, tau, out=tmp)
    np.add(y, tmp, out=tmp)
    rhs.evaluate_into(tmp, k4)

    # out = y + (tau / 6) * (k1 + 2*k2 + 2*k3 + k4)
    np.add(k2, k3, out=tmp)
    np.multiply(tmp, 2.0, out=tmp)
    np.add(tmp, k1, out=tmp)
    np.add(tmp, k4, out=tmp)
    np.multiply(tmp, tau / 6.0, out=tmp)
    np.add(y, tmp, out=out)
    return out


def rk4_step(rhs: CompiledFlowRHS, y: np.ndarray, tau: float) -> np.ndarray:
    """Advance autonomous ODE dy/dl = rhs(y) by one classical 4-stage RK4 step of size tau."""
    half_tau = 0.5 * tau
    k1 = rhs(y)
    k2 = rhs(y + half_tau * k1)
    k3 = rhs(y + half_tau * k2)
    k4 = rhs(y + tau * k3)
    return y + (tau / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)


class RK4Integrator(NumericalIntegrator):
    """Fixed-step classical 4th-order Runge-Kutta integrator for CUT flow equations."""

    def __init__(self, backend: str = "python") -> None:
        super().__init__(backend=backend)

    @property
    def name(self) -> str:
        return "RK4"

    def integrate(
        self,
        system: BaseFlowEquationSystem,
        y0: Sequence[float] | np.ndarray,
        config: FlowConfig | None = None,
        rod_calculator: RODCalculator | None = None,
    ) -> FlowResult:
        cfg = config if config is not None else FlowConfig()
        rod_calc = rod_calculator if rod_calculator is not None else RODCalculator(system)
        rhs = get_compiled_rhs(system)
        y = self._validate_y0(system, y0)

        if self._backend == "numba":
            from anharmonic_cut.integrator.numba_kernels import run_numba_rk4

            return run_numba_rk4(
                system=system,
                rhs=rhs,
                rod_calc=rod_calc,
                y0=y,
                cfg=cfg,
                integrator_name=self.name,
            )
        ell = float(cfg.l_start)
        accepted_steps = 0
        status = FlowStatus.MAX_ELL_REACHED
        recorder = _TrajectoryRecorder(rod_calc, cfg)
        step_size = cfg.step_size
        div_limit = cfg.div_limit
        rod_tol = cfg.rod_tol
        min_ell = cfg.min_ell
        conv = cfg.rod_convention
        rec_hist = cfg.record_history
        rec_stride = cfg.record_stride
        isfinite = np.isfinite
        compute_mon = rod_calc.compute_monitor

        with np.errstate(over="ignore", invalid="ignore"):
            if rec_hist:
                recorder.record(0, ell, y)

            mon_rod = compute_mon(y, conv)
            if (not isfinite(y).all()) or (not math.isfinite(mon_rod)) or mon_rod > div_limit:
                status = FlowStatus.DIVERGED
                return recorder.build_result(
                    system=system,
                    integrator_name=self.name,
                    status=status,
                    accepted_steps=accepted_steps,
                    rejected_steps=0,
                    final_ell=ell,
                    final_y=y,
                )
            if ell >= min_ell and mon_rod < rod_tol:
                status = FlowStatus.CONVERGED
                return recorder.build_result(
                    system=system,
                    integrator_name=self.name,
                    status=status,
                    accepted_steps=accepted_steps,
                    rejected_steps=0,
                    final_ell=ell,
                    final_y=y,
                )

            span = cfg.l_max - cfg.l_start
            raw_steps = span / step_size
            rounded = round(raw_steps)
            if abs(raw_steps - rounded) < 1e-12:
                n_full_steps = int(rounded)
                remainder = 0.0
            else:
                n_full_steps = int(math.floor(raw_steps))
                remainder = span - n_full_steps * step_size

            for step_idx in range(1, n_full_steps + 1):
                y = rk4_step(rhs, y, step_size)
                ell = cfg.l_start + step_idx * step_size
                accepted_steps += 1

                mon_rod = compute_mon(y, conv)
                if (
                    (not isfinite(y).all())
                    or (not math.isfinite(mon_rod))
                    or mon_rod > div_limit
                ):
                    status = FlowStatus.DIVERGED
                    break

                if rec_hist and (accepted_steps % rec_stride == 0):
                    recorder.record(accepted_steps, ell, y)

                if ell >= min_ell and mon_rod < rod_tol:
                    status = FlowStatus.CONVERGED
                    break
            else:
                # Optional remainder step to land cleanly at l_max when span is not an integer multiple
                if cfg.clamp_final_step and remainder > 1e-12 * step_size:
                    y = rk4_step(rhs, y, remainder)
                    ell = cfg.l_max
                    accepted_steps += 1
                    mon_rod = compute_mon(y, conv)
                    if (
                        (not isfinite(y).all())
                        or (not math.isfinite(mon_rod))
                        or mon_rod > div_limit
                    ):
                        status = FlowStatus.DIVERGED
                    elif ell >= min_ell and mon_rod < rod_tol:
                        status = FlowStatus.CONVERGED

            return recorder.build_result(
                system=system,
                integrator_name=self.name,
                status=status,
                accepted_steps=accepted_steps,
                rejected_steps=0,
                final_ell=ell,
                final_y=y,
            )
