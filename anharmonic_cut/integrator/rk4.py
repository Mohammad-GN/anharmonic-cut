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
from anharmonic_cut.integrator.rhs import CompiledFlowRHS
from anharmonic_cut.rod.calculator import RODCalculator


def rk4_step(rhs: CompiledFlowRHS, y: np.ndarray, tau: float) -> np.ndarray:
    """Advance autonomous ODE dy/dl = rhs(y) by one classical 4-stage RK4 step of size tau."""
    k1 = rhs(y)
    k2 = rhs(y + 0.5 * tau * k1)
    k3 = rhs(y + 0.5 * tau * k2)
    k4 = rhs(y + tau * k3)
    return y + (tau / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


class RK4Integrator(NumericalIntegrator):
    """Fixed-step classical 4th-order Runge-Kutta integrator for CUT flow equations."""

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
        rhs = CompiledFlowRHS(system)

        y = self._validate_y0(system, y0)
        ell = float(cfg.l_start)
        accepted_steps = 0
        status = FlowStatus.MAX_ELL_REACHED
        recorder = _TrajectoryRecorder(rod_calc, cfg)

        with np.errstate(over="ignore", invalid="ignore"):
            if cfg.record_history:
                recorder.record(0, ell, y)

            mon_rod = rod_calc.compute_monitor(y, cfg.rod_convention)
            if (not np.all(np.isfinite(y))) or (not math.isfinite(mon_rod)) or mon_rod > cfg.div_limit:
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
            if ell >= cfg.min_ell and mon_rod < cfg.rod_tol:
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
            raw_steps = span / cfg.step_size
            rounded = round(raw_steps)
            if abs(raw_steps - rounded) < 1e-12:
                n_full_steps = int(rounded)
                remainder = 0.0
            else:
                n_full_steps = int(math.floor(raw_steps))
                remainder = span - n_full_steps * cfg.step_size

            for step_idx in range(1, n_full_steps + 1):
                y = rk4_step(rhs, y, cfg.step_size)
                ell = cfg.l_start + step_idx * cfg.step_size
                accepted_steps += 1

                mon_rod = rod_calc.compute_monitor(y, cfg.rod_convention)
                if (
                    (not np.all(np.isfinite(y)))
                    or (not math.isfinite(mon_rod))
                    or mon_rod > cfg.div_limit
                ):
                    status = FlowStatus.DIVERGED
                    break

                if cfg.record_history and (accepted_steps % cfg.record_stride == 0):
                    recorder.record(accepted_steps, ell, y)

                if ell >= cfg.min_ell and mon_rod < cfg.rod_tol:
                    status = FlowStatus.CONVERGED
                    break
            else:
                # Optional remainder step to land cleanly at l_max when span is not an integer multiple
                if cfg.clamp_final_step and remainder > 1e-12 * cfg.step_size:
                    y = rk4_step(rhs, y, remainder)
                    ell = cfg.l_max
                    accepted_steps += 1
                    mon_rod = rod_calc.compute_monitor(y, cfg.rod_convention)
                    if (
                        (not np.all(np.isfinite(y)))
                        or (not math.isfinite(mon_rod))
                        or mon_rod > cfg.div_limit
                    ):
                        status = FlowStatus.DIVERGED
                    elif ell >= cfg.min_ell and mon_rod < cfg.rod_tol:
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
