"""Adaptive step-doubling fourth-order Runge-Kutta (RKA) integrator.

Algorithm:
- Compares two half-steps of size tau/2 (``x_small``) against one full step of
  size tau (``x_big``) without Richardson extrapolation (12 RHS evaluations per attempt).
- Computes the L_infinity scaled error ratio:
      scale_i = rtol * (|x_small_i| + |x_big_i|) / 2
      error_ratio = max_i |x_small_i - x_big_i| / (scale_i + atol)
- Updates the step size with exponent -0.20 (1/5 for 4th-order RK4), clamped by
  ``safety_factor`` (0.9) and ``max_step_scale`` (4.0):
      tau_new = clamp(safe1 * tau * error_ratio**(-0.20), tau / safe2, tau * safe2).
- Accepts ``y = x_small`` iff ``error_ratio < 1.0``.
- Reports ``FlowStatus.STEP_FAILED`` explicitly on retry exhaustion or step underflow.
"""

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
from anharmonic_cut.integrator.rk4 import rk4_step
from anharmonic_cut.rod.calculator import RODCalculator


class AdaptiveRKAIntegrator(NumericalIntegrator):
    """Adaptive step-doubling fourth-order Runge-Kutta (RKA) integrator."""

    @property
    def name(self) -> str:
        return "AdaptiveRKA"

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
        tau = float(cfg.step_size)
        if cfg.max_step_size is not None:
            tau = min(tau, cfg.max_step_size)

        accepted_steps = 0
        rejected_steps = 0
        status = FlowStatus.MAX_ELL_REACHED
        recorder = _TrajectoryRecorder(rod_calc, cfg)
        ell_eps = 1e-15 * max(1.0, abs(cfg.l_max))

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
                    rejected_steps=rejected_steps,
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
                    rejected_steps=rejected_steps,
                    final_ell=ell,
                    final_y=y,
                )

            while ell < cfg.l_max - ell_eps:
                if cfg.clamp_final_step and ell + tau > cfg.l_max:
                    tau_try = cfg.l_max - ell
                    clamped = True
                else:
                    tau_try = tau
                    clamped = False

                step_accepted = False
                step_failed = False

                for _ in range(cfg.max_step_attempts):
                    # Two half-steps of size tau_try / 2
                    y_mid = rk4_step(rhs, y, 0.5 * tau_try)
                    x_small = rk4_step(rhs, y_mid, 0.5 * tau_try)
                    # One full step of size tau_try
                    x_big = rk4_step(rhs, y, tau_try)

                    if not (np.all(np.isfinite(x_small)) and np.all(np.isfinite(x_big))):
                        rejected_steps += 1
                        tau_try = tau_try / cfg.max_step_scale
                        tau = tau_try
                        clamped = False
                        if tau_try < cfg.min_step_size:
                            step_failed = True
                            break
                        continue

                    scale = cfg.rtol * 0.5 * (np.abs(x_small) + np.abs(x_big))
                    diff = np.abs(x_small - x_big)
                    error_ratio = float(np.max(diff / (scale + cfg.atol))) if diff.size > 0 else 0.0

                    if not math.isfinite(error_ratio):
                        rejected_steps += 1
                        tau_try = tau_try / cfg.max_step_scale
                        tau = tau_try
                        clamped = False
                        if tau_try < cfg.min_step_size:
                            step_failed = True
                            break
                        continue

                    if error_ratio == 0.0:
                        tau_new = tau_try * cfg.max_step_scale
                    else:
                        tau_new = cfg.safety_factor * tau_try * (error_ratio ** (-0.20))
                        tau_new = min(
                            max(tau_new, tau_try / cfg.max_step_scale),
                            tau_try * cfg.max_step_scale,
                        )
                    if cfg.max_step_size is not None:
                        tau_new = min(tau_new, cfg.max_step_size)

                    if error_ratio < 1.0:
                        y = x_small
                        ell = cfg.l_max if clamped else (ell + tau_try)
                        if not clamped:
                            tau = tau_new
                        accepted_steps += 1
                        step_accepted = True
                        break

                    rejected_steps += 1
                    tau_try = tau_new
                    tau = tau_new
                    clamped = False
                    if tau_try < cfg.min_step_size:
                        step_failed = True
                        break

                if step_failed or not step_accepted:
                    status = FlowStatus.STEP_FAILED
                    break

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

            return recorder.build_result(
                system=system,
                integrator_name=self.name,
                status=status,
                accepted_steps=accepted_steps,
                rejected_steps=rejected_steps,
                final_ell=ell,
                final_y=y,
            )
