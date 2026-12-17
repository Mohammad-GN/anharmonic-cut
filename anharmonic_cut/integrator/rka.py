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
from anharmonic_cut.integrator.rhs import get_compiled_rhs
from anharmonic_cut.integrator.rk4 import rk4_step
from anharmonic_cut.rod.calculator import RODCalculator


class AdaptiveRKAIntegrator(NumericalIntegrator):
    """Adaptive step-doubling fourth-order Runge-Kutta (RKA) integrator."""

    def __init__(self, backend: str = "python") -> None:
        super().__init__(backend=backend)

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
        rhs = get_compiled_rhs(system)
        y = self._validate_y0(system, y0)

        if self._backend == "numba":
            from anharmonic_cut.integrator.numba_kernels import run_numba_rka

            return run_numba_rka(
                system=system,
                rhs=rhs,
                rod_calc=rod_calc,
                y0=y,
                cfg=cfg,
                integrator_name=self.name,
            )
        n = y.shape[0]
        ell = float(cfg.l_start)
        tau = float(cfg.step_size)
        max_step = cfg.max_step_size
        if max_step is not None:
            tau = min(tau, max_step)

        accepted_steps = 0
        rejected_steps = 0
        status = FlowStatus.MAX_ELL_REACHED
        recorder = _TrajectoryRecorder(rod_calc, cfg)
        l_max = cfg.l_max
        ell_limit = l_max - 1e-15 * max(1.0, abs(l_max))
        clamp_final = cfg.clamp_final_step
        max_attempts = cfg.max_step_attempts
        min_step = cfg.min_step_size
        safe1 = cfg.safety_factor
        safe2 = cfg.max_step_scale
        half_rtol = 0.5 * cfg.rtol
        atol = cfg.atol
        div_limit = cfg.div_limit
        rod_tol = cfg.rod_tol
        min_ell = cfg.min_ell
        conv = cfg.rod_convention
        rec_hist = cfg.record_history
        rec_stride = cfg.record_stride
        isfinite = np.isfinite
        np_abs = np.abs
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
                    rejected_steps=rejected_steps,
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
                    rejected_steps=rejected_steps,
                    final_ell=ell,
                    final_y=y,
                )

            while ell < ell_limit:
                if clamp_final and ell + tau > l_max:
                    tau_try = l_max - ell
                    clamped = True
                else:
                    tau_try = tau
                    clamped = False

                step_accepted = False
                step_failed = False

                for _ in range(max_attempts):
                    half_tau = 0.5 * tau_try
                    y_mid = rk4_step(rhs, y, half_tau)
                    x_small = rk4_step(rhs, y_mid, half_tau)
                    x_big = rk4_step(rhs, y, tau_try)

                    if not (isfinite(x_small).all() and isfinite(x_big).all()):
                        rejected_steps += 1
                        tau_try = tau_try / safe2
                        tau = tau_try
                        clamped = False
                        if tau_try < min_step:
                            step_failed = True
                            break
                        continue

                    if n > 0:
                        scale = half_rtol * (np_abs(x_small) + np_abs(x_big))
                        error_ratio = float((np_abs(x_small - x_big) / (scale + atol)).max())
                    else:
                        error_ratio = 0.0

                    if not math.isfinite(error_ratio):
                        rejected_steps += 1
                        tau_try = tau_try / safe2
                        tau = tau_try
                        clamped = False
                        if tau_try < min_step:
                            step_failed = True
                            break
                        continue

                    if error_ratio == 0.0:
                        tau_new = tau_try * safe2
                    else:
                        tau_new = safe1 * tau_try * (error_ratio ** (-0.20))
                        lo = tau_try / safe2
                        hi = tau_try * safe2
                        if tau_new < lo:
                            tau_new = lo
                        elif tau_new > hi:
                            tau_new = hi
                    if max_step is not None and tau_new > max_step:
                        tau_new = max_step

                    if error_ratio < 1.0:
                        y = x_small
                        ell = l_max if clamped else (ell + tau_try)
                        if not clamped:
                            tau = tau_new
                        accepted_steps += 1
                        step_accepted = True
                        break

                    rejected_steps += 1
                    tau_try = tau_new
                    tau = tau_new
                    clamped = False
                    if tau_try < min_step:
                        step_failed = True
                        break

                if step_failed or not step_accepted:
                    status = FlowStatus.STEP_FAILED
                    break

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

            return recorder.build_result(
                system=system,
                integrator_name=self.name,
                status=status,
                accepted_steps=accepted_steps,
                rejected_steps=rejected_steps,
                final_ell=ell,
                final_y=y,
            )
