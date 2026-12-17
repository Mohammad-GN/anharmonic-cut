"""Core numerical integration interfaces, configuration, status, and trajectory results."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

import numpy as np

from anharmonic_cut.flow.system import BaseFlowEquationSystem
from anharmonic_cut.model.oscillator import RealParam
from anharmonic_cut.rod.calculator import RODCalculator, RODConvention, RODSnapshot

SUPPORTED_COMPUTATIONAL_BACKENDS: tuple[str, ...] = ("python", "numba")


def validate_computational_backend(backend: str) -> str:
    """Validate and normalize COMPUTATIONAL_BACKEND ('python' or 'numba')."""
    if not isinstance(backend, str):
        raise ValueError(
            f"COMPUTATIONAL_BACKEND must be a string in {list(SUPPORTED_COMPUTATIONAL_BACKENDS)}, "
            f"got {backend!r}."
        )
    norm = backend.strip().lower()
    if norm not in SUPPORTED_COMPUTATIONAL_BACKENDS:
        raise ValueError(
            f"Unknown COMPUTATIONAL_BACKEND {backend!r}. "
            f"Supported backends: {list(SUPPORTED_COMPUTATIONAL_BACKENDS)}."
        )
    return norm


class FlowStatus(Enum):
    """Termination status of a numerical CUT flow integration."""

    CONVERGED = "converged"
    MAX_ELL_REACHED = "max_ell_reached"
    DIVERGED = "diverged"
    STEP_FAILED = "step_failed"


@dataclass(frozen=True)
class FlowConfig:
    """Configuration for fixed-step RK4 and adaptive step-doubling RKA integration.

    Parameters
    ----------
    l_start:
        Initial flow parameter l_0 (default 0.0).
    l_max:
        Maximum integration parameter l_max (default 20.0).
    step_size:
        Fixed step size for RK4, or initial trial step size tau_0 for adaptive RKA.
    rod_convention:
        ROD norm used for convergence and divergence stopping checks. Defaults to
        ``RODConvention.WEIGHTED`` (symmetry-invariant orbit-weighted norm).
    rod_tol:
        ROD threshold below which convergence is declared (once ``ell >= min_ell``).
        Interpreted strictly in the selected ``rod_convention``.
    min_ell:
        Minimum flow parameter required before ROD-based convergence may terminate
        the integration (defaults to 0.0).
    div_limit:
        Maximum allowed ROD (in the selected ``rod_convention``) before declaring
        divergence (default 100.0).
    rtol:
        Relative local-error tolerance for adaptive step-doubling control.
    atol:
        Absolute local-error floor for adaptive step-doubling control.
    safety_factor:
        Step-size rescale safety factor in (0, 1] (default 0.9).
    max_step_scale:
        Maximum multiplicative step-size rescale factor per step (default 4.0,
        clamping ``tau_new`` to ``[tau/4, 4*tau]``).
    max_step_attempts:
        Maximum rejected step retries before reporting ``FlowStatus.STEP_FAILED``.
    min_step_size:
        Lower bound on adaptive step size to detect step underflow cleanly.
    max_step_size:
        Optional upper bound on adaptive step size.
    clamp_final_step:
        If True, clamp the final step so integration finishes cleanly at ``l_max``.
    record_history:
        Whether to record intermediate trajectory points along the flow.
    record_stride:
        Record every ``record_stride``-th accepted step (always includes initial and final points).
    record_coefficients:
        Whether to store the coefficient vector h(l) at each recorded point.
    record_order_resolved:
        Whether to store order-resolved ROD histories along the flow.
    """

    l_start: float = 0.0
    l_max: float = 20.0
    step_size: float = 1e-3
    rod_convention: RODConvention = RODConvention.WEIGHTED
    rod_tol: float = 1e-8
    min_ell: float = 0.0
    div_limit: float = 1e2
    rtol: float = 1e-10
    atol: float = 1e-10
    safety_factor: float = 0.9
    max_step_scale: float = 4.0
    max_step_attempts: int = 100
    min_step_size: float = 1e-14
    max_step_size: float | None = None
    clamp_final_step: bool = True
    record_history: bool = True
    record_stride: int = 1
    record_coefficients: bool = True
    record_order_resolved: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.l_start) or not math.isfinite(self.l_max):
            raise ValueError("l_start and l_max must be finite numbers.")
        if self.l_max < self.l_start:
            raise ValueError(f"l_max ({self.l_max}) must be >= l_start ({self.l_start}).")
        if not math.isfinite(self.step_size) or self.step_size <= 0.0:
            raise ValueError(f"step_size must be finite and > 0, got {self.step_size!r}.")
        if not isinstance(self.rod_convention, RODConvention):
            raise TypeError(
                f"rod_convention must be a RODConvention, got {type(self.rod_convention).__name__}."
            )
        if not math.isfinite(self.rod_tol) or self.rod_tol < 0.0:
            raise ValueError(f"rod_tol must be finite and >= 0, got {self.rod_tol!r}.")
        if not math.isfinite(self.min_ell):
            raise ValueError(f"min_ell must be finite, got {self.min_ell!r}.")
        if math.isnan(self.div_limit) or self.div_limit <= 0.0:
            raise ValueError(f"div_limit must be > 0 (or inf), got {self.div_limit!r}.")
        if not math.isfinite(self.rtol) or self.rtol < 0.0:
            raise ValueError(f"rtol must be finite and >= 0, got {self.rtol!r}.")
        if not math.isfinite(self.atol) or self.atol < 0.0:
            raise ValueError(f"atol must be finite and >= 0, got {self.atol!r}.")
        if self.rtol == 0.0 and self.atol == 0.0:
            raise ValueError("At least one of rtol or atol must be strictly positive.")
        if not (0.0 < self.safety_factor <= 1.0):
            raise ValueError(f"safety_factor must be in (0, 1], got {self.safety_factor!r}.")
        if not math.isfinite(self.max_step_scale) or self.max_step_scale <= 1.0:
            raise ValueError(f"max_step_scale must be finite and > 1, got {self.max_step_scale!r}.")
        if isinstance(self.max_step_attempts, bool) or self.max_step_attempts < 1:
            raise ValueError(f"max_step_attempts must be >= 1, got {self.max_step_attempts!r}.")
        if not math.isfinite(self.min_step_size) or self.min_step_size <= 0.0:
            raise ValueError(f"min_step_size must be > 0, got {self.min_step_size!r}.")
        if self.max_step_size is not None and (
            not math.isfinite(self.max_step_size) or self.max_step_size <= 0.0
        ):
            raise ValueError(f"max_step_size must be > 0 when set, got {self.max_step_size!r}.")
        if isinstance(self.record_stride, bool) or self.record_stride < 1:
            raise ValueError(f"record_stride must be an integer >= 1, got {self.record_stride!r}.")


@dataclass
class FlowResult:
    """Structured result of a numerical CUT flow integration."""

    ell_values: np.ndarray
    coefficients_history: np.ndarray | None
    rod_weighted_history: np.ndarray
    rod_rep_history: np.ndarray
    generator_norm_weighted_history: np.ndarray
    rod_weighted_by_order_history: dict[int, np.ndarray]
    rod_rep_by_order_history: dict[int, np.ndarray]
    status: FlowStatus
    accepted_steps: int
    rejected_steps: int
    final_ell: float
    final_coefficients: np.ndarray
    final_rod: RODSnapshot
    rod_convention: RODConvention
    integrator_name: str
    generator_name: str
    truncation_name: str

    @property
    def converged(self) -> bool:
        return self.status is FlowStatus.CONVERGED

    @property
    def diverged(self) -> bool:
        return self.status is FlowStatus.DIVERGED

    @property
    def selected_rod_history(self) -> np.ndarray:
        if self.rod_convention is RODConvention.WEIGHTED:
            return self.rod_weighted_history
        if self.rod_convention is RODConvention.REPRESENTATIVE:
            return self.rod_rep_history
        return self.generator_norm_weighted_history

    @property
    def final_selected_rod(self) -> float:
        return self.final_rod.selected_value(self.rod_convention)


class _TrajectoryRecorder:
    """Internal helper accumulating recorded flow trajectory points cleanly."""

    def __init__(self, rod_calc: RODCalculator, config: FlowConfig) -> None:
        self._rod_calc = rod_calc
        self._config = config
        self._orders = rod_calc.tracked_orders
        self._ells: list[float] = []
        self._coeffs: list[np.ndarray] = []
        self._rod_w: list[float] = []
        self._rod_r: list[float] = []
        self._gen_w: list[float] = []
        self._ord_w: dict[int, list[float]] = {o: [] for o in self._orders}
        self._ord_r: dict[int, list[float]] = {o: [] for o in self._orders}
        self._last_recorded_step: int = -1

    def record(self, step_index: int, ell: float, y: np.ndarray) -> None:
        if step_index == self._last_recorded_step:
            return
        self._last_recorded_step = step_index
        rod_w, rod_r, gen_w = self._rod_calc.compute_fast_totals(y)
        self._ells.append(ell)
        self._rod_w.append(rod_w)
        self._rod_r.append(rod_r)
        self._gen_w.append(gen_w)
        if self._config.record_coefficients:
            self._coeffs.append(y.copy())
        if self._config.record_order_resolved and self._orders:
            ow, orp = self._rod_calc.compute_order_resolved(y)
            for o in self._orders:
                self._ord_w[o].append(ow[o])
                self._ord_r[o].append(orp[o])

    def build_result(
        self,
        *,
        system: BaseFlowEquationSystem,
        integrator_name: str,
        status: FlowStatus,
        accepted_steps: int,
        rejected_steps: int,
        final_ell: float,
        final_y: np.ndarray,
    ) -> FlowResult:
        # Always include final point in history
        self.record(accepted_steps, final_ell, final_y)

        coeffs_hist = (
            np.vstack(self._coeffs)
            if (self._config.record_coefficients and self._coeffs)
            else None
        )
        ord_w_hist = (
            {o: np.array(vals, dtype=np.float64) for o, vals in self._ord_w.items()}
            if self._config.record_order_resolved
            else {}
        )
        ord_r_hist = (
            {o: np.array(vals, dtype=np.float64) for o, vals in self._ord_r.items()}
            if self._config.record_order_resolved
            else {}
        )

        return FlowResult(
            ell_values=np.array(self._ells, dtype=np.float64),
            coefficients_history=coeffs_hist,
            rod_weighted_history=np.array(self._rod_w, dtype=np.float64),
            rod_rep_history=np.array(self._rod_r, dtype=np.float64),
            generator_norm_weighted_history=np.array(self._gen_w, dtype=np.float64),
            rod_weighted_by_order_history=ord_w_hist,
            rod_rep_by_order_history=ord_r_hist,
            status=status,
            accepted_steps=accepted_steps,
            rejected_steps=rejected_steps,
            final_ell=final_ell,
            final_coefficients=final_y.copy(),
            final_rod=self._rod_calc.compute(final_y),
            rod_convention=self._config.rod_convention,
            integrator_name=integrator_name,
            generator_name=system.generator_name,
            truncation_name=system.truncation_name,
        )


class NumericalIntegrator(ABC):
    """Abstract base class for CUT ODE integrators (generator-agnostic)."""

    def __init__(self, backend: str = "python") -> None:
        self._backend = validate_computational_backend(backend)
        if self._backend == "numba":
            # Lazy import only when explicitly requested; raises clear ImportError if missing
            from anharmonic_cut.integrator.numba_kernels import require_numba

            require_numba()

    @property
    def backend(self) -> str:
        """Selected computational backend ('python' or 'numba')."""
        return self._backend

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for this numerical integrator."""

    @abstractmethod
    def integrate(
        self,
        system: BaseFlowEquationSystem,
        y0: Sequence[float] | np.ndarray,
        config: FlowConfig | None = None,
        rod_calculator: RODCalculator | None = None,
    ) -> FlowResult:
        """Integrate dh/dl = f(h) starting from initial vector ``y0``."""

    def integrate_at_coupling(
        self,
        system: BaseFlowEquationSystem,
        g: RealParam,
        config: FlowConfig | None = None,
        omega: RealParam | None = None,
        rod_calculator: RODCalculator | None = None,
    ) -> FlowResult:
        """Convenience wrapper evaluating initial conditions of ``system`` at ``(g, omega)``."""
        y0 = system.initial_values_float(g=g, omega=omega)
        return self.integrate(system, y0, config=config, rod_calculator=rod_calculator)

    @staticmethod
    def _validate_y0(
        system: BaseFlowEquationSystem, y0: Sequence[float] | np.ndarray
    ) -> np.ndarray:
        arr = np.array(y0, dtype=np.float64, copy=True)
        if arr.ndim != 1 or arr.shape[0] != system.num_operators:
            raise ValueError(
                f"Expected initial state vector of length {system.num_operators}, got shape {arr.shape}."
            )
        return arr
