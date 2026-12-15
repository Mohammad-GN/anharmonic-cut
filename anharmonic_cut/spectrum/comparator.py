"""CUT vs. independent Exact Diagonalization (ED) spectrum comparison tools.

Default conventions:
- Canonical operator representation: ``HermitianSymmetry`` (combining Hermitian-conjugate
  monomial pairs; distinct from physical parity symmetry).
- Default ROD stopping/validation convention: ``RODConvention.WEIGHTED`` (accounting for
  full symmetry orbit weights).
- ``IdentitySymmetry`` remains supported for independent representation-invariance tests.

Error separation:
- CUT truncation error is measured as ``E_n^CUT - E_n^ED`` (reported as signed, absolute,
  and relative error).
- ED basis-truncation convergence error ``|E_n^ED(N_final) - E_n^ED(N_prev)|`` is tracked
  and reported strictly separately so the two error sources are never conflated.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from anharmonic_cut.algebra import HermitianSymmetry, Symmetry
from anharmonic_cut.flow import BaseFlowEquationSystem, FlowEquationBuilder
from anharmonic_cut.generators import Generator
from anharmonic_cut.integrator import (
    AdaptiveRKAIntegrator,
    FlowConfig,
    FlowResult,
    FlowStatus,
    NumericalIntegrator,
)
from anharmonic_cut.model import QuarticOscillatorModel
from anharmonic_cut.rod import RODConvention
from anharmonic_cut.spectrum.ed import (
    EDConvergenceResult,
    EDResult,
    ExactDiagonalizationSolver,
)
from anharmonic_cut.spectrum.effective import (
    CUTSpectrumCalculator,
    CUTSpectrumResult,
    EffectiveHamiltonian,
)
from anharmonic_cut.truncations import TruncationScheme


@dataclass(frozen=True)
class LevelComparison:
    """Comparison of a single Fock energy level E_n between CUT and independent ED."""

    level: int
    e_cut: float
    e_ed: float
    signed_error: float
    abs_error: float
    rel_error: float
    ed_cutoff_error: float | None


@dataclass(frozen=True)
class SpectrumComparisonReport:
    """Structured CUT-vs-ED comparison report at a single coupling (omega, g)."""

    omega: float
    g: float
    generator_name: str
    truncation_name: str
    symmetry_name: str
    rod_convention: RODConvention
    cut_valid: bool
    cut_status: FlowStatus | None
    cut_rejection_reason: str | None
    cut_final_ell: float | None
    cut_final_rod_weighted: float
    cut_final_rod_rep: float
    decoupled_max_level: int | None
    ed_n_fock: int
    ed_converged: bool
    ed_max_cutoff_error: float | None
    level_comparisons: tuple[LevelComparison, ...]

    @property
    def max_abs_error(self) -> float | None:
        if not self.cut_valid or not self.level_comparisons:
            return None
        return max(item.abs_error for item in self.level_comparisons)

    @property
    def max_rel_error(self) -> float | None:
        if not self.cut_valid or not self.level_comparisons:
            return None
        return max(item.rel_error for item in self.level_comparisons)

    def by_level(self) -> dict[int, LevelComparison]:
        return {item.level: item for item in self.level_comparisons}

    def format_table(self) -> str:
        header = (
            f"CUT vs ED | {self.generator_name} | {self.truncation_name} | "
            f"{self.symmetry_name} | omega={self.omega}, g={self.g}"
        )
        ed_err_str = (
            f"{self.ed_max_cutoff_error:.2e}"
            if self.ed_max_cutoff_error is not None
            else "n/a"
        )
        meta = (
            f"  CUT: valid={self.cut_valid}, status="
            f"{self.cut_status.value if self.cut_status else 'none'}, "
            f"l_final={self.cut_final_ell}, "
            f"ROD_w={self.cut_final_rod_weighted:.2e}, "
            f"ROD_rep={self.cut_final_rod_rep:.2e}\n"
            f"  ED : N_fock={self.ed_n_fock}, converged={self.ed_converged}, "
            f"max_cutoff_err={ed_err_str}"
        )
        if not self.cut_valid:
            return f"{header}\n{meta}\n  [REJECTED] {self.cut_rejection_reason}"

        lines = [
            header,
            meta,
            f"  {'n':>2} | {'E_CUT':>16} | {'E_ED':>16} | {'Abs Err':>10} | "
            f"{'Rel Err':>10} | {'ED Cut Err':>10}",
            "  " + "-" * 79,
        ]
        for row in self.level_comparisons:
            ed_e = f"{row.ed_cutoff_error:.2e}" if row.ed_cutoff_error is not None else "n/a"
            lines.append(
                f"  {row.level:>2} | {row.e_cut:>16.10f} | {row.e_ed:>16.10f} | "
                f"{row.abs_error:>10.3e} | {row.rel_error:>10.3e} | {ed_e:>10}"
            )
        return "\n".join(lines)


class SpectrumComparator:
    """Compares validated CUT spectra against independently converged ED spectra."""

    def __init__(
        self,
        *,
        ed_solver: ExactDiagonalizationSolver | None = None,
        spectrum_calculator: CUTSpectrumCalculator | None = None,
    ) -> None:
        self._ed_solver = (
            ExactDiagonalizationSolver() if ed_solver is None else ed_solver
        )
        self._spectrum_calculator = (
            CUTSpectrumCalculator(
                residual_rod_tol=1e-6,
                rod_convention=RODConvention.WEIGHTED,
            )
            if spectrum_calculator is None
            else spectrum_calculator
        )

    @property
    def ed_solver(self) -> ExactDiagonalizationSolver:
        return self._ed_solver

    @property
    def spectrum_calculator(self) -> CUTSpectrumCalculator:
        return self._spectrum_calculator

    def compare(
        self,
        cut_result: CUTSpectrumResult,
        ed_result: EDConvergenceResult | EDResult,
        *,
        g: float | None = None,
        omega: float | None = None,
    ) -> SpectrumComparisonReport:
        """Compare a ``CUTSpectrumResult`` with an independent ``EDConvergenceResult`` or ``EDResult``.

        Non-converged or rejected CUT results (``cut_result.valid == False``) never emit
        misleading level errors: ``level_comparisons`` is returned empty along with the
        exact rejection reason.
        """
        w = ed_result.omega if omega is None else float(omega)
        g_val = ed_result.g if g is None else float(g)
        if not math.isclose(w, ed_result.omega, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(
                f"omega mismatch between comparison ({w}) and ED result ({ed_result.omega})."
            )
        if not math.isclose(g_val, ed_result.g, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(
                f"g mismatch between comparison ({g_val}) and ED result ({ed_result.g})."
            )

        if isinstance(ed_result, EDConvergenceResult):
            ed_converged = ed_result.converged
            ed_max_err: float | None = ed_result.max_error
            ed_err_map: dict[int, float | None] = {
                n: err for n, err in ed_result.error_map().items()
            }
        else:
            ed_converged = False
            ed_max_err = None
            ed_err_map = {n: None for n in ed_result.levels}

        if not cut_result.valid or cut_result.energies is None:
            return SpectrumComparisonReport(
                omega=w,
                g=g_val,
                generator_name=cut_result.generator_name,
                truncation_name=cut_result.truncation_name,
                symmetry_name=cut_result.symmetry_name,
                rod_convention=cut_result.rod_convention,
                cut_valid=False,
                cut_status=cut_result.flow_status,
                cut_rejection_reason=cut_result.rejection_reason,
                cut_final_ell=cut_result.final_ell,
                cut_final_rod_weighted=cut_result.residual_rod_weighted,
                cut_final_rod_rep=cut_result.residual_rod_rep,
                decoupled_max_level=cut_result.decoupled_max_level,
                ed_n_fock=ed_result.n_fock,
                ed_converged=ed_converged,
                ed_max_cutoff_error=ed_max_err,
                level_comparisons=(),
            )

        ed_energy_map = ed_result.energy_map()
        rows: list[LevelComparison] = []
        for level, e_cut in zip(cut_result.levels, cut_result.energies):
            if (
                cut_result.decoupled_max_level is not None
                and level > cut_result.decoupled_max_level
            ):
                raise ValueError(
                    f"Level n={level} exceeds decoupled_max_level="
                    f"{cut_result.decoupled_max_level} for {cut_result.generator_name}."
                )
            if level not in ed_energy_map:
                raise ValueError(
                    f"Level n={level} requested in CUT result is missing from ED result "
                    f"(ED levels={ed_result.levels})."
                )
            e_ed = ed_energy_map[level]
            signed_err = e_cut - e_ed
            abs_err = abs(signed_err)
            rel_err = abs_err / abs(e_ed) if e_ed != 0.0 else math.inf
            rows.append(
                LevelComparison(
                    level=level,
                    e_cut=e_cut,
                    e_ed=e_ed,
                    signed_error=signed_err,
                    abs_error=abs_err,
                    rel_error=rel_err,
                    ed_cutoff_error=ed_err_map[level],
                )
            )

        return SpectrumComparisonReport(
            omega=w,
            g=g_val,
            generator_name=cut_result.generator_name,
            truncation_name=cut_result.truncation_name,
            symmetry_name=cut_result.symmetry_name,
            rod_convention=cut_result.rod_convention,
            cut_valid=True,
            cut_status=cut_result.flow_status,
            cut_rejection_reason=None,
            cut_final_ell=cut_result.final_ell,
            cut_final_rod_weighted=cut_result.residual_rod_weighted,
            cut_final_rod_rep=cut_result.residual_rod_rep,
            decoupled_max_level=cut_result.decoupled_max_level,
            ed_n_fock=ed_result.n_fock,
            ed_converged=ed_converged,
            ed_max_cutoff_error=ed_max_err,
            level_comparisons=tuple(rows),
        )

    def compare_flow(
        self,
        system: BaseFlowEquationSystem,
        flow_result: FlowResult,
        ed_result: EDConvergenceResult | EDResult,
        *,
        g: float | None = None,
        omega: float | None = None,
        levels: Sequence[int] | None = None,
    ) -> SpectrumComparisonReport:
        """Extract CUT spectrum from ``flow_result`` and compare against ``ed_result``."""
        effective_h = EffectiveHamiltonian.from_flow_result(system, flow_result)
        cut_result = self._spectrum_calculator.extract(effective_h, levels=levels)
        return self.compare(cut_result, ed_result, g=g, omega=omega)

    def sweep_couplings(
        self,
        model: QuarticOscillatorModel,
        generator: Generator,
        truncation: TruncationScheme,
        g_values: Sequence[float],
        *,
        levels: Sequence[int] | None = None,
        symmetry: Symmetry | None = None,
        integrator: NumericalIntegrator | None = None,
        flow_config: FlowConfig | None = None,
        ed_initial_cutoff: int = 40,
        ed_cutoff_step: int = 20,
        ed_max_cutoff: int = 400,
        ed_tol: float = 1e-10,
    ) -> list[SpectrumComparisonReport]:
        """Build flow equations once, integrate across ``g_values``, and compare with converged ED.

        Defaults to the project's production conventions: ``HermitianSymmetry()``,
        ``RODConvention.WEIGHTED``, and ``AdaptiveRKAIntegrator()``.
        """
        sym = HermitianSymmetry() if symmetry is None else symmetry
        integ = AdaptiveRKAIntegrator() if integrator is None else integrator
        cfg = (
            FlowConfig(
                l_max=20.0,
                step_size=1e-3,
                rod_convention=RODConvention.WEIGHTED,
                rod_tol=1e-8,
                record_history=False,
                record_coefficients=False,
                record_order_resolved=False,
            )
            if flow_config is None
            else flow_config
        )

        system = FlowEquationBuilder().build(
            model=model,
            generator=generator,
            truncation=truncation,
            symmetry=sym,
        )

        omega_val = float(model.omega)
        reports: list[SpectrumComparisonReport] = []
        for g in g_values:
            g_val = float(g)
            flow_res = integ.integrate_at_coupling(
                system, g=g_val, omega=omega_val, config=cfg
            )
            effective_h = EffectiveHamiltonian.from_flow_result(system, flow_res)
            cut_res = self._spectrum_calculator.extract(effective_h, levels=levels)
            ed_res = self._ed_solver.solve_converged(
                omega=omega_val,
                g=g_val,
                levels=cut_res.levels,
                initial_cutoff=ed_initial_cutoff,
                cutoff_step=ed_cutoff_step,
                max_cutoff=ed_max_cutoff,
                tol=ed_tol,
            )
            reports.append(self.compare(cut_res, ed_res, g=g_val, omega=omega_val))
        return reports
