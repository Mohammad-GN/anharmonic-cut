"""Generator-agnostic CUT benchmark runner, symbolic exporter, and raw-constant validator."""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
from pathlib import Path
import platform
import time
from typing import Any

import matplotlib
import numpy as np

from anharmonic_cut.algebra import BosonicMonomial
from anharmonic_cut.benchmark.cache import (
    CACHE_METADATA_FILENAME,
    CACHE_NPZ_FILENAME,
    CACHE_SCHEMA_VERSION,
    CachedBenchmarkData,
    CachedDirectComparison,
    CachedEDData,
    CachedRODTrajectory,
    CachedRunData,
    POINT_STATUS_CONVERGED,
    POINT_STATUS_DIVERGED,
    POINT_STATUS_INTEGRATOR_FAILED,
    POINT_STATUS_INVALID_SPECTRUM,
    POINT_STATUS_L_MAX_REACHED,
    POINT_STATUS_NON_FINITE,
    POINT_STATUS_NOT_RUN,
    VALIDATION_SUMMARY_FILENAME,
    check_output_directory_safety,
    compute_error_arrays,
    has_disconnected_convergence,
    save_benchmark_cache,
)
from anharmonic_cut.benchmark.config import (
    ResolvedBenchmarkConfig,
    ResolvedRunSpec,
    compute_config_fingerprint,
)
from anharmonic_cut.flow import (
    BaseFlowEquationSystem,
    FlowEquationBuilder,
    FlowEquationSystem,
    WegnerFlowEquationSystem,
)
from anharmonic_cut.integrator import FlowConfig, FlowResult, FlowStatus
from anharmonic_cut.model import QuarticOscillatorModel
from anharmonic_cut.rod import RODConvention
from anharmonic_cut.spectrum import (
    CUTSpectrumCalculator,
    CUTSpectrumResult,
    EffectiveHamiltonian,
    ExactDiagonalizationSolver,
)
from anharmonic_cut.truncations import DeepCUTOmaxPruner, OmaxPruningResult

RAW_CONSTANTS_COLUMNS = [
    "contribution_id",
    "run_id",
    "generator",
    "truncation",
    "variant",
    "order",
    "equation_degree",
    "pair_order",
    "triple_order",
    "k",
    "i",
    "j",
    "c",
    "operator_k",
    "operator_i",
    "operator_j",
    "operator_c",
    "coeff_num",
    "coeff_den",
    "coeff_exact",
    "coeff_float",
]

RAW_CONSTANTS_PREAMBLE = [
    "# Unified exact raw commutator constants for CUT flow equations.",
    "# Each row represents a single ordered raw algebraic contribution prior to combining",
    "# swapped input indices into the final symmetrized differential equations.",
    "#",
    "# Bilinear systems (MKU, Reduced; equation_degree = 2):",
    "#   dh_k/dl = sum_{i,j} D_{kij} h_i h_j, where i is the generator slot eta(A_i) and",
    "#   j is the Hamiltonian slot A_j. Ordered pairs (i, j) and (j, i) are retained separately",
    "#   because [eta(A_i), A_j] != [eta(A_j), A_i] in general. pair_order = O_min(i) + O_min(j)",
    "#   (blank for non-perturbative truncations); c, operator_c, and triple_order are blank.",
    "#",
    "# Cubic systems (Wegner; equation_degree = 3):",
    "#   dh_k/dl = sum_{a,b,c} C_{kabc} h_a h_b h_c from [[A_a, A_b], A_c], stored as",
    "#   (i=a in H_d, j=b in H_nd, c=c in H). Ordered triples are retained without merging.",
    "#   triple_order = O_min(a) + O_min(b) + O_min(c) (blank for non-perturbative truncations);",
    "#   pair_order is blank.",
    "#",
    "# Identifiers: run_id uniquely labels the benchmark run; generator, truncation, variant",
    "# ('full' or 'omax_qpN'), and order (overall perturbative truncation order) identify its origin.",
    "# Exact rational values coeff_num/coeff_den (coeff_exact) are the authoritative source of truth.",
    "# Load with Python's csv.DictReader by skipping lines starting with '#'.",
]


def canonical_operator_label(m: int, n: int, orbit_weight: int) -> str:
    def _mono(a: int, b: int) -> str:
        if a == 0 and b == 0:
            return "1"
        parts: list[str] = []
        if a == 1:
            parts.append("a†")
        elif a > 1:
            parts.append(f"(a†)^{a}")
        if b == 1:
            parts.append("a")
        elif b > 1:
            parts.append(f"a^{b}")
        return " ".join(parts)

    primary = _mono(m, n)
    if m != n and orbit_weight == 2:
        return f"{primary} + {_mono(n, m)}"
    return primary


def fraction_str(val: Fraction) -> str:
    return f"{val.numerator}/{val.denominator}" if val.denominator != 1 else str(val.numerator)


def _format_monomial_product(indices: tuple[int, ...]) -> str:
    counts: dict[int, int] = {}
    for idx in indices:
        counts[idx] = counts.get(idx, 0) + 1
    parts: list[str] = []
    for idx, power in counts.items():
        parts.append(f"h_{idx}^{power}" if power > 1 else f"h_{idx}")
    return "*".join(parts)


def format_equation_wrapped(
    system: BaseFlowEquationSystem, k: int, max_line_width: int = 78
) -> str:
    """Format dh_k/dl cleanly with 4-space continuation indentation and exact rationals."""
    lhs = f"dh_{k}/dl = "
    if isinstance(system, FlowEquationSystem):
        terms = [(t.coeff, (t.g0, t.g1)) for t in system.equation_terms(k)]
    elif isinstance(system, WegnerFlowEquationSystem):
        terms = [(t.coeff, t.indices) for t in system.equation_terms(k)]
    else:
        terms = [(t.coeff, t.indices) for t in system.polynomial_terms() if t.k == k]

    if not terms:
        return f"{lhs}0"

    formatted_terms: list[tuple[str, str]] = []
    for coeff, idxs in terms:
        sign = "-" if coeff < 0 else "+"
        body = f"{fraction_str(abs(coeff))}*{_format_monomial_product(idxs)}"
        formatted_terms.append((sign, body))

    lines: list[str] = []
    first_sign, first_body = formatted_terms[0]
    current = f"{lhs}-{first_body}" if first_sign == "-" else f"{lhs}{first_body}"
    for sign, body in formatted_terms[1:]:
        addition = f" {sign} {body}"
        if len(current) + len(addition) > max_line_width:
            lines.append(current)
            current = f"    {sign} {body}"
        else:
            current += addition
    lines.append(current)
    return "\n".join(lines)


def _format_basis_table(
    system: BaseFlowEquationSystem,
    omax_by_new_index: dict[int, int] | None = None,
) -> str:
    header = (
        f"{'idx':>3} | {'Canonical Operator':<26} | {'m':>2} | {'n':>2} | {'type':>4} | "
        f"{'O_min':>5} | {'O_max':>5} | {'deg':>3} | {'band':>4} | {'w':>2} | {'gen':>3} | "
        f"{'c^(0)':>5} | {'c^(V)':>5}"
    )
    sep = "-" * len(header)
    rows = [header, sep]
    for op in system.basis:
        m, n = op.monomial.m, op.monomial.n
        label = canonical_operator_label(m, n, op.orbit_weight)
        op_type = "diag" if op.monomial.is_diagonal else "off"
        omax_str = str(omax_by_new_index[op.index]) if omax_by_new_index is not None else "-"
        rows.append(
            f"{op.index:>3} | {label:<26} | {m:>2} | {n:>2} | {op_type:>4} | "
            f"{op.min_order:>5} | {omax_str:>5} | {op.monomial.degree:>3} | "
            f"{op.monomial.band:>4} | {op.orbit_weight:>2} | {'yes' if op.in_generator else 'no':>3} | "
            f"{fraction_str(op.h0_unit_coeff):>5} | {fraction_str(op.v_unit_coeff):>5}"
        )
    return "\n".join(rows)


def export_equations_txt(
    *,
    run: ResolvedRunSpec,
    system: BaseFlowEquationSystem,
    full_system: BaseFlowEquationSystem,
    omax_result: OmaxPruningResult | None,
    rod_convention: RODConvention,
    out_path: Path,
) -> None:
    """Write self-contained human-readable equation TXT file for bilinear or cubic systems."""
    if isinstance(system, FlowEquationSystem):
        n_raw = system.num_raw_constants
        eq_form = "Bilinear: dh_k/dl = sum_{i,j} D_{kij} h_i h_j = sum_{g0 <= g1} C_{k;g0,g1} h_{g0} h_{g1}"
    elif isinstance(system, WegnerFlowEquationSystem):
        n_raw = system.num_raw_cubic_constants
        eq_form = (
            "Cubic (Wegner): dh_k/dl = sum_{a in H_d, b in H_nd, c in H} C_{kabc} h_a h_b h_c "
            "= sum_{g0 <= g1 <= g2} C_{k;g0,g1,g2} h_{g0} h_{g1} h_{g2}"
        )
    else:
        n_raw = 0
        eq_form = f"Polynomial degree {system.polynomial_degree}"

    lines = [
        f"CUT Flow Equations — {run.run_id}",
        "=" * 78,
        f"Run ID                    : {run.run_id}",
        f"Generator                 : {system.generator_name}",
        f"Generator params          : {run.generator_params}",
        f"Truncation scheme         : {system.truncation_name}",
        f"DeepCUT order             : {run.order if run.order is not None else 'non-order-based'}",
        f"Variant                   : {'O_max-pruned DeepCUT' if run.omax.enabled else 'Full-basis DeepCUT'} ({run.variant})",
        f"Symmetry convention       : {system.symmetry_name}",
        f"ROD convention            : {rod_convention.value}",
        f"Equation structure        : {eq_form}",
        f"Basis operators           : {system.num_operators}",
        f"Raw structure constants   : {n_raw}",
        f"Combined ODE terms        : {system.num_combined_terms}",
    ]

    omax_by_new_idx: dict[int, int] | None = None
    if omax_result is not None:
        old_to_new = omax_result.old_to_new_index
        omax_by_new_idx = {
            new_i: omax_result.omax_values[old_i] for old_i, new_i in old_to_new.items()
        }
        removed_old = [
            old_i for old_i in range(full_system.num_operators) if old_i not in old_to_new
        ]
        removed_labels = [
            f"{old_i}:{canonical_operator_label(full_system.basis[old_i].monomial.m, full_system.basis[old_i].monomial.n, full_system.basis[old_i].orbit_weight)}"
            for old_i in removed_old
        ]
        target_new = [old_to_new[old_i] for old_i in omax_result.target_indices if old_i in old_to_new]
        lines.extend(
            [
                "",
                "DeepCUT O_max Pruning Summary:",
                f"  Target qp / monomials   : {run.omax.to_dict()}",
                f"  Fixed-point iterations  : {omax_result.iterations}",
                f"  Target operator indices : old={list(omax_result.target_indices)}, pruned={target_new}",
                f"  Retained operators      : {system.num_operators} / {full_system.num_operators} (old indices: {list(omax_result.kept_old_indices)})",
                f"  Removed operators       : {len(removed_old)} ({', '.join(removed_labels) if removed_labels else 'none'})",
                f"  Retained combined terms : {system.num_combined_terms} / {full_system.num_combined_terms}",
            ]
        )

    lines.extend(
        [
            "",
            "Initial Hamiltonian decomposition: H(0) = H_0 + g * V (shown at omega = 1),",
            "with initial coefficients h_i(0) = c_i^(0) * omega + c_i^(V) * g / omega^2.",
            "",
            "Operator Basis:",
            _format_basis_table(system, omax_by_new_index=omax_by_new_idx),
            "",
            "Differential Equations:",
            "",
            "\n\n".join(format_equation_wrapped(system, k) for k in range(system.num_operators)),
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def read_raw_constants_csv(csv_path: Path) -> list[dict[str, str]]:
    """Read unified raw_constants.csv while skipping '#' comment preamble lines."""
    with csv_path.open("r", encoding="utf-8") as fh:
        data_lines = [line for line in fh if not line.lstrip().startswith("#") and line.strip()]
    return list(csv.DictReader(data_lines))


def validate_raw_constants_reconstruction(
    raw_csv_path: Path,
    systems_by_run_id: dict[str, BaseFlowEquationSystem],
) -> dict[str, dict[str, object]]:
    """Independently read raw_constants.csv and verify exact rational reconstruction for every run.

    Supports both bilinear systems (equation_degree == 2, summing D_{kij} over sorted (i, j))
    and cubic Wegner systems (equation_degree == 3, summing C_{kabc} over sorted (a, b, c)).
    """
    rows_by_run: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_raw_constants_csv(raw_csv_path):
        rows_by_run[row["run_id"]].append(row)

    results: dict[str, dict[str, object]] = {}
    for run_id, system in systems_by_run_id.items():
        rows = rows_by_run[run_id]
        reconstructed: dict[tuple[int, tuple[int, ...]], Fraction] = defaultdict(Fraction)

        for row in rows:
            deg = int(row["equation_degree"])
            k = int(row["k"])
            i_idx = int(row["i"])
            j_idx = int(row["j"])
            coeff = Fraction(int(row["coeff_num"]), int(row["coeff_den"]))
            if fraction_str(coeff) != row["coeff_exact"]:
                raise ValueError(
                    f"Exact fraction mismatch in raw_constants.csv for {run_id}: "
                    f"{coeff} vs {row['coeff_exact']!r}."
                )
            if deg == 2:
                key_indices = (i_idx, j_idx) if i_idx <= j_idx else (j_idx, i_idx)
            elif deg == 3:
                c_idx = int(row["c"])
                key_indices = tuple(sorted((i_idx, j_idx, c_idx)))
            else:
                raise ValueError(f"Unsupported equation_degree={deg} in raw_constants.csv.")
            reconstructed[(k, key_indices)] += coeff

        reconstructed_nonzero = {key: val for key, val in reconstructed.items() if val != 0}
        expected = {
            (t.k, t.indices): t.coeff for t in system.polynomial_terms()
        }
        exact_match = reconstructed_nonzero == expected
        if not exact_match:
            raise AssertionError(
                f"Exact rational reconstruction FAILED for run_id={run_id!r}!"
            )

        results[run_id] = {
            "generator": system.generator_name,
            "truncation": system.truncation_name,
            "equation_degree": system.polynomial_degree,
            "raw_rows_read": len(rows),
            "reconstructed_combined_terms": len(reconstructed_nonzero),
            "expected_combined_terms": len(expected),
            "exact_rational_match": exact_match,
        }
    return results


@dataclass
class EDPointRecord:
    g: float
    converged: bool
    n_basis: int
    highest_fock_state: int
    energies: dict[int, float] | None
    cutoff_errors: dict[int, float]
    verified_through_max_cutoff: bool


@dataclass
class EDReferenceData:
    omega: float
    cutoffs: tuple[int, ...]
    tol: float
    levels: tuple[int, ...]
    points: tuple[EDPointRecord, ...]

    @property
    def converged_count(self) -> int:
        return sum(1 for p in self.points if p.converged)

    @property
    def unconverged_couplings(self) -> list[float]:
        return [p.g for p in self.points if not p.converged]


@dataclass
class RODTrajectoryData:
    g: float
    status: str
    ell: np.ndarray
    rod_weighted: np.ndarray


@dataclass(frozen=True)
class PointClassification:
    """Explicit physical convergence classification and diagnostics for one (run, g) point."""

    status: str
    is_valid: bool
    termination_reason: str
    reached_l_max: bool
    reached_rod_tol: bool
    reached_div_limit: bool
    is_finite_solution: bool


def classify_flow_point(
    flow_res: FlowResult,
    eff_h: EffectiveHamiltonian,
    cut_res: CUTSpectrumResult | None,
    flow_cfg: FlowConfig,
) -> PointClassification:
    """Classify one numerical CUT flow outcome into an explicit, reliable status.

    Guarantees:
    - Non-finite coefficients or ROD are classified as ``non_finite_solution``.
    - Reaching ``l_max`` without achieving ``ROD < rod_tol`` is ``l_max_reached``
      (never treated as converged).
    - Divergence beyond ``div_limit`` is ``diverged``.
    - Step-size underflow / retry exhaustion is ``integrator_failed``.
    - ``converged`` requires finite coefficients, ``FlowStatus.CONVERGED``, active
      monitor ROD < ``rod_tol``, and a valid finite ``CUTSpectrumResult``.
    """
    coeffs_finite = bool(np.all(np.isfinite(flow_res.final_coefficients)))
    rod_w = float(flow_res.final_rod.rod_weighted)
    mon_rod = float(flow_res.final_selected_rod)
    is_finite = coeffs_finite and math.isfinite(rod_w) and math.isfinite(mon_rod)

    ell_eps = 1e-12 * max(1.0, abs(flow_cfg.l_max))
    reached_l_max = bool(
        flow_res.status is FlowStatus.MAX_ELL_REACHED
        or flow_res.final_ell >= flow_cfg.l_max - ell_eps
    )
    reached_rod_tol = bool(
        is_finite and (flow_res.final_ell >= flow_cfg.min_ell) and (mon_rod < flow_cfg.rod_tol)
    )
    reached_div_limit = bool(is_finite and (mon_rod > flow_cfg.div_limit))

    if not is_finite:
        return PointClassification(
            status=POINT_STATUS_NON_FINITE,
            is_valid=False,
            termination_reason=(
                f"Non-finite state or ROD encountered at ell={flow_res.final_ell:.6g} "
                f"(integrator status={flow_res.status.value})."
            ),
            reached_l_max=reached_l_max,
            reached_rod_tol=False,
            reached_div_limit=False,
            is_finite_solution=False,
        )

    if flow_res.status is FlowStatus.DIVERGED:
        return PointClassification(
            status=POINT_STATUS_DIVERGED,
            is_valid=False,
            termination_reason=(
                f"Monitor {flow_cfg.rod_convention.value}={mon_rod:.3e} exceeded "
                f"div_limit={flow_cfg.div_limit:.3e} at ell={flow_res.final_ell:.6g}."
            ),
            reached_l_max=False,
            reached_rod_tol=False,
            reached_div_limit=True,
            is_finite_solution=True,
        )

    if flow_res.status is FlowStatus.STEP_FAILED:
        return PointClassification(
            status=POINT_STATUS_INTEGRATOR_FAILED,
            is_valid=False,
            termination_reason=(
                f"Integrator {flow_res.integrator_name} failed (step underflow or retry exhaustion) "
                f"at ell={flow_res.final_ell:.6g}, rod_weighted={rod_w:.3e}."
            ),
            reached_l_max=reached_l_max,
            reached_rod_tol=reached_rod_tol,
            reached_div_limit=reached_div_limit,
            is_finite_solution=True,
        )

    if flow_res.status is FlowStatus.MAX_ELL_REACHED:
        return PointClassification(
            status=POINT_STATUS_L_MAX_REACHED,
            is_valid=False,
            termination_reason=(
                f"Reached l_max={flow_cfg.l_max:g} without satisfying "
                f"{flow_cfg.rod_convention.value}={mon_rod:.3e} < rod_tol={flow_cfg.rod_tol:.3e}."
            ),
            reached_l_max=True,
            reached_rod_tol=False,
            reached_div_limit=reached_div_limit,
            is_finite_solution=True,
        )

    # FlowStatus.CONVERGED: verify physical convergence condition and valid spectrum extraction
    if not reached_rod_tol:
        return PointClassification(
            status=POINT_STATUS_INVALID_SPECTRUM,
            is_valid=False,
            termination_reason=(
                f"Integrator reported converged but {flow_cfg.rod_convention.value}={mon_rod:.3e} "
                f">= rod_tol={flow_cfg.rod_tol:.3e}."
            ),
            reached_l_max=reached_l_max,
            reached_rod_tol=False,
            reached_div_limit=reached_div_limit,
            is_finite_solution=True,
        )

    if cut_res is None or (not cut_res.valid) or (cut_res.energies is None):
        reason = (
            cut_res.rejection_reason
            if (cut_res is not None and cut_res.rejection_reason)
            else "No extractable decoupled levels or spectrum validation rejected effective Hamiltonian."
        )
        return PointClassification(
            status=POINT_STATUS_INVALID_SPECTRUM,
            is_valid=False,
            termination_reason=reason,
            reached_l_max=reached_l_max,
            reached_rod_tol=reached_rod_tol,
            reached_div_limit=reached_div_limit,
            is_finite_solution=True,
        )

    if not all(math.isfinite(e) for e in cut_res.energies):
        return PointClassification(
            status=POINT_STATUS_NON_FINITE,
            is_valid=False,
            termination_reason="Extracted CUT energy contained non-finite value.",
            reached_l_max=reached_l_max,
            reached_rod_tol=reached_rod_tol,
            reached_div_limit=reached_div_limit,
            is_finite_solution=False,
        )

    return PointClassification(
        status=POINT_STATUS_CONVERGED,
        is_valid=True,
        termination_reason=(
            f"Converged at ell={flow_res.final_ell:.6g} with "
            f"{flow_cfg.rod_convention.value}={mon_rod:.3e} < {flow_cfg.rod_tol:.3e}."
        ),
        reached_l_max=reached_l_max,
        reached_rod_tol=True,
        reached_div_limit=False,
        is_finite_solution=True,
    )


@dataclass
class RunExecutionResult:
    spec: ResolvedRunSpec
    system: BaseFlowEquationSystem
    full_system: BaseFlowEquationSystem
    omax_result: OmaxPruningResult | None
    equations_file: str
    g_values: tuple[float, ...]
    statuses: tuple[str, ...]
    cut_valid_flags: tuple[bool, ...]
    ell_finals: np.ndarray
    rod_finals: np.ndarray
    energies_by_level: dict[int, np.ndarray]  # NaN where invalid / diverged / undecoupled
    rod_trajectories: tuple[RODTrajectoryData, ...]
    status_counts: dict[str, int]
    last_converged_g: float | None
    first_unsuccessful_g: float | None
    termination_reasons: tuple[str, ...] = field(default_factory=tuple)
    rod_selected_finals: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    generator_norm_finals: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    all_offdiag_finals: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    accepted_steps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    rejected_steps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    reached_l_max: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    reached_rod_tol: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    reached_div_limit: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    is_finite_solution: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    abs_errors_by_level: dict[int, np.ndarray] = field(default_factory=dict)
    rel_errors_pct_by_level: dict[int, np.ndarray] = field(default_factory=dict)
    build_time_seconds: float = 0.0
    integration_time_seconds: float = 0.0


@dataclass
class BenchmarkResult:
    config: ResolvedBenchmarkConfig
    executed_utc: str
    results_dir: Path
    figures_dir: Path
    ed_reference: EDReferenceData
    run_results: dict[str, RunExecutionResult]
    raw_reconstruction: dict[str, dict[str, object]]
    generated_files: list[str]
    config_fingerprint: str = ""
    run_uid: str = ""
    cache_info: dict[str, Any] = field(default_factory=dict)

    def to_cached_data(self) -> CachedBenchmarkData:
        """Convert this in-memory BenchmarkResult into a self-contained CachedBenchmarkData."""
        cfg = self.config
        g_arr = np.asarray(cfg.g_values, dtype=np.float64)
        n_g = g_arr.shape[0]
        ed_conv = np.array([p.converged for p in self.ed_reference.points], dtype=bool)
        ed_nb = np.array([p.n_basis for p in self.ed_reference.points], dtype=np.int64)
        ed_ver = np.array(
            [p.verified_through_max_cutoff for p in self.ed_reference.points], dtype=bool
        )
        ed_e: dict[int, np.ndarray] = {}
        ed_err: dict[int, np.ndarray] = {}
        for lvl in cfg.energy_levels:
            e_vec = np.full(n_g, np.nan, dtype=np.float64)
            u_vec = np.full(n_g, np.nan, dtype=np.float64)
            for idx, pt in enumerate(self.ed_reference.points):
                if pt.converged and pt.energies is not None and lvl in pt.energies:
                    e_vec[idx] = float(pt.energies[lvl])
                if lvl in pt.cutoff_errors:
                    u_vec[idx] = float(pt.cutoff_errors[lvl])
            ed_e[lvl] = e_vec
            ed_err[lvl] = u_vec

        cached_ed = CachedEDData(
            omega=cfg.omega,
            cutoffs=cfg.ed_cutoffs,
            tol=cfg.ed_tol,
            levels=cfg.energy_levels,
            g_values=g_arr,
            converged=ed_conv,
            n_basis=ed_nb,
            verified_through_max=ed_ver,
            energies_by_level=ed_e,
            cutoff_errors_by_level=ed_err,
        )

        run_uid_val = self.run_uid or f"{cfg.output_name}_{self.executed_utc}"
        fp_val = self.config_fingerprint or compute_config_fingerprint(cfg.raw_config_snapshot)

        cached_runs: dict[str, CachedRunData] = {}
        for run_id, res in self.run_results.items():
            n_raw = (
                res.system.num_raw_constants
                if isinstance(res.system, FlowEquationSystem)
                else (
                    res.system.num_raw_cubic_constants
                    if isinstance(res.system, WegnerFlowEquationSystem)
                    else 0
                )
            )
            omax_info: dict[str, Any] = res.spec.omax.to_dict()
            if res.omax_result is not None:
                removed_old = [
                    i
                    for i in range(res.full_system.num_operators)
                    if i not in res.omax_result.old_to_new_index
                ]
                omax_info = {
                    **omax_info,
                    "iterations": res.omax_result.iterations,
                    "retained_operators": res.system.num_operators,
                    "removed_operators": len(removed_old),
                    "full_operators": res.full_system.num_operators,
                    "retained_combined_terms": res.system.num_combined_terms,
                    "full_combined_terms": res.full_system.num_combined_terms,
                }

            abs_errs = res.abs_errors_by_level
            rel_errs = res.rel_errors_pct_by_level
            if not abs_errs or not rel_errs:
                abs_errs, rel_errs = compute_error_arrays(
                    cut_energies_by_level=res.energies_by_level,
                    cut_valid_flags=np.asarray(res.cut_valid_flags, dtype=bool),
                    ed_reference=cached_ed,
                    energy_levels=cfg.energy_levels,
                )

            cached_runs[run_id] = CachedRunData(
                run_id=run_id,
                display_label=res.spec.display_label,
                source=res.spec.source,
                comparison_group=res.spec.comparison_group,
                omax_pair_key=res.spec.omax_pair_key,
                generator_name=res.system.generator_name,
                generator_type=res.spec.generator_type,
                generator_stability=res.spec.generator_stability,
                truncation_name=res.system.truncation_name,
                truncation_type=res.spec.truncation_type,
                truncation_stability=res.spec.truncation_stability,
                is_experimental=res.spec.is_experimental,
                order=res.spec.order,
                variant=res.spec.variant,
                omax_info=omax_info,
                decoupled_max_level=res.spec.decoupled_max_level,
                num_operators=res.system.num_operators,
                num_raw_constants=n_raw,
                num_combined_terms=res.system.num_combined_terms,
                g_values=g_arr,
                statuses=res.statuses,
                termination_reasons=res.termination_reasons or tuple("" for _ in res.statuses),
                cut_valid_flags=np.asarray(res.cut_valid_flags, dtype=bool),
                ell_finals=res.ell_finals,
                rod_finals=res.rod_finals,
                rod_selected_finals=(
                    res.rod_selected_finals if res.rod_selected_finals.size == n_g else res.rod_finals
                ),
                generator_norm_finals=(
                    res.generator_norm_finals if res.generator_norm_finals.size == n_g else res.rod_finals
                ),
                all_offdiag_finals=(
                    res.all_offdiag_finals if res.all_offdiag_finals.size == n_g else res.rod_finals
                ),
                accepted_steps=(
                    res.accepted_steps if res.accepted_steps.size == n_g else np.zeros(n_g, dtype=np.int64)
                ),
                rejected_steps=(
                    res.rejected_steps if res.rejected_steps.size == n_g else np.zeros(n_g, dtype=np.int64)
                ),
                reached_l_max=(
                    res.reached_l_max if res.reached_l_max.size == n_g else np.zeros(n_g, dtype=bool)
                ),
                reached_rod_tol=(
                    res.reached_rod_tol
                    if res.reached_rod_tol.size == n_g
                    else np.asarray(res.cut_valid_flags, dtype=bool)
                ),
                reached_div_limit=(
                    res.reached_div_limit if res.reached_div_limit.size == n_g else np.zeros(n_g, dtype=bool)
                ),
                is_finite_solution=(
                    res.is_finite_solution
                    if res.is_finite_solution.size == n_g
                    else np.ones(n_g, dtype=bool)
                ),
                energies_by_level=res.energies_by_level,
                abs_errors_by_level=abs_errs,
                rel_errors_pct_by_level=rel_errs,
                rod_trajectories=tuple(
                    CachedRODTrajectory(
                        g=t.g, status=t.status, ell=t.ell, rod_weighted=t.rod_weighted
                    )
                    for t in res.rod_trajectories
                ),
                status_counts=res.status_counts,
                last_converged_g=res.last_converged_g,
                first_unsuccessful_g=res.first_unsuccessful_g,
                build_time_seconds=res.build_time_seconds,
                integration_time_seconds=res.integration_time_seconds,
                source_run_uid=run_uid_val,
                source_config_fingerprint=fp_val,
            )

        return CachedBenchmarkData(
            schema_version=CACHE_SCHEMA_VERSION,
            run_uid=run_uid_val,
            created_utc=self.executed_utc,
            output_name=cfg.output_name,
            config_fingerprint=fp_val,
            results_dir=self.results_dir,
            figures_dir=self.figures_dir,
            omega=cfg.omega,
            g_min=cfg.g_min,
            g_max=cfg.g_max,
            g_step=cfg.g_step,
            energy_levels=cfg.energy_levels,
            rod_convention=cfg.rod_convention.value,
            rod_tol=cfg.rod_flow_config.rod_tol,
            div_limit=cfg.rod_flow_config.div_limit,
            energy_inset_enabled=cfg.energy_inset_enabled,
            energy_inset_g_range=cfg.energy_inset_g_range,
            convergence_policy=cfg.convergence_policy,
            generate_error_plots=cfg.generate_error_plots,
            error_y_scale=cfg.error_y_scale,
            figure_format=cfg.figure_format,
            png_dpi=cfg.png_dpi,
            use_tex=cfg.use_tex,
            plot_style=dict(cfg.plot_style),
            plot_selection=dict(cfg.plot_selection),
            figure_count_warning_threshold=cfg.figure_count_warning_threshold,
            direct_comparisons=tuple(
                CachedDirectComparison(name=dc.name, members=dc.members)
                for dc in cfg.direct_comparisons
            ),
            ed_reference=cached_ed,
            run_results=cached_runs,
            metadata={
                "environment": {
                    "python_version": platform.python_version(),
                    "platform": platform.platform(),
                    "numpy_version": np.__version__,
                    "matplotlib_version": matplotlib.__version__,
                },
                "numerical_settings": {
                    "integrator": cfg.integrator_type,
                    "computational_backend": cfg.computational_backend,
                    "symmetry": cfg.symmetry_name,
                    "l_start": cfg.energy_flow_config.l_start,
                    "l_max": cfg.energy_flow_config.l_max,
                    "rtol": cfg.energy_flow_config.rtol,
                    "atol": cfg.energy_flow_config.atol,
                    "spectrum_residual_rod_tol": cfg.spectrum_residual_rod_tol,
                },
            },
        )


class BenchmarkRunner:
    """Executes a validated ResolvedBenchmarkConfig across any supported generators and truncations."""

    def __init__(self, package_root: Path | None = None) -> None:
        self._package_root = (
            Path(__file__).resolve().parents[2] if package_root is None else package_root
        )

    def _run_ed_reference(self, cfg: ResolvedBenchmarkConfig) -> EDReferenceData:
        ed_solver = ExactDiagonalizationSolver()
        points: list[EDPointRecord] = []
        max_n = cfg.ed_cutoffs[-1]

        for g in cfg.g_values:
            conv = ed_solver.check_convergence(
                omega=cfg.omega,
                g=g,
                cutoffs=cfg.ed_cutoffs,
                levels=cfg.energy_levels,
                tol=cfg.ed_tol,
            )
            selected_step = None
            verified = False
            final_step = conv.history[-1]
            for idx in range(1, len(conv.history)):
                step = conv.history[idx]
                assert step.max_diff is not None
                if step.max_diff <= cfg.ed_tol:
                    subsequent_ok = all(
                        (s.max_diff is not None and s.max_diff <= cfg.ed_tol)
                        for s in conv.history[idx:]
                    )
                    drift_to_max = max(
                        abs(final_step.energies[pos] - step.energies[pos])
                        for pos in range(len(cfg.energy_levels))
                    )
                    if subsequent_ok and drift_to_max <= cfg.ed_tol:
                        selected_step = step
                        verified = True
                        break

            if selected_step is not None and verified:
                assert selected_step.per_level_diff is not None
                points.append(
                    EDPointRecord(
                        g=g,
                        converged=True,
                        n_basis=selected_step.n_fock,
                        highest_fock_state=selected_step.n_fock - 1,
                        energies=dict(zip(cfg.energy_levels, selected_step.energies)),
                        cutoff_errors=dict(zip(cfg.energy_levels, selected_step.per_level_diff)),
                        verified_through_max_cutoff=True,
                    )
                )
            else:
                assert final_step.per_level_diff is not None
                points.append(
                    EDPointRecord(
                        g=g,
                        converged=False,
                        n_basis=max_n,
                        highest_fock_state=max_n - 1,
                        energies=None,
                        cutoff_errors=dict(zip(cfg.energy_levels, final_step.per_level_diff)),
                        verified_through_max_cutoff=False,
                    )
                )

        return EDReferenceData(
            omega=cfg.omega,
            cutoffs=cfg.ed_cutoffs,
            tol=cfg.ed_tol,
            levels=cfg.energy_levels,
            points=tuple(points),
        )

    def _build_system_for_run(
        self,
        model: QuarticOscillatorModel,
        cfg: ResolvedBenchmarkConfig,
        run: ResolvedRunSpec,
        builder: FlowEquationBuilder,
        full_cache: dict[tuple[str, str], BaseFlowEquationSystem],
    ) -> tuple[BaseFlowEquationSystem, BaseFlowEquationSystem, OmaxPruningResult | None]:
        cache_key = (run.generator.name, run.truncation.name)
        if cache_key not in full_cache:
            full_cache[cache_key] = builder.build(
                model=model,
                generator=run.generator,
                truncation=run.truncation,
                symmetry=cfg.symmetry,
            )
        full_system = full_cache[cache_key]

        if not run.omax.enabled:
            return full_system, full_system, None

        assert run.omax.max_order is not None
        if run.omax.target_qp is not None:
            pruner = DeepCUTOmaxPruner(
                max_order=run.omax.max_order, target_qp=run.omax.target_qp
            )
        else:
            assert run.omax.target_monomials is not None
            pruner = DeepCUTOmaxPruner(
                max_order=run.omax.max_order,
                target_monomials=[BosonicMonomial(m, n) for m, n in run.omax.target_monomials],
            )
        omax_res = pruner.prune(full_system)
        return omax_res.pruned_system, full_system, omax_res

    def _collect_raw_rows(
        self,
        *,
        run: ResolvedRunSpec,
        system: BaseFlowEquationSystem,
        start_id: int,
    ) -> list[dict[str, object]]:
        op_labels = {
            op.index: canonical_operator_label(op.monomial.m, op.monomial.n, op.orbit_weight)
            for op in system.basis
        }
        rows: list[dict[str, object]] = []
        cid = start_id
        order_field: object = run.order if run.order is not None else ""

        if isinstance(system, FlowEquationSystem):
            for entry in system.raw_constants:
                cid += 1
                rows.append(
                    {
                        "contribution_id": cid,
                        "run_id": run.run_id,
                        "generator": system.generator_name,
                        "truncation": system.truncation_name,
                        "variant": run.variant,
                        "order": order_field,
                        "equation_degree": 2,
                        "pair_order": entry.order if system.is_perturbative else "",
                        "triple_order": "",
                        "k": entry.k,
                        "i": entry.i,
                        "j": entry.j,
                        "c": "",
                        "operator_k": op_labels[entry.k],
                        "operator_i": op_labels[entry.i],
                        "operator_j": op_labels[entry.j],
                        "operator_c": "",
                        "coeff_num": entry.coeff.numerator,
                        "coeff_den": entry.coeff.denominator,
                        "coeff_exact": fraction_str(entry.coeff),
                        "coeff_float": float(entry.coeff),
                    }
                )
        elif isinstance(system, WegnerFlowEquationSystem):
            for entry in system.raw_cubic_constants:
                cid += 1
                rows.append(
                    {
                        "contribution_id": cid,
                        "run_id": run.run_id,
                        "generator": system.generator_name,
                        "truncation": system.truncation_name,
                        "variant": run.variant,
                        "order": order_field,
                        "equation_degree": 3,
                        "pair_order": "",
                        "triple_order": entry.order if system.is_perturbative else "",
                        "k": entry.k,
                        "i": entry.a,
                        "j": entry.b,
                        "c": entry.c,
                        "operator_k": op_labels[entry.k],
                        "operator_i": op_labels[entry.a],
                        "operator_j": op_labels[entry.b],
                        "operator_c": op_labels[entry.c],
                        "coeff_num": entry.coeff.numerator,
                        "coeff_den": entry.coeff.denominator,
                        "coeff_exact": fraction_str(entry.coeff),
                        "coeff_float": float(entry.coeff),
                    }
                )
        return rows

    def _write_optional_plot_csvs(
        self,
        *,
        out_root: Path,
        cfg: ResolvedBenchmarkConfig,
        ed_ref: EDReferenceData,
        run_results: dict[str, RunExecutionResult],
    ) -> list[str]:
        """Export energy_curves.csv and rod_curves.csv ONLY when SAVE_PLOT_DATA=True."""
        energy_rows: list[dict[str, object]] = []
        for pt in ed_ref.points:
            energy_rows.append(
                {
                    "g": pt.g,
                    "run_id": "ED",
                    "method": "ED",
                    "generator": "",
                    "truncation": "",
                    "variant": "",
                    "order": "",
                    "status": "converged" if pt.converged else "unconverged",
                    "ell_final": "",
                    "rod_final": "",
                    "N_basis": pt.n_basis,
                    "E0": "" if pt.energies is None else pt.energies.get(0, ""),
                    "E1": "" if pt.energies is None else pt.energies.get(1, ""),
                }
            )
        for run_id, res in run_results.items():
            for idx, g in enumerate(res.g_values):
                e0 = res.energies_by_level[0][idx] if 0 in res.energies_by_level else np.nan
                e1 = res.energies_by_level[1][idx] if 1 in res.energies_by_level else np.nan
                energy_rows.append(
                    {
                        "g": g,
                        "run_id": run_id,
                        "method": res.spec.generator_type,
                        "generator": res.system.generator_name,
                        "truncation": res.system.truncation_name,
                        "variant": res.spec.variant,
                        "order": "" if res.spec.order is None else res.spec.order,
                        "status": res.statuses[idx],
                        "ell_final": float(res.ell_finals[idx]),
                        "rod_final": float(res.rod_finals[idx]),
                        "N_basis": "",
                        "E0": "" if np.isnan(e0) else float(e0),
                        "E1": "" if np.isnan(e1) else float(e1),
                    }
                )

        energy_csv = out_root / "energy_curves.csv"
        with energy_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(energy_rows[0].keys()))
            writer.writeheader()
            writer.writerows(energy_rows)

        rod_rows: list[dict[str, object]] = []
        for run_id, res in run_results.items():
            for traj in res.rod_trajectories:
                for pt_i in range(traj.ell.shape[0]):
                    rod_rows.append(
                        {
                            "run_id": run_id,
                            "generator": res.system.generator_name,
                            "order": "" if res.spec.order is None else res.spec.order,
                            "variant": res.spec.variant,
                            "g": traj.g,
                            "ell": float(traj.ell[pt_i]),
                            "rod_weighted": float(traj.rod_weighted[pt_i]),
                            "status": traj.status,
                            "point_index": pt_i,
                        }
                    )

        rod_csv = out_root / "rod_curves.csv"
        with rod_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "run_id",
                    "generator",
                    "order",
                    "variant",
                    "g",
                    "ell",
                    "rod_weighted",
                    "status",
                    "point_index",
                ],
            )
            writer.writeheader()
            writer.writerows(rod_rows)

        return ["energy_curves.csv", "rod_curves.csv"]

    def _write_output_readmes(
        self,
        *,
        out_root: Path,
        eq_dir: Path,
        cfg: ResolvedBenchmarkConfig,
        run_results: dict[str, RunExecutionResult],
    ) -> None:
        has_cubic = any(
            isinstance(res.system, WegnerFlowEquationSystem) for res in run_results.values()
        )
        eq_list = "\n".join(
            f"- `{res.equations_file}` — {res.system.generator_name}, {res.system.truncation_name} ({res.spec.variant})"
            for res in run_results.values()
        )
        optional_note = (
            "- `energy_curves.csv` and `rod_curves.csv` — optional human-readable curve CSVs (`SAVE_PLOT_DATA = True`).\n"
            if cfg.save_plot_data
            else "- Human-readable curve CSV exports are disabled by default (`SAVE_PLOT_DATA = False`); compact numerical data is always stored in `benchmark_results.npz` for fast plot-only regeneration.\n"
        )

        bench_readme = f"""# Benchmark Output (`results/{cfg.output_name}/`)

Generated automatically by `scripts/run_benchmark.py` from `benchmark_config.py`.
Regenerate figures without recomputing CUT or ED using `python3 scripts/plot_benchmark.py`.

## Files

- `config.json` — requested model, coupling grid, generator, truncation, Omax, integration, ED, convergence policy, and figure configuration.
- `manifest.json` — actual execution record: UTC timestamp, config fingerprint, software versions, generated files, run convergence counts, ED summary, exact-rational raw-constant validation results, cache size, and figure status.
- `benchmark_results.npz` — compact compressed binary numerical cache (couplings, energies, statuses, termination diagnostics, ED reference, absolute/relative errors, and offset-packed ROD histories).
- `cache_metadata.json` — cache schema version, configuration fingerprint, run identity, software/numerical settings, and per-run descriptors.
- `validation_summary.json` — concise quantitative CUT-vs-ED error summaries (`max_abs_error`, `rms_abs_error`, `max_rel_error_pct`, `mean_rel_error_pct`), convergence fractions, and separate ED cutoff uncertainties.
{optional_note}- `flow_equations/raw_constants.csv` — unified exact ordered raw commutator constants (with `#` preamble comments).
- `flow_equations/README.md` — mathematical conventions and column-by-column data dictionary for `raw_constants.csv`.
{eq_list}

## Conventions

- Symmetry: `{cfg.symmetry_name}`
- Hamiltonian ROD norm: `{cfg.rod_convention.value}` (actual off-diagonal Hamiltonian norm; distinct from Wegner's generator norm).
- Convergence policy: `{cfg.convergence_policy}`
- Exact harmonic limit ($g = 0$): included in energy calculations ($E_0 = \\omega/2$, $E_1 = 3\\omega/2$), excluded from logarithmic ROD plots because $\\mathrm{{ROD}}(0) \\equiv 0$.
"""
        (out_root / "README.md").write_text(bench_readme, encoding="utf-8")

        cubic_note = (
            "For cubic Wegner systems (`equation_degree = 3`), ordered triples `(i=a in H_d, j=b in H_nd, c=c in H)` "
            "from `[[A_a, A_b], A_c]` are combined by summing `C_{kabc}` over all ordered triples sharing the same "
            "sorted multiset `(g0, g1, g2) = tuple(sorted((a, b, c)))`."
            if has_cubic
            else "The unified schema also supports cubic Wegner systems (`equation_degree = 3`, using `i=a`, `j=b`, `c=c`, and `triple_order`)."
        )

        eq_readme = f"""# Flow Equations and Unified Raw Commutator Constants (`flow_equations/`)

This directory contains the self-contained human-readable flow equation TXT files and the single consolidated exact raw commutator table `raw_constants.csv`.

## Reading `raw_constants.csv`

`raw_constants.csv` begins with `#`-prefixed explanatory comment lines followed immediately by the CSV header:

```python
import csv

with open("raw_constants.csv", encoding="utf-8") as fh:
    rows = list(csv.DictReader(line for line in fh if not line.lstrip().startswith("#") and line.strip()))
```

## Exact Reconstruction Rule

- **Bilinear systems (`equation_degree = 2`, MKU and Reduced):**
  - Diagonal pair ($i = j$): $C_{{k;\\,i,i}} = D_{{k,i,i}}$.
  - Off-diagonal pair ($i < j$): $C_{{k;\\,i,j}} = D_{{k,i,j}} + D_{{k,j,i}}$ (omitting exact zero sums).
  - Ordered pairs $(i, j)$ and $(j, i)$ are preserved separately because $[\\eta(A_i), A_j] \\neq [\\eta(A_j), A_i]$ in general.
- **Cubic systems (`equation_degree = 3`, Wegner):**
  - {cubic_note}

## Column-by-Column Data Dictionary (`raw_constants.csv`)

| Column | Role | Interpretation |
|---|---|---|
| `contribution_id` | Provenance ID | Sequential positive integer across all rows. |
| `run_id` | Run identifier | Matches the corresponding equation TXT file and `manifest.json` entry. |
| `generator` | Generator name | Exact generator identifier (`MKU`, `Reduced(qp=...)`, `Wegner(...)`). |
| `truncation` | Truncation name | Exact truncation identifier (including DeepCUT Omax when pruned). |
| `variant` | Variant label | `full` for unpruned runs or `omax_qpN` for Omax-pruned runs. |
| `order` | Truncation order | Overall perturbative truncation order of the run (blank for non-perturbative schemes). |
| `equation_degree` | Polynomial degree | `2` for bilinear MKU/Reduced; `3` for cubic Wegner. |
| `pair_order` | Perturbative pair order | $O_{{\\min}}(i) + O_{{\\min}}(j)$ for perturbative bilinear rows (blank otherwise). |
| `triple_order` | Perturbative triple order | $O_{{\\min}}(a) + O_{{\\min}}(b) + O_{{\\min}}(c)$ for perturbative cubic rows (blank otherwise). |
| `k` | Output operator index | Equation index `dh_k/dl` in the run's operator basis. |
| `i` | First input index | Generator slot $A_i$ (bilinear) or diagonal $A_a \\in H_d$ (Wegner). |
| `j` | Second input index | Hamiltonian slot $A_j$ (bilinear) or off-diagonal $A_b \\in H_{{nd}}$ (Wegner). |
| `c` | Third input index | Hamiltonian slot $A_c \\in H$ for Wegner (blank for bilinear). |
| `operator_k`, `operator_i`, `operator_j`, `operator_c` | Canonical operator labels | Human-readable normal-ordered representations (`operator_c` blank for bilinear). |
| `coeff_num`, `coeff_den`, `coeff_exact` | Exact rational coefficient | Authoritative reduced fraction `coeff_num / coeff_den`. |
| `coeff_float` | Floating-point value | IEEE 754 `float64` convenience value. |
"""
        (eq_dir / "README.md").write_text(eq_readme, encoding="utf-8")

    def run(
        self,
        cfg: ResolvedBenchmarkConfig,
        *,
        results_root: Path | None = None,
        figures_root: Path | None = None,
        overwrite: bool = False,
    ) -> BenchmarkResult:
        out_root = (
            self._package_root / "results" / cfg.output_name
            if results_root is None
            else results_root
        )
        fig_root = (
            self._package_root / "figures" / cfg.output_name
            if figures_root is None
            else figures_root
        )

        # Enforce safe output-directory policy BEFORE any computation or file write
        config_fingerprint = compute_config_fingerprint(cfg.raw_config_snapshot)
        check_output_directory_safety(out_root, config_fingerprint, overwrite=overwrite)

        eq_dir = out_root / "flow_equations"
        out_root.mkdir(parents=True, exist_ok=True)
        eq_dir.mkdir(parents=True, exist_ok=True)
        fig_root.mkdir(parents=True, exist_ok=True)

        executed_utc = datetime.now(timezone.utc).isoformat()
        run_uid = f"{cfg.output_name}_{executed_utc.replace(':', '').replace('-', '')[:15]}_{config_fingerprint[:8]}"
        (out_root / "config.json").write_text(
            json.dumps(cfg.raw_config_snapshot, indent=2), encoding="utf-8"
        )

        # 1. Independent ED reference across the configured coupling grid
        ed_ref = self._run_ed_reference(cfg)
        g_arr = np.asarray(cfg.g_values, dtype=np.float64)
        n_g = g_arr.shape[0]
        ed_cached = CachedEDData(
            omega=cfg.omega,
            cutoffs=cfg.ed_cutoffs,
            tol=cfg.ed_tol,
            levels=cfg.energy_levels,
            g_values=g_arr,
            converged=np.array([p.converged for p in ed_ref.points], dtype=bool),
            n_basis=np.array([p.n_basis for p in ed_ref.points], dtype=np.int64),
            verified_through_max=np.array(
                [p.verified_through_max_cutoff for p in ed_ref.points], dtype=bool
            ),
            energies_by_level={
                lvl: np.array(
                    [
                        float(p.energies[lvl])
                        if (p.converged and p.energies is not None and lvl in p.energies)
                        else np.nan
                        for p in ed_ref.points
                    ],
                    dtype=np.float64,
                )
                for lvl in cfg.energy_levels
            },
            cutoff_errors_by_level={
                lvl: np.array(
                    [float(p.cutoff_errors.get(lvl, np.nan)) for p in ed_ref.points],
                    dtype=np.float64,
                )
                for lvl in cfg.energy_levels
            },
        )

        # 2. Build symbolic systems, apply Omax where configured, export TXT & raw constants
        model = QuarticOscillatorModel(omega=cfg.omega_exact)
        builder = FlowEquationBuilder()
        spec_calc = CUTSpectrumCalculator(
            residual_rod_tol=cfg.spectrum_residual_rod_tol,
            rod_convention=cfg.rod_convention,
        )

        full_cache: dict[tuple[str, str], BaseFlowEquationSystem] = {}
        systems_by_run_id: dict[str, BaseFlowEquationSystem] = {}
        raw_rows: list[dict[str, object]] = []
        run_results: dict[str, RunExecutionResult] = {}
        generated_files: list[str] = [
            "config.json",
            "manifest.json",
            CACHE_NPZ_FILENAME,
            CACHE_METADATA_FILENAME,
            VALIDATION_SUMMARY_FILENAME,
            "README.md",
            "flow_equations/README.md",
            "flow_equations/raw_constants.csv",
        ]

        for run in cfg.runs:
            t_build_0 = time.perf_counter()
            system, full_system, omax_res = self._build_system_for_run(
                model, cfg, run, builder, full_cache
            )
            build_dt = time.perf_counter() - t_build_0
            systems_by_run_id[run.run_id] = system

            eq_rel = f"flow_equations/{run.run_id}_equations.txt"
            export_equations_txt(
                run=run,
                system=system,
                full_system=full_system,
                omax_result=omax_res,
                rod_convention=cfg.rod_convention,
                out_path=out_root / eq_rel,
            )
            generated_files.append(eq_rel)

            raw_rows.extend(
                self._collect_raw_rows(run=run, system=system, start_id=len(raw_rows))
            )

            # Determine valid extractable energy levels (strictly <= qp for Reduced(qp))
            extract_levels = tuple(
                lvl
                for lvl in cfg.energy_levels
                if run.decoupled_max_level is None or lvl <= run.decoupled_max_level
            )

            t_int_0 = time.perf_counter()
            statuses: list[str] = []
            term_reasons: list[str] = []
            valid_flags: list[bool] = []
            ell_finals = np.empty(n_g, dtype=np.float64)
            rod_finals = np.empty(n_g, dtype=np.float64)
            rod_selected_finals = np.empty(n_g, dtype=np.float64)
            gen_norm_finals = np.empty(n_g, dtype=np.float64)
            all_offdiag_finals = np.empty(n_g, dtype=np.float64)
            acc_steps = np.empty(n_g, dtype=np.int64)
            rej_steps = np.empty(n_g, dtype=np.int64)
            reached_l_max = np.empty(n_g, dtype=bool)
            reached_rod_tol = np.empty(n_g, dtype=bool)
            reached_div_limit = np.empty(n_g, dtype=bool)
            is_finite_sol = np.empty(n_g, dtype=bool)
            energies_by_level = {
                lvl: np.full(n_g, np.nan, dtype=np.float64) for lvl in cfg.energy_levels
            }
            status_counts: dict[str, int] = {}
            last_conv_g: float | None = None
            first_fail_g: float | None = None

            for idx, g in enumerate(cfg.g_values):
                flow_res = cfg.integrator.integrate_at_coupling(
                    system, g=g, omega=cfg.omega, config=cfg.energy_flow_config
                )
                eff_h = EffectiveHamiltonian.from_flow_result(system, flow_res)
                if extract_levels:
                    cut_res = spec_calc.extract(eff_h, levels=extract_levels)
                else:
                    cut_res = None

                cls = classify_flow_point(flow_res, eff_h, cut_res, cfg.energy_flow_config)
                statuses.append(cls.status)
                term_reasons.append(cls.termination_reason)
                valid_flags.append(cls.is_valid)
                status_counts[cls.status] = status_counts.get(cls.status, 0) + 1
                ell_finals[idx] = float(flow_res.final_ell)
                # Always report actual Hamiltonian off-diagonal ROD (RODConvention.WEIGHTED)
                rod_finals[idx] = float(flow_res.final_rod.rod_weighted)
                rod_selected_finals[idx] = float(flow_res.final_selected_rod)
                gen_norm_finals[idx] = float(flow_res.final_rod.generator_norm_weighted)
                all_offdiag_finals[idx] = float(eff_h.residual_all_offdiag_weighted)
                acc_steps[idx] = int(flow_res.accepted_steps)
                rej_steps[idx] = int(flow_res.rejected_steps)
                reached_l_max[idx] = cls.reached_l_max
                reached_rod_tol[idx] = cls.reached_rod_tol
                reached_div_limit[idx] = cls.reached_div_limit
                is_finite_sol[idx] = cls.is_finite_solution

                if cls.is_valid and cut_res is not None and cut_res.energies is not None:
                    last_conv_g = g
                    for lvl, val in zip(cut_res.levels, cut_res.energies):
                        energies_by_level[lvl][idx] = val
                elif first_fail_g is None:
                    first_fail_g = g

            # Integrate exact configured ROD trajectories
            rod_trajs: list[RODTrajectoryData] = []
            for g_rod in run.rod_couplings:
                flow_rod = cfg.integrator.integrate_at_coupling(
                    system, g=g_rod, omega=cfg.omega, config=cfg.rod_flow_config
                )
                eff_rod = EffectiveHamiltonian.from_flow_result(system, flow_rod)
                rod_cut = spec_calc.extract(eff_rod, levels=extract_levels) if extract_levels else None
                rod_cls = classify_flow_point(flow_rod, eff_rod, rod_cut, cfg.rod_flow_config)
                rod_trajs.append(
                    RODTrajectoryData(
                        g=g_rod,
                        status=rod_cls.status,
                        ell=flow_rod.ell_values.copy(),
                        rod_weighted=flow_rod.rod_weighted_history.copy(),
                    )
                )
            int_dt = time.perf_counter() - t_int_0

            abs_errs, rel_errs_pct = compute_error_arrays(
                cut_energies_by_level=energies_by_level,
                cut_valid_flags=np.asarray(valid_flags, dtype=bool),
                ed_reference=ed_cached,
                energy_levels=cfg.energy_levels,
            )

            run_results[run.run_id] = RunExecutionResult(
                spec=run,
                system=system,
                full_system=full_system,
                omax_result=omax_res,
                equations_file=eq_rel,
                g_values=cfg.g_values,
                statuses=tuple(statuses),
                cut_valid_flags=tuple(valid_flags),
                ell_finals=ell_finals,
                rod_finals=rod_finals,
                energies_by_level=energies_by_level,
                rod_trajectories=tuple(rod_trajs),
                status_counts=status_counts,
                last_converged_g=last_conv_g,
                first_unsuccessful_g=first_fail_g,
                termination_reasons=tuple(term_reasons),
                rod_selected_finals=rod_selected_finals,
                generator_norm_finals=gen_norm_finals,
                all_offdiag_finals=all_offdiag_finals,
                accepted_steps=acc_steps,
                rejected_steps=rej_steps,
                reached_l_max=reached_l_max,
                reached_rod_tol=reached_rod_tol,
                reached_div_limit=reached_div_limit,
                is_finite_solution=is_finite_sol,
                abs_errors_by_level=abs_errs,
                rel_errors_pct_by_level=rel_errs_pct,
                build_time_seconds=build_dt,
                integration_time_seconds=int_dt,
            )

        # Write unified raw_constants.csv with '#' preamble comments
        raw_csv_path = eq_dir / "raw_constants.csv"
        with raw_csv_path.open("w", newline="", encoding="utf-8") as fh:
            for comment_line in RAW_CONSTANTS_PREAMBLE:
                fh.write(f"{comment_line}\n")
            writer = csv.DictWriter(fh, fieldnames=RAW_CONSTANTS_COLUMNS)
            writer.writeheader()
            writer.writerows(raw_rows)

        # Independent exact-rational reconstruction check
        raw_reconstruction = validate_raw_constants_reconstruction(
            raw_csv_path, systems_by_run_id
        )

        # Optional numerical curve CSVs ONLY when SAVE_PLOT_DATA=True
        if cfg.save_plot_data:
            opt_files = self._write_optional_plot_csvs(
                out_root=out_root, cfg=cfg, ed_ref=ed_ref, run_results=run_results
            )
            generated_files.extend(opt_files)

        self._write_output_readmes(
            out_root=out_root, eq_dir=eq_dir, cfg=cfg, run_results=run_results
        )

        result = BenchmarkResult(
            config=cfg,
            executed_utc=executed_utc,
            results_dir=out_root,
            figures_dir=fig_root,
            ed_reference=ed_ref,
            run_results=run_results,
            raw_reconstruction=raw_reconstruction,
            generated_files=generated_files,
            config_fingerprint=config_fingerprint,
            run_uid=run_uid,
        )

        # Save compact compressed NPZ cache + cache_metadata.json + validation_summary.json
        cached_data = result.to_cached_data()
        cache_info = save_benchmark_cache(
            cached_data, rod_max_stored_points=cfg.rod_max_stored_points
        )
        result.cache_info = cache_info

        # Build and save manifest.json
        ed_n_counts: dict[str, int] = defaultdict(int)
        for pt in ed_ref.points:
            if pt.converged:
                ed_n_counts[str(pt.n_basis)] += 1

        runs_manifest: dict[str, Any] = {}
        for run_id, res in run_results.items():
            n_raw = (
                res.system.num_raw_constants
                if isinstance(res.system, FlowEquationSystem)
                else (
                    res.system.num_raw_cubic_constants
                    if isinstance(res.system, WegnerFlowEquationSystem)
                    else 0
                )
            )
            entry: dict[str, Any] = {
                "run_id": run_id,
                "display_label": res.spec.display_label,
                "source": res.spec.source,
                "comparison_group": res.spec.comparison_group,
                "generator": res.system.generator_name,
                "generator_stability": res.spec.generator_stability,
                "truncation": res.system.truncation_name,
                "truncation_stability": res.spec.truncation_stability,
                "is_experimental": res.spec.is_experimental,
                "variant": res.spec.variant,
                "order": res.spec.order,
                "equation_degree": res.system.polynomial_degree,
                "num_operators": res.system.num_operators,
                "num_raw_constants": n_raw,
                "num_combined_terms": res.system.num_combined_terms,
                "build_time_seconds": round(res.build_time_seconds, 6),
                "integration_time_seconds": round(res.integration_time_seconds, 6),
                "status_counts": res.status_counts,
                "last_converged_g": res.last_converged_g,
                "first_unsuccessful_g": res.first_unsuccessful_g,
                "has_disconnected_convergence": has_disconnected_convergence(res.statuses),
                "decoupled_max_level": res.spec.decoupled_max_level,
                "equations_file": res.equations_file,
                "rod_trajectories": {f"{t.g:g}": t.status for t in res.rod_trajectories},
            }
            if res.omax_result is not None:
                removed_old = [
                    i
                    for i in range(res.full_system.num_operators)
                    if i not in res.omax_result.old_to_new_index
                ]
                entry["omax"] = {
                    **res.spec.omax.to_dict(),
                    "iterations": res.omax_result.iterations,
                    "omax_values": list(res.omax_result.omax_values),
                    "target_old_indices": list(res.omax_result.target_indices),
                    "retained_old_indices": list(res.omax_result.kept_old_indices),
                    "removed_old_indices": removed_old,
                    "retained_operators": res.system.num_operators,
                    "removed_operators": len(removed_old),
                    "retained_combined_terms": res.system.num_combined_terms,
                    "full_combined_terms": res.full_system.num_combined_terms,
                }
            runs_manifest[run_id] = entry

        manifest = {
            "benchmark_name": cfg.output_name,
            "run_uid": run_uid,
            "executed_utc": executed_utc,
            "config_fingerprint": config_fingerprint,
            "convergence_policy": cfg.convergence_policy,
            "cache": {
                "schema_version": CACHE_SCHEMA_VERSION,
                "npz_file": CACHE_NPZ_FILENAME,
                "npz_size_bytes": cache_info["npz_size_bytes"],
                "metadata_file": CACHE_METADATA_FILENAME,
                "validation_summary_file": VALIDATION_SUMMARY_FILENAME,
            },
            "environment": {
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "numpy_version": np.__version__,
                "matplotlib_version": matplotlib.__version__,
            },
            "save_plot_data": cfg.save_plot_data,
            "generated_files": generated_files,
            "couplings_attempted": list(cfg.g_values),
            "ed_summary": {
                "cutoffs_tested": list(cfg.ed_cutoffs),
                "max_cutoff": max(cfg.ed_cutoffs),
                "tol": cfg.ed_tol,
                "converged_count": ed_ref.converged_count,
                "unconverged_count": len(ed_ref.unconverged_couplings),
                "unconverged_couplings": ed_ref.unconverged_couplings,
                "selected_N_basis_counts": dict(sorted(ed_n_counts.items(), key=lambda kv: int(kv[0]))),
            },
            "runs": runs_manifest,
            "raw_constant_reconstruction_validation": raw_reconstruction,
            "figure_generation": {
                "status": "pending",
                "figures": [],
            },
        }
        (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return result
