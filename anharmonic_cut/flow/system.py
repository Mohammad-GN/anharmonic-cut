"""Symbolic representation of automatically generated CUT flow equations.

Supports both:
- Bilinear flow systems (``FlowEquationSystem``) produced by linear sign-based
  generators (MKU, Reduced):
      dh_k/dl = sum_{i,j} D_{kij} h_i h_j
  preserving both raw structure constants D_{kij} and combined bilinear terms (g0 <= g1).
- Cubic flow systems (``WegnerFlowEquationSystem``) produced by Wegner's generator
  eta_W = [H_d, H_nd]:
      eta_p   = sum_{a in diag, b in off} W_{p;a,b} h_a h_b
      dh_k/dl = sum_{p,c} D_tilde_{k;p,c} eta_p h_c
              = sum_{g0 <= g1 <= g2} C_{k;g0,g1,g2} h_{g0} h_{g1} h_{g2}
  preserving both the factored two-stage tensors (W, D_tilde), raw cubic constants,
  and combined cubic polynomial terms.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

from anharmonic_cut.algebra import BosonicMonomial
from anharmonic_cut.algebra.expression import ExactScalar, to_exact_fraction
from anharmonic_cut.model.oscillator import RealParam


@dataclass(frozen=True, slots=True)
class BasisOperator:
    """Metadata for a single canonical operator A_k in the closed CUT basis."""

    index: int
    monomial: BosonicMonomial
    min_order: int
    orbit_weight: int
    in_generator: bool
    h0_unit_coeff: Fraction = Fraction(0)
    v_unit_coeff: Fraction = Fraction(0)

    def initial_value_exact(
        self, g: ExactScalar, omega: ExactScalar = Fraction(1, 1)
    ) -> Fraction:
        g_frac = to_exact_fraction(g)
        w_frac = to_exact_fraction(omega)
        if w_frac <= 0:
            raise ValueError(f"omega must be strictly positive, got {omega!r}.")
        return self.h0_unit_coeff * w_frac + self.v_unit_coeff * g_frac / (w_frac ** 2)

    def initial_value_float(self, g: float, omega: float = 1.0) -> float:
        w_val = float(omega)
        return (
            float(self.h0_unit_coeff) * w_val
            + float(self.v_unit_coeff) * float(g) / (w_val * w_val)
        )


@dataclass(frozen=True, slots=True)
class RawStructureConstant:
    """Single nonzero entry D_{kij} in dh_k/dl = sum_{i,j} D_{kij} h_i h_j."""

    k: int
    i: int
    j: int
    coeff: Fraction
    order: int


@dataclass(frozen=True, slots=True)
class CombinedBilinearTerm:
    """Combined nonzero bilinear ODE entry after symmetrizing unordered pairs g0 <= g1."""

    k: int
    g0: int
    g1: int
    coeff: Fraction
    order: int

    def __post_init__(self) -> None:
        if self.g0 > self.g1:
            raise ValueError(
                f"CombinedBilinearTerm requires g0 <= g1, got ({self.g0}, {self.g1})."
            )
        if self.coeff == 0:
            raise ValueError("CombinedBilinearTerm coeff must be nonzero.")


@dataclass(frozen=True, slots=True)
class CombinedPolynomialTerm:
    """Generic combined nonzero polynomial ODE term coeff * prod_{idx in indices} h_{idx}.

    Used for higher-degree flow equations (e.g. cubic Wegner equations) and as a
    unified representation for generic analyses such as DeepCUT fixed-point O_max pruning.
    """

    k: int
    indices: tuple[int, ...]
    coeff: Fraction
    order: int

    def __post_init__(self) -> None:
        if not self.indices:
            raise ValueError("CombinedPolynomialTerm.indices must be non-empty.")
        if tuple(sorted(self.indices)) != self.indices:
            raise ValueError(
                f"CombinedPolynomialTerm.indices must be sorted non-decreasing, got {self.indices}."
            )
        if self.coeff == 0:
            raise ValueError("CombinedPolynomialTerm coeff must be nonzero.")

    @property
    def degree(self) -> int:
        return len(self.indices)


@dataclass(frozen=True, slots=True)
class GeneratorBasisOperator:
    """Canonical anti-Hermitian generator basis operator B_p for Wegner's eta_W."""

    index: int
    monomial: BosonicMonomial
    orbit_weight: int


@dataclass(frozen=True, slots=True)
class WegnerGeneratorTerm:
    """Exact entry W_{p;a,b} in eta_p = sum_{a in diag, b in off} W_{p;a,b} h_a h_b."""

    p: int
    a: int
    b: int
    coeff: Fraction
    order: int


@dataclass(frozen=True, slots=True)
class WegnerCommutatorTerm:
    """Exact entry D_tilde_{k;p,c} in [B_p, A_c] = sum_k D_tilde_{k;p,c} A_k."""

    k: int
    p: int
    c: int
    coeff: Fraction


@dataclass(frozen=True, slots=True)
class RawCubicStructureConstant:
    """Exact raw entry C_{k;a,b,c} of h_a h_b h_c from [[A_a, A_b], A_c] (a in diag, b in off)."""

    k: int
    a: int
    b: int
    c: int
    coeff: Fraction
    order: int


def _format_monomial_product(indices: tuple[int, ...]) -> str:
    counts: dict[int, int] = {}
    for idx in indices:
        counts[idx] = counts.get(idx, 0) + 1
    parts: list[str] = []
    for idx, power in counts.items():
        parts.append(f"h_{idx}^{power}" if power > 1 else f"h_{idx}")
    return "*".join(parts)


class BaseFlowEquationSystem(ABC):
    """Common polymorphic interface for bilinear and higher-order CUT flow systems."""

    def __init__(
        self,
        basis: Sequence[BasisOperator],
        generator_name: str,
        truncation_name: str,
        symmetry_name: str,
        model_omega: RealParam = Fraction(1, 1),
        is_perturbative: bool = True,
        max_order: int | None = None,
    ) -> None:
        self._basis: tuple[BasisOperator, ...] = tuple(basis)
        self._generator_name = generator_name
        self._truncation_name = truncation_name
        self._symmetry_name = symmetry_name
        self._model_omega = model_omega
        self._is_perturbative = is_perturbative
        self._max_order = max_order
        self._monomial_to_index: dict[BosonicMonomial, int] = {
            op.monomial: op.index for op in self._basis
        }

    @property
    def basis(self) -> tuple[BasisOperator, ...]:
        return self._basis

    @property
    def generator_name(self) -> str:
        return self._generator_name

    @property
    def truncation_name(self) -> str:
        return self._truncation_name

    @property
    def symmetry_name(self) -> str:
        return self._symmetry_name

    @property
    def model_omega(self) -> RealParam:
        return self._model_omega

    @property
    def is_perturbative(self) -> bool:
        return self._is_perturbative

    @property
    def max_order(self) -> int | None:
        return self._max_order

    @property
    def num_operators(self) -> int:
        return len(self._basis)

    @property
    def generator_indices(self) -> tuple[int, ...]:
        return tuple(op.index for op in self._basis if op.in_generator)

    @property
    def diagonal_indices(self) -> tuple[int, ...]:
        return tuple(op.index for op in self._basis if op.monomial.is_diagonal)

    @property
    def off_diagonal_indices(self) -> tuple[int, ...]:
        return tuple(op.index for op in self._basis if not op.monomial.is_diagonal)

    @property
    @abstractmethod
    def polynomial_degree(self) -> int:
        """Polynomial degree of the flow RHS in h (2 for MKU/Reduced, 3 for Wegner)."""

    @property
    @abstractmethod
    def num_combined_terms(self) -> int:
        """Total count of combined nonzero polynomial terms across all equations."""

    @abstractmethod
    def polynomial_terms(self) -> tuple[CombinedPolynomialTerm, ...]:
        """Unified tuple of combined polynomial ODE terms for generic analysis/pruning."""

    def index_of(self, monomial: BosonicMonomial) -> int:
        return self._monomial_to_index[monomial]

    def initial_values_exact(
        self, g: ExactScalar, omega: ExactScalar | None = None
    ) -> tuple[Fraction, ...]:
        w = self._model_omega if omega is None else omega
        return tuple(op.initial_value_exact(g, w) for op in self._basis)  # type: ignore[arg-type]

    def initial_values_float(
        self, g: RealParam, omega: RealParam | None = None
    ) -> tuple[float, ...]:
        w = float(self._model_omega if omega is None else omega)
        g_val = float(g)
        return tuple(op.initial_value_float(g_val, w) for op in self._basis)

    @abstractmethod
    def evaluate_rhs_exact(self, h: Sequence[ExactScalar]) -> tuple[Fraction, ...]:
        """Evaluate dh/dl exactly over Q."""

    @abstractmethod
    def evaluate_rhs_float(self, h: Sequence[float]) -> list[float]:
        """Evaluate dh/dl in floating-point arithmetic."""

    @abstractmethod
    def format_equation(self, k: int) -> str:
        """Format dh_k/dl as a human-readable string."""

    def format_all_equations(self) -> str:
        return "\n".join(self.format_equation(k) for k in range(self.num_operators))

    def format_basis_table(self) -> str:
        header = (
            f"{'k':>3} | {'(m,n)':>6} | {'O_min':>5} | {'deg':>3} | {'band':>4} | "
            f"{'w':>2} | {'gen':>3} | {'Canonical Operator'}"
        )
        sep = "-" * len(header)
        rows = [header, sep]
        for op in self._basis:
            m = op.monomial
            label = str(m) if m.is_diagonal or op.orbit_weight == 1 else f"{m} + {m.adjoint()}"
            rows.append(
                f"{op.index:>3} | ({m.m},{m.n})  | {op.min_order:>5} | {m.degree:>3} | "
                f"{m.band:>4} | {op.orbit_weight:>2} | {'yes' if op.in_generator else 'no':>3} | {label}"
            )
        return "\n".join(rows)


class FlowEquationSystem(BaseFlowEquationSystem):
    """Immutable container for exact bilinear CUT flow equations (MKU, Reduced)."""

    def __init__(
        self,
        basis: Sequence[BasisOperator],
        raw_constants: Sequence[RawStructureConstant],
        combined_terms: Sequence[CombinedBilinearTerm],
        generator_name: str,
        truncation_name: str,
        symmetry_name: str,
        model_omega: RealParam = Fraction(1, 1),
        is_perturbative: bool = True,
        max_order: int | None = None,
    ) -> None:
        super().__init__(
            basis=basis,
            generator_name=generator_name,
            truncation_name=truncation_name,
            symmetry_name=symmetry_name,
            model_omega=model_omega,
            is_perturbative=is_perturbative,
            max_order=max_order,
        )
        self._raw_constants: tuple[RawStructureConstant, ...] = tuple(raw_constants)
        self._combined_terms: tuple[CombinedBilinearTerm, ...] = tuple(combined_terms)

        grouped: list[list[CombinedBilinearTerm]] = [[] for _ in self._basis]
        for term in self._combined_terms:
            grouped[term.k].append(term)
        self._terms_by_k: tuple[tuple[CombinedBilinearTerm, ...], ...] = tuple(
            tuple(row) for row in grouped
        )

    @property
    def polynomial_degree(self) -> int:
        return 2

    @property
    def raw_constants(self) -> tuple[RawStructureConstant, ...]:
        return self._raw_constants

    @property
    def combined_terms(self) -> tuple[CombinedBilinearTerm, ...]:
        return self._combined_terms

    @property
    def num_raw_constants(self) -> int:
        return len(self._raw_constants)

    @property
    def num_combined_terms(self) -> int:
        return len(self._combined_terms)

    def polynomial_terms(self) -> tuple[CombinedPolynomialTerm, ...]:
        return tuple(
            CombinedPolynomialTerm(
                k=t.k, indices=(t.g0, t.g1), coeff=t.coeff, order=t.order
            )
            for t in self._combined_terms
        )

    def equation_terms(self, k: int) -> tuple[CombinedBilinearTerm, ...]:
        return self._terms_by_k[k]

    def raw_constants_dict(self) -> dict[tuple[int, int, int], Fraction]:
        """Return mapping (k, i, j) -> exact Fraction D_{kij}."""
        return {(c.k, c.i, c.j): c.coeff for c in self._raw_constants}

    def raw_constants_by_order(self, order: int) -> dict[tuple[int, int, int], Fraction]:
        """Return mapping (k, i, j) -> D_{kij} restricted to pair order O_min(i)+O_min(j) == order."""
        return {
            (c.k, c.i, c.j): c.coeff for c in self._raw_constants if c.order == order
        }

    def raw_counts_by_order(self) -> dict[int, int]:
        """Return counts of nonzero raw structure constants grouped by pair order."""
        counts: dict[int, int] = {}
        for c in self._raw_constants:
            counts[c.order] = counts.get(c.order, 0) + 1
        return dict(sorted(counts.items()))

    def combined_terms_dict(self) -> dict[tuple[int, int, int], Fraction]:
        """Return mapping (k, g0, g1) -> exact Fraction combined bilinear coefficient."""
        return {(t.k, t.g0, t.g1): t.coeff for t in self._combined_terms}

    def evaluate_rhs_exact(self, h: Sequence[ExactScalar]) -> tuple[Fraction, ...]:
        """Evaluate dh/dl exactly over Q using combined bilinear terms."""
        if len(h) != self.num_operators:
            raise ValueError(
                f"Expected state vector of length {self.num_operators}, got {len(h)}."
            )
        h_frac = [to_exact_fraction(v) for v in h]
        dh = [Fraction(0) for _ in range(self.num_operators)]
        for term in self._combined_terms:
            dh[term.k] += term.coeff * h_frac[term.g0] * h_frac[term.g1]
        return tuple(dh)

    def evaluate_rhs_raw_exact(self, h: Sequence[ExactScalar]) -> tuple[Fraction, ...]:
        """Evaluate dh/dl exactly over Q directly from unsymmetrized raw D_{kij}."""
        if len(h) != self.num_operators:
            raise ValueError(
                f"Expected state vector of length {self.num_operators}, got {len(h)}."
            )
        h_frac = [to_exact_fraction(v) for v in h]
        dh = [Fraction(0) for _ in range(self.num_operators)]
        for entry in self._raw_constants:
            dh[entry.k] += entry.coeff * h_frac[entry.i] * h_frac[entry.j]
        return tuple(dh)

    def evaluate_rhs_float(self, h: Sequence[float]) -> list[float]:
        """Evaluate dh/dl in floating-point arithmetic using combined bilinear terms."""
        if len(h) != self.num_operators:
            raise ValueError(
                f"Expected state vector of length {self.num_operators}, got {len(h)}."
            )
        dh = [0.0] * self.num_operators
        for term in self._combined_terms:
            dh[term.k] += float(term.coeff) * h[term.g0] * h[term.g1]
        return dh

    def format_equation(self, k: int) -> str:
        terms = self._terms_by_k[k]
        if not terms:
            return f"dh_{k}/dl = 0"
        pieces: list[str] = []
        for idx, t in enumerate(terms):
            sign = "-" if t.coeff < 0 else "+"
            mag = abs(t.coeff)
            c_str = f"{mag.numerator}/{mag.denominator}" if mag.denominator != 1 else str(mag.numerator)
            prod = _format_monomial_product((t.g0, t.g1))
            body = f"{c_str}*{prod}"
            if idx == 0:
                pieces.append(f"-{body}" if sign == "-" else body)
            else:
                pieces.append(f" {sign} {body}")
        return f"dh_{k}/dl = " + "".join(pieces)


class WegnerFlowEquationSystem(BaseFlowEquationSystem):
    """Immutable container for exact cubic Wegner CUT flow equations dH/dl = [[H_d, H_nd], H].

    Stores:
    - ``generator_basis``: canonical anti-Hermitian basis {B_p} of eta_W(l).
    - ``generator_terms``: exact rational W_{p;a,b} in eta_p = sum W_{p;a,b} h_a h_b.
    - ``commutator_terms``: exact rational D_tilde_{k;p,c} in [B_p, A_c] = sum D_tilde_{k;p,c} A_k.
    - ``raw_cubic_constants``: exact rational C_{k;a,b,c} for ordered triples (a in diag, b in off, c).
    - ``combined_cubic_terms``: exact symmetrized cubic polynomial terms (g0 <= g1 <= g2).
    """

    def __init__(
        self,
        basis: Sequence[BasisOperator],
        generator_basis: Sequence[GeneratorBasisOperator],
        generator_terms: Sequence[WegnerGeneratorTerm],
        commutator_terms: Sequence[WegnerCommutatorTerm],
        raw_cubic_constants: Sequence[RawCubicStructureConstant],
        combined_cubic_terms: Sequence[CombinedPolynomialTerm],
        generator_name: str,
        truncation_name: str,
        symmetry_name: str,
        truncate_generator: bool,
        model_omega: RealParam = Fraction(1, 1),
        is_perturbative: bool = False,
        max_order: int | None = None,
        output_order_bounds: Sequence[int] | None = None,
    ) -> None:
        super().__init__(
            basis=basis,
            generator_name=generator_name,
            truncation_name=truncation_name,
            symmetry_name=symmetry_name,
            model_omega=model_omega,
            is_perturbative=is_perturbative,
            max_order=max_order,
        )
        self._truncate_generator = truncate_generator
        self._generator_basis: tuple[GeneratorBasisOperator, ...] = tuple(generator_basis)
        self._generator_terms: tuple[WegnerGeneratorTerm, ...] = tuple(generator_terms)
        self._commutator_terms: tuple[WegnerCommutatorTerm, ...] = tuple(commutator_terms)
        self._raw_cubic_constants: tuple[RawCubicStructureConstant, ...] = tuple(
            raw_cubic_constants
        )
        self._combined_cubic_terms: tuple[CombinedPolynomialTerm, ...] = tuple(
            combined_cubic_terms
        )
        self._output_order_bounds: tuple[int, ...] | None = (
            tuple(output_order_bounds) if output_order_bounds is not None else None
        )

        grouped: list[list[CombinedPolynomialTerm]] = [[] for _ in self._basis]
        for term in self._combined_cubic_terms:
            grouped[term.k].append(term)
        self._terms_by_k: tuple[tuple[CombinedPolynomialTerm, ...], ...] = tuple(
            tuple(row) for row in grouped
        )

    @property
    def polynomial_degree(self) -> int:
        return 3

    @property
    def truncate_generator(self) -> bool:
        return self._truncate_generator

    @property
    def generator_basis(self) -> tuple[GeneratorBasisOperator, ...]:
        return self._generator_basis

    @property
    def num_generator_operators(self) -> int:
        return len(self._generator_basis)

    @property
    def generator_terms(self) -> tuple[WegnerGeneratorTerm, ...]:
        return self._generator_terms

    @property
    def commutator_terms(self) -> tuple[WegnerCommutatorTerm, ...]:
        return self._commutator_terms

    @property
    def raw_cubic_constants(self) -> tuple[RawCubicStructureConstant, ...]:
        return self._raw_cubic_constants

    @property
    def combined_cubic_terms(self) -> tuple[CombinedPolynomialTerm, ...]:
        return self._combined_cubic_terms

    @property
    def num_raw_cubic_constants(self) -> int:
        return len(self._raw_cubic_constants)

    @property
    def num_combined_terms(self) -> int:
        return len(self._combined_cubic_terms)

    def polynomial_terms(self) -> tuple[CombinedPolynomialTerm, ...]:
        return self._combined_cubic_terms

    def equation_terms(self, k: int) -> tuple[CombinedPolynomialTerm, ...]:
        return self._terms_by_k[k]

    def evaluate_eta_exact(self, h: Sequence[ExactScalar]) -> tuple[Fraction, ...]:
        """Evaluate exact components eta_p(h) = sum_{a,b} W_{p;a,b} h_a h_b in generator_basis."""
        if len(h) != self.num_operators:
            raise ValueError(
                f"Expected state vector of length {self.num_operators}, got {len(h)}."
            )
        h_frac = [to_exact_fraction(v) for v in h]
        eta = [Fraction(0) for _ in range(self.num_generator_operators)]
        for term in self._generator_terms:
            eta[term.p] += term.coeff * h_frac[term.a] * h_frac[term.b]
        return tuple(eta)

    def evaluate_eta_float(self, h: Sequence[float]) -> list[float]:
        """Evaluate floating-point components eta_p(h) = sum_{a,b} W_{p;a,b} h_a h_b."""
        if len(h) != self.num_operators:
            raise ValueError(
                f"Expected state vector of length {self.num_operators}, got {len(h)}."
            )
        eta = [0.0] * self.num_generator_operators
        for term in self._generator_terms:
            eta[term.p] += float(term.coeff) * h[term.a] * h[term.b]
        return eta

    def evaluate_rhs_exact(self, h: Sequence[ExactScalar]) -> tuple[Fraction, ...]:
        """Evaluate exact cubic dh/dl over Q using combined_cubic_terms."""
        if len(h) != self.num_operators:
            raise ValueError(
                f"Expected state vector of length {self.num_operators}, got {len(h)}."
            )
        h_frac = [to_exact_fraction(v) for v in h]
        dh = [Fraction(0) for _ in range(self.num_operators)]
        for term in self._combined_cubic_terms:
            g0, g1, g2 = term.indices
            dh[term.k] += term.coeff * h_frac[g0] * h_frac[g1] * h_frac[g2]
        return tuple(dh)

    def evaluate_rhs_raw_exact(self, h: Sequence[ExactScalar]) -> tuple[Fraction, ...]:
        """Evaluate exact cubic dh/dl over Q directly from unsymmetrized raw C_{k;a,b,c}."""
        if len(h) != self.num_operators:
            raise ValueError(
                f"Expected state vector of length {self.num_operators}, got {len(h)}."
            )
        h_frac = [to_exact_fraction(v) for v in h]
        dh = [Fraction(0) for _ in range(self.num_operators)]
        for entry in self._raw_cubic_constants:
            dh[entry.k] += entry.coeff * h_frac[entry.a] * h_frac[entry.b] * h_frac[entry.c]
        return tuple(dh)

    def evaluate_rhs_two_stage_exact(self, h: Sequence[ExactScalar]) -> tuple[Fraction, ...]:
        """Evaluate exact dh/dl via the two-stage factored tensors (W, D_tilde).

        For perturbative Wegner systems, stratifies eta_p by generator order r = O_min(a) + O_min(b)
        and includes only channels with r + O_min(c) <= max_order so no higher-order terms leak in.
        """
        if len(h) != self.num_operators:
            raise ValueError(
                f"Expected state vector of length {self.num_operators}, got {len(h)}."
            )
        h_frac = [to_exact_fraction(v) for v in h]
        dh = [Fraction(0) for _ in range(self.num_operators)]

        if not self._is_perturbative or self._max_order is None:
            eta = self.evaluate_eta_exact(h_frac)
            for term in self._commutator_terms:
                dh[term.k] += term.coeff * eta[term.p] * h_frac[term.c]
            return tuple(dh)

        # Order-stratified two-stage evaluation for perturbative Wegner
        eta_by_order: dict[int, list[Fraction]] = defaultdict(
            lambda: [Fraction(0) for _ in range(self.num_generator_operators)]
        )
        for gt in self._generator_terms:
            eta_by_order[gt.order][gt.p] += gt.coeff * h_frac[gt.a] * h_frac[gt.b]

        max_ord = self._max_order
        for ct in self._commutator_terms:
            ord_c = self._basis[ct.c].min_order
            k_cap = (
                min(max_ord, self._output_order_bounds[ct.k])
                if self._output_order_bounds is not None
                else max_ord
            )
            max_r = k_cap - ord_c
            if max_r < 0:
                continue
            eta_sum = Fraction(0)
            for r, eta_vec in eta_by_order.items():
                if r <= max_r:
                    eta_sum += eta_vec[ct.p]
            if eta_sum != 0:
                dh[ct.k] += ct.coeff * eta_sum * h_frac[ct.c]
        return tuple(dh)

    def evaluate_rhs_float(self, h: Sequence[float]) -> list[float]:
        """Evaluate cubic dh/dl in floating-point arithmetic."""
        if len(h) != self.num_operators:
            raise ValueError(
                f"Expected state vector of length {self.num_operators}, got {len(h)}."
            )
        dh = [0.0] * self.num_operators
        for term in self._combined_cubic_terms:
            g0, g1, g2 = term.indices
            dh[term.k] += float(term.coeff) * h[g0] * h[g1] * h[g2]
        return dh

    def format_equation(self, k: int) -> str:
        terms = self._terms_by_k[k]
        if not terms:
            return f"dh_{k}/dl = 0"
        pieces: list[str] = []
        for idx, t in enumerate(terms):
            sign = "-" if t.coeff < 0 else "+"
            mag = abs(t.coeff)
            c_str = f"{mag.numerator}/{mag.denominator}" if mag.denominator != 1 else str(mag.numerator)
            prod = _format_monomial_product(t.indices)
            body = f"{c_str}*{prod}"
            if idx == 0:
                pieces.append(f"-{body}" if sign == "-" else body)
            else:
                pieces.append(f" {sign} {body}")
        return f"dh_{k}/dl = " + "".join(pieces)
