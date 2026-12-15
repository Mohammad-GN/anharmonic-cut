"""DeepCUT exact fixed-point O_max backward pruning.

Implements the fixed-point backward order-bound propagation and compaction rules:

1. Target set Q:
   - Either all diagonal operators (m == n) with m <= target_qp,
   - Or an explicit user-supplied set of target canonical monomials.
2. Initialization:
       O_max[i] = max_order   if i in Q,
       O_max[i] = 0           otherwise.
3. Fixed-point backward propagation (for any polynomial degree p >= 2):
   Repeat until O_max converges:
       For every nonzero combined ODE term dh_k/dl <- (g_0, ..., g_{p-1}):
           For each input position r:
               O_max_next[g_r] = max(O_max_next[g_r],
                                     min(max_order, O_max[k] - sum_{s != r} O_min[g_s]))
       Re-pin O_max_next[q] = max_order for all q in Q.
4. Compaction / Simplification Rules:
   - Rule 1: Keep operator i iff O_max[i] >= O_min[i].
   - Rule 2: Keep ODE term k <- (g_0, ..., g_{p-1}) iff
       (a) O_max[k] >= O_min[k],
       (b) O_max[g_s] >= O_min[g_s] for every input g_s, and
       (c) O_max[k] >= sum_s O_min[g_s].
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

from anharmonic_cut.algebra import BosonicMonomial
from anharmonic_cut.flow.system import (
    BaseFlowEquationSystem,
    BasisOperator,
    CombinedBilinearTerm,
    CombinedPolynomialTerm,
    FlowEquationSystem,
    GeneratorBasisOperator,
    RawCubicStructureConstant,
    RawStructureConstant,
    WegnerCommutatorTerm,
    WegnerFlowEquationSystem,
    WegnerGeneratorTerm,
)


@dataclass(frozen=True, slots=True)
class OmaxPruningResult:
    """Output of DeepCUTOmaxPruner.prune(system)."""

    pruned_system: BaseFlowEquationSystem
    omax_values: tuple[int, ...]
    target_indices: tuple[int, ...]
    kept_old_indices: tuple[int, ...]
    old_to_new_index: Mapping[int, int]
    iterations: int


class DeepCUTOmaxPruner:
    """Exact fixed-point backward O_max pruner for perturbative CUT flow systems."""

    def __init__(
        self,
        max_order: int,
        target_qp: int | None = None,
        *,
        target_monomials: Iterable[BosonicMonomial] | None = None,
    ) -> None:
        if isinstance(max_order, bool) or not isinstance(max_order, int) or max_order < 0:
            raise ValueError(f"max_order must be a non-negative integer, got {max_order!r}.")
        if target_qp is not None and target_monomials is not None:
            raise ValueError(
                "Specify either target_qp or target_monomials, not both simultaneously."
            )
        if target_qp is None and target_monomials is None:
            raise ValueError(
                "DeepCUTOmaxPruner requires either target_qp or target_monomials."
            )

        if target_qp is not None:
            if isinstance(target_qp, bool) or not isinstance(target_qp, int) or target_qp < 0:
                raise ValueError(
                    f"target_qp must be a non-negative integer, got {target_qp!r}."
                )
            self._target_qp: int | None = target_qp
            self._target_monomials: frozenset[BosonicMonomial] | None = None
        else:
            parsed = frozenset(target_monomials)  # type: ignore[arg-type]
            if not parsed or not all(isinstance(m, BosonicMonomial) for m in parsed):
                raise ValueError(
                    "target_monomials must be a non-empty iterable of BosonicMonomial instances."
                )
            self._target_qp = None
            self._target_monomials = parsed

        self._max_order = max_order

    @property
    def max_order(self) -> int:
        return self._max_order

    @property
    def target_qp(self) -> int | None:
        return self._target_qp

    @property
    def target_monomials(self) -> frozenset[BosonicMonomial] | None:
        return self._target_monomials

    @property
    def name(self) -> str:
        if self._target_qp is not None:
            return f"DeepCUTOmax(max_order={self._max_order}, target_qp={self._target_qp})"
        return f"DeepCUTOmax(max_order={self._max_order}, targets={len(self._target_monomials or ())})"

    def compute_omax(
        self, system: BaseFlowEquationSystem
    ) -> tuple[tuple[int, ...], tuple[int, ...], int]:
        """Run fixed-point O_max backward propagation without modifying ``system``.

        Returns ``(omax_values, target_indices, iterations)``.
        """
        self._validate_system(system)

        n_ops = system.num_operators
        min_orders = [op.min_order for op in system.basis]
        target_set = self._resolve_targets(system)

        omax = [self._max_order if i in target_set else 0 for i in range(n_ops)]
        poly_terms = system.polynomial_terms()

        iterations = 0
        while True:
            iterations += 1
            next_omax = list(omax)
            changed = False

            for term in poly_terms:
                ok = omax[term.k]
                total_in_omin = sum(min_orders[idx] for idx in term.indices)
                for idx in term.indices:
                    other_omin = total_in_omin - min_orders[idx]
                    candidate = min(self._max_order, ok - other_omin)
                    if candidate > next_omax[idx]:
                        next_omax[idx] = candidate
                        changed = True

            for q in target_set:
                if next_omax[q] != self._max_order:
                    next_omax[q] = self._max_order
                    changed = True

            omax = next_omax
            if not changed:
                break

        return tuple(omax), tuple(sorted(target_set)), iterations

    def prune(self, system: BaseFlowEquationSystem) -> OmaxPruningResult:
        """Execute fixed-point O_max propagation and compact the flow system."""
        omax, target_indices, iterations = self.compute_omax(system)

        min_orders = [op.min_order for op in system.basis]
        kept_old = tuple(i for i in range(system.num_operators) if omax[i] >= min_orders[i])
        old_to_new = {old_i: new_i for new_i, old_i in enumerate(kept_old)}

        new_basis = [
            BasisOperator(
                index=old_to_new[old_i],
                monomial=system.basis[old_i].monomial,
                min_order=system.basis[old_i].min_order,
                orbit_weight=system.basis[old_i].orbit_weight,
                in_generator=system.basis[old_i].in_generator,
                h0_unit_coeff=system.basis[old_i].h0_unit_coeff,
                v_unit_coeff=system.basis[old_i].v_unit_coeff,
            )
            for old_i in kept_old
        ]

        pruned_trunc_name = f"{system.truncation_name} + {self.name}"

        if isinstance(system, FlowEquationSystem):
            pruned_system: BaseFlowEquationSystem = self._compact_bilinear(
                system, omax, min_orders, old_to_new, new_basis, pruned_trunc_name
            )
        elif isinstance(system, WegnerFlowEquationSystem):
            pruned_system = self._compact_wegner(
                system, omax, min_orders, old_to_new, new_basis, pruned_trunc_name
            )
        else:
            raise TypeError(
                f"Unsupported flow equation system type for O_max pruning: {type(system).__name__}."
            )

        return OmaxPruningResult(
            pruned_system=pruned_system,
            omax_values=omax,
            target_indices=target_indices,
            kept_old_indices=kept_old,
            old_to_new_index=MappingProxyType(old_to_new),
            iterations=iterations,
        )

    def _validate_system(self, system: BaseFlowEquationSystem) -> None:
        if not system.is_perturbative:
            raise ValueError(
                f"DeepCUTOmaxPruner requires a perturbative flow system with valid O_min "
                f"assignments; received non-perturbative system ({system.truncation_name})."
            )
        if system.max_order is not None and self._max_order > system.max_order:
            raise ValueError(
                f"DeepCUTOmaxPruner max_order={self._max_order} exceeds the system's "
                f"expansion order max_order={system.max_order}."
            )

    def _resolve_targets(self, system: BaseFlowEquationSystem) -> set[int]:
        if self._target_qp is not None:
            targets = {
                op.index
                for op in system.basis
                if op.monomial.is_diagonal and op.monomial.m <= self._target_qp
            }
        else:
            assert self._target_monomials is not None
            targets = {
                op.index
                for op in system.basis
                if op.monomial in self._target_monomials
            }
            missing = self._target_monomials - {system.basis[i].monomial for i in targets}
            if missing:
                raise ValueError(
                    f"Target monomials not found in flow system basis: {sorted(missing)}."
                )
        if not targets:
            raise ValueError("Resolved DeepCUT target set Q is empty.")
        return targets

    def _compact_bilinear(
        self,
        system: FlowEquationSystem,
        omax: tuple[int, ...],
        min_orders: list[int],
        old_to_new: dict[int, int],
        new_basis: list[BasisOperator],
        trunc_name: str,
    ) -> FlowEquationSystem:
        kept_combined: list[CombinedBilinearTerm] = []
        kept_keys: set[tuple[int, int, int]] = set()

        for term in system.combined_terms:
            if (
                term.k in old_to_new
                and term.g0 in old_to_new
                and term.g1 in old_to_new
                and omax[term.k] >= min_orders[term.g0] + min_orders[term.g1]
            ):
                nk = old_to_new[term.k]
                n0, n1 = old_to_new[term.g0], old_to_new[term.g1]
                if n0 > n1:
                    n0, n1 = n1, n0
                kept_combined.append(
                    CombinedBilinearTerm(
                        k=nk, g0=n0, g1=n1, coeff=term.coeff, order=term.order
                    )
                )
                kept_keys.add((term.k, term.g0, term.g1))

        kept_raw: list[RawStructureConstant] = []
        for entry in system.raw_constants:
            g0, g1 = (entry.i, entry.j) if entry.i <= entry.j else (entry.j, entry.i)
            if (
                entry.k in old_to_new
                and entry.i in old_to_new
                and entry.j in old_to_new
                and omax[entry.k] >= min_orders[entry.i] + min_orders[entry.j]
                and (entry.k, g0, g1) in kept_keys
            ):
                kept_raw.append(
                    RawStructureConstant(
                        k=old_to_new[entry.k],
                        i=old_to_new[entry.i],
                        j=old_to_new[entry.j],
                        coeff=entry.coeff,
                        order=entry.order,
                    )
                )

        return FlowEquationSystem(
            basis=new_basis,
            raw_constants=kept_raw,
            combined_terms=kept_combined,
            generator_name=system.generator_name,
            truncation_name=trunc_name,
            symmetry_name=system.symmetry_name,
            model_omega=system.model_omega,
            is_perturbative=True,
            max_order=self._max_order,
        )

    def _compact_wegner(
        self,
        system: WegnerFlowEquationSystem,
        omax: tuple[int, ...],
        min_orders: list[int],
        old_to_new: dict[int, int],
        new_basis: list[BasisOperator],
        trunc_name: str,
    ) -> WegnerFlowEquationSystem:
        kept_combined: list[CombinedPolynomialTerm] = []
        kept_keys: set[tuple[int, tuple[int, ...]]] = set()

        for term in system.combined_cubic_terms:
            if (
                term.k in old_to_new
                and all(idx in old_to_new for idx in term.indices)
                and omax[term.k] >= sum(min_orders[idx] for idx in term.indices)
            ):
                nk = old_to_new[term.k]
                new_indices = tuple(sorted(old_to_new[idx] for idx in term.indices))
                kept_combined.append(
                    CombinedPolynomialTerm(
                        k=nk, indices=new_indices, coeff=term.coeff, order=term.order
                    )
                )
                kept_keys.add((term.k, term.indices))

        kept_raw: list[RawCubicStructureConstant] = []
        for entry in system.raw_cubic_constants:
            sorted_old = tuple(sorted((entry.a, entry.b, entry.c)))
            if (
                entry.k in old_to_new
                and entry.a in old_to_new
                and entry.b in old_to_new
                and entry.c in old_to_new
                and omax[entry.k]
                >= min_orders[entry.a] + min_orders[entry.b] + min_orders[entry.c]
                and (entry.k, sorted_old) in kept_keys
            ):
                kept_raw.append(
                    RawCubicStructureConstant(
                        k=old_to_new[entry.k],
                        a=old_to_new[entry.a],
                        b=old_to_new[entry.b],
                        c=old_to_new[entry.c],
                        coeff=entry.coeff,
                        order=entry.order,
                    )
                )

        # Restrict generator basis and factored two-stage tensors to kept Hamiltonian operators
        kept_gen_terms_old = [
            gt
            for gt in system.generator_terms
            if gt.a in old_to_new and gt.b in old_to_new
        ]
        used_p = sorted({gt.p for gt in kept_gen_terms_old})
        old_p_to_new = {old_p: new_p for new_p, old_p in enumerate(used_p)}

        new_gen_basis = [
            GeneratorBasisOperator(
                index=old_p_to_new[old_p],
                monomial=system.generator_basis[old_p].monomial,
                orbit_weight=system.generator_basis[old_p].orbit_weight,
            )
            for old_p in used_p
        ]
        new_gen_terms = [
            WegnerGeneratorTerm(
                p=old_p_to_new[gt.p],
                a=old_to_new[gt.a],
                b=old_to_new[gt.b],
                coeff=gt.coeff,
                order=gt.order,
            )
            for gt in kept_gen_terms_old
        ]
        new_comm_terms = [
            WegnerCommutatorTerm(
                k=old_to_new[ct.k],
                p=old_p_to_new[ct.p],
                c=old_to_new[ct.c],
                coeff=ct.coeff,
            )
            for ct in system.commutator_terms
            if ct.k in old_to_new and ct.c in old_to_new and ct.p in old_p_to_new
        ]
        new_output_bounds = tuple(omax[old_i] for old_i in sorted(old_to_new, key=lambda i: old_to_new[i]))

        return WegnerFlowEquationSystem(
            basis=new_basis,
            generator_basis=new_gen_basis,
            generator_terms=new_gen_terms,
            commutator_terms=new_comm_terms,
            raw_cubic_constants=kept_raw,
            combined_cubic_terms=kept_combined,
            generator_name=system.generator_name,
            truncation_name=trunc_name,
            symmetry_name=system.symmetry_name,
            truncate_generator=system.truncate_generator,
            model_omega=system.model_omega,
            is_perturbative=True,
            max_order=self._max_order,
            output_order_bounds=new_output_bounds,
        )
