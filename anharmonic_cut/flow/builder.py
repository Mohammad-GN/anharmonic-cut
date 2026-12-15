"""Automatic symbolic CUT flow-equation builder.

Supports all mathematically valid combinations of:
- Linear sign-based generators (``MKUGenerator``, ``ReducedGenerator``) -> bilinear
  ``FlowEquationSystem``, and
- Nonlinear Wegner generator (``WegnerGenerator``, with configurable
  ``truncate_generator``) -> cubic ``WegnerFlowEquationSystem``,

paired independently with:
- Perturbative expansions (``PerturbativeOrderTruncation`` or ``CompositeTruncation``
  containing one) -> order-by-order perturbative basis expansion, and
- Non-perturbative finite-closing truncations (``DegreeTruncation``, bounded
  ``ParticleNumberTruncation``, or finite-closing ``CompositeTruncation``) -> fixed-point
  closure driver.
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import itertools
from typing import Iterable

from anharmonic_cut.algebra import (
    BosonicAlgebra,
    BosonicMonomial,
    CommutatorEngine,
    HermitianSymmetry,
    OperatorExpression,
    Symmetry,
)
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
from anharmonic_cut.generators.base import Generator
from anharmonic_cut.generators.wegner import WegnerGenerator
from anharmonic_cut.model.oscillator import BareOperatorTerm, QuarticOscillatorModel
from anharmonic_cut.truncations.base import TruncationScheme


class FlowEquationBuilder:
    """Constructs exact CUT flow equations automatically from operator commutators."""

    def __init__(
        self,
        algebra: BosonicAlgebra | None = None,
        commutator_engine: CommutatorEngine | None = None,
    ) -> None:
        self._algebra = algebra if algebra is not None else BosonicAlgebra()
        self._commutator = (
            commutator_engine
            if commutator_engine is not None
            else CommutatorEngine(self._algebra)
        )

    @property
    def algebra(self) -> BosonicAlgebra:
        return self._algebra

    @property
    def commutator_engine(self) -> CommutatorEngine:
        return self._commutator

    def build(
        self,
        model: QuarticOscillatorModel,
        generator: Generator,
        truncation: TruncationScheme,
        symmetry: Symmetry | None = None,
    ) -> BaseFlowEquationSystem:
        """Automatically construct the closed CUT basis and exact flow equations."""
        sym = symmetry if symmetry is not None else HermitianSymmetry()

        if not truncation.is_finite_closing:
            raise ValueError(
                f"Truncation scheme {truncation.name!r} does not guarantee finite operator "
                f"closure on the quartic bosonic oscillator. Compose it with a finite-closing "
                f"scheme (e.g. PerturbativeOrderTruncation, DegreeTruncation, or bounded "
                f"ParticleNumberTruncation) via CompositeTruncation."
            )

        if generator.is_linear:
            return self._build_linear(model, generator, truncation, sym)
        if isinstance(generator, WegnerGenerator):
            return self._build_wegner(model, generator, truncation, sym)

        raise NotImplementedError(
            f"Unsupported nonlinear generator type: {type(generator).__name__}."
        )

    # ------------------------------------------------------------------
    # Linear sign-based generators (MKU, Reduced) -> bilinear system
    # ------------------------------------------------------------------
    def _build_linear(
        self,
        model: QuarticOscillatorModel,
        generator: Generator,
        truncation: TruncationScheme,
        sym: Symmetry,
    ) -> FlowEquationSystem:
        bare_terms = model.bare_terms(sym)
        bare_by_monomial: dict[BosonicMonomial, BareOperatorTerm] = {
            t.monomial: t for t in bare_terms
        }

        is_hermitian_sym = isinstance(sym, HermitianSymmetry)
        inflated_cache: dict[BosonicMonomial, OperatorExpression] = {}
        eta_cache: dict[BosonicMonomial, OperatorExpression] = {}
        min_orders: dict[BosonicMonomial, int] = {}

        def keep_orbit(rep: BosonicMonomial, order: int) -> bool:
            return all(truncation.keep_term(mem, order) for mem in sym.orbit(rep))

        def register_operator(rep: BosonicMonomial, order: int) -> None:
            min_orders[rep] = order
            inflated = sym.inflate(rep)
            eta_op = generator.apply(inflated, order=order)
            if is_hermitian_sym:
                if not inflated.is_hermitian():
                    raise RuntimeError(f"Basis operator for {rep} is not Hermitian.")
                if not eta_op.is_anti_hermitian():
                    raise RuntimeError(
                        f"Generator {generator.name} produced non-anti-Hermitian term for {rep}."
                    )
            inflated_cache[rep] = inflated
            eta_cache[rep] = eta_op

        def net_pair_folded(
            rep_a: BosonicMonomial,
            ord_a: int,
            rep_b: BosonicMonomial,
            ord_b: int,
        ) -> dict[BosonicMonomial, Fraction]:
            net = OperatorExpression.zero()
            eta_a = eta_cache[rep_a]
            if not eta_a.is_zero and truncation.keep_pair(ord_a, ord_b, rep_a, rep_b):
                net = net + self._commutator.commutator(eta_a, inflated_cache[rep_b])
            if rep_a != rep_b:
                eta_b = eta_cache[rep_b]
                if not eta_b.is_zero and truncation.keep_pair(ord_b, ord_a, rep_b, rep_a):
                    net = net + self._commutator.commutator(eta_b, inflated_cache[rep_a])
            if net.is_zero:
                return {}
            return sym.fold_expression(net)

        if truncation.is_perturbative_expansion:
            max_order = truncation.max_order
            if max_order is None:
                raise ValueError(
                    f"Perturbative truncation {truncation.name!r} must specify an integer max_order."
                )
            ops_by_order: dict[int, list[BosonicMonomial]] = defaultdict(list)

            for order in range(max_order + 1):
                for term in bare_terms:
                    if term.min_order == order and term.monomial not in min_orders:
                        if keep_orbit(term.monomial, order):
                            register_operator(term.monomial, order)
                            ops_by_order[order].append(term.monomial)

                # Inner blocks: ord_a + ord_b == order (1 <= ord_a <= ord_b)
                for ord_a in range(1, (order // 2) + 1):
                    ord_b = order - ord_a
                    list_a = list(ops_by_order[ord_a])
                    list_b = list(ops_by_order[ord_b])
                    for idx_a, rep_a in enumerate(list_a):
                        start_b = idx_a if ord_a == ord_b else 0
                        for idx_b in range(start_b, len(list_b)):
                            rep_b = list_b[idx_b]
                            folded = net_pair_folded(rep_a, ord_a, rep_b, ord_b)
                            for rep_k in folded:
                                if rep_k not in min_orders and keep_orbit(rep_k, order):
                                    register_operator(rep_k, order)
                                    ops_by_order[order].append(rep_k)

                # Outer self-similar closure: (order, 0) / (0, order)
                if order == 0:
                    frontier_0 = list(ops_by_order[0])
                    while frontier_0:
                        next_frontier_0: list[BosonicMonomial] = []
                        current_0 = list(ops_by_order[0])
                        for rep_a in frontier_0:
                            for rep_b in current_0:
                                folded = net_pair_folded(rep_a, 0, rep_b, 0)
                                for rep_k in folded:
                                    if rep_k not in min_orders and keep_orbit(rep_k, 0):
                                        register_operator(rep_k, 0)
                                        ops_by_order[0].append(rep_k)
                                        next_frontier_0.append(rep_k)
                        frontier_0 = next_frontier_0
                else:
                    frontier = list(ops_by_order[order])
                    order0_ops = list(ops_by_order[0])
                    while frontier and order0_ops:
                        next_frontier: list[BosonicMonomial] = []
                        for rep_n in frontier:
                            for rep_0 in order0_ops:
                                folded = net_pair_folded(rep_n, order, rep_0, 0)
                                for rep_k in folded:
                                    if rep_k not in min_orders and keep_orbit(rep_k, order):
                                        register_operator(rep_k, order)
                                        ops_by_order[order].append(rep_k)
                                        next_frontier.append(rep_k)
                        frontier = next_frontier

            ordered_reps = sorted(
                min_orders.keys(),
                key=lambda m: (min_orders[m], m.band, m.degree, m.m, m.n),
            )
            is_pert = True
            resolved_max_order: int | None = max_order
        else:
            # Non-perturbative fixed-point basis discovery
            discovered_list: list[BosonicMonomial] = []
            for term in bare_terms:
                if term.monomial not in min_orders and keep_orbit(term.monomial, term.min_order):
                    register_operator(term.monomial, term.min_order)
                    discovered_list.append(term.monomial)

            old_count = 0
            while old_count < len(discovered_list):
                new_start = old_count
                current_end = len(discovered_list)
                # Evaluate all unordered pairs involving at least one newly added operator
                for idx_a in range(new_start, current_end):
                    rep_a = discovered_list[idx_a]
                    ord_a = min_orders[rep_a]
                    for idx_b in range(0, idx_a + 1):
                        rep_b = discovered_list[idx_b]
                        ord_b = min_orders[rep_b]
                        folded = net_pair_folded(rep_a, ord_a, rep_b, ord_b)
                        pair_ord = ord_a + ord_b
                        for rep_k in folded:
                            if rep_k not in min_orders and keep_orbit(rep_k, pair_ord):
                                register_operator(rep_k, pair_ord)
                                discovered_list.append(rep_k)
                old_count = current_end

            ordered_reps = self._sort_nonperturbative_basis(min_orders.keys(), bare_by_monomial)
            is_pert = False
            resolved_max_order = None

        rep_to_index = {rep: idx for idx, rep in enumerate(ordered_reps)}
        basis: list[BasisOperator] = []
        for idx, rep in enumerate(ordered_reps):
            bare = bare_by_monomial.get(rep)
            basis.append(
                BasisOperator(
                    index=idx,
                    monomial=rep,
                    min_order=min_orders[rep],
                    orbit_weight=sym.orbit_weight(rep),
                    in_generator=not eta_cache[rep].is_zero,
                    h0_unit_coeff=bare.h0_unit_coeff if bare is not None else Fraction(0),
                    v_unit_coeff=bare.v_unit_coeff if bare is not None else Fraction(0),
                )
            )

        raw_constants: list[RawStructureConstant] = []
        combined_accum: dict[tuple[int, int, int], Fraction] = defaultdict(Fraction)
        combined_order: dict[tuple[int, int, int], int] = {}

        for i, op_i in enumerate(basis):
            eta_i = eta_cache[op_i.monomial]
            if eta_i.is_zero:
                continue
            for j, op_j in enumerate(basis):
                if not truncation.keep_pair(
                    op_i.min_order, op_j.min_order, op_i.monomial, op_j.monomial
                ):
                    continue
                comm_ij = self._commutator.commutator(eta_i, inflated_cache[op_j.monomial])
                if comm_ij.is_zero:
                    continue
                folded = sym.fold_expression(comm_ij)
                pair_order = op_i.min_order + op_j.min_order
                for rep_k, coeff in sorted(folded.items()):
                    k = rep_to_index.get(rep_k)
                    if k is None:
                        continue
                    raw_constants.append(
                        RawStructureConstant(
                            k=k, i=i, j=j, coeff=coeff, order=pair_order
                        )
                    )
                    g0, g1 = (i, j) if i <= j else (j, i)
                    key = (k, g0, g1)
                    combined_accum[key] += coeff
                    combined_order[key] = pair_order

        raw_constants.sort(key=lambda c: (c.order, c.i, c.j, c.k))
        combined_terms = [
            CombinedBilinearTerm(
                k=k, g0=g0, g1=g1, coeff=coeff, order=combined_order[(k, g0, g1)]
            )
            for (k, g0, g1), coeff in sorted(combined_accum.items())
            if coeff != 0
        ]

        return FlowEquationSystem(
            basis=basis,
            raw_constants=raw_constants,
            combined_terms=combined_terms,
            generator_name=generator.name,
            truncation_name=truncation.name,
            symmetry_name=type(sym).__name__,
            model_omega=model.omega,
            is_perturbative=is_pert,
            max_order=resolved_max_order,
        )

    # ------------------------------------------------------------------
    # Wegner canonical generator eta_W = [H_d, H_nd] -> cubic system
    # ------------------------------------------------------------------
    def _build_wegner(
        self,
        model: QuarticOscillatorModel,
        generator: WegnerGenerator,
        truncation: TruncationScheme,
        sym: Symmetry,
    ) -> WegnerFlowEquationSystem:
        bare_terms = model.bare_terms(sym)
        bare_by_monomial: dict[BosonicMonomial, BareOperatorTerm] = {
            t.monomial: t for t in bare_terms
        }

        is_hermitian_sym = isinstance(sym, HermitianSymmetry)
        inflated_cache: dict[BosonicMonomial, OperatorExpression] = {}
        min_orders: dict[BosonicMonomial, int] = {}
        eta_pair_cache: dict[tuple[BosonicMonomial, BosonicMonomial, int], OperatorExpression] = {}

        def keep_orbit(rep: BosonicMonomial, order: int) -> bool:
            return all(truncation.keep_term(mem, order) for mem in sym.orbit(rep))

        def register_operator(rep: BosonicMonomial, order: int) -> None:
            min_orders[rep] = order
            inflated = sym.inflate(rep)
            if is_hermitian_sym and not inflated.is_hermitian():
                raise RuntimeError(f"Basis operator for {rep} is not Hermitian.")
            inflated_cache[rep] = inflated

        def filter_intermediate_eta(
            eta_expr: OperatorExpression, eta_order: int
        ) -> OperatorExpression:
            if not generator.truncate_generator or eta_expr.is_zero:
                return eta_expr
            kept: dict[BosonicMonomial, Fraction] = {}
            for mon, coeff in eta_expr.terms.items():
                rep = sym.canonical_representative(mon)
                if keep_orbit(rep, eta_order):
                    kept[mon] = coeff
            filtered = OperatorExpression(kept)
            if is_hermitian_sym and not filtered.is_anti_hermitian():
                raise RuntimeError("Filtered Wegner generator violated anti-Hermiticity.")
            return filtered

        def get_eta_ab(
            rep_a: BosonicMonomial, rep_b: BosonicMonomial, eta_order: int
        ) -> OperatorExpression:
            # Cache key uses eta_order only for perturbative schemes (0 otherwise)
            ord_key = eta_order if truncation.is_perturbative_expansion else 0
            cache_key = (rep_a, rep_b, ord_key)
            cached = eta_pair_cache.get(cache_key)
            if cached is not None:
                return cached
            raw_eta = self._commutator.commutator(inflated_cache[rep_a], inflated_cache[rep_b])
            if is_hermitian_sym and not raw_eta.is_anti_hermitian():
                raise RuntimeError(
                    f"Wegner commutator [{rep_a}, {rep_b}] is not anti-Hermitian."
                )
            filtered = filter_intermediate_eta(raw_eta, eta_order)
            eta_pair_cache[cache_key] = filtered
            return filtered

        def net_triple_folded(
            rep_x: BosonicMonomial,
            rep_y: BosonicMonomial,
            rep_z: BosonicMonomial,
        ) -> dict[BosonicMonomial, Fraction]:
            """Evaluate net operator contribution of unordered triple {x, y, z} to [[H_d, H_nd], H]."""
            net = OperatorExpression.zero()
            seen_perms: set[tuple[BosonicMonomial, BosonicMonomial, BosonicMonomial]] = set()
            for a, b, c in itertools.permutations((rep_x, rep_y, rep_z)):
                if not a.is_diagonal or b.is_diagonal:
                    continue
                if (a, b, c) in seen_perms:
                    continue
                seen_perms.add((a, b, c))
                oa, ob, oc = min_orders[a], min_orders[b], min_orders[c]
                if not truncation.keep_triple(oa, ob, oc, a, b, c):
                    continue
                eta_ab = get_eta_ab(a, b, oa + ob)
                if eta_ab.is_zero:
                    continue
                net = net + self._commutator.commutator(eta_ab, inflated_cache[c])
            if net.is_zero:
                return {}
            return sym.fold_expression(net)

        if truncation.is_perturbative_expansion:
            max_order = truncation.max_order
            if max_order is None:
                raise ValueError(
                    f"Perturbative truncation {truncation.name!r} must specify an integer max_order."
                )
            ops_by_order: dict[int, list[BosonicMonomial]] = defaultdict(list)

            for order in range(max_order + 1):
                for term in bare_terms:
                    if term.min_order == order and term.monomial not in min_orders:
                        if keep_orbit(term.monomial, order):
                            register_operator(term.monomial, order)
                            ops_by_order[order].append(term.monomial)

                # Inner triples: oa + ob + oc == order with 0 <= oa <= ob <= oc < order
                for oa in range(0, order):
                    for ob in range(oa, order):
                        oc = order - oa - ob
                        if oc < ob or oc >= order:
                            continue
                        la = list(ops_by_order[oa])
                        lb = list(ops_by_order[ob])
                        lc = list(ops_by_order[oc])
                        for ia, rx in enumerate(la):
                            sb = ia if oa == ob else 0
                            for ib in range(sb, len(lb)):
                                ry = lb[ib]
                                sc = ib if ob == oc else 0
                                for ic in range(sc, len(lc)):
                                    rz = lc[ic]
                                    if not (
                                        (rx.is_diagonal or ry.is_diagonal or rz.is_diagonal)
                                        and (not rx.is_diagonal or not ry.is_diagonal or not rz.is_diagonal)
                                    ):
                                        continue
                                    folded = net_triple_folded(rx, ry, rz)
                                    for rep_k in folded:
                                        if rep_k not in min_orders and keep_orbit(rep_k, order):
                                            register_operator(rep_k, order)
                                            ops_by_order[order].append(rep_k)

                # Outer closure: (order, 0, 0) triples until basis at `order` stabilizes
                if order == 0:
                    frontier_0 = list(ops_by_order[0])
                    while frontier_0:
                        next_0: list[BosonicMonomial] = []
                        cur_0 = list(ops_by_order[0])
                        for rx in frontier_0:
                            for ib, ry in enumerate(cur_0):
                                for ic in range(ib, len(cur_0)):
                                    rz = cur_0[ic]
                                    if not (
                                        (rx.is_diagonal or ry.is_diagonal or rz.is_diagonal)
                                        and (not rx.is_diagonal or not ry.is_diagonal or not rz.is_diagonal)
                                    ):
                                        continue
                                    folded = net_triple_folded(rx, ry, rz)
                                    for rep_k in folded:
                                        if rep_k not in min_orders and keep_orbit(rep_k, 0):
                                            register_operator(rep_k, 0)
                                            ops_by_order[0].append(rep_k)
                                            next_0.append(rep_k)
                        frontier_0 = next_0
                else:
                    frontier = list(ops_by_order[order])
                    order0_ops = list(ops_by_order[0])
                    while frontier and order0_ops:
                        next_frontier: list[BosonicMonomial] = []
                        for rn in frontier:
                            for i0, r0a in enumerate(order0_ops):
                                for j0 in range(i0, len(order0_ops)):
                                    r0b = order0_ops[j0]
                                    if not (
                                        (rn.is_diagonal or r0a.is_diagonal or r0b.is_diagonal)
                                        and (not rn.is_diagonal or not r0a.is_diagonal or not r0b.is_diagonal)
                                    ):
                                        continue
                                    folded = net_triple_folded(rn, r0a, r0b)
                                    for rep_k in folded:
                                        if rep_k not in min_orders and keep_orbit(rep_k, order):
                                            register_operator(rep_k, order)
                                            ops_by_order[order].append(rep_k)
                                            next_frontier.append(rep_k)
                        frontier = next_frontier

            ordered_reps = sorted(
                min_orders.keys(),
                key=lambda m: (min_orders[m], m.band, m.degree, m.m, m.n),
            )
            is_pert = True
            resolved_max_order: int | None = max_order
        else:
            # Non-perturbative fixed-point basis discovery for Wegner
            discovered_list: list[BosonicMonomial] = []
            for term in bare_terms:
                if term.monomial not in min_orders and keep_orbit(term.monomial, term.min_order):
                    register_operator(term.monomial, term.min_order)
                    discovered_list.append(term.monomial)

            old_count = 0
            while old_count < len(discovered_list):
                new_start = old_count
                current_end = len(discovered_list)
                # Evaluate all unordered triples with max index in [new_start, current_end)
                for iz in range(new_start, current_end):
                    rz = discovered_list[iz]
                    for iy in range(0, iz + 1):
                        ry = discovered_list[iy]
                        for ix in range(0, iy + 1):
                            rx = discovered_list[ix]
                            if not (
                                (rx.is_diagonal or ry.is_diagonal or rz.is_diagonal)
                                and (not rx.is_diagonal or not ry.is_diagonal or not rz.is_diagonal)
                            ):
                                continue
                            folded = net_triple_folded(rx, ry, rz)
                            triple_ord = min_orders[rx] + min_orders[ry] + min_orders[rz]
                            for rep_k in folded:
                                if rep_k not in min_orders and keep_orbit(rep_k, triple_ord):
                                    register_operator(rep_k, triple_ord)
                                    discovered_list.append(rep_k)
                old_count = current_end

            ordered_reps = self._sort_nonperturbative_basis(min_orders.keys(), bare_by_monomial)
            is_pert = False
            resolved_max_order = None

        rep_to_index = {rep: idx for idx, rep in enumerate(ordered_reps)}
        basis: list[BasisOperator] = []
        for idx, rep in enumerate(ordered_reps):
            bare = bare_by_monomial.get(rep)
            basis.append(
                BasisOperator(
                    index=idx,
                    monomial=rep,
                    min_order=min_orders[rep],
                    orbit_weight=sym.orbit_weight(rep),
                    in_generator=not rep.is_diagonal,
                    h0_unit_coeff=bare.h0_unit_coeff if bare is not None else Fraction(0),
                    v_unit_coeff=bare.v_unit_coeff if bare is not None else Fraction(0),
                )
            )

        # Stage 2: Construct factored generator basis {B_p} and W_{p;a,b} from [A_a, A_b].
        diag_ops = [op for op in basis if op.monomial.is_diagonal]
        off_ops = [op for op in basis if not op.monomial.is_diagonal]

        raw_w_entries: list[tuple[BosonicMonomial, int, int, Fraction, int]] = []
        gen_monomials_set: set[BosonicMonomial] = set()

        for op_a in diag_ops:
            for op_b in off_ops:
                eta_order = op_a.min_order + op_b.min_order
                if is_pert and resolved_max_order is not None and eta_order > resolved_max_order:
                    continue
                eta_ab = get_eta_ab(op_a.monomial, op_b.monomial, eta_order)
                if eta_ab.is_zero:
                    continue
                if isinstance(sym, HermitianSymmetry):
                    folded_eta = sym.fold_anti_hermitian(eta_ab)
                else:
                    folded_eta = sym.fold_expression(eta_ab)
                for gen_rep, coeff in folded_eta.items():
                    gen_monomials_set.add(gen_rep)
                    raw_w_entries.append((gen_rep, op_a.index, op_b.index, coeff, eta_order))

        ordered_gen_reps = sorted(
            gen_monomials_set, key=lambda m: (m.degree, m.band, m.m, m.n)
        )
        gen_rep_to_idx = {rep: idx for idx, rep in enumerate(ordered_gen_reps)}
        generator_basis = [
            GeneratorBasisOperator(
                index=idx,
                monomial=rep,
                orbit_weight=sym.orbit_weight(rep),
            )
            for idx, rep in enumerate(ordered_gen_reps)
        ]

        generator_terms = sorted(
            (
                WegnerGeneratorTerm(
                    p=gen_rep_to_idx[gen_rep], a=a, b=b, coeff=coeff, order=eta_ord
                )
                for gen_rep, a, b, coeff, eta_ord in raw_w_entries
            ),
            key=lambda t: (t.order, t.p, t.a, t.b),
        )

        # Stage 3: Construct second-stage commutator tensor D_tilde_{k;p,c} from [B_p, A_c].
        commutator_terms: list[WegnerCommutatorTerm] = []
        d_by_pc: dict[tuple[int, int], list[tuple[int, Fraction]]] = defaultdict(list)

        for gen_op in generator_basis:
            if isinstance(sym, HermitianSymmetry):
                b_expr = sym.inflate_anti_hermitian(gen_op.monomial)
            else:
                b_expr = sym.inflate(gen_op.monomial)
            for op_c in basis:
                comm_pc = self._commutator.commutator(b_expr, inflated_cache[op_c.monomial])
                if comm_pc.is_zero:
                    continue
                folded_pc = sym.fold_expression(comm_pc)
                for rep_k, coeff in sorted(folded_pc.items()):
                    k = rep_to_index.get(rep_k)
                    if k is None:
                        continue
                    commutator_terms.append(
                        WegnerCommutatorTerm(k=k, p=gen_op.index, c=op_c.index, coeff=coeff)
                    )
                    d_by_pc[(gen_op.index, op_c.index)].append((k, coeff))

        commutator_terms.sort(key=lambda t: (t.k, t.p, t.c))

        # Stage 4: Expand exact raw cubic constants C_{k;a,b,c} and combined cubic terms.
        w_by_ab: dict[tuple[int, int], list[tuple[int, Fraction]]] = defaultdict(list)
        for gt in generator_terms:
            w_by_ab[(gt.a, gt.b)].append((gt.p, gt.coeff))

        raw_cubic_constants: list[RawCubicStructureConstant] = []
        combined_cubic_accum: dict[tuple[int, tuple[int, int, int]], Fraction] = defaultdict(Fraction)
        combined_cubic_order: dict[tuple[int, tuple[int, int, int]], int] = {}

        for (a, b), p_list in sorted(w_by_ab.items()):
            op_a = basis[a]
            op_b = basis[b]
            for op_c in basis:
                c = op_c.index
                if not truncation.keep_triple(
                    op_a.min_order,
                    op_b.min_order,
                    op_c.min_order,
                    op_a.monomial,
                    op_b.monomial,
                    op_c.monomial,
                ):
                    continue
                triple_order = op_a.min_order + op_b.min_order + op_c.min_order
                k_accum: dict[int, Fraction] = defaultdict(Fraction)
                for p, w_coeff in p_list:
                    for k, d_coeff in d_by_pc.get((p, c), ()):
                        k_accum[k] += w_coeff * d_coeff
                sorted_triple = tuple(sorted((a, b, c)))
                for k, total_coeff in sorted(k_accum.items()):
                    if total_coeff == 0:
                        continue
                    raw_cubic_constants.append(
                        RawCubicStructureConstant(
                            k=k, a=a, b=b, c=c, coeff=total_coeff, order=triple_order
                        )
                    )
                    key = (k, sorted_triple)  # type: ignore[assignment]
                    combined_cubic_accum[key] += total_coeff
                    combined_cubic_order[key] = triple_order

        raw_cubic_constants.sort(key=lambda r: (r.order, r.a, r.b, r.c, r.k))
        combined_cubic_terms = [
            CombinedPolynomialTerm(
                k=k,
                indices=indices,
                coeff=coeff,
                order=combined_cubic_order[(k, indices)],
            )
            for (k, indices), coeff in sorted(combined_cubic_accum.items())
            if coeff != 0
        ]

        return WegnerFlowEquationSystem(
            basis=basis,
            generator_basis=generator_basis,
            generator_terms=generator_terms,
            commutator_terms=commutator_terms,
            raw_cubic_constants=raw_cubic_constants,
            combined_cubic_terms=combined_cubic_terms,
            generator_name=generator.name,
            truncation_name=truncation.name,
            symmetry_name=type(sym).__name__,
            truncate_generator=generator.truncate_generator,
            model_omega=model.omega,
            is_perturbative=is_pert,
            max_order=resolved_max_order,
        )

    @staticmethod
    def _sort_nonperturbative_basis(
        reps: Iterable[BosonicMonomial],
        bare_by_monomial: dict[BosonicMonomial, BareOperatorTerm],
    ) -> list[BosonicMonomial]:
        """Canonically order non-perturbative basis: H_0 bare ops, then V bare ops,
        then generated ops by (degree, band, m, n).
        """
        def sort_key(m: BosonicMonomial) -> tuple[int, int, int, int, int, int]:
            bare = bare_by_monomial.get(m)
            if bare is not None:
                return (bare.min_order, 0, m.band, m.degree, m.m, m.n)
            return (2, m.degree, m.band, m.degree, m.m, m.n)

        return sorted(reps, key=sort_key)
