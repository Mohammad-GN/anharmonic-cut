"""Configuration validation, factories, and resolved run specifications for CUT benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from anharmonic_cut.algebra import (
    BosonicMonomial,
    HermitianSymmetry,
    IdentitySymmetry,
    Symmetry,
)
from anharmonic_cut.generators import (
    Generator,
    MKUGenerator,
    ReducedGenerator,
    WegnerGenerator,
)
from anharmonic_cut.integrator import (
    AdaptiveRKAIntegrator,
    FlowConfig,
    NumericalIntegrator,
    RK4Integrator,
)
from anharmonic_cut.rod import RODConvention
from anharmonic_cut.truncations import (
    BandWidthTruncation,
    CompositeTruncation,
    DegreeTruncation,
    NoTruncation,
    ParticleNumberTruncation,
    PerturbativeOrderTruncation,
    TruncationScheme,
)

SUPPORTED_GENERATORS = ("MKU", "Reduced", "Wegner")
SUPPORTED_TRUNCATIONS = (
    "perturbative_order",
    "degree",
    "particle_number",
    "bandwidth",
    "composite",
    "none",
)
SUPPORTED_OMAX_MODES = ("off", "omax_only", "compare")
SUPPORTED_CONVERGENCE_POLICIES = ("all_independent", "stop_after_first_failure")
SUPPORTED_ERROR_Y_SCALES = ("linear", "log")
SUPPORTED_FIGURE_FORMATS = ("pdf", "png")
SUPPORTED_ERROR_DOMAIN_MODES = ("common", "method_specific", "both")
SUPPORTED_PLOT_CATEGORIES = (
    "energy",
    "error_vs_g",
    "error_vs_order",
    "rod",
    "direct_comparisons",
)
DEFAULT_PLOT_SELECTION: dict[str, bool] = {
    "energy": True,
    "error_vs_g": True,
    "error_vs_order": False,
    "rod": True,
    "direct_comparisons": True,
}
DEFAULT_ERROR_VS_ORDER_COUPLINGS: tuple[float, ...] = (0.25, 0.5, 1.0)

GENERATOR_STABILITY: dict[str, str] = {
    "MKU": "stable",
    "Reduced": "stable",
    "Wegner": "experimental",
}

TRUNCATION_STABILITY: dict[str, str] = {
    "perturbative_order": "stable",
    "degree": "experimental",
    "particle_number": "experimental",
    "composite": "experimental",
    "bandwidth": "invalid_standalone",
    "none": "invalid_standalone",
}


def _slug(text: str) -> str:
    cleaned = []
    for ch in text:
        if ch.isalnum() or ch in ("_", "-"):
            cleaned.append(ch)
        else:
            cleaned.append("_")
    return "".join(cleaned).strip("_")


def build_symmetry(name: str) -> Symmetry:
    """Construct a validated Symmetry instance from configuration string."""
    if not isinstance(name, str):
        raise TypeError(f"SYMMETRY must be a string, got {type(name).__name__}.")
    key = name.strip().lower()
    if key in ("hermitian", "hermitiansymmetry"):
        return HermitianSymmetry()
    if key in ("identity", "identitysymmetry", "none"):
        return IdentitySymmetry()
    raise ValueError(
        f"Unknown SYMMETRY {name!r}. Supported values: 'Hermitian', 'Identity'."
    )


def build_rod_convention(name: str) -> RODConvention:
    """Construct a validated RODConvention from configuration string."""
    if isinstance(name, RODConvention):
        return name
    if not isinstance(name, str):
        raise TypeError(f"ROD_CONVENTION must be a string, got {type(name).__name__}.")
    key = name.strip().lower()
    for conv in RODConvention:
        if key in (conv.value.lower(), conv.name.lower()):
            return conv
    valid = ", ".join(c.value for c in RODConvention)
    raise ValueError(f"Unknown ROD_CONVENTION {name!r}. Supported values: {valid}.")


def build_generator(spec: Mapping[str, Any]) -> tuple[Generator, str, dict[str, Any]]:
    """Construct a validated Generator from a configuration dictionary.

    Returns ``(generator_instance, canonical_type, normalized_params)``.
    """
    if not isinstance(spec, Mapping):
        raise TypeError(f"Generator spec must be a dict/mapping, got {type(spec).__name__}.")
    raw_type = spec.get("type")
    if not isinstance(raw_type, str) or not raw_type.strip():
        raise ValueError("Generator spec must specify a non-empty string 'type'.")
    params = spec.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, Mapping):
        raise TypeError(f"Generator 'params' must be a dict/mapping, got {type(params).__name__}.")

    gen_type = raw_type.strip()
    if gen_type == "MKU":
        if params:
            raise ValueError(
                f"MKUGenerator accepts no parameters, got unexpected params: {dict(params)}."
            )
        return MKUGenerator(), "MKU", {}

    if gen_type == "Reduced":
        unknown = set(params.keys()) - {"qp"}
        if unknown:
            raise ValueError(
                f"ReducedGenerator received unknown parameters {sorted(unknown)}. Allowed: ['qp']."
            )
        if "qp" not in params or params["qp"] is None:
            raise ValueError(
                "ReducedGenerator requires explicit non-negative integer parameter 'qp' in "
                "GENERATOR['params'] (for example, {'qp': 1} when requesting ENERGY_LEVELS = (0, 1)). "
                "No default 'qp' is assumed."
            )
        qp = params["qp"]
        gen = ReducedGenerator(qp=qp)
        return gen, "Reduced", {"qp": gen.qp}

    if gen_type == "Wegner":
        unknown = set(params.keys()) - {"truncate_generator"}
        if unknown:
            raise ValueError(
                f"WegnerGenerator received unknown parameters {sorted(unknown)}. "
                f"Allowed: ['truncate_generator']."
            )
        if "truncate_generator" not in params or params["truncate_generator"] is None:
            raise ValueError(
                "WegnerGenerator requires explicit boolean parameter 'truncate_generator' in "
                "GENERATOR['params'] (True or False). No implicit default is assumed."
            )
        trunc_gen = params["truncate_generator"]
        if not isinstance(trunc_gen, bool):
            raise ValueError(
                f"Wegner 'truncate_generator' must be a bool, got {trunc_gen!r}."
            )
        gen = WegnerGenerator(truncate_generator=trunc_gen)
        return gen, "Wegner", {"truncate_generator": gen.truncate_generator}

    raise ValueError(
        f"Unknown generator type {raw_type!r}. Supported generator types: {list(SUPPORTED_GENERATORS)}."
    )


def _spec_contains_perturbative(spec: Mapping[str, Any]) -> bool:
    t = str(spec.get("type", "")).strip().lower()
    if t == "perturbative_order":
        return True
    if t == "composite":
        schemes = spec.get("params", {}).get("schemes", spec.get("schemes", ()))
        return any(_spec_contains_perturbative(s) for s in schemes if isinstance(s, Mapping))
    return False


def _extract_perturbative_order_from_spec(spec: Mapping[str, Any]) -> int | None:
    t = str(spec.get("type", "")).strip().lower()
    if t == "perturbative_order":
        params = spec.get("params") or {}
        if "order" in spec:
            return spec["order"]
        if "max_order" in spec:
            return spec["max_order"]
        if isinstance(params, Mapping):
            if "max_order" in params:
                return params["max_order"]
            if "order" in params:
                return params["order"]
        return None
    if t == "composite":
        params = spec.get("params") or {}
        schemes = params.get("schemes", spec.get("schemes", ()))
        orders = [
            o
            for s in schemes
            if isinstance(s, Mapping)
            and (o := _extract_perturbative_order_from_spec(s)) is not None
        ]
        return min(orders) if orders else None
    return None


def build_truncation(
    spec: Mapping[str, Any],
    *,
    override_order: int | None = None,
    require_finite_closing: bool = True,
) -> tuple[TruncationScheme, str, dict[str, Any], int | None]:
    """Construct and validate a TruncationScheme from a configuration dictionary.

    Returns ``(truncation_instance, canonical_type, normalized_params, perturbative_order)``.
    """
    if not isinstance(spec, Mapping):
        raise TypeError(f"Truncation spec must be a dict/mapping, got {type(spec).__name__}.")
    raw_type = spec.get("type")
    if not isinstance(raw_type, str) or not raw_type.strip():
        raise ValueError("Truncation spec must specify a non-empty string 'type'.")

    t_type = raw_type.strip().lower()
    params = spec.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, Mapping):
        raise TypeError(f"Truncation 'params' must be a dict/mapping, got {type(params).__name__}.")

    if t_type == "perturbative_order":
        unknown = set(params.keys()) - {"max_order", "order"}
        if unknown:
            raise ValueError(
                f"perturbative_order truncation received unknown params {sorted(unknown)}."
            )
        ord_val = override_order
        if ord_val is None:
            ord_val = spec.get("order", spec.get("max_order", params.get("max_order", params.get("order"))))
        if ord_val is None or isinstance(ord_val, bool) or not isinstance(ord_val, int) or ord_val < 0:
            raise ValueError(
                f"perturbative_order truncation requires a non-negative integer order, got {ord_val!r}."
            )
        scheme: TruncationScheme = PerturbativeOrderTruncation(max_order=ord_val)
        return scheme, "perturbative_order", {"max_order": ord_val}, ord_val

    if t_type == "degree":
        unknown = set(params.keys()) - {"max_degree"}
        if unknown:
            raise ValueError(f"degree truncation received unknown params {sorted(unknown)}.")
        max_deg = params.get("max_degree", spec.get("max_degree"))
        if max_deg is None:
            raise ValueError("degree truncation requires parameter 'max_degree'.")
        scheme = DegreeTruncation(max_degree=max_deg)
        return scheme, "degree", {"max_degree": max_deg}, None

    if t_type == "particle_number":
        allowed_keys = {"max_n", "max_cre", "max_ann", "allowed_blocks"}
        unknown = set(params.keys()) - allowed_keys
        if unknown:
            raise ValueError(
                f"particle_number truncation received unknown params {sorted(unknown)}."
            )
        norm_params: dict[str, Any] = {}
        kwargs: dict[str, Any] = {}
        for k in ("max_n", "max_cre", "max_ann"):
            if k in params and params[k] is not None:
                kwargs[k] = params[k]
                norm_params[k] = params[k]
        if "allowed_blocks" in params and params["allowed_blocks"] is not None:
            blocks = [tuple(pair) for pair in params["allowed_blocks"]]
            kwargs["allowed_blocks"] = blocks
            norm_params["allowed_blocks"] = [list(pair) for pair in blocks]
        scheme = ParticleNumberTruncation(**kwargs)
        if require_finite_closing and not scheme.is_finite_closing:
            raise ValueError(
                f"Truncation {scheme.name!r} is not finite-closing (both creation and "
                f"annihilation powers must be bounded for standalone closure)."
            )
        return scheme, "particle_number", norm_params, None

    if t_type == "bandwidth":
        unknown = set(params.keys()) - {"max_band"}
        if unknown:
            raise ValueError(f"bandwidth truncation received unknown params {sorted(unknown)}.")
        max_band = params.get("max_band", spec.get("max_band"))
        if max_band is None:
            raise ValueError("bandwidth truncation requires parameter 'max_band'.")
        scheme = BandWidthTruncation(max_band=max_band)
        if require_finite_closing:
            raise ValueError(
                f"BandWidthTruncation(max_band={max_band}) does not guarantee finite operator "
                f"closure on its own. Combine it with a finite-closing truncation (such as "
                f"'perturbative_order', 'degree', or bounded 'particle_number') via 'composite'."
            )
        return scheme, "bandwidth", {"max_band": max_band}, None

    if t_type == "none":
        if params:
            raise ValueError(f"none truncation accepts no parameters, got {dict(params)}.")
        scheme = NoTruncation()
        if require_finite_closing:
            raise ValueError(
                "NoTruncation cannot be used as a standalone finite flow closure on the "
                "unbounded quartic bosonic oscillator."
            )
        return scheme, "none", {}, None

    if t_type == "composite":
        raw_schemes = params.get("schemes", spec.get("schemes"))
        if not isinstance(raw_schemes, Sequence) or isinstance(raw_schemes, (str, bytes)) or not raw_schemes:
            raise ValueError("composite truncation requires a non-empty list of 'schemes'.")
        built_schemes: list[TruncationScheme] = []
        norm_sub: list[dict[str, Any]] = []
        pert_orders: list[int] = []
        for sub in raw_schemes:
            sub_is_pert = _spec_contains_perturbative(sub)
            s_obj, s_type, s_params, s_ord = build_truncation(
                sub,
                override_order=override_order if sub_is_pert else None,
                require_finite_closing=False,
            )
            built_schemes.append(s_obj)
            norm_sub.append({"type": s_type, "params": s_params})
            if s_ord is not None:
                pert_orders.append(s_ord)
        scheme = CompositeTruncation(built_schemes)
        if require_finite_closing and not scheme.is_finite_closing:
            raise ValueError(
                f"CompositeTruncation {scheme.name!r} does not contain any finite-closing "
                f"truncation scheme (e.g. perturbative_order, degree, or bounded particle_number)."
            )
        pert_order = min(pert_orders) if pert_orders else None
        return scheme, "composite", {"schemes": norm_sub}, pert_order

    raise ValueError(
        f"Unknown truncation type {raw_type!r}. Supported types: {list(SUPPORTED_TRUNCATIONS)}."
    )


def build_integrator(spec: Mapping[str, Any]) -> NumericalIntegrator:
    """Construct a validated NumericalIntegrator from configuration."""
    raw_type = str(spec.get("type", "AdaptiveRKA")).strip()
    if raw_type == "AdaptiveRKA":
        return AdaptiveRKAIntegrator()
    if raw_type == "RK4":
        return RK4Integrator()
    raise ValueError(
        f"Unknown integrator type {raw_type!r}. Supported types: ['AdaptiveRKA', 'RK4']."
    )


@dataclass(frozen=True)
class OmaxSpec:
    """Resolved DeepCUT O_max pruning configuration for a single run."""

    enabled: bool
    max_order: int | None = None
    target_qp: int | None = None
    target_monomials: tuple[tuple[int, int], ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False}
        out: dict[str, Any] = {"enabled": True, "max_order": self.max_order}
        if self.target_qp is not None:
            out["target_qp"] = self.target_qp
        if self.target_monomials is not None:
            out["target_monomials"] = [list(mn) for mn in self.target_monomials]
        return out


@dataclass(frozen=True)
class ResolvedRunSpec:
    """Fully validated single CUT calculation specification ready for execution."""

    run_id: str
    display_label: str
    source: str  # "primary_sweep", "primary_omax", or "comparison_case"
    comparison_group: str | None
    omax_pair_key: str | None  # Links full and pruned runs when OMAX mode == "compare"
    generator: Generator
    generator_type: str
    generator_params: dict[str, Any]
    truncation: TruncationScheme
    truncation_type: str
    truncation_params: dict[str, Any]
    order: int | None
    variant: str  # "full" or f"omax_qp{qp}"
    omax: OmaxSpec
    rod_couplings: tuple[float, ...]
    decoupled_max_level: int | None = None
    generator_stability: str = "stable"
    truncation_stability: str = "stable"

    @property
    def is_experimental(self) -> bool:
        return self.generator_stability != "stable" or self.truncation_stability != "stable"


@dataclass(frozen=True)
class DirectComparisonSpec:
    """Resolved user-selected direct comparison group across compatible CUT runs."""

    name: str
    members: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "members": list(self.members)}


@dataclass(frozen=True)
class ResolvedBenchmarkConfig:
    """Validated, fully resolved benchmark configuration."""

    output_name: str
    omega: float
    omega_exact: Fraction
    g_min: float
    g_max: float
    g_step: float
    g_values: tuple[float, ...]
    energy_levels: tuple[int, ...]
    min_order: int
    max_order: int
    symmetry: Symmetry
    symmetry_name: str
    rod_convention: RODConvention
    integrator: NumericalIntegrator
    integrator_type: str
    energy_flow_config: FlowConfig
    rod_flow_config: FlowConfig
    spectrum_residual_rod_tol: float
    ed_cutoffs: tuple[int, ...]
    ed_tol: float
    energy_inset_enabled: bool
    energy_inset_g_range: tuple[float, float]
    save_plot_data: bool
    convergence_policy: str
    generate_error_plots: bool
    error_y_scale: str
    figure_format: str
    png_dpi: int
    plot_selection: dict[str, bool]
    error_domain_mode: str
    figure_count_warning_threshold: int
    error_vs_order_couplings: tuple[float, ...]
    direct_comparisons_mode: str
    direct_comparisons: tuple[DirectComparisonSpec, ...]
    rod_max_stored_points: int
    run_primary: bool
    primary_generator_type: str
    primary_truncation_type: str
    primary_omax_mode: str
    runs: tuple[ResolvedRunSpec, ...]
    raw_config_snapshot: dict[str, Any] = field(default_factory=dict)


def validate_error_y_scale(value: Any) -> str:
    """Validate and normalize ERROR_Y_SCALE ('linear' or 'log')."""
    if not isinstance(value, str):
        raise ValueError(
            f"ERROR_Y_SCALE must be a string in {list(SUPPORTED_ERROR_Y_SCALES)}, got {value!r}."
        )
    norm = value.strip().lower()
    if norm not in SUPPORTED_ERROR_Y_SCALES:
        raise ValueError(
            f"Invalid ERROR_Y_SCALE {value!r}. Supported values: {list(SUPPORTED_ERROR_Y_SCALES)}."
        )
    return norm


def validate_figure_format(value: Any) -> str:
    """Validate and normalize FIGURE_FORMAT ('pdf' or 'png')."""
    if not isinstance(value, str):
        raise ValueError(
            f"FIGURE_FORMAT must be a string in {list(SUPPORTED_FIGURE_FORMATS)}, got {value!r}."
        )
    norm = value.strip().lower()
    if norm not in SUPPORTED_FIGURE_FORMATS:
        raise ValueError(
            f"Invalid FIGURE_FORMAT {value!r}. Supported values: {list(SUPPORTED_FIGURE_FORMATS)} "
            f"(only one format may be generated per run)."
        )
    return norm


def validate_png_dpi(value: Any) -> int:
    """Validate PNG_DPI (integer >= 72)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 72:
        raise ValueError(f"PNG_DPI must be an integer >= 72, got {value!r}.")
    return int(value)


def validate_error_domain_mode(value: Any) -> str:
    """Validate and normalize ERROR_DOMAIN_MODE ('common', 'method_specific', or 'both')."""
    if not isinstance(value, str):
        raise ValueError(
            f"ERROR_DOMAIN_MODE must be a string in {list(SUPPORTED_ERROR_DOMAIN_MODES)}, got {value!r}."
        )
    norm = value.strip().lower()
    if norm not in SUPPORTED_ERROR_DOMAIN_MODES:
        raise ValueError(
            f"Invalid ERROR_DOMAIN_MODE {value!r}. Supported values: {list(SUPPORTED_ERROR_DOMAIN_MODES)}."
        )
    return norm


def validate_plot_selection(
    raw_selection: Any,
    *,
    legacy_generate_error_plots: bool | None = None,
) -> dict[str, bool]:
    """Validate PLOT_SELECTION mapping and merge with defaults."""
    selection = dict(DEFAULT_PLOT_SELECTION)
    if raw_selection is None:
        if legacy_generate_error_plots is False:
            selection["error_vs_g"] = False
            selection["error_vs_order"] = False
        return selection
    if not isinstance(raw_selection, Mapping):
        raise TypeError(f"PLOT_SELECTION must be a dict/mapping, got {type(raw_selection).__name__}.")
    for key, val in raw_selection.items():
        if key == "convergence_summary":
            raise ValueError(
                "PLOT_SELECTION key 'convergence_summary' is not supported: convergence_summary "
                "figures have been permanently removed from the plotting pipeline."
            )
        if key not in SUPPORTED_PLOT_CATEGORIES:
            raise ValueError(
                f"Unknown PLOT_SELECTION key {key!r}. Supported keys: {list(SUPPORTED_PLOT_CATEGORIES)}."
            )
        if not isinstance(val, bool):
            raise ValueError(
                f"PLOT_SELECTION[{key!r}] must be a bool, got {val!r}."
            )
        selection[key] = val
    return selection


def _parse_direct_comparisons_raw(raw_val: Any) -> tuple[str, list[tuple[str, tuple[str, ...]]]]:
    """Parse DIRECT_COMPARISONS ('all' or list of {'name': str, 'members': [str, ...]})."""
    if raw_val is None:
        return "all", []
    if isinstance(raw_val, str):
        if raw_val.strip().lower() == "all":
            return "all", []
        raise ValueError(
            f"DIRECT_COMPARISONS string value must be 'all', got {raw_val!r}. "
            f"Alternatively pass a list of {{'name': ..., 'members': [...]}} dicts."
        )
    if not isinstance(raw_val, Sequence) or isinstance(raw_val, (str, bytes)):
        raise TypeError(
            f"DIRECT_COMPARISONS must be 'all' or a list of comparison dicts, got {type(raw_val).__name__}."
        )
    parsed: list[tuple[str, tuple[str, ...]]] = []
    seen_names: set[str] = set()
    for idx, entry in enumerate(raw_val):
        if not isinstance(entry, Mapping):
            raise TypeError(f"DIRECT_COMPARISONS[{idx}] must be a dict/mapping.")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"DIRECT_COMPARISONS[{idx}] requires a non-empty string 'name'.")
        clean_name = name.strip()
        if clean_name in seen_names:
            raise ValueError(f"Duplicate DIRECT_COMPARISONS group name {clean_name!r}.")
        seen_names.add(clean_name)

        members_raw = entry.get("members")
        if (
            not isinstance(members_raw, Sequence)
            or isinstance(members_raw, (str, bytes))
            or len(members_raw) < 2
        ):
            raise ValueError(
                f"DIRECT_COMPARISONS[{idx}] ({clean_name!r}) requires 'members' with at least 2 run names."
            )
        members: list[str] = []
        for m in members_raw:
            if not isinstance(m, str) or not m.strip():
                raise ValueError(
                    f"DIRECT_COMPARISONS[{idx}] ({clean_name!r}): each member must be a non-empty string, got {m!r}."
                )
            ms = m.strip()
            if ms not in members:
                members.append(ms)
        if len(members) < 2:
            raise ValueError(
                f"DIRECT_COMPARISONS[{idx}] ({clean_name!r}) requires at least 2 distinct member names."
            )
        parsed.append((clean_name, tuple(members)))
    return "explicit", parsed


def _generate_coupling_grid(g_min: float, g_max: float, g_step: float) -> tuple[float, ...]:
    if not (math.isfinite(g_min) and math.isfinite(g_max) and math.isfinite(g_step)):
        raise ValueError("G_MIN, G_MAX, and G_STEP must be finite numbers.")
    if g_min < 0.0:
        raise ValueError(f"G_MIN must be >= 0 for a bounded quartic oscillator, got {g_min}.")
    if g_max < g_min:
        raise ValueError(f"G_MAX ({g_max}) must be >= G_MIN ({g_min}).")
    if g_step <= 0.0:
        raise ValueError(f"G_STEP must be strictly positive, got {g_step}.")
    if g_max == g_min:
        return (round(g_min, 10),)

    n_steps = int(round((g_max - g_min) / g_step))
    if not math.isclose(g_min + n_steps * g_step, g_max, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"(G_MAX - G_MIN) = {g_max - g_min} is not an integer multiple of G_STEP = {g_step}."
        )
    # Determine clean decimal precision from g_step string
    step_str = f"{g_step:.10f}".rstrip("0")
    decimals = len(step_str.split(".")[1]) if "." in step_str else 0
    return tuple(round(g_min + i * g_step, max(decimals, 2)) for i in range(n_steps + 1))


def _resolve_omax_spec(
    omax_cfg: Mapping[str, Any],
    *,
    truncation: TruncationScheme,
    underlying_order: int | None,
    energy_levels: Sequence[int],
    context_label: str,
) -> tuple[str, OmaxSpec | None]:
    """Validate an OMAX dictionary and return (mode, OmaxSpec | None)."""
    if not isinstance(omax_cfg, Mapping):
        raise TypeError(f"{context_label}: OMAX config must be a dict/mapping.")
    mode = str(omax_cfg.get("mode", "off")).strip().lower()
    if mode not in SUPPORTED_OMAX_MODES:
        raise ValueError(
            f"{context_label}: Unknown OMAX mode {mode!r}. Supported: {list(SUPPORTED_OMAX_MODES)}."
        )
    if mode == "off":
        return "off", None

    if not truncation.is_perturbative_expansion or underlying_order is None:
        raise ValueError(
            f"{context_label}: DeepCUT Omax (mode={mode!r}) requires a perturbative truncation "
            f"with valid O_min assignments, but got non-perturbative truncation {truncation.name!r}."
        )

    omax_max_order = omax_cfg.get("max_order", underlying_order)
    if isinstance(omax_max_order, bool) or not isinstance(omax_max_order, int) or omax_max_order < 0:
        raise ValueError(
            f"{context_label}: OMAX max_order must be a non-negative integer, got {omax_max_order!r}."
        )
    if omax_max_order > underlying_order:
        raise ValueError(
            f"{context_label}: OMAX max_order ({omax_max_order}) cannot exceed the underlying "
            f"perturbative truncation order ({underlying_order})."
        )

    target_qp = omax_cfg.get("target_qp", None)
    target_monomials_raw = omax_cfg.get("target_monomials", None)
    if target_qp is None and target_monomials_raw is None:
        raise ValueError(
            f"{context_label}: DeepCUT Omax (mode={mode!r}) requires explicit 'target_qp' "
            f"(e.g. target_qp={max(energy_levels)} for ENERGY_LEVELS={tuple(energy_levels)}) "
            f"or 'target_monomials'."
        )
    if target_qp is not None and target_monomials_raw is not None:
        raise ValueError(
            f"{context_label}: Specify either OMAX 'target_qp' or 'target_monomials', not both."
        )
    if target_qp is not None:
        if isinstance(target_qp, bool) or not isinstance(target_qp, int) or target_qp < 0:
            raise ValueError(
                f"{context_label}: OMAX target_qp must be a non-negative integer, got {target_qp!r}."
            )
        max_lvl = max(energy_levels)
        if target_qp < max_lvl:
            raise ValueError(
                f"{context_label}: OMAX target_qp={target_qp} is insufficient for requested "
                f"ENERGY_LEVELS={tuple(energy_levels)} (requires target_qp >= {max_lvl} because "
                f"DeepCUT O_max is target-sector dependent)."
            )
        return mode, OmaxSpec(enabled=True, max_order=omax_max_order, target_qp=target_qp)

    monos: list[tuple[int, int]] = []
    for item in target_monomials_raw:
        if isinstance(item, BosonicMonomial):
            monos.append((item.m, item.n))
        elif isinstance(item, Sequence) and len(item) == 2:
            m_val, n_val = item[0], item[1]
            # Validate via BosonicMonomial
            bm = BosonicMonomial(m_val, n_val)
            monos.append((bm.m, bm.n))
        else:
            raise ValueError(
                f"{context_label}: Invalid target_monomial entry {item!r}; expected (m, n) tuple."
            )
    if not monos:
        raise ValueError(f"{context_label}: OMAX target_monomials must be non-empty.")
    return mode, OmaxSpec(
        enabled=True, max_order=omax_max_order, target_monomials=tuple(monos)
    )


def _resolve_omax_orders(
    omax_orders_raw: Any,
    *,
    available_orders: Sequence[int],
    context_label: str,
) -> list[int]:
    """Resolve OMAX['orders'] supporting 'all' or an explicit non-empty list of ints."""
    avail_list = list(available_orders)
    if isinstance(omax_orders_raw, str):
        if omax_orders_raw.strip().lower() == "all":
            return avail_list
        raise ValueError(
            f"{context_label}: OMAX['orders'] string value must be 'all', got {omax_orders_raw!r}."
        )
    if (
        not isinstance(omax_orders_raw, Sequence)
        or isinstance(omax_orders_raw, (str, bytes))
        or not omax_orders_raw
    ):
        raise ValueError(
            f"{context_label}: OMAX['orders'] must be 'all' or a non-empty list of perturbative orders."
        )
    resolved: list[int] = []
    for item in omax_orders_raw:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(
                f"{context_label}: OMAX['orders'] entries must be integers, got {item!r}."
            )
        if item not in avail_list:
            raise ValueError(
                f"{context_label}: OMAX order {item} is outside configured order scope {avail_list}."
            )
        if item not in resolved:
            resolved.append(item)
    return resolved


def _validate_reduced_levels(
    gen: Generator,
    energy_levels: Sequence[int],
    *,
    context_label: str,
) -> int | None:
    """Validate that ReducedGenerator(qp) decouples all requested ENERGY_LEVELS."""
    if not isinstance(gen, ReducedGenerator):
        return None
    max_lvl = max(energy_levels)
    if gen.qp < max_lvl:
        raise ValueError(
            f"{context_label}: ReducedGenerator(qp={gen.qp}) only decouples Fock levels "
            f"0..{gen.qp}, which is insufficient for requested ENERGY_LEVELS={tuple(energy_levels)}. "
            f"Set 'params': {{'qp': {max_lvl}}} (or higher), or restrict ENERGY_LEVELS to levels <= {gen.qp}."
        )
    return gen.qp


def _select_rod_couplings(
    *,
    run_id: str,
    order: int | None,
    rod_couplings_by_order: Mapping[int, Sequence[float]],
    case_rod_couplings: Mapping[str, Sequence[float]],
    default_rod_couplings: Sequence[float],
    g_max: float,
) -> tuple[float, ...]:
    if run_id in case_rod_couplings:
        raw = case_rod_couplings[run_id]
    elif order is not None and order in rod_couplings_by_order:
        raw = rod_couplings_by_order[order]
    else:
        raw = default_rod_couplings
    cleaned: list[float] = []
    for val in raw:
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"ROD coupling must be finite and >= 0, got {val!r}.")
        if fval == 0.0:
            # g = 0 has identically zero ROD and is excluded from logarithmic ROD trajectories
            continue
        if fval <= g_max + 1e-12:
            cleaned.append(fval)
    if not cleaned:
        # Fallback to positive couplings inside (0, g_max]
        cleaned = [round(g_max * frac, 4) for frac in (0.25, 0.5, 0.75, 1.0) if g_max * frac > 0.0]
    return tuple(cleaned)


def validate_and_resolve_config(raw: Mapping[str, Any]) -> ResolvedBenchmarkConfig:
    """Validate a raw configuration mapping and resolve all executable CUT runs."""
    omega_raw = raw.get("OMEGA", 1.0)
    if isinstance(omega_raw, bool) or not isinstance(omega_raw, (int, float, Fraction)):
        raise TypeError(f"OMEGA must be numeric, got {type(omega_raw).__name__}.")
    omega_float = float(omega_raw)
    if not math.isfinite(omega_float) or omega_float <= 0.0:
        raise ValueError(f"OMEGA must be finite and > 0, got {omega_raw!r}.")
    omega_exact = (
        omega_raw
        if isinstance(omega_raw, Fraction)
        else Fraction(omega_raw).limit_denominator(10**6)
    )

    g_values_explicit = raw.get("G_VALUES", None)
    if g_values_explicit is not None:
        if (
            not isinstance(g_values_explicit, Sequence)
            or isinstance(g_values_explicit, (str, bytes))
            or not g_values_explicit
        ):
            raise ValueError("G_VALUES must be a non-empty sequence of non-negative finite floats.")
        parsed_gs = sorted({float(x) for x in g_values_explicit})
        if any((not math.isfinite(x)) or x < 0.0 for x in parsed_gs):
            raise ValueError(f"G_VALUES entries must be finite and >= 0, got {g_values_explicit!r}.")
        g_values = tuple(parsed_gs)
        g_min = g_values[0]
        g_max = g_values[-1]
        g_step = float(raw.get("G_STEP", 0.0))
    else:
        g_min = float(raw.get("G_MIN", 0.0))
        g_max = float(raw.get("G_MAX", 4.0))
        g_step = float(raw.get("G_STEP", 0.05))
        g_values = _generate_coupling_grid(g_min, g_max, g_step)

    levels_raw = raw.get("ENERGY_LEVELS", (0, 1))
    energy_levels = tuple(int(n) for n in levels_raw)
    if not energy_levels or any(n < 0 for n in energy_levels):
        raise ValueError(f"ENERGY_LEVELS must be non-empty non-negative integers, got {levels_raw!r}.")

    min_order = raw.get("MIN_ORDER", 2)
    max_order = raw.get("MAX_ORDER", 5)
    if isinstance(min_order, bool) or not isinstance(min_order, int) or min_order < 1:
        raise ValueError(f"MIN_ORDER must be an integer >= 1, got {min_order!r}.")
    if isinstance(max_order, bool) or not isinstance(max_order, int) or max_order < min_order:
        raise ValueError(
            f"MAX_ORDER ({max_order!r}) must be an integer >= MIN_ORDER ({min_order!r})."
        )

    symmetry = build_symmetry(raw.get("SYMMETRY", "Hermitian"))
    rod_convention = build_rod_convention(raw.get("ROD_CONVENTION", "rod_weighted"))

    integ_spec = raw.get("INTEGRATOR", {})
    if not isinstance(integ_spec, Mapping):
        raise TypeError("INTEGRATOR must be a dict/mapping.")
    integrator = build_integrator(integ_spec)
    integrator_type = str(integ_spec.get("type", "AdaptiveRKA")).strip()

    l_start = float(integ_spec.get("l_start", 0.0))
    l_max = float(integ_spec.get("l_max", 300.0))
    step_size = float(integ_spec.get("step_size", 1e-3))
    energy_max_step = integ_spec.get("energy_max_step_size", 0.1)
    rod_max_step = integ_spec.get("rod_max_step_size", 0.05)
    rod_tol = float(integ_spec.get("rod_tol", 1e-8))
    div_limit = float(integ_spec.get("div_limit", 100.0))
    rtol = float(integ_spec.get("rtol", 1e-10))
    atol = float(integ_spec.get("atol", 1e-10))
    spec_res_tol = float(integ_spec.get("spectrum_residual_rod_tol", 1e-6))

    energy_flow_cfg = FlowConfig(
        l_start=l_start,
        l_max=l_max,
        step_size=step_size,
        rod_convention=rod_convention,
        rod_tol=rod_tol,
        min_ell=0.0,
        div_limit=div_limit,
        rtol=rtol,
        atol=atol,
        max_step_size=None if energy_max_step is None else float(energy_max_step),
        clamp_final_step=True,
        record_history=False,
        record_coefficients=False,
        record_order_resolved=False,
    )
    rod_flow_cfg = FlowConfig(
        l_start=l_start,
        l_max=l_max,
        step_size=step_size,
        rod_convention=rod_convention,
        rod_tol=rod_tol,
        min_ell=0.0,
        div_limit=div_limit,
        rtol=rtol,
        atol=atol,
        max_step_size=None if rod_max_step is None else float(rod_max_step),
        clamp_final_step=True,
        record_history=True,
        record_stride=1,
        record_coefficients=False,
        record_order_resolved=False,
    )

    ed_cfg = raw.get("ED_CONFIG", {"cutoffs": [20, 40, 60, 80, 100, 120], "tol": 1e-10})
    if not isinstance(ed_cfg, Mapping):
        raise TypeError("ED_CONFIG must be a dict/mapping.")
    ed_cutoffs = tuple(int(c) for c in ed_cfg.get("cutoffs", (20, 40, 60, 80, 100, 120)))
    if len(ed_cutoffs) < 2 or any(ed_cutoffs[i] >= ed_cutoffs[i + 1] for i in range(len(ed_cutoffs) - 1)):
        raise ValueError(f"ED_CONFIG['cutoffs'] must be at least 2 strictly increasing integers, got {ed_cutoffs}.")
    if ed_cutoffs[0] <= max(energy_levels):
        raise ValueError(
            f"Smallest ED cutoff ({ed_cutoffs[0]}) must exceed max requested level ({max(energy_levels)})."
        )
    ed_tol = float(ed_cfg.get("tol", 1e-10))
    if not math.isfinite(ed_tol) or ed_tol < 0.0:
        raise ValueError(f"ED_CONFIG['tol'] must be finite and >= 0, got {ed_tol!r}.")

    inset_cfg = raw.get("ENERGY_INSET", {"enabled": True, "g_min": 1.15, "g_max": 1.50})
    if not isinstance(inset_cfg, Mapping):
        raise TypeError("ENERGY_INSET must be a dict/mapping.")
    inset_enabled = bool(inset_cfg.get("enabled", True))
    inset_g_min = float(inset_cfg.get("g_min", 1.15))
    inset_g_max = float(inset_cfg.get("g_max", 1.50))
    if inset_enabled and inset_g_max <= inset_g_min:
        raise ValueError(f"ENERGY_INSET g_max ({inset_g_max}) must exceed g_min ({inset_g_min}).")

    save_plot_data = bool(raw.get("SAVE_PLOT_DATA", False))
    convergence_policy = str(raw.get("CONVERGENCE_POLICY", "all_independent")).strip().lower()
    if convergence_policy not in SUPPORTED_CONVERGENCE_POLICIES:
        raise ValueError(
            f"Unknown CONVERGENCE_POLICY {convergence_policy!r}. "
            f"Supported policies: {list(SUPPORTED_CONVERGENCE_POLICIES)}."
        )

    err_cfg = raw.get("ERROR_ANALYSIS", {})
    if err_cfg is None:
        err_cfg = {}
    if not isinstance(err_cfg, Mapping):
        raise TypeError("ERROR_ANALYSIS must be a dict/mapping.")
    legacy_gen_err: bool | None = None
    if "generate_error_plots" in err_cfg:
        legacy_gen_err = bool(err_cfg["generate_error_plots"])
    elif "GENERATE_ERROR_PLOTS" in raw:
        legacy_gen_err = bool(raw["GENERATE_ERROR_PLOTS"])

    error_y_scale = validate_error_y_scale(
        raw.get("ERROR_Y_SCALE", err_cfg.get("error_y_scale", "linear"))
    )
    figure_format = validate_figure_format(raw.get("FIGURE_FORMAT", "pdf"))
    png_dpi = validate_png_dpi(raw.get("PNG_DPI", 300))
    plot_selection = validate_plot_selection(
        raw.get("PLOT_SELECTION", None),
        legacy_generate_error_plots=legacy_gen_err,
    )
    generate_error_plots = bool(plot_selection["error_vs_g"] or plot_selection["error_vs_order"])
    error_domain_mode = validate_error_domain_mode(raw.get("ERROR_DOMAIN_MODE", "common"))

    fig_warn_threshold = raw.get("FIGURE_COUNT_WARNING_THRESHOLD", 20)
    if isinstance(fig_warn_threshold, bool) or not isinstance(fig_warn_threshold, int) or fig_warn_threshold < 1:
        raise ValueError(
            f"FIGURE_COUNT_WARNING_THRESHOLD must be an integer >= 1, got {fig_warn_threshold!r}."
        )

    evo_raw = raw.get("ERROR_VS_ORDER_COUPLINGS", DEFAULT_ERROR_VS_ORDER_COUPLINGS)
    if not isinstance(evo_raw, Sequence) or isinstance(evo_raw, (str, bytes)) or not evo_raw:
        raise ValueError("ERROR_VS_ORDER_COUPLINGS must be a non-empty sequence of positive floats.")
    error_vs_order_couplings_list: list[float] = []
    for val in evo_raw:
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(f"ERROR_VS_ORDER_COUPLINGS entries must be finite and > 0, got {val!r}.")
        error_vs_order_couplings_list.append(fval)
    error_vs_order_couplings = tuple(error_vs_order_couplings_list)

    direct_cmp_mode, direct_cmp_entries = _parse_direct_comparisons_raw(
        raw.get("DIRECT_COMPARISONS", "all")
    )

    rod_max_stored_points = raw.get("ROD_MAX_STORED_POINTS", 600)
    if (
        isinstance(rod_max_stored_points, bool)
        or not isinstance(rod_max_stored_points, int)
        or rod_max_stored_points < 20
    ):
        raise ValueError(
            f"ROD_MAX_STORED_POINTS must be an integer >= 20, got {rod_max_stored_points!r}."
        )

    output_name = str(raw.get("OUTPUT_NAME", "mku_benchmark")).strip()
    if not output_name:
        raise ValueError("OUTPUT_NAME must be a non-empty string.")

    rod_couplings_raw = raw.get("ROD_COUPLINGS", {})
    rod_couplings_by_order: dict[int, tuple[float, ...]] = {
        int(k): tuple(float(x) for x in v) for k, v in rod_couplings_raw.items()
    }
    default_rod_couplings = tuple(
        float(x)
        for x in raw.get("DEFAULT_ROD_COUPLINGS", (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0))
    )
    case_rod_couplings = {
        str(k): tuple(float(x) for x in v)
        for k, v in raw.get("CASE_ROD_COUPLINGS", {}).items()
    }

    run_primary = bool(raw.get("RUN_PRIMARY", True))
    primary_gen_spec = raw.get("GENERATOR", {"type": "MKU", "params": {}})
    primary_trunc_spec = raw.get("TRUNCATION", {"type": "perturbative_order", "params": {}})
    primary_omax_cfg = raw.get("OMAX", {"mode": "off"})

    # Always validate primary generator spec even if RUN_PRIMARY is False
    primary_gen, primary_gen_type, primary_gen_params = build_generator(primary_gen_spec)
    primary_gen_stability = GENERATOR_STABILITY[primary_gen_type]
    primary_decoupled_max = (
        _validate_reduced_levels(primary_gen, energy_levels, context_label="Primary GENERATOR")
        if run_primary
        else (primary_gen.qp if isinstance(primary_gen, ReducedGenerator) else None)
    )
    primary_is_pert = _spec_contains_perturbative(primary_trunc_spec)
    primary_omax_mode = str(primary_omax_cfg.get("mode", "off")).strip().lower()
    if primary_omax_mode not in SUPPORTED_OMAX_MODES:
        raise ValueError(
            f"Unknown OMAX mode {primary_omax_mode!r}. Supported: {list(SUPPORTED_OMAX_MODES)}."
        )

    runs: list[ResolvedRunSpec] = []
    used_run_ids: set[str] = set()

    def _register(run: ResolvedRunSpec) -> None:
        if run.run_id in used_run_ids:
            raise ValueError(f"Duplicate run_id / case name detected: {run.run_id!r}.")
        used_run_ids.add(run.run_id)
        runs.append(run)

    if run_primary:
        if primary_is_pert:
            sweep_orders = list(range(min_order, max_order + 1))
            omax_orders_raw = primary_omax_cfg.get("orders", "all")
            if primary_omax_mode != "off":
                omax_orders = _resolve_omax_orders(
                    omax_orders_raw,
                    available_orders=sweep_orders,
                    context_label="Primary OMAX",
                )
            else:
                omax_orders = []

            for ord_val in sweep_orders:
                trunc_obj, trunc_type, trunc_params, resolved_ord = build_truncation(
                    primary_trunc_spec,
                    override_order=ord_val,
                    require_finite_closing=True,
                )
                assert resolved_ord == ord_val
                trunc_stability = TRUNCATION_STABILITY[trunc_type]
                gen_tag = (
                    f"{primary_gen_type}_qp{primary_gen.qp}"
                    if isinstance(primary_gen, ReducedGenerator)
                    else (
                        f"{primary_gen_type}_{'trunc' if primary_gen.truncate_generator else 'full'}"
                        if isinstance(primary_gen, WegnerGenerator)
                        else primary_gen_type
                    )
                )
                base_id = f"{gen_tag}_O{ord_val}"
                if trunc_type == "composite":
                    base_id = f"{gen_tag}_{_slug(trunc_obj.name)}"

                apply_omax_here = (primary_omax_mode != "off") and (ord_val in omax_orders)
                omax_pair_key = f"{base_id}_omax_cmp" if (primary_omax_mode == "compare" and apply_omax_here) else None

                # Include full unpruned run when mode is "off", "compare", or when ord_val not in omax_orders
                include_full = (primary_omax_mode in ("off", "compare")) or (not apply_omax_here)
                if include_full:
                    rod_gs = _select_rod_couplings(
                        run_id=base_id,
                        order=ord_val,
                        rod_couplings_by_order=rod_couplings_by_order,
                        case_rod_couplings=case_rod_couplings,
                        default_rod_couplings=default_rod_couplings,
                        g_max=g_max,
                    )
                    _register(
                        ResolvedRunSpec(
                            run_id=base_id,
                            display_label=f"Order {ord_val}",
                            source="primary_sweep",
                            comparison_group=None,
                            omax_pair_key=omax_pair_key,
                            generator=primary_gen,
                            generator_type=primary_gen_type,
                            generator_params=dict(primary_gen_params),
                            truncation=trunc_obj,
                            truncation_type=trunc_type,
                            truncation_params=dict(trunc_params),
                            order=ord_val,
                            variant="full",
                            omax=OmaxSpec(enabled=False),
                            rod_couplings=rod_gs,
                            decoupled_max_level=primary_decoupled_max,
                            generator_stability=primary_gen_stability,
                            truncation_stability=trunc_stability,
                        )
                    )

                if apply_omax_here:
                    _, omax_spec = _resolve_omax_spec(
                        primary_omax_cfg,
                        truncation=trunc_obj,
                        underlying_order=ord_val,
                        energy_levels=energy_levels,
                        context_label=f"Primary OMAX O{ord_val}",
                    )
                    assert omax_spec is not None
                    qp_tag = (
                        f"qp{omax_spec.target_qp}"
                        if omax_spec.target_qp is not None
                        else f"t{len(omax_spec.target_monomials or ())}"
                    )
                    omax_id = f"{base_id}_omax_{qp_tag}"
                    rod_gs_omax = _select_rod_couplings(
                        run_id=omax_id,
                        order=ord_val,
                        rod_couplings_by_order=rod_couplings_by_order,
                        case_rod_couplings=case_rod_couplings,
                        default_rod_couplings=default_rod_couplings,
                        g_max=g_max,
                    )
                    _register(
                        ResolvedRunSpec(
                            run_id=omax_id,
                            display_label=f"Order {ord_val} (Omax {qp_tag})",
                            source="primary_omax",
                            comparison_group=None,
                            omax_pair_key=omax_pair_key,
                            generator=primary_gen,
                            generator_type=primary_gen_type,
                            generator_params=dict(primary_gen_params),
                            truncation=trunc_obj,
                            truncation_type=trunc_type,
                            truncation_params=dict(trunc_params),
                            order=ord_val,
                            variant=f"omax_{qp_tag}",
                            omax=omax_spec,
                            rod_couplings=rod_gs_omax,
                            decoupled_max_level=primary_decoupled_max,
                            generator_stability=primary_gen_stability,
                            truncation_stability=trunc_stability,
                        )
                    )
        else:
            # Non-perturbative primary truncation (e.g., DegreeTruncation or bounded ParticleNumberTruncation)
            trunc_obj, trunc_type, trunc_params, resolved_ord = build_truncation(
                primary_trunc_spec,
                override_order=None,
                require_finite_closing=True,
            )
            trunc_stability = TRUNCATION_STABILITY[trunc_type]
            # Validate OMAX incompatibility loudly before running anything
            _resolve_omax_spec(
                primary_omax_cfg,
                truncation=trunc_obj,
                underlying_order=resolved_ord,
                energy_levels=energy_levels,
                context_label="Primary OMAX",
            )
            run_id = _slug(f"{primary_gen_type}_{trunc_obj.name}")
            rod_gs = _select_rod_couplings(
                run_id=run_id,
                order=None,
                rod_couplings_by_order=rod_couplings_by_order,
                case_rod_couplings=case_rod_couplings,
                default_rod_couplings=default_rod_couplings,
                g_max=g_max,
            )
            _register(
                ResolvedRunSpec(
                    run_id=run_id,
                    display_label=f"{primary_gen.name} ({trunc_obj.name})",
                    source="primary_sweep",
                    comparison_group=None,
                    omax_pair_key=None,
                    generator=primary_gen,
                    generator_type=primary_gen_type,
                    generator_params=dict(primary_gen_params),
                    truncation=trunc_obj,
                    truncation_type=trunc_type,
                    truncation_params=dict(trunc_params),
                    order=None,
                    variant="full",
                    omax=OmaxSpec(enabled=False),
                    rod_couplings=rod_gs,
                    decoupled_max_level=primary_decoupled_max,
                    generator_stability=primary_gen_stability,
                    truncation_stability=trunc_stability,
                )
            )

    # ------------------------------------------------------------------
    # Named COMPARISON_CASES + DIRECT_COMPARISONS resolution
    # ------------------------------------------------------------------
    comp_cases = raw.get("COMPARISON_CASES", ())
    if not isinstance(comp_cases, Sequence) or isinstance(comp_cases, (str, bytes)):
        raise TypeError("COMPARISON_CASES must be a list/tuple of case dicts.")

    candidate_comp_runs: list[ResolvedRunSpec] = []
    candidate_comp_by_id: dict[str, ResolvedRunSpec] = {}
    case_name_to_run_ids: dict[str, list[str]] = {}

    def _register_candidate(spec: ResolvedRunSpec, base_case_name: str) -> None:
        if spec.run_id in used_run_ids or spec.run_id in candidate_comp_by_id:
            raise ValueError(f"Duplicate resolved run_id {spec.run_id!r} in configuration.")
        candidate_comp_by_id[spec.run_id] = spec
        candidate_comp_runs.append(spec)
        case_name_to_run_ids.setdefault(base_case_name, []).append(spec.run_id)

    for idx, case in enumerate(comp_cases):
        if not isinstance(case, Mapping):
            raise TypeError(f"COMPARISON_CASES[{idx}] must be a dict/mapping.")
        case_name = case.get("name")
        if not isinstance(case_name, str) or not case_name.strip():
            raise ValueError(f"COMPARISON_CASES[{idx}] requires a non-empty string 'name'.")
        case_name = case_name.strip()

        raw_group_name = case.get("comparison_group")
        if direct_cmp_mode == "all":
            if not isinstance(raw_group_name, str) or not raw_group_name.strip():
                raise ValueError(
                    f"Comparison case {case_name!r} requires a non-empty string 'comparison_group'."
                )
            group_name: str | None = raw_group_name.strip()
        else:
            if raw_group_name is None:
                group_name = None
            elif isinstance(raw_group_name, str) and raw_group_name.strip():
                group_name = raw_group_name.strip()
            else:
                raise ValueError(
                    f"Comparison case {case_name!r}: 'comparison_group' must be a non-empty string or None."
                )

        c_gen, c_gen_type, c_gen_params = build_generator(case["generator"])
        c_gen_stability = GENERATOR_STABILITY[c_gen_type]
        c_decoupled_max = _validate_reduced_levels(
            c_gen, energy_levels, context_label=f"Comparison case {case_name!r}"
        )

        c_trunc_spec = case["truncation"]
        c_is_pert = _spec_contains_perturbative(c_trunc_spec)
        explicit_ord = _extract_perturbative_order_from_spec(c_trunc_spec)
        c_orders_raw = case.get("orders", None)

        # Resolve unambiguous order scope for this comparison case
        if c_orders_raw is not None:
            if not c_is_pert:
                raise ValueError(
                    f"Comparison case {case_name!r}: 'orders' is only valid for perturbative truncations."
                )
            if explicit_ord is not None:
                raise ValueError(
                    f"Comparison case {case_name!r}: specify either case 'orders' or truncation 'order', not both."
                )
            if isinstance(c_orders_raw, str):
                if c_orders_raw.strip().lower() == "all":
                    case_order_scope: list[int | None] = list(range(min_order, max_order + 1))
                else:
                    raise ValueError(
                        f"Comparison case {case_name!r}: 'orders' string must be 'all', got {c_orders_raw!r}."
                    )
            elif (
                isinstance(c_orders_raw, Sequence)
                and not isinstance(c_orders_raw, (str, bytes))
                and c_orders_raw
            ):
                case_order_scope = []
                for o in c_orders_raw:
                    if isinstance(o, bool) or not isinstance(o, int) or o < 1:
                        raise ValueError(
                            f"Comparison case {case_name!r}: order entries must be integers >= 1, got {o!r}."
                        )
                    if o not in case_order_scope:
                        case_order_scope.append(o)
            else:
                raise ValueError(
                    f"Comparison case {case_name!r}: 'orders' must be 'all' or a non-empty list of integers."
                )
            multi_order_case = True
        else:
            case_order_scope = [explicit_ord]
            multi_order_case = False

        c_omax_cfg = case.get("omax", {"mode": "off"})
        if not isinstance(c_omax_cfg, Mapping):
            raise TypeError(f"Comparison case {case_name!r}: 'omax' must be a dict/mapping.")
        c_omax_mode_global = str(c_omax_cfg.get("mode", "off")).strip().lower()
        if c_omax_mode_global not in SUPPORTED_OMAX_MODES:
            raise ValueError(
                f"Comparison case {case_name!r}: Unknown OMAX mode {c_omax_mode_global!r}. "
                f"Supported: {list(SUPPORTED_OMAX_MODES)}."
            )

        if c_omax_mode_global != "off" and c_is_pert:
            int_scope = [o for o in case_order_scope if o is not None]
            if not int_scope:
                raise ValueError(
                    f"Comparison case {case_name!r}: perturbative truncation requires an explicit order or 'orders'."
                )
            c_omax_orders = _resolve_omax_orders(
                c_omax_cfg.get("orders", "all"),
                available_orders=int_scope,
                context_label=f"Comparison case {case_name!r} OMAX",
            )
        else:
            c_omax_orders = []

        case_label_base = str(case.get("label", case_name))
        for ord_item in case_order_scope:
            c_trunc, c_trunc_type, c_trunc_params, c_ord = build_truncation(
                c_trunc_spec,
                override_order=ord_item,
                require_finite_closing=True,
            )
            c_trunc_stability = TRUNCATION_STABILITY[c_trunc_type]

            item_name = f"{case_name}_O{c_ord}" if multi_order_case else case_name
            item_label = f"{case_label_base} O{c_ord}" if multi_order_case else case_label_base

            apply_omax_item = (c_omax_mode_global != "off") and (
                (not c_is_pert) or (c_ord in c_omax_orders)
            )
            if apply_omax_item:
                c_omax_mode, c_omax_spec = _resolve_omax_spec(
                    c_omax_cfg,
                    truncation=c_trunc,
                    underlying_order=c_ord,
                    energy_levels=energy_levels,
                    context_label=f"Comparison case {item_name!r}",
                )
            else:
                c_omax_mode, c_omax_spec = "off", None

            if c_omax_mode == "off":
                rod_gs = _select_rod_couplings(
                    run_id=item_name,
                    order=c_ord,
                    rod_couplings_by_order=rod_couplings_by_order,
                    case_rod_couplings=case_rod_couplings,
                    default_rod_couplings=default_rod_couplings,
                    g_max=g_max,
                )
                _register_candidate(
                    ResolvedRunSpec(
                        run_id=item_name,
                        display_label=item_label,
                        source="comparison_case",
                        comparison_group=group_name,
                        omax_pair_key=None,
                        generator=c_gen,
                        generator_type=c_gen_type,
                        generator_params=dict(c_gen_params),
                        truncation=c_trunc,
                        truncation_type=c_trunc_type,
                        truncation_params=dict(c_trunc_params),
                        order=c_ord,
                        variant="full",
                        omax=OmaxSpec(enabled=False),
                        rod_couplings=rod_gs,
                        decoupled_max_level=c_decoupled_max,
                        generator_stability=c_gen_stability,
                        truncation_stability=c_trunc_stability,
                    ),
                    case_name,
                )
            elif c_omax_mode == "omax_only":
                assert c_omax_spec is not None
                qp_tag = (
                    f"qp{c_omax_spec.target_qp}"
                    if c_omax_spec.target_qp is not None
                    else f"t{len(c_omax_spec.target_monomials or ())}"
                )
                rod_gs = _select_rod_couplings(
                    run_id=item_name,
                    order=c_ord,
                    rod_couplings_by_order=rod_couplings_by_order,
                    case_rod_couplings=case_rod_couplings,
                    default_rod_couplings=default_rod_couplings,
                    g_max=g_max,
                )
                _register_candidate(
                    ResolvedRunSpec(
                        run_id=item_name,
                        display_label=item_label,
                        source="comparison_case",
                        comparison_group=group_name,
                        omax_pair_key=None,
                        generator=c_gen,
                        generator_type=c_gen_type,
                        generator_params=dict(c_gen_params),
                        truncation=c_trunc,
                        truncation_type=c_trunc_type,
                        truncation_params=dict(c_trunc_params),
                        order=c_ord,
                        variant=f"omax_{qp_tag}",
                        omax=c_omax_spec,
                        rod_couplings=rod_gs,
                        decoupled_max_level=c_decoupled_max,
                        generator_stability=c_gen_stability,
                        truncation_stability=c_trunc_stability,
                    ),
                    case_name,
                )
            else:
                # c_omax_mode == "compare" inside a named case spawns both full & pruned variants
                assert c_omax_spec is not None
                qp_tag = (
                    f"qp{c_omax_spec.target_qp}"
                    if c_omax_spec.target_qp is not None
                    else f"t{len(c_omax_spec.target_monomials or ())}"
                )
                pair_key = f"{item_name}_omax_cmp"
                full_id = f"{item_name}_full"
                pruned_id = f"{item_name}_omax_{qp_tag}"
                for rid, lbl, var, omx in (
                    (full_id, f"{item_label} (full)", "full", OmaxSpec(enabled=False)),
                    (pruned_id, f"{item_label} (Omax {qp_tag})", f"omax_{qp_tag}", c_omax_spec),
                ):
                    rod_gs = _select_rod_couplings(
                        run_id=rid,
                        order=c_ord,
                        rod_couplings_by_order=rod_couplings_by_order,
                        case_rod_couplings=case_rod_couplings,
                        default_rod_couplings=default_rod_couplings,
                        g_max=g_max,
                    )
                    _register_candidate(
                        ResolvedRunSpec(
                            run_id=rid,
                            display_label=lbl,
                            source="comparison_case",
                            comparison_group=group_name,
                            omax_pair_key=pair_key,
                            generator=c_gen,
                            generator_type=c_gen_type,
                            generator_params=dict(c_gen_params),
                            truncation=c_trunc,
                            truncation_type=c_trunc_type,
                            truncation_params=dict(c_trunc_params),
                            order=c_ord,
                            variant=var,
                            omax=omx,
                            rod_couplings=rod_gs,
                            decoupled_max_level=c_decoupled_max,
                            generator_stability=c_gen_stability,
                            truncation_stability=c_trunc_stability,
                        ),
                        case_name,
                    )

    resolved_direct_comparisons: list[DirectComparisonSpec] = []
    if direct_cmp_mode == "all":
        for spec in candidate_comp_runs:
            _register(spec)

        # Derive direct comparison specs strictly from user-configured comparison_groups
        # and omax_pair_keys (NEVER an arbitrary Cartesian product), deduplicating identical member sets.
        seen_member_sets: set[frozenset[str]] = set()
        grouped_by_name: dict[str, list[str]] = {}
        for r in runs:
            if r.comparison_group is not None:
                grouped_by_name.setdefault(r.comparison_group, []).append(r.run_id)
        for grp_name, member_ids in grouped_by_name.items():
            if len(member_ids) >= 2:
                resolved_direct_comparisons.append(
                    DirectComparisonSpec(name=grp_name, members=tuple(member_ids))
                )
                seen_member_sets.add(frozenset(member_ids))

        omax_pairs_by_key: dict[str, list[str]] = {}
        for r in runs:
            if r.omax_pair_key is not None:
                omax_pairs_by_key.setdefault(r.omax_pair_key, []).append(r.run_id)
        for pkey, member_ids in omax_pairs_by_key.items():
            if len(member_ids) >= 2 and frozenset(member_ids) not in seen_member_sets:
                clean_name = pkey.replace("_omax_cmp", "_OMAX_comparison")
                resolved_direct_comparisons.append(
                    DirectComparisonSpec(name=clean_name, members=tuple(member_ids))
                )
                seen_member_sets.add(frozenset(member_ids))
    else:
        # Explicit DIRECT_COMPARISONS selection: ONLY calculate COMPARISON_CASES referenced here!
        primary_ids = set(used_run_ids)
        selected_comp_ids: list[str] = []
        selected_comp_set: set[str] = set()
        all_known = sorted(primary_ids | set(candidate_comp_by_id.keys()) | set(case_name_to_run_ids.keys()))

        for grp_name, raw_members in direct_cmp_entries:
            resolved_members: list[str] = []
            for m in raw_members:
                if m in primary_ids:
                    if m not in resolved_members:
                        resolved_members.append(m)
                elif m in candidate_comp_by_id:
                    if m not in resolved_members:
                        resolved_members.append(m)
                    if m not in selected_comp_set:
                        selected_comp_set.add(m)
                        selected_comp_ids.append(m)
                elif m in case_name_to_run_ids:
                    for rid in case_name_to_run_ids[m]:
                        if rid not in resolved_members:
                            resolved_members.append(rid)
                        if rid not in selected_comp_set:
                            selected_comp_set.add(rid)
                            selected_comp_ids.append(rid)
                else:
                    raise ValueError(
                        f"DIRECT_COMPARISONS group {grp_name!r} references unknown member {m!r}. "
                        f"Known run IDs / case names: {all_known}."
                    )
            if len(resolved_members) < 2:
                raise ValueError(
                    f"DIRECT_COMPARISONS group {grp_name!r} resolved to fewer than 2 distinct runs: "
                    f"{resolved_members}."
                )
            resolved_direct_comparisons.append(
                DirectComparisonSpec(name=grp_name, members=tuple(resolved_members))
            )

        # Register ONLY the selected comparison runs (unselected COMPARISON_CASES are NOT calculated)
        for rid in selected_comp_ids:
            _register(candidate_comp_by_id[rid])

    if not runs:
        raise ValueError(
            "Configuration resolved to zero CUT runs. Enable RUN_PRIMARY=True or specify COMPARISON_CASES "
            "selected by DIRECT_COMPARISONS."
        )

    snapshot = {
        "output_name": output_name,
        "model": {
            "name": "QuarticOscillatorModel",
            "hamiltonian": "H = p^2/2 + omega^2 x^2/2 + g x^4",
            "omega": omega_float,
            "g_min": g_min,
            "g_max": g_max,
            "g_step": g_step,
            "g_values_explicit": list(g_values) if g_values_explicit is not None else None,
            "num_couplings": len(g_values),
            "energy_levels": list(energy_levels),
        },
        "primary": {
            "enabled": run_primary,
            "min_order": min_order,
            "max_order": max_order,
            "generator": {
                "type": primary_gen_type,
                "params": primary_gen_params,
                "stability": primary_gen_stability,
            },
            "truncation": dict(primary_trunc_spec),
            "omax": dict(primary_omax_cfg),
        },
        "symmetry": type(symmetry).__name__,
        "rod_convention": rod_convention.value,
        "convergence_policy": convergence_policy,
        "direct_comparisons": {
            "mode": direct_cmp_mode,
            "groups": [dc.to_dict() for dc in resolved_direct_comparisons],
        },
        "plotting": {
            "error_y_scale": error_y_scale,
            "figure_format": figure_format,
            "png_dpi": png_dpi,
            "plot_selection": dict(plot_selection),
            "error_domain_mode": error_domain_mode,
            "figure_count_warning_threshold": fig_warn_threshold,
            "error_vs_order_couplings": list(error_vs_order_couplings),
        },
        "rod_max_stored_points": rod_max_stored_points,
        "integrator": {
            "type": integrator_type,
            "l_start": l_start,
            "l_max": l_max,
            "step_size": step_size,
            "energy_max_step_size": energy_max_step,
            "rod_max_step_size": rod_max_step,
            "rod_tol": rod_tol,
            "div_limit": div_limit,
            "rtol": rtol,
            "atol": atol,
            "spectrum_residual_rod_tol": spec_res_tol,
        },
        "ed": {
            "cutoffs": list(ed_cutoffs),
            "max_cutoff": max(ed_cutoffs),
            "matrix_dimension_convention": "P_N H P_N is an N x N matrix spanning |0>, ..., |N - 1>.",
            "tol": ed_tol,
        },
        "energy_inset": {
            "enabled": inset_enabled,
            "g_min": inset_g_min,
            "g_max": inset_g_max,
        },
        "save_plot_data": save_plot_data,
        "resolved_runs": [
            {
                "run_id": r.run_id,
                "display_label": r.display_label,
                "source": r.source,
                "comparison_group": r.comparison_group,
                "omax_pair_key": r.omax_pair_key,
                "generator": r.generator.name,
                "generator_type": r.generator_type,
                "generator_stability": r.generator_stability,
                "truncation": r.truncation.name,
                "truncation_type": r.truncation_type,
                "truncation_stability": r.truncation_stability,
                "is_experimental": r.is_experimental,
                "order": r.order,
                "variant": r.variant,
                "omax": r.omax.to_dict(),
                "rod_couplings": list(r.rod_couplings),
                "decoupled_max_level": r.decoupled_max_level,
            }
            for r in runs
        ],
    }

    return ResolvedBenchmarkConfig(
        output_name=output_name,
        omega=omega_float,
        omega_exact=omega_exact,
        g_min=g_min,
        g_max=g_max,
        g_step=g_step,
        g_values=g_values,
        energy_levels=energy_levels,
        min_order=min_order,
        max_order=max_order,
        symmetry=symmetry,
        symmetry_name=type(symmetry).__name__,
        rod_convention=rod_convention,
        integrator=integrator,
        integrator_type=integrator_type,
        energy_flow_config=energy_flow_cfg,
        rod_flow_config=rod_flow_cfg,
        spectrum_residual_rod_tol=spec_res_tol,
        ed_cutoffs=ed_cutoffs,
        ed_tol=ed_tol,
        energy_inset_enabled=inset_enabled,
        energy_inset_g_range=(inset_g_min, inset_g_max),
        save_plot_data=save_plot_data,
        convergence_policy=convergence_policy,
        generate_error_plots=generate_error_plots,
        error_y_scale=error_y_scale,
        figure_format=figure_format,
        png_dpi=png_dpi,
        plot_selection=plot_selection,
        error_domain_mode=error_domain_mode,
        figure_count_warning_threshold=fig_warn_threshold,
        error_vs_order_couplings=error_vs_order_couplings,
        direct_comparisons_mode=direct_cmp_mode,
        direct_comparisons=tuple(resolved_direct_comparisons),
        rod_max_stored_points=rod_max_stored_points,
        run_primary=run_primary,
        primary_generator_type=primary_gen_type,
        primary_truncation_type=str(primary_trunc_spec.get("type", "")).strip().lower(),
        primary_omax_mode=primary_omax_mode,
        runs=tuple(runs),
        raw_config_snapshot=snapshot,
    )


def compute_config_fingerprint(snapshot: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint for the scientific calculation configuration.

    Plot-only visual settings under ``'plotting'`` (e.g. ``error_y_scale``, ``figure_format``,
    ``plot_selection``) are intentionally excluded so changing visualization options never
    invalidates or alters the scientific calculation fingerprint.
    """
    scientific_snapshot = {k: v for k, v in snapshot.items() if k != "plotting"}
    canonical = json.dumps(scientific_snapshot, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_config_module(config_path: Path) -> dict[str, Any]:
    """Load uppercase configuration settings from a Python configuration file."""
    path = config_path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    spec = importlib.util.spec_from_file_location("_anharmonic_cut_user_config", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load configuration module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {
        name: getattr(module, name)
        for name in dir(module)
        if name.isupper() and not name.startswith("_")
    }
