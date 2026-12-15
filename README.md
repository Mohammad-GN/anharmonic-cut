# `anharmonic_cut`

An object-oriented Python package and configurable research application for **Continuous Unitary Transformations (CUT)** applied to the single-mode quartic anharmonic oscillator:

$$H = \frac{1}{2} p^2 + \frac{1}{2}\omega^2 x^2 + g x^4, \qquad \omega > 0,\; g \ge 0.$$

The package performs exact symbolic bosonic operator algebra over $\mathbb{Q}$ (`fractions.Fraction`), derives CUT flow differential equations automatically from canonical commutators ($[a, a^\dagger] = 1$), optionally applies DeepCUT exact fixed-point $O_{\max}$ backward pruning, monitors Residual Off-Diagonality (ROD), integrates the ODE systems numerically, validates effective Hamiltonians and energy levels, compares results quantitatively against an independent Fock-space Exact Diagonalization (ED) solver, saves a compact compressed numerical cache, and generates journal-quality vector PDF or PNG figures (one selected format per run) with automatic metadata-driven parameter annotations and provenance.

---

## Quick Start

Requires **Python 3.10+**, **NumPy**, and **Matplotlib**:

```bash
python3 -m pip install numpy matplotlib
```

All commands below are run from the `anharmonic_cut/` directory.

### 1. Run a new calculation (symbolic build + CUT integration + ED + cache + initial figures)

```bash
python3 scripts/run_benchmark.py
```

Options:
- `--config path/to/my_config.py` — run a custom Python configuration file instead of `benchmark_config.py`.
- `--no-plots` — run only the calculations and save the compressed cache + symbolic exports without rendering figures.
- `--overwrite` — explicitly allow replacing an existing `results/<OUTPUT_NAME>/` directory (defaults to `False`).

**Run immutability and explicit overwrite policy:** By default (`--overwrite` not passed), `run_benchmark.py` refuses to overwrite **any** existing `results/<OUTPUT_NAME>/` directory that already contains a previous run — whether its configuration fingerprint is different, identical, unreadable, or a legacy directory without a numerical cache. This safety check executes **before** ED, symbolic construction, or ODE integration, and existing directories are never automatically cleaned. To start a new experiment without disturbing prior results, change `OUTPUT_NAME`; to regenerate figures from an existing run, use `plot_benchmark.py`; to replace an existing run intentionally, pass `--overwrite`.

### 2. Regenerate plots from a previously saved calculation (plot-only, zero recomputation)

```bash
python3 scripts/plot_benchmark.py
```

`scripts/plot_benchmark.py` is strictly decoupled from symbolic construction and numerical computation:
- It loads previously computed data from `results/<OUTPUT_NAME>/benchmark_results.npz` and `cache_metadata.json`.
- It **never** builds symbolic flow equations, **never** calls CUT ODE integrators, and **never** runs Exact Diagonalization.
- Because it skips all scientific computation, plot regeneration is significantly faster than `run_benchmark.py` (especially for high-order sweeps or multi-generator benchmarks).
- If the required cache does not exist, it exits with a clear error message instructing you to run `python3 scripts/run_benchmark.py` first — it never silently falls back to recomputation.
- If `benchmark_config.py` has been edited since the cache was created, `plot_benchmark.py` detects the configuration fingerprint mismatch and explicitly identifies which cached run is being plotted.

Useful plot-only options (all take effect without recomputing CUT or ED):
- `--results-dir results/<OUTPUT_NAME>` — regenerate plots directly from a specific cached output folder (isolated from active `benchmark_config.py` physical parameters).
- `--figures-dir path/to/output_dir` — write regenerated figures and `figure_metadata.json` to an explicit directory without modifying the cached `results/` directory.
- `--figure-format pdf` (default) or `--figure-format png` (`--png-dpi 300`) — select the **single** output format for this run (PDF and PNG are never generated simultaneously).
- `--error-y-scale linear` (default) or `--error-y-scale log` — switch CUT-vs-ED error plots between linear and logarithmic y-axes without modifying stored error arrays.
- `--error-domain-mode common` (default), `method_specific`, or `both` — control whether multi-method error plots show only the fair shared common domain, method-specific domains, or both.
- `--convergence-policy stop_after_first_failure` (or `all_independent`) — switch the disconnected-region presentation policy at plot time.
- `--no-energy`, `--no-error-vs-g`, `--error-vs-order`, `--no-rod`, `--no-direct-comparisons`, `--no-error-plots` — enable or disable specific figure categories.
- `--direct-compare <group_name> <cache_dir:run_id> <cache_dir:run_id> [...]` — build and plot a validated multi-method comparison directly from existing cached runs across one or more result directories (exact shared coupling intersection, zero interpolation, zero recomputation).

Example — switch an existing cached run to PNG with logarithmic error axes:

```bash
python3 scripts/plot_benchmark.py \
    --results-dir results/milestone81_validation \
    --figures-dir figures/validation_png_log \
    --figure-format png --png-dpi 300 \
    --error-y-scale log
```

Example — cross-cache 3-method direct comparison without recomputing:

```bash
python3 scripts/plot_benchmark.py \
    --direct-compare o6_omax_vs_o7 \
        results/milestone81_o6_full_vs_omax:MKU_O6_omax_qp1 \
        results/milestone81_o7_boundary_mku_vs_reduced_qp1:MKU_O7 \
        results/milestone81_o7_boundary_mku_vs_reduced_qp1:Reduced_qp1_O7 \
    --figures-dir figures/o6_omax_vs_o7 \
    --figure-format pdf --error-y-scale linear
```

### 3. Run the complete unit test suite

```bash
python3 -m unittest discover -s tests -v
```

---

## Compressed Numerical Cache & Output Structure

Every `run_benchmark.py` execution writes a reproducible, self-contained output directory under `results/<OUTPUT_NAME>/`:

```text
results/<OUTPUT_NAME>/
├── config.json                 # Exact resolved configuration snapshot
├── manifest.json               # Execution record, timings, cache metadata, reconstruction checks, figure list
├── benchmark_results.npz       # Compact compressed binary numerical cache (NumPy .npz)
├── cache_metadata.json         # Cache schema version, run UID, SHA-256 config fingerprint, run descriptors
├── validation_summary.json     # Concise quantitative CUT-vs-ED error & convergence summaries
├── README.md                   # Output directory overview
└── flow_equations/
    ├── raw_constants.csv       # Unified exact rational ordered raw commutator constants ('#' preamble)
    ├── README.md               # Mathematical reconstruction rules & column data dictionary
    └── <run_id>_equations.txt  # Self-contained human-readable basis table & differential equations
```

**What `benchmark_results.npz` stores:**
- Coupling grid `g_values` and requested `energy_levels`.
- Independent ED reference energies, convergence flags, selected Fock cutoffs `N_basis`, and ED finite-basis cutoff uncertainties.
- Per-run energies (`NaN` wherever non-converged), absolute errors $\Delta E_n(g)$, relative errors $\epsilon_n(g)\%$, explicit per-point statuses, termination reasons, final $\ell$, final Hamiltonian `ROD_weighted`, generator norm, step counts, and boolean termination flags (`reached_l_max`, `reached_rod_tol`, `reached_div_limit`, `is_finite`).
- Downsampled, offset-packed Hamiltonian `ROD_weighted(ell)` trajectories (capped by `ROD_MAX_STORED_POINTS = 600` per curve while preserving endpoints and logarithmic decay fidelity).

Full Hamiltonian coefficient trajectories are not stored. `SAVE_PLOT_DATA = False` remains the default (disabling large CSV curve dumps); setting `SAVE_PLOT_DATA = True` optionally exports human-readable `energy_curves.csv` and `rod_curves.csv` in addition to the compact `.npz` cache.

---

## Configuring Calculations (`benchmark_config.py`)

`benchmark_config.py` is the single user-editable control file. No edits to scripts or core library modules are needed to change orders, generators, truncations, Omax settings, convergence policies, error analysis options, or comparison cases.

All required parameters are validated **before** symbolic construction or numerical integration starts; missing required parameters (such as `"qp"` for `Reduced` or `"target_qp"` when `OMAX` is active) raise informative errors rather than silently substituting defaults.

### Valid Primary Generator Configurations for `ENERGY_LEVELS = (0, 1)`

- **Reference calculation (all Fock levels decoupled):**
  ```python
  GENERATOR = {"type": "MKU", "params": {}}
  ```
- **Reduced calculation for `E0` and `E1` (explicit `qp >= 1` required):**
  ```python
  GENERATOR = {"type": "Reduced", "params": {"qp": 1}}
  ```

**Important distinction between `GENERATOR["params"]["qp"]` and `OMAX["target_qp"]`:**
- `GENERATOR["params"]["qp"]` applies only to `ReducedGenerator` and defines which Fock states $|0\rangle, \dots, |\mathrm{qp}\rangle$ are decoupled from higher sectors by the unitary flow generator $\eta(\ell)$.
- `OMAX["target_qp"]` applies only when DeepCUT $O_{\max}$ backward pruning is enabled (`OMAX["mode"] != "off"`) and defines which diagonal target operators $(a^\dagger)^k a^k$ ($k \le \mathrm{target\_qp}$) are protected during symbolic ODE compaction.
- Both parameters are validated independently against `ENERGY_LEVELS` and must satisfy $\ge \max(\mathrm{ENERGY\_LEVELS})$ whenever active.

### Stability Classification of Generators and Truncations

| Component | Configuration | Stability Tier | Notes |
|---|---|---|---|
| **Generator:** `MKU` | `{"type": "MKU", "params": {}}` | **Stable / validated** | Reference particle-conserving bilinear generator; decouples all Fock states; preserves band width $\|m-n\| \le 4$. |
| **Generator:** `Reduced` | `{"type": "Reduced", "params": {"qp": 1}}` | **Stable / validated** | Explicit `"qp"` is **required** and must satisfy `qp >= max(ENERGY_LEVELS)` (e.g. `qp >= 1` for `E0, E1`). |
| **Generator:** `Wegner` | `{"type": "Wegner", "params": {"truncate_generator": True}}` | **Experimental** | Canonical $\eta_W = [H_d, H_{nd}]$ cubic flow; algebraically & weak-coupling verified against extended Fock matrices and ED, but strong-coupling cubic stiffness remains experimental. |
| **Truncation:** `perturbative_order` | `{"type": "perturbative_order", "params": {}}` | **Stable / validated** | Reference systematic coupling expansion ($O_{\min}(i)+O_{\min}(j)\le M$ or $O_{\min}(a)+O_{\min}(b)+O_{\min}(c)\le M$). |
| **Truncation:** `degree` | `{"type": "degree", "params": {"max_degree": 4}}` | **Experimental** | Non-perturbative sCUT ($m + n \le d_{\max}$); finite-closing; incompatible with DeepCUT $O_{\max}$. |
| **Truncation:** `particle_number` | `{"type": "particle_number", "params": {"max_n": 4}}` | **Experimental** | Non-perturbative $(m, n)$ block bounds (`max_n`, `max_cre`+`max_ann`, or `allowed_blocks`); unilateral `max_cre`/`max_ann` rejected. |
| **Truncation:** `composite` | `{"type": "composite", "params": {"schemes": [...]}}` | **Experimental** | Exact logical-AND intersection of constituent schemes; must include at least one finite-closing constituent. |
| **Truncation:** `bandwidth` | `{"type": "bandwidth", "params": {"max_band": 4}}` | **Invalid standalone** | Does not bound total degree $m+n$; valid only inside `composite`. |
| **Truncation:** `none` | `{"type": "none", "params": {}}` | **Invalid standalone** | Quartic bosonic commutator algebra does not close finitely; valid only inside `composite` or single-step checks. |

---

## Convergence Statuses, Disconnected Regions, and Quantitative Errors

### Explicit Convergence Status Taxonomy
Every `(run, g)` calculation is assigned an explicit status:
- `converged` — finite solution, integrator terminated via ROD threshold (`mon_rod < rod_tol`), and validated spectrum extraction succeeded.
- `diverged` — ROD exceeded `div_limit`.
- `l_max_reached` — integration reached `l_max` without satisfying `ROD < rod_tol` (never classified as converged).
- `integrator_failed` — adaptive step-size underflow or retry exhaustion.
- `non_finite_solution` — `NaN` or `±Inf` encountered in coefficients, ROD, or energies.
- `invalid_spectrum` — effective Hamiltonian failed residual-ROD or decoupling validation.
- `not_run` — coupling point not evaluated.

Failed points always store `NaN` in ordinary energy and error arrays and are excluded from quantitative error summaries.

### Convergence Presentation Policy (`CONVERGENCE_POLICY`)
Because each coupling $g$ is solved independently, truncated nonlinear CUT flows can occasionally exhibit disconnected convergence regions:
- `"all_independent"` (default): plots every independently `converged` point while strictly **breaking lines across failed points** (never bridging or interpolating).
- `"stop_after_first_failure"`: excludes coupling points at and beyond the first failure from ordinary presentation plots while preserving all raw statuses and diagnostics in `benchmark_results.npz`.

### Quantitative Error Definitions (Method-Specific vs. Common-Domain)
For valid common `(CUT, ED)` points:
$$\Delta E_n(g) = \left|E_n^{\mathrm{CUT}}(g) - E_n^{\mathrm{ED}}(g)\right|, \qquad \epsilon_n(g) = \frac{\left|E_n^{\mathrm{CUT}}(g) - E_n^{\mathrm{ED}}(g)\right|}{\left|E_n^{\mathrm{ED}}(g)\right|} \times 100\%.$$

Because different orders or methods can converge over different subsets of the coupling grid, `validation_summary.json` and the plotting pipeline strictly distinguish:
- **Method-specific statistics & plots** (`runs[run_id]["levels"]`, `E{n}_abs_error_vs_g`, `E{n}_rel_error_vs_g`): evaluated over each method's own valid coupling points. Maximum errors over different coupling domains must not be used directly as an accuracy ranking.
- **Common-domain statistics & plots** (`common_domain_comparisons`, `E{n}_common_domain_abs_error_vs_g`, `E{n}_common_domain_rel_error_vs_g`, plus Omax and comparison-group counterparts): evaluated strictly on the shared coupling points where **all** compared methods and ED are converged and valid.

Four distinct quantities are tracked separately and never conflated: CUT truncation error relative to ED, flow convergence / final residual off-diagonality (ROD), ODE integration tolerance error, and independent ED finite-basis cutoff uncertainty.

> **Removal of `convergence_summary` figures:** Visual `convergence_summary` matrix/heatmap figures have been permanently removed from the plotting pipeline to keep figure output concise and journal-focused. All underlying per-point convergence statuses, termination reasons, masks, and statistics remain fully preserved in `benchmark_results.npz` and `validation_summary.json`.

---

## Plotting Controls, Direct Method Comparisons, and Provenance

All visualization options below are configurable in `benchmark_config.py` (or overridden via `scripts/plot_benchmark.py` CLI flags) and are **strictly plot-only** — changing them never alters the scientific `config_fingerprint` and never requires rerunning CUT or ED:

- **`ERROR_Y_SCALE`:** `"linear"` (default) or `"log"`. Applies to both absolute and relative error plots. In `"linear"` mode, exact zero errors (e.g., at $g=0$) plot cleanly at zero; in `"log"` mode, non-positive values are masked strictly at the visualization layer without mutating stored arrays.
- **`FIGURE_FORMAT` and `PNG_DPI`:** `"pdf"` (default, journal vector) or `"png"` (configurable `PNG_DPI = 300`). Exactly **one** format is produced per run (never both simultaneously).
- **`PLOT_SELECTION`:** Explicit per-category toggles:
  ```python
  PLOT_SELECTION = {
      "energy": True,
      "error_vs_g": True,
      "error_vs_order": False,
      "rod": True,
      "direct_comparisons": True,
  }
  ```
- **`ERROR_DOMAIN_MODE`:** `"common"` (default — emits only fair shared-domain error plots for multi-run comparisons), `"method_specific"`, or `"both"`.
- **Figure plan & warning threshold:** Before rendering, the plotter prints a concise **Figure generation plan** (counts per category + total files in the selected format) and warns (without refusing) if the total exceeds `FIGURE_COUNT_WARNING_THRESHOLD` (default `20`).
- **`DIRECT_COMPARISONS`:** Controls which direct multi-method comparisons are calculated and plotted alongside `COMPARISON_CASES`:
  - `"all"` (default) — runs and plots all user-configured `COMPARISON_CASES` grouped by their declared `comparison_group` (deduplicating identical member sets; never builds an arbitrary Cartesian product).
  - `[]` — skips all `COMPARISON_CASES` and direct comparison plots.
  - Explicit list of `{"name": "...", "members": ["run_id_1", "run_id_2", ...]}` — calculates and plots **only** the referenced members (unselected `COMPARISON_CASES` are neither built nor integrated).
  - Compatibility checks enforce identical physical model and $\omega$, compatible `ENERGY_LEVELS` (including `Reduced(qp)` decoupling limits), explicit `truncate_generator` for Wegner, compatible ED references, and exact shared coupling intersection without interpolation.
- **Automatic parameter annotations & `figure_metadata.json`:** Every figure embeds a compact in-axes parameter annotation derived strictly from cached metadata ($\omega$, generator, truncation/order, $O_{\max}$ target when relevant, and error domain; ROD plots keep the exact y-axis label `ROD`). Full per-figure provenance (source `run_uid`, `config_fingerprint`, $\omega$, coupling grid, legend labels, format, and error scale) is saved to `figures/<OUTPUT_NAME>/figure_metadata.json`. Plotting an older cached dataset always annotates from that cache's metadata, never from active `benchmark_config.py` physical parameters.

---

## DeepCUT $O_{\max}$ Across All Configured Orders

DeepCUT $O_{\max}$ backward pruning is target-sector dependent: for `ENERGY_LEVELS = (0, 1)`, `target_qp >= 1` is strictly enforced. Set `"orders": "all"` to apply $O_{\max}$ automatically across every order in `MIN_ORDER .. MAX_ORDER` (or pass an explicit list such as `[4, 6]`):

```python
OMAX = {
    "mode": "compare",   # "off", "omax_only", or "compare"
    "target_qp": 1,      # required >= max(ENERGY_LEVELS)
    "orders": "all",     # resolves automatically to MIN_ORDER .. MAX_ORDER
}
```

Named `COMPARISON_CASES` also support `"orders": "all"` (or explicit order lists) together with `"omax": {"mode": ..., "target_qp": 1, "orders": "all"}`. Note that $O_{\max}$ reduces operator and ODE-term counts substantially, but does not guarantee wider strong-coupling convergence or smaller energy errors.

---

## Practical Example Configurations

### Example 1 — MKU Orders O2–O8 (Full Perturbative Sweep)

```python
OMEGA = 1.0
G_MIN, G_MAX, G_STEP = 0.0, 2.0, 0.05
ENERGY_LEVELS = (0, 1)
RUN_PRIMARY = True
MIN_ORDER, MAX_ORDER = 2, 8
GENERATOR = {"type": "MKU", "params": {}}
TRUNCATION = {"type": "perturbative_order", "params": {}}
OMAX = {"mode": "off"}
CONVERGENCE_POLICY = "all_independent"
ERROR_Y_SCALE = "linear"         # "linear" (default) or "log"
FIGURE_FORMAT = "pdf"            # "pdf" (default) or "png" (single format per run)
PNG_DPI = 300
ERROR_DOMAIN_MODE = "common"     # "common" (default), "method_specific", or "both"
PLOT_SELECTION = {
    "energy": True,
    "error_vs_g": True,
    "error_vs_order": False,
    "rod": True,
    "direct_comparisons": True,
}
OUTPUT_NAME = "mku_O2_to_O8"
```

### Example 2 — Reduced Generator (`qp = 1`) for `E0` and `E1`

```python
OMEGA = 1.0
G_MIN, G_MAX, G_STEP = 0.0, 1.5, 0.05
ENERGY_LEVELS = (0, 1)
RUN_PRIMARY = True
MIN_ORDER, MAX_ORDER = 2, 6
GENERATOR = {"type": "Reduced", "params": {"qp": 1}}   # explicit qp >= max(ENERGY_LEVELS) required
TRUNCATION = {"type": "perturbative_order", "params": {}}
OMAX = {"mode": "off"}
CONVERGENCE_POLICY = "all_independent"
ERROR_Y_SCALE = "linear"
FIGURE_FORMAT = "pdf"
OUTPUT_NAME = "reduced_qp1_O2_to_O6"
```

### Example 3 — High-Order Study (O6–O8) with Full vs. DeepCUT $O_{\max}$ Across All Orders

```python
OMEGA = 1.0
G_MIN, G_MAX, G_STEP = 0.0, 1.5, 0.05
ENERGY_LEVELS = (0, 1)
RUN_PRIMARY = True
MIN_ORDER, MAX_ORDER = 6, 8
GENERATOR = {"type": "MKU", "params": {}}         # or {"type": "Reduced", "params": {"qp": 1}}
TRUNCATION = {"type": "perturbative_order", "params": {}}
OMAX = {
    "mode": "compare",
    "target_qp": 1,
    "orders": "all",                               # automatically resolves to [6, 7, 8]
}
CONVERGENCE_POLICY = "all_independent"
ERROR_Y_SCALE = "linear"
FIGURE_FORMAT = "pdf"
OUTPUT_NAME = "mku_O6_to_O8_omax_compare"
```

### Example 4 — Explicit 3-Method Direct Comparison (MKU Omax O6, Wegner Degree(4), MKU Full O7)

```python
OMEGA = 1.0
G_MIN, G_MAX, G_STEP = 0.0, 1.0, 0.05
ENERGY_LEVELS = (0, 1)
RUN_PRIMARY = False
COMPARISON_CASES = [
    {
        "name": "MKU_O6_omax_qp1",
        "generator": {"type": "MKU", "params": {}},
        "truncation": {"type": "perturbative_order", "order": 6},
        "omax": {"mode": "omax_only", "target_qp": 1},
    },
    {
        "name": "Wegner_deg4",
        "generator": {"type": "Wegner", "params": {"truncate_generator": True}},
        "truncation": {"type": "degree", "params": {"max_degree": 4}},
        "omax": {"mode": "off"},
    },
    {
        "name": "MKU_O7_full",
        "generator": {"type": "MKU", "params": {}},
        "truncation": {"type": "perturbative_order", "order": 7},
        "omax": {"mode": "off"},
    },
]
# Only the members listed in DIRECT_COMPARISONS are calculated and plotted;
# set DIRECT_COMPARISONS = "all" to run all COMPARISON_CASES grouped by comparison_group.
DIRECT_COMPARISONS = [
    {
        "name": "o6_omax_wegner_o7",
        "members": ["MKU_O6_omax_qp1", "Wegner_deg4", "MKU_O7_full"],
    },
]
ERROR_Y_SCALE = "linear"
FIGURE_FORMAT = "pdf"
ERROR_DOMAIN_MODE = "common"
OUTPUT_NAME = "custom_three_method_comparison"
```

---

## Repository Layout

```text
anharmonic_cut/
├── README.md
├── .gitignore
├── benchmark_config.py             # Single user-editable benchmark configuration file
├── anharmonic_cut/                 # Core CUT library + configurable benchmark module
│   ├── algebra/                    # Bosonic monomials, normal ordering, commutators, symmetry
│   ├── model/                      # QuarticOscillatorModel
│   ├── generators/                 # MKU, Reduced, Wegner (experimental) generators
│   ├── truncations/                # Perturbative, degree, block, bandwidth, composite, DeepCUT Omax
│   ├── flow/                       # Symbolic FlowEquationBuilder & bilinear/cubic systems
│   ├── rod/                        # Residual Off-Diagonality calculator
│   ├── integrator/                 # Compiled RHS, RK4, Adaptive RKA
│   ├── spectrum/                   # EffectiveHamiltonian, CUTSpectrumCalculator, ED, comparator
│   └── benchmark/                  # config, cache (NPZ), runner, plotter (cache-backed)
├── scripts/
│   ├── run_benchmark.py            # Run calculations, export symbolic/cache files, render initial plots
│   └── plot_benchmark.py           # Plot-only regeneration from saved NPZ cache (zero recomputation)
├── tests/                          # Complete unit and Milestone 8 scientific validation test suite
├── docs/                           # Technical reviews, CUT-vs-ED report, Milestone 8 scientific audit
├── results/<OUTPUT_NAME>/          # config, manifest, benchmark_results.npz, cache_metadata, validation_summary, flow_equations/
└── figures/<OUTPUT_NAME>/          # Journal-quality PDF or PNG figures (single format per run) + figure_metadata.json
```
