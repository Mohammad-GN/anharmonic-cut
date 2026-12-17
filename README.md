# `anharmonic_cut`

An object-oriented Python package and configurable research application implementing **Deep Continuous Unitary Transformations (DeepCUT)** for the single-mode quartic anharmonic oscillator:

$$H = \frac{1}{2} p^2 + \frac{1}{2}\omega^2 x^2 + g x^4, \qquad \omega > 0,\; g \ge 0.$$

The package performs exact symbolic bosonic operator algebra over $\mathbb{Q}$ (`fractions.Fraction`), derives the nonlinear DeepCUT flow differential equations automatically from canonical commutators ($[a, a^\dagger] = 1$), supports both **full-basis DeepCUT** and **$O_{\max}$-pruned DeepCUT** (exact fixed-point target-based backward simplification), monitors Residual Off-Diagonality (ROD), integrates the flow ODEs numerically using either the reference **Python** backend or an optional **Numba** accelerated backend, validates effective Hamiltonians and energy levels against an independent Fock-space Exact Diagonalization (ED) solver, saves compact compressed numerical caches, and generates publication-quality LaTeX figures (vector PDF or high-DPI PNG).

> **Method terminology:** This project implements **DeepCUT** (numerical integration of order-truncated nonlinear flow equations at finite coupling $g$), **not** pCUT. The $O_{\max}$ stage is a target-sector simplification of the DeepCUT ODE system rather than a different physical method.

---

## Project History

The original anharmonic oscillator toy-model project dates back to **2024**. It was developed during the author's M.Sc. work as a learning-oriented computational project to understand and implement the Continuous Unitary Transformation (CUT) flow-equation framework, using the quartic anharmonic oscillator as a simple model for learning and testing CUT methods.

The project was later organized into a standalone repository and received additional software development, performance optimization, optional Numba support, and publication-quality plotting improvements in **2026**.

---

## Quick Start

### Dependencies

Required: **Python 3.10+**, **NumPy**, **Matplotlib**, and a working **LaTeX** installation (`latex`, `dvipng`, `mathptmx`) when `USE_TEX = True` (default):

```bash
python3 -m pip install numpy matplotlib
```

Optional accelerated ODE backend (**Numba** is **not** required for the default Python backend):

```bash
python3 -m pip install numba
```

All commands below are executed from the `anharmonic_cut/` directory.

### 1. Run a DeepCUT calculation (`scripts/run_benchmark.py`)

```bash
python3 scripts/run_benchmark.py
```

Options:
- `--config path/to/my_config.py` — run a custom configuration file instead of `benchmark_config.py`.
- `--no-plots` — execute symbolic construction, ODE integration, ED, and cache/export generation without rendering figures.
- `--overwrite` — explicitly allow replacing an existing `results/<OUTPUT_NAME>/` directory (defaults to `False`).

**Run immutability policy:** By default (`--overwrite` not passed), `run_benchmark.py` refuses to overwrite **any** existing `results/<OUTPUT_NAME>/` directory containing a prior run. Choose a new `OUTPUT_NAME` for a new calculation, or use `plot_benchmark.py` to regenerate figures from an existing cache.

### 2. Regenerate publication figures from cache (`scripts/plot_benchmark.py`, plot-only)

```bash
python3 scripts/plot_benchmark.py
```

`scripts/plot_benchmark.py` is strictly decoupled from symbolic construction and numerical integration:
- Loads stored numerical results from `results/<OUTPUT_NAME>/benchmark_results.npz` and `cache_metadata.json`.
- **Never** builds symbolic equations, **never** runs DeepCUT ODE integration, and **never** calls ED.
- Generates **one** selected output format per run (`pdf` or `png`) with real LaTeX rendering (`USE_TEX = True` by default; raises a clear diagnostic if `latex` is unavailable rather than silently switching styles).

Useful plot-only options:
- `--results-dir results/<OUTPUT_NAME>` — plot directly from a specific cached dataset (annotations always reflect that cache's metadata, never active `benchmark_config.py` physical parameters).
- `--figures-dir path/to/output_dir` — write figures and `figure_metadata.json` to an explicit folder without modifying `results/`.
- `--figure-format pdf` (default) or `--figure-format png` (`--png-dpi 300`).
- `--error-y-scale linear` (default) or `--error-y-scale log` — switch absolute error plots $|E_n^{\mathrm{DeepCUT}} - E_n^{\mathrm{ED}}|$ between linear and logarithmic y-axes.
- `--use-tex` / `--no-tex` — enable (default) or disable LaTeX rendering.
- `--convergence-policy all_independent` or `stop_after_first_failure`.
- `--no-energy`, `--no-error-vs-g`, `--no-rod`, `--no-direct-comparisons`.
- `--direct-compare <group_name> <cache_dir:run_id> <cache_dir:run_id> [...]` — compare runs across one or more existing caches using exact shared coupling intersection (no interpolation or extrapolation, zero recomputation).

Example — generate final vector PDF and high-DPI PNG figures from an existing cache:

```bash
python3 scripts/plot_benchmark.py \
    --results-dir results/final_results \
    --figures-dir figures/final_results/pdf \
    --figure-format pdf --error-y-scale linear

python3 scripts/plot_benchmark.py \
    --results-dir results/final_results \
    --figures-dir figures/final_results/png \
    --figure-format png --png-dpi 300 --error-y-scale linear
```

### 3. Run the complete test suite

```bash
python3 -m unittest discover -s tests -v
```

---

## How the DeepCUT Calculation Is Organized

1. **Symbolic Bosonic Algebra (`anharmonic_cut/algebra/`, `model/`):** Constructs $H = \frac{1}{2}p^2 + \frac{1}{2}\omega^2 x^2 + g x^4$ automatically using $[a, a^\dagger] = 1$, normal ordering, and Hermitian symmetry folding over exact rationals (`Fraction`).
2. **Generators (`anharmonic_cut/generators/`):**
   - `MKU` (stable reference): particle-number-conserving bilinear generator decoupling all Fock states.
   - `Reduced(qp=...)` (stable): decouples Fock levels $|0\rangle, \dots, |\mathrm{qp}\rangle$; explicit `qp >= max(ENERGY_LEVELS)` required.
   - `Wegner(truncate_generator=...)` (experimental): canonical cubic flow $\eta_W = [H_d, H_{nd}]$; explicit boolean `truncate_generator` required.
3. **Full-Basis DeepCUT vs. $O_{\max}$-Pruned DeepCUT (`anharmonic_cut/truncations/`):**
   - **Full-basis DeepCUT (`DeepCUTOrderTruncation`, config `"type": "deepcut_order"`):** Retains all canonical operators with minimal coupling order $O_{\min}(A_k) \le M$ and commutator terms with $\sum O_{\min} \le M$. (Backward-compatible alias: `PerturbativeOrderTruncation` / `"perturbative_order"`.)
   - **$O_{\max}$-pruned DeepCUT (`DeepCUTOmaxPruner`):** Target-sector backward fixed-point simplification propagating maximal required orders $O_{\max}[i]$ from diagonal target operators ($k \le \mathrm{target\_qp}$), pruning operators with $O_{\max}[i] < O_{\min}[i]$ and ODE terms with $O_{\max}[k] < \sum O_{\min}$. Reduces ODE size substantially while targeting the same physical energy sector.
   - Additional finite-closing schemes: `degree`, bounded `particle_number`, and `composite`.
4. **Numerical Integration & Optional Numba Backend (`anharmonic_cut/integrator/`, `rod/`):**
   - `COMPUTATIONAL_BACKEND = "python"` (default): reference NumPy/Python implementation with identity-safe `CompiledFlowRHS` caching.
   - `COMPUTATIONAL_BACKEND = "numba"`: optional `@numba.njit(cache=True, fastmath=False)` kernels for bilinear (`MKU`, `Reduced`) and cubic (`Wegner`) `AdaptiveRKA` and `RK4` integration, ROD/generator-norm monitoring, and trajectory recording. Raises a clear `ImportError` if Numba is not installed (never silently falls back).
5. **Independent Exact Diagonalization (`anharmonic_cut/spectrum/`):** Projects $P_N H P_N$ in the Fock basis $\{|0\rangle, \dots, |N-1\rangle\}$ with cutoff convergence checks ($N \in [20, 40, \dots, 120]$) completely independent of DeepCUT.

---

## Configuration Structure (`benchmark_config.py`)

`benchmark_config.py` cleanly separates four concerns:

1. **Physical calculation parameters:** `OMEGA`, `G_MIN`, `G_MAX`, `G_STEP`, `ENERGY_LEVELS`, `MIN_ORDER`, `MAX_ORDER`, `GENERATOR`, `TRUNCATION`, `OMAX`, `SYMMETRY`, `ROD_CONVENTION`, `INTEGRATOR`, `ED_CONFIG`.
2. **Computational backend:** `COMPUTATIONAL_BACKEND = "python"` (default) or `"numba"`.
3. **Benchmark and comparison settings:** `RUN_PRIMARY`, `COMPARISON_CASES`, `DIRECT_COMPARISONS` (`"all"`, `[]`, or explicit `[{"name": ..., "members": [...]}]`), `CONVERGENCE_POLICY`, `OUTPUT_NAME`.
4. **Plot-only visual and output settings:** `USE_TEX = True`, `PLOT_STYLE` (optional overrides for `PlotStyleConfig`), `ERROR_Y_SCALE = "linear"` (`"linear"` | `"log"`), `FIGURE_FORMAT = "pdf"` (`"pdf"` | `"png"`), `PNG_DPI = 300`, `PLOT_SELECTION`, `FIGURE_COUNT_WARNING_THRESHOLD = 20`.

### Compact Configuration Example

```python
# 1. Physical parameters
OMEGA = 1.0
G_MIN, G_MAX, G_STEP = 0.0, 2.0, 0.05
ENERGY_LEVELS = (0, 1)
RUN_PRIMARY = True
MIN_ORDER, MAX_ORDER = 2, 6
GENERATOR = {"type": "MKU", "params": {}}
TRUNCATION = {"type": "deepcut_order", "params": {}}
OMAX = {"mode": "off"}  # or {"mode": "compare", "target_qp": 1, "orders": [6]}

# 2. Computational backend
COMPUTATIONAL_BACKEND = "python"  # or "numba" (requires optional numba package)

# 3. Direct comparisons & convergence policy
COMPARISON_CASES = []
DIRECT_COMPARISONS = "all"
CONVERGENCE_POLICY = "all_independent"

# 4. Plot-only settings
USE_TEX = True
ERROR_Y_SCALE = "linear"          # "linear" (default) or "log"
FIGURE_FORMAT = "pdf"             # "pdf" (default) or "png"
PNG_DPI = 300
PLOT_SELECTION = {
    "energy": True,
    "error_vs_g": True,
    "rod": True,
    "direct_comparisons": True,
}
OUTPUT_NAME = "deepcut_mku_O2_to_O6"
```

---

## Outputs and Publication Figures

Every `run_benchmark.py` run writes a self-contained directory `results/<OUTPUT_NAME>/`:
- `config.json`, `manifest.json`, `benchmark_results.npz`, `cache_metadata.json`, `validation_summary.json`, and `flow_equations/` (`raw_constants.csv` + `<run_id>_equations.txt`).

Every `plot_benchmark.py` run writes figures in the single selected format plus `figure_metadata.json`:
- **Energy figures (`E{n}_vs_g`):** DeepCUT energies vs. ED with frameless legends, frameless parameter annotations ($\omega$, generator, DeepCUT order/variant), and broken lines across failed points.
- **Absolute error figures (`E{n}_abs_error_vs_g`):** $|E_n^{\mathrm{DeepCUT}} - E_n^{\mathrm{ED}}|$ only (no relative/percentage error plots, no common-domain masking or redundant variants). Each order displays its own valid converged points.
- **ROD figures (`ROD_{run_id}_vs_ell`):** Logarithmic $\mathrm{ROD}(\ell)$ vs. $\ell$ with no inset, frameless legend, and frameless DeepCUT parameter annotation ($\omega$, generator, DeepCUT order, $O_{\max}$ variant when pruned).
- **Direct comparison figures (`E{n}_compare_{group}`, `E{n}_compare_{group}_abs_error`):** Generated only for explicitly selected `DIRECT_COMPARISONS` groups.
- `convergence_summary` matrix figures are permanently removed; all per-point statuses remain in `benchmark_results.npz` and `validation_summary.json`.

### Scope of Currently Included Figures

The figures currently included in `figures/final_results/` represent **full-basis, order-truncated DeepCUT without $O_{\max}$ pruning**:

- **Order truncation:** The flow equations are truncated at the specified DeepCUT order; "full-basis DeepCUT" means all operators up to that order are retained, **not** an untruncated or exact calculation.
- **No $O_{\max}$ pruning:** No additional target-based $O_{\max}$ pruning has been applied to the currently presented calculations.
- **Current dataset:** The available figure dataset contains **MKU O2, O3, and O4** results (stored in `results/final_results/`; see `results/final_results/README.md` for full parameters and reproduction commands).
- **$O_{\max}$ support:** The codebase supports $O_{\max}$-pruned DeepCUT calculations, but corresponding results are not included in the current figure set.

---

## Repository Layout

```text
anharmonic_cut/
├── README.md
├── benchmark_config.py             # Single user-editable configuration file
├── anharmonic_cut/
│   ├── algebra/                    # Bosonic monomials, normal ordering, commutators, symmetry
│   ├── model/                      # QuarticOscillatorModel
│   ├── generators/                 # MKU, Reduced, Wegner (experimental)
│   ├── truncations/                # DeepCUTOrderTruncation, DeepCUTOmaxPruner, degree, block, composite
│   ├── flow/                       # Symbolic FlowEquationBuilder & bilinear/cubic systems
│   ├── rod/                        # Residual Off-Diagonality calculator
│   ├── integrator/                 # CompiledFlowRHS, RK4, AdaptiveRKA, optional Numba kernels
│   ├── spectrum/                   # EffectiveHamiltonian, CUTSpectrumCalculator, ED, comparator
│   └── benchmark/                  # config, cache (NPZ), runner, publication LaTeX plotter
├── scripts/
│   ├── run_benchmark.py            # Run calculations, save cache/exports, render figures
│   └── plot_benchmark.py           # Plot-only regeneration from cache (zero recomputation)
├── tests/                          # Complete unit and validation test suite
├── docs/                           # Technical reviews and scientific audit
├── results/<OUTPUT_NAME>/          # Numerical caches, summaries, and symbolic equation exports
└── figures/<OUTPUT_NAME>/          # Publication-quality LaTeX PDF or PNG figures + figure_metadata.json
```
