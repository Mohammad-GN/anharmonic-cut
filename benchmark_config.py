"""Primary user configuration file for ``anharmonic_cut`` benchmark calculations.

This configuration reproduces the final benchmark dataset stored in
``results/final_results/`` (full-basis, order-truncated DeepCUT with the MKU
generator at orders O2, O3, and O4, without target-based O_max pruning).

Edit the settings below and run:

    python3 scripts/run_benchmark.py

No edits to ``scripts/run_benchmark.py``, ``scripts/plot_benchmark.py``, or core library
files are required to change DeepCUT orders, generators, truncation schemes,
DeepCUT O_max pruning, or named comparison cases.
"""

# ---------------------------------------------------------------------------
# 1. Model and Coupling Grid
# ---------------------------------------------------------------------------
OMEGA = 1.0

G_MIN = 0.0
G_MAX = 4.0
G_STEP = 0.01

ENERGY_LEVELS = (0, 1)

# ---------------------------------------------------------------------------
# 2. DeepCUT Order Sweep (inclusive: MIN_ORDER .. MAX_ORDER)
# ---------------------------------------------------------------------------
# Example: set MAX_ORDER = 6 to automatically build and run DeepCUT Order 2..6.
RUN_PRIMARY = True
MIN_ORDER = 2
MAX_ORDER = 4

# ---------------------------------------------------------------------------
# 3. Primary Generator Selection
# ---------------------------------------------------------------------------
# Supported types:
#   {"type": "MKU", "params": {}}                         # stable reference (decouples all Fock states)
#   {"type": "Reduced", "params": {"qp": 1}}              # stable; explicit 'qp' REQUIRED, must be >= max(ENERGY_LEVELS)
#   {"type": "Wegner", "params": {"truncate_generator": True}}  # experimental cubic flow
#
# Distinction between GENERATOR['params']['qp'] and OMAX['target_qp']:
# - GENERATOR['params']['qp'] (Reduced generator ONLY) controls WHICH Fock sectors |0>,...,|qp>
#   are decoupled by the unitary generator eta(l) during the flow itself.
# - OMAX['target_qp'] (DeepCUT O_max pruning ONLY) controls WHICH diagonal target operators
#   (a†)^k a^k (k <= target_qp) are preserved during backward symbolic ODE pruning.
# Both must be >= max(ENERGY_LEVELS) when active (for ENERGY_LEVELS = (0, 1), >= 1).
GENERATOR = {
    "type": "MKU",
    "params": {},
}

# ---------------------------------------------------------------------------
# 4. Primary Truncation Scheme
# ---------------------------------------------------------------------------
# Supported types:
#   {"type": "deepcut_order", "params": {}}               # uses MIN_ORDER..MAX_ORDER (alias: "perturbative_order")
#   {"type": "degree", "params": {"max_degree": 4}}
#   {"type": "particle_number", "params": {"max_n": 3}}
#   {"type": "composite", "params": {"schemes": [
#       {"type": "deepcut_order"},
#       {"type": "bandwidth", "params": {"max_band": 4}},
#   ]}}
# Note: "none" and standalone "bandwidth" are non-finite-closing and rejected.
TRUNCATION = {
    "type": "deepcut_order",
    "params": {},
}

# ---------------------------------------------------------------------------
# 5. Optional DeepCUT O_max Pruning Stage
# ---------------------------------------------------------------------------
# Supported modes:
#   "off"       -> ordinary unpruned system only (default)
#   "omax_only" -> O_max-pruned system only for selected orders
#   "compare"   -> run both full and O_max-pruned systems + dedicated comparison plots
# "orders" accepts either "all" (resolves to MIN_ORDER..MAX_ORDER) or an explicit list.
# Note: OMAX['target_qp'] selects the backward-pruning target sector (distinct from Reduced
# generator's GENERATOR['params']['qp']); for ENERGY_LEVELS = (0, 1), target_qp >= 1 is required.
OMAX = {
    "mode": "off",
    "target_qp": 1,
    "orders": "all",
}

# ---------------------------------------------------------------------------
# 6. Optional Named Comparison Cases
# ---------------------------------------------------------------------------
# Define any number of named cases grouped by "comparison_group" for direct
# multi-generator / multi-truncation / O_max comparison plots alongside ED.
#
# Example:
# COMPARISON_CASES = [
#     {
#         "name": "MKU_O4_full",
#         "label": "MKU O4 (full)",
#         "comparison_group": "O4_methods",
#         "generator": {"type": "MKU", "params": {}},
#         "truncation": {"type": "perturbative_order", "order": 4},
#         "omax": {"mode": "off"},
#     },
#     {
#         "name": "MKU_O4_omax_qp1",
#         "label": "MKU O4 (Omax qp=1)",
#         "comparison_group": "O4_methods",
#         "generator": {"type": "MKU", "params": {}},
#         "truncation": {"type": "perturbative_order", "order": 4},
#         "omax": {"mode": "omax_only", "target_qp": 1},
#     },
#     {
#         "name": "Reduced_qp1_O4",
#         "label": "Reduced(qp=1) O4",
#         "comparison_group": "O4_methods",
#         "generator": {"type": "Reduced", "params": {"qp": 1}},
#         "truncation": {"type": "perturbative_order", "order": 4},
#         "omax": {"mode": "off"},
#     },
# ]
COMPARISON_CASES = []

# Select which direct method comparisons to calculate and plot:
#   "all" -> all user-configured COMPARISON_CASES grouped by their declared comparison_group
#   []    -> no direct comparisons (unselected COMPARISON_CASES are skipped)
#   [{"name": "custom_cmp", "members": ["MKU_O6_omax_qp1", "Wegner_deg4", "MKU_O7_full"]}]
DIRECT_COMPARISONS = "all"

# ---------------------------------------------------------------------------
# 7. Symmetry, ROD, and Numerical Integration Settings
# ---------------------------------------------------------------------------
SYMMETRY = "Hermitian"            # "Hermitian" (default) or "Identity"
ROD_CONVENTION = "rod_weighted"   # "rod_weighted" (default) or "rod_rep"
COMPUTATIONAL_BACKEND = "python"  # "python" (default reference) or "numba" (optional accelerated backend)

INTEGRATOR = {
    "type": "AdaptiveRKA",        # "AdaptiveRKA" (default) or "RK4"
    "l_start": 0.0,
    "l_max": 300.0,
    "step_size": 1e-3,
    "energy_max_step_size": 0.1,
    "rod_max_step_size": 0.05,
    "rod_tol": 1e-8,
    "div_limit": 100.0,
    "rtol": 1e-10,
    "atol": 1e-10,
    "spectrum_residual_rod_tol": 1e-6,
}

# ---------------------------------------------------------------------------
# 8. Independent Exact Diagonalization (ED) Reference Settings
# ---------------------------------------------------------------------------
ED_CONFIG = {
    "cutoffs": [20, 40, 60, 80, 100, 120],
    "tol": 1e-10,
}

# ---------------------------------------------------------------------------
# 9. ROD Figure Coupling Lists, Inset, and Output Settings
# ---------------------------------------------------------------------------
ROD_COUPLINGS = {
    2: [1, 2, 3, 3.5, 3.6, 3.7, 3.8, 3.9, 3.95, 4],
    3: [1, 1.5, 1.7, 2, 2.5, 2.7, 3, 3.5, 3.7, 4],
    4: [0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.3, 1.4, 1.5],
}
DEFAULT_ROD_COUPLINGS = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
CASE_ROD_COUPLINGS = {}

# Single zoom inset on energy plots (no artificial divergence vertical line)
ENERGY_INSET = {
    "enabled": True,
    "g_min": 1.15,
    "g_max": 1.50,
}

# Convergence presentation policy for disconnected convergence regions:
#   "all_independent"          -> retain all independently converged points, breaking lines across failures (default)
#   "stop_after_first_failure" -> hide higher-g points after the first failure in ordinary plots (raw cache preserved)
CONVERGENCE_POLICY = "stop_after_first_failure"

# ---------------------------------------------------------------------------
# 10. Plot-Only Visual Controls (Editable without Recomputing DeepCUT or ED)
# ---------------------------------------------------------------------------
# Real LaTeX typography (Times New Roman via mathptmx); raises clearly if latex is unavailable
USE_TEX = True

# Absolute error plot y-axis scale: "linear" (default) or "log"
ERROR_Y_SCALE = "linear"

# Single figure output format per run: "pdf" (default, journal vector) or "png"
FIGURE_FORMAT = "pdf"
PNG_DPI = 300

# Select which figure categories to generate
PLOT_SELECTION = {
    "energy": True,
    "error_vs_g": True,
    "rod": True,
    "direct_comparisons": True,
}

# Warn (without refusing) when planned figure count exceeds this threshold
FIGURE_COUNT_WARNING_THRESHOLD = 20

# Maximum stored points per ROD trajectory in the compact binary cache (benchmark_results.npz)
ROD_MAX_STORED_POINTS = 600

# Optional readable CSV curve export (compact benchmark_results.npz is ALWAYS saved for plot_benchmark.py)
SAVE_PLOT_DATA = False

# Subdirectory name inside results/ and figures/
OUTPUT_NAME = "final_results"
