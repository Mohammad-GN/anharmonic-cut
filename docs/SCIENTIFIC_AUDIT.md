# Scientific Audit, Convergence Diagnostics, and Reproducible Cache Specification

This technical reference documents the scientific validation of `anharmonic_cut`, covering convergence diagnostics, run isolation, computation-versus-plotting separation, fair method-specific and common-domain error analysis, memory profiling definitions, and independent audits of the Wegner generator, truncation schemes, and higher perturbative orders (O6–O8).

---

## 1. O7 Disconnected Convergence Regions & `Reduced` Configuration Validation

### 1.1 Missing `qp` Configuration Defect (Fixed)
Previously, specifying `GENERATOR = {"type": "Reduced", "params": {}}` with `ENERGY_LEVELS = (0, 1)` silently defaulted to `qp = 0` inside `build_generator()`, producing a `Reduced(qp=0)` run that decouples only $|0\rangle$ (omitting `E1_vs_g`).

**Enforced validation rules:**
- `Reduced` strictly requires an explicit non-negative integer `"qp"` in `GENERATOR["params"]`; missing `"qp"` raises `ValueError` before symbolic construction or numerical integration.
- `validate_and_resolve_config()` strictly enforces `qp >= max(ENERGY_LEVELS)` (e.g., `qp >= 1` for `ENERGY_LEVELS = (0, 1)`).
- `GENERATOR["params"]["qp"]` (which Fock sectors $|0\rangle, \dots, |\mathrm{qp}\rangle$ the Reduced generator decouples) is distinct from `OMAX["target_qp"]` (which diagonal target operators $(a^\dagger)^k a^k$, $k \le \mathrm{target\_qp}$, are protected by DeepCUT $O_{\max}$ backward pruning). Both must satisfy $\ge \max(\mathrm{ENERGY\_LEVELS})$ when active.

### 1.2 Root Cause of the O7 Two-Region Behavior & Refined Boundary Scans
Controlled diagnostics at order O7 ($\omega = 1$, `HermitianSymmetry`, `RODConvention.WEIGHTED`, `l_max = 300`, `rod_tol = 1e-8`, `div_limit = 100`, `rtol = atol = 1e-10`) establish:

- **`Reduced(qp=0)` O7 (invalid for `ENERGY_LEVELS=(0, 1)`, 45 ops, 639 combined terms):**
  - Converges on the tested grid for $g \in [0.00, 0.25]$, diverges (finite-$\ell$ blowup $\mathrm{ROD}_w > 100$) for $g \in [0.30, 3.65]$, and re-enters a convergent fixed-point basin for $g \in [3.70, 4.00]$.
  - At $g = 4.00$, standard RKA (`rtol=1e-10, rod_tol=1e-8`), tightened RKA (`rtol=1e-12, rod_tol=1e-10, div_limit=1e5`), and independent fixed-step RK4 (`dt=2e-4`) all converge to the same fixed point ($E_0 = 1.205525$, peak transient $\mathrm{ROD}_w = 8.60$, Fock decoupling residual $\|P_\perp H_{\mathrm{eff}}|0\rangle\|_2 = 1.02 \times 10^{-10}$).
  - **Scientific interpretation:** This high-coupling convergence is **re-entry of a truncated finite-dimensional quadratic flow system** into an attracting fixed point; it is **not** evidence of a separate physical phase or an exact strong-coupling solution. Indeed, at $g = 4.0$, this re-entrant branch differs from independent ED ($E_0^{\mathrm{ED}} = 1.148789$) by **~4.9%** ($\Delta E_0 = 5.67 \times 10^{-2}$).
- **Refined boundary scan for `MKU O7` (valid for `E0, E1`, 24 ops, 372 combined terms):**
  - Sampled on a shared 37-point grid across $[0.10, 4.00]$ plus fine $\Delta g = 0.005$ probing on $[1.380, 1.400]$:
  - Converges on all tested points up to **$g = 1.385$** ($\ell_{\mathrm{fin}} = 4.011$, $E_0 = 0.868247$; at $g = 1.380$, $\Delta E_0 = 5.53 \times 10^{-4}$ / `0.0638%`, $\Delta E_1 = 6.39 \times 10^{-3}$ / `0.2146%`).
  - Diverges on all tested points **$g \ge 1.390$** through $g = 4.00$ (even at `rtol=1e-12, div_limit=1e5`), with no disconnected re-entry observed on the tested grid.
- **Refined boundary scan for `Reduced(qp=1) O7` (valid for `E0, E1`, 44 ops, 803 combined terms):**
  - Sampled on the identical 37-point grid plus fine $\Delta g = 0.005$ probing on $[0.550, 0.590]$:
  - Exhibits **non-monotonic convergence** across a narrow transition window $[0.550, 0.585]$:
    - Converges on all tested points up to $g = 0.550$ ($\Delta E_0 = 8.44 \times 10^{-5}$ / `0.0119%`, $\Delta E_1 = 3.71 \times 10^{-3}$ / `0.1562%`).
    - Diverges at $g = 0.555, 0.560$ (confirmed blowup to $\mathrm{ROD}_w > 10^5$ under tightened tolerances).
    - Converges at $g = 0.565$ ($E_0 = 0.712482$, identical under standard and tightened RKA).
    - Diverges at $g = 0.570$ (confirmed blowup to $\mathrm{ROD}_w > 10^5$).
    - Converges at $g = 0.575, 0.580$ ($E_0 = 0.714826, 0.715992$; at $g = 0.580$, $\Delta E_0 = 2.48 \times 10^{-4}$ / `0.0347%`, $\Delta E_1 = 4.42 \times 10^{-3}$ / `0.1838%`).
    - Diverges on all tested points $g \ge 0.585$ through $g = 4.00$.
  - This confirms that truncated nonlinear CUT flows can exhibit sensitive, non-monotonic basin boundaries even for valid `qp = 1` configurations; convergence must therefore be tracked per point without assuming monotonicity.

### 1.3 Explicit Convergence Status Taxonomy & Presentation Policy
Every `(run, g)` point is explicitly classified into one of seven statuses:
`converged`, `diverged`, `l_max_reached`, `integrator_failed`, `non_finite_solution`, `invalid_spectrum`, or `not_run`.

- Reaching $\ell_{\max}$ without satisfying $\mathrm{ROD} < \mathrm{rod\_tol}$ is classified as `l_max_reached` (never `converged`).
- Non-converged points store `NaN` in ordinary energy and error arrays and preserve explicit `termination_reason` and numerical flags (`reached_l_max`, `reached_rod_tol`, `reached_div_limit`, `is_finite_solution`, `accepted_steps`, `rejected_steps`).
- Presentation policy (`CONVERGENCE_POLICY`):
  - `"all_independent"` (default): plots all independently converged points while strictly breaking lines across failed points (never bridging or interpolating).
  - `"stop_after_first_failure"`: hides higher-$g$ points after the first failure in ordinary plots while preserving all raw records in the cache.

---

## 2. Run Isolation, Computation/Plot Separation, and Compact Cache

- **Safe output-directory policy:** Before any symbolic build, ED calculation, or file write begins, `BenchmarkRunner.run()` checks `results/<OUTPUT_NAME>/` via `check_output_directory_safety()`. If the directory already contains a previous run (`cache_metadata.json`, `manifest.json`, or `config.json`) with a **different configuration fingerprint** (or unreadable provenance metadata), execution halts immediately with `FileExistsError` unless `overwrite=True` (`--overwrite`, default `False`) is explicitly passed. Output directories containing previous runs are never automatically cleaned.
- `scripts/run_benchmark.py` runs symbolic construction, CUT integration, independent ED, method-specific and common-domain error analysis, and saves `benchmark_results.npz`, `cache_metadata.json`, and `validation_summary.json` alongside `config.json`, `manifest.json`, and `flow_equations/`.
- `scripts/plot_benchmark.py` loads only `benchmark_results.npz` and `cache_metadata.json` via `anharmonic_cut.benchmark.cache` and renders figures via `anharmonic_cut.benchmark.plotter` — it **never** calls `FlowEquationBuilder`, `NumericalIntegrator`, `ExactDiagonalizationSolver`, or `BenchmarkRunner`.

---

## 3. Quantitative Error Analysis & Separation of Error Sources

For every valid common `(CUT, ED)` point:
$$\Delta E_n(g) = \left|E_n^{\mathrm{CUT}}(g) - E_n^{\mathrm{ED}}(g)\right|, \qquad \epsilon_n(g) = \frac{\left|E_n^{\mathrm{CUT}}(g) - E_n^{\mathrm{ED}}(g)\right|}{\left|E_n^{\mathrm{ED}}(g)\right|} \times 100\%.$$

### 3.1 Method-Specific vs. Common-Domain Statistics
`validation_summary.json` strictly separates:
1. **Method-specific statistics (`runs[run_id]["levels"]`, `domain_scope = "method_specific"`):** computed over each method's own valid coupling points. Maximum errors from different convergence domains must **not** be compared directly as an accuracy ranking.
2. **Common-domain statistics (`common_domain_comparisons`, `domain_scope = "common_domain"`):** computed for primary sweeps, Omax pairs, and named comparison groups strictly on the intersection of coupling points where **all** compared methods and ED are converged and valid, accompanied by dedicated common-domain error plots (`*_common_domain_abs_error*`, `*_common_domain_rel_error*`).

### 3.2 Distinction Between Error Sources
Four distinct quantities are tracked separately and never conflated:
1. **CUT truncation / approximation error** relative to independent ED ($\Delta E_n, \epsilon_n$).
2. **Flow convergence & residual non-diagonality (ROD)** at flow termination (measuring decoupling of $H_{\mathrm{eff}}$, not truncation accuracy).
3. **ODE integration tolerance error** (assessed independently by tightening RKA `rtol/atol` and comparing against fixed-step RK4).
4. **ED finite-basis cutoff uncertainty** ($\max_n |E_n(N) - E_n(N_{\mathrm{prev}})|$, stored separately per point and per summary).

Representative sensitivity check results ($\omega = 1$, MKU):

| Case | CUT–ED $\Delta E_0$ | CUT–ED $\Delta E_1$ | ED Basis Error ($N=120$) | RKA Tight Sensitivity ($\Delta E_0 / \Delta E_1$) | RKA vs RK4 ($\Delta E_0 / \Delta E_1$) | Final $\mathrm{ROD}_w$ |
|---|---:|---:|---:|---:|---:|---:|
| MKU O4 ($g=1.0$) | `1.275e-03` | `1.367e-02` | `5.39e-12` | `7.84e-11` / `4.63e-10` | `9.92e-09` / `1.13e-07` | `7.03e-09` |
| MKU O5 ($g=2.0$) | `2.769e-03` | `5.675e-02` | `8.17e-12` | `5.63e-11` / `4.20e-10` | `3.60e-07` / `3.07e-06` | `8.29e-09` |
| MKU O7 ($g=1.0$) | `2.055e-04` | `3.099e-03` | `5.39e-12` | `5.28e-11` / `3.44e-10` | `8.31e-09` / `8.36e-08` | `8.28e-09` |

---

## 4. Wegner Generator Scientific Audit (Classification: `experimental`)

- **Independent extended Fock-matrix check ($N=60$, safe interior $12\times 12$ block, $g=0.2$):**
  - $\|\eta_{W,\mathrm{alg}} - [H_d, H_{nd}]_{\mathrm{mat}}\|_\infty = 1.71 \times 10^{-13}$, strictly anti-Hermitian.
  - $\|[\eta_W, H]_{\mathrm{alg}} - [[H_d, H_{nd}], H]_{\mathrm{mat}}\|_\infty = 4.00 \times 10^{-11}$.
  - `FlowEquationBuilder` with `DegreeTruncation(8)` and `truncate_generator=False` reproduces the Fock double commutator to $4.00 \times 10^{-11}$.
- **Exact rational self-consistency:** `evaluate_rhs_exact == evaluate_rhs_raw_exact == evaluate_rhs_two_stage_exact` verified identically over $\mathbb{Q}$ for `Degree(4, 6)` and `PerturbativeOrder(2, 3, 4)` under both `truncate_generator=True` and `False`.
- **Symmetry invariance:** `HermitianSymmetry` vs `IdentitySymmetry` on `Wegner(trunc) + Degree(4)` at $g=0.1$ agrees to $|\Delta E_0| = 3.33 \times 10^{-16}$, $|\Delta E_1| = 1.11 \times 10^{-15}$.
- **Mathematical meaning of `truncate_generator`:**
  - Under `PerturbativeOrderTruncation(M)`, `truncate_generator=True` and `False` are identical because `keep_term` checks only `eta_order <= M`, already guaranteed by `keep_triple`.
  - Under non-perturbative `DegreeTruncation` or `ParticleNumberTruncation`, `truncate_generator=True` discards out-of-space intermediates in $\eta_W$ before computing $[\eta_W, H]$, whereas `truncate_generator=False` retains them so contractions back into the truncated space modify the cubic flow coefficients.
- **Status:** Marked **`experimental`** until strong-coupling cubic stiffness and broader convergence/accuracy benchmarks are completed.

---

## 5. Truncation Scheme Scientific Audit

| Scheme | Operator / Commutator Rule | Perturbative? | Finite Closure? | Compatible Generators | Stability Tier | Notes |
|---|---|---|---|---|---|---|
| `perturbative_order` | $O_{\min}(k) \le M$; bilinear $O_{\min}(i)+O_{\min}(j)\le M$; cubic $O_{\min}(a)+O_{\min}(b)+O_{\min}(c)\le M$ | Yes | Yes | MKU, Reduced, Wegner (+ Omax) | **Stable / validated** | Reference systematic expansion in $g$. |
| `degree` | Total operator degree $m + n \le d_{\max}$; all internal commutators kept | No (sCUT) | Yes | MKU, Reduced, Wegner (no Omax) | **Experimental** | `Degree(4)` = 6 ops / 20 terms; `Degree(10)` = 15 ops / 214 terms. |
| `particle_number` | Bounds on $(m, n)$ via `max_n`, `max_cre`+`max_ann`, or `allowed_blocks` | No (sCUT) | Yes iff bounded in both $m$ and $n$ | MKU, Reduced, Wegner (no Omax) | **Experimental** | Unilateral `max_cre` or `max_ann` fails closure and is rejected. |
| `composite` | Logical-AND intersection of all constituent rules | Yes if any constituent is | Yes if any constituent is | Same as constituents | **Experimental** | Verified exact intersection. |
| `bandwidth` | Band width $|m - n| \le B$ | No | **No** ($m+n$ unbounded) | Only inside `composite` | **Invalid standalone** | Rejected standalone; valid inside `composite`. |
| `none` | Keeps all monomials and commutators | No | **No** (quartic algebra unbounded) | Only inside `composite` / single-step checks | **Invalid standalone** | Rejected standalone; neutral element in `composite`. |

---

## 6. Controlled O6–O8 Diagnostics, Targeted O6 $O_{\max}$ Check, and Memory Clarification

### 6.1 Memory Measurement Definitions
Memory figures distinguish three distinct metrics (all available from Python stdlib + Linux `/proc/self/status`):
1. **Incremental Python heap allocation (`tracemalloc` peak):** Peak Python-managed heap bytes allocated *during* a specific operation (e.g., `0.23–0.60 MB` during O6–O7 symbolic construction). This is **not** total process memory.
2. **Total process resident memory (`VmRSS`):** Current physical RAM resident in the Python + NumPy + `anharmonic_cut` process (`~33.8–34.9 MB`).
3. **Peak process resident memory (`VmHWM`):** High-water mark of physical RAM used by the process over its lifetime (`34.06 MB` for `MKU O7`, `34.86 MB` for `Reduced(qp=1) O7`). Note that on Linux, `resource.getrusage(RUSAGE_SELF).ru_maxrss` inherits a parent process's peak RSS across `fork+exec`, so `/proc/self/status` `VmHWM` is used for accurate per-subprocess peak RSS reporting.

| Operation (Isolated Process) | Baseline `VmRSS` | Build `tracemalloc` Peak | Post-Build `VmRSS` | 5-pt Integration `tracemalloc` Peak | Final `VmRSS` / `VmHWM` |
|---|---:|---:|---:|---:|---:|
| `MKU O6` Full | 34.14 MB | 0.234 MB | 34.24 MB | 0.076 MB | 34.37 MB / 34.37 MB |
| `MKU O6` Omax (`qp=1`) | 33.99 MB | 0.240 MB | 34.12 MB | 0.044 MB | 34.24 MB / 34.24 MB |
| `MKU O7` Full | 34.06 MB | 0.332 MB | 34.20 MB | 0.093 MB | 34.35 MB / 34.35 MB |
| `Reduced(qp=1) O7` Full | 34.05 MB | 0.595 MB | 34.69 MB | 0.172 MB | 34.86 MB / 34.86 MB |

### 6.2 Targeted `MKU O6 Full` vs `MKU O6 Omax(target_qp=1)` Comparison
Tested on 14 representative couplings $g \in \{0.05, 0.10, 0.25, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 1.00, 1.50, 2.00, 3.00, 4.00\}$:
- **System size:** Full = 21 ops (0 removed), 444 raw, 266 combined (`0.123s` build, `1.529s` integration); Omax(`qp=1`) = 13 ops (8 removed), 145 raw, 100 combined (`0.003s` prune, `1.165s` integration).
- **Tested-grid convergence:** Full converged on 6/14 tested points ($g \in [0.05, 0.65]$, diverging at $g \ge 0.70$); Omax(`qp=1`) converged on 13/14 tested points ($g \in [0.05, 3.00]$, diverging at $g = 4.00$).
- **Fair common-domain accuracy comparison (6 common points $g \in \{0.05, 0.10, 0.25, 0.50, 0.60, 0.65\}$):**
  - `MKU O6 Full`: $E_0$ max $|\Delta E| = 8.430 \times 10^{-5}$ (`0.01151%`), RMS $= 4.353 \times 10^{-5}$; $E_1$ max $|\Delta E| = 1.636 \times 10^{-3}$ (`0.06636%`), RMS $= 8.469 \times 10^{-4}$.
  - `MKU O6 Omax(qp=1)`: $E_0$ max $|\Delta E| = 1.462 \times 10^{-3}$ (`0.19951%`), RMS $= 8.080 \times 10^{-4}$; $E_1$ max $|\Delta E| = 1.201 \times 10^{-2}$ (`0.48716%`), RMS $= 7.073 \times 10^{-3}$.
- **Observation:** On the shared weak-to-intermediate coupling domain ($g \le 0.65$), `MKU O6 Full` is ~7–17× more accurate than `MKU O6 Omax(qp=1)`, while `Omax(qp=1)` converges over a wider subset of the tested grid (at the cost of larger truncation error, reaching 5.83% on $E_0$ at $g = 3.0$).

### 6.3 Controlled O6–O8 Observations on the Tested Discrete Grid
On the discrete 11-point probe $g \in \{0.05, 0.1, 0.25, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0\}$ (and refined O7 scans in Section 1.2):
- Observed tested-grid convergence ranges (not exact critical boundaries): `MKU O6` Full through $g = 0.65$ (diverging at $0.70$), `MKU O7` Full through $g = 1.385$ (diverging at $1.390$), `MKU O8` Full through $g = 0.25$ (diverging at $0.50$); `Reduced(qp=1)` Full through $g = 0.80$ (O6), non-monotonic boundary window $[0.550, 0.585]$ (O7), and $g = 0.25$ (O8).
- These discrete observations illustrate that higher perturbative order improves weak-coupling accuracy on the tested points without guaranteeing a monotonically larger strong-coupling convergence domain, and DeepCUT $O_{\max}$ reduces system size without guaranteeing wider convergence or smaller error (neither observation is presented as a proof of a universal asymptotic law).
