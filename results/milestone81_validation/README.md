# Milestone 8.1 Persistent Validation Datasets (`results/milestone81_validation/`)

This directory holds the primary **MKU O2–O5 common-domain error comparison** dataset together with structured diagnostic summaries linking all three persistent Milestone 8.1 validation datasets:

| Dataset Directory | Purpose | Methods & Orders | Coupling Grid |
|---|---|---|---|
| `results/milestone81_validation/` | Fair common-domain vs. method-specific error comparison across perturbative orders | `MKU_O2`, `MKU_O3`, `MKU_O4`, `MKU_O5` | Uniform $g \in [0.00, 4.00]$, $\Delta g = 0.05$ (81 points; 27-point common domain $[0.00, 1.30]$) |
| `results/milestone81_o6_full_vs_omax/` | Targeted Full vs. DeepCUT $O_{\max}$ accuracy, convergence, and cost comparison | `MKU_O6_full`, `MKU_O6_omax_qp1` | 15 couplings ($g = 0$ + 14 weak/intermediate/strong points through $g = 4.0$) |
| `results/milestone81_o7_boundary_mku_vs_reduced_qp1/` | Controlled O7 boundary scan capturing non-monotonic `Reduced(qp=1)` transition | `MKU_O7`, `Reduced_qp1_O7` | 42-point shared grid with $\Delta g = 0.005$ refinement on $[0.55, 0.59]$ and $[1.38, 1.40]$ |

## Shared Numerical Settings
- Model: $H = \frac{1}{2}p^2 + \frac{1}{2}\omega^2 x^2 + g x^4$, $\omega = 1.0$, `ENERGY_LEVELS = (0, 1)`.
- Symmetry: `HermitianSymmetry`; Hamiltonian ROD norm: `RODConvention.WEIGHTED`.
- Integrator: `AdaptiveRKA` (`l_max = 300`, `step_size = 1e-3`, `rod_tol = 1e-8`, `div_limit = 100`, `rtol = atol = 1e-10`).
- Independent ED reference: Fock cutoffs `[20, 40, 60, 80, 100, 120]`, `tol = 1e-10`.
- Convergence policy: `CONVERGENCE_POLICY = "all_independent"` (lines strictly broken across failed points).

## Files
- `config.json`, `manifest.json`, `cache_metadata.json`, `benchmark_results.npz`, `validation_summary.json` — full reproducible cache and provenance for the MKU O2–O5 dataset (including explicit boolean `common_mask__primary_sweep__L0/L1` arrays inside `benchmark_results.npz`).
- `flow_equations/` — unified exact rational `raw_constants.csv`, data dictionary `README.md`, and per-order equation TXT files.
- `diagnostics/o2_o5_common_domain_summary.json` — cross-linked summary for `results/milestone81_validation/`.
- `diagnostics/o6_full_vs_omax_summary.json` — cross-linked summary for `results/milestone81_o6_full_vs_omax/`.
- `diagnostics/o7_boundary_summary.json` — cross-linked summary for `results/milestone81_o7_boundary_mku_vs_reduced_qp1/`.

## Regenerating Figures Without Recomputation (Plot-Only)

Run from `anharmonic_cut/`:

```bash
python3 scripts/plot_benchmark.py --results-dir results/milestone81_validation
python3 scripts/plot_benchmark.py --results-dir results/milestone81_o6_full_vs_omax
python3 scripts/plot_benchmark.py --results-dir results/milestone81_o7_boundary_mku_vs_reduced_qp1
```
