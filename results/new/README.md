# Benchmark Output (`results/new/`)

Generated automatically by `scripts/run_benchmark.py` from `benchmark_config.py`.
Regenerate figures without recomputing CUT or ED using `python3 scripts/plot_benchmark.py`.

## Files

- `config.json` — requested model, coupling grid, generator, truncation, Omax, integration, ED, convergence policy, and figure configuration.
- `manifest.json` — actual execution record: UTC timestamp, config fingerprint, software versions, generated files, run convergence counts, ED summary, exact-rational raw-constant validation results, cache size, and figure status.
- `benchmark_results.npz` — compact compressed binary numerical cache (couplings, energies, statuses, termination diagnostics, ED reference, absolute/relative errors, and offset-packed ROD histories).
- `cache_metadata.json` — cache schema version, configuration fingerprint, run identity, software/numerical settings, and per-run descriptors.
- `validation_summary.json` — concise quantitative CUT-vs-ED error summaries (`max_abs_error`, `rms_abs_error`, `max_rel_error_pct`, `mean_rel_error_pct`), convergence fractions, and separate ED cutoff uncertainties.
- Human-readable curve CSV exports are disabled by default (`SAVE_PLOT_DATA = False`); compact numerical data is always stored in `benchmark_results.npz` for fast plot-only regeneration.
- `flow_equations/raw_constants.csv` — unified exact ordered raw commutator constants (with `#` preamble comments).
- `flow_equations/README.md` — mathematical conventions and column-by-column data dictionary for `raw_constants.csv`.
- `flow_equations/Reduced_qp1_O2_equations.txt` — Reduced(qp=1), PerturbativeOrder(max_order=2) (full)
- `flow_equations/Reduced_qp1_O3_equations.txt` — Reduced(qp=1), PerturbativeOrder(max_order=3) (full)
- `flow_equations/Reduced_qp1_O4_omax_qp1_equations.txt` — Reduced(qp=1), PerturbativeOrder(max_order=4) + DeepCUTOmax(max_order=4, target_qp=1) (omax_qp1)
- `flow_equations/Reduced_qp1_O5_omax_qp1_equations.txt` — Reduced(qp=1), PerturbativeOrder(max_order=5) + DeepCUTOmax(max_order=5, target_qp=1) (omax_qp1)

## Conventions

- Symmetry: `HermitianSymmetry`
- Hamiltonian ROD norm: `rod_weighted` (actual off-diagonal Hamiltonian norm; distinct from Wegner's generator norm).
- Convergence policy: `all_independent`
- Exact harmonic limit ($g = 0$): included in energy calculations ($E_0 = \omega/2$, $E_1 = 3\omega/2$), excluded from logarithmic ROD plots because $\mathrm{ROD}(0) \equiv 0$.
