# Benchmark Output (`results/demo_comparisons/`)

Generated automatically by `scripts/run_benchmark.py` from `benchmark_config.py`.

## Files

- `config.json` — requested model, coupling grid, generator, truncation, Omax, integration, ED, and figure configuration.
- `manifest.json` — actual execution record: UTC timestamp, software versions, generated files, run convergence counts, ED convergence summary, exact-rational raw-constant validation results, and figure status.
- Numerical energy and ROD curves are held in memory during plotting by default (`SAVE_PLOT_DATA = False`); set `SAVE_PLOT_DATA = True` in `benchmark_config.py` to export `energy_curves.csv` and `rod_curves.csv`.
- `flow_equations/raw_constants.csv` — unified exact ordered raw commutator constants (with `#` preamble comments).
- `flow_equations/README.md` — mathematical conventions and column-by-column data dictionary for `raw_constants.csv`.
- `flow_equations/MKU_O4_full_equations.txt` — MKU, PerturbativeOrder(max_order=4) (full)
- `flow_equations/MKU_O4_omax_qp1_equations.txt` — MKU, PerturbativeOrder(max_order=4) + DeepCUTOmax(max_order=4, target_qp=1) (omax_qp1)
- `flow_equations/Reduced_qp1_O4_equations.txt` — Reduced(qp=1), PerturbativeOrder(max_order=4) (full)
- `flow_equations/Wegner_Degree4_equations.txt` — Wegner(truncated_eta), Degree(max_degree=4) (full)

## Conventions

- Symmetry: `HermitianSymmetry`
- Hamiltonian ROD norm: `rod_weighted` (actual off-diagonal Hamiltonian norm; distinct from Wegner's generator norm).
- Exact harmonic limit ($g = 0$): included in energy calculations ($E_0 = \omega/2$, $E_1 = 3\omega/2$), excluded from logarithmic ROD plots because $\mathrm{ROD}(0) \equiv 0$.
