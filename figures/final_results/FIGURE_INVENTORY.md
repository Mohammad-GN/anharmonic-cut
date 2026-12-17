# Final Figure Inventory (`figures/final_results/`)

All figures below were generated strictly **plot-only** (zero recomputation) with real LaTeX rendering (`USE_TEX = True`, `\usepackage{mathptmx}`, Times New Roman serif, frameless legends and annotations). Their underlying numerical dataset is stored in `results/final_results/` (see `results/final_results/README.md` for full parameters and plot-only reproduction commands).

- **Vector PDFs:** `figures/final_results/pdf/` (+ `figure_metadata.json`)
- **High-DPI PNGs (300 DPI):** `figures/final_results/png/` (+ `figure_metadata.json`)
- **Visual review contact sheet:** `figures/final_results/contact_sheet.png`

## Calculation Scope

The figures in this directory represent **full-basis, order-truncated DeepCUT without $O_{\max}$ pruning**:

- The flow equations are truncated at the specified DeepCUT order ("full-basis" indicates that no secondary target-based pruning was applied, **not** that the calculation is untruncated or exact).
- No target-based $O_{\max}$ pruning has been applied to any of the currently presented calculations.
- The currently available figure dataset contains **MKU O2, O3, and O4** results (`results/final_results/`).
- The codebase supports $O_{\max}$-pruned DeepCUT calculations, but corresponding results are not included in the current figure set.

## Figure Table

| Filename (PDF & PNG) | What It Shows | Source Cache / Dataset | Model Parameters & Calculation Settings |
|---|---|---|---|
| `E0_vs_g.{pdf,png}` | Ground-state energy $E_0(g)$ vs. independent ED, with zoom inset on $g \in [1.15, 1.50]$ | `results/final_results/` (`MKU_O2`, `MKU_O3`, `MKU_O4`) | $\omega = 1$, $g \in [0, 4.0]$ ($\Delta g = 0.01$, 401 pts), MKU, Full-basis DeepCUT (Order 2–4), ED $N \in [20..120]$ ($\text{tol}=10^{-10}$), `stop_after_first_failure` |
| `E1_vs_g.{pdf,png}` | First excited-state energy $E_1(g)$ vs. independent ED, with zoom inset on $g \in [1.15, 1.50]$ | `results/final_results/` (`MKU_O2`, `MKU_O3`, `MKU_O4`) | $\omega = 1$, $g \in [0, 4.0]$ ($\Delta g = 0.01$, 401 pts), MKU, Full-basis DeepCUT (Order 2–4), ED $N \in [20..120]$ ($\text{tol}=10^{-10}$), `stop_after_first_failure` |
| `E0_abs_error_vs_g.{pdf,png}` | Ground-state absolute error $\|E_0^{\mathrm{DeepCUT}} - E_0^{\mathrm{ED}}\|$ (linear y-axis, each order over its own converged range) | `results/final_results/` (`MKU_O2`, `MKU_O3`, `MKU_O4`) | $\omega = 1$, $g \in [0, 4.0]$ (401 pts), MKU, Full-basis DeepCUT (Order 2–4), linear scale, absolute error only |
| `E1_abs_error_vs_g.{pdf,png}` | First excited-state absolute error $\|E_1^{\mathrm{DeepCUT}} - E_1^{\mathrm{ED}}\|$ (linear y-axis, each order over its own converged range) | `results/final_results/` (`MKU_O2`, `MKU_O3`, `MKU_O4`) | $\omega = 1$, $g \in [0, 4.0]$ (401 pts), MKU, Full-basis DeepCUT (Order 2–4), linear scale, absolute error only |
| `ROD_MKU_O2_vs_ell.{pdf,png}` | Logarithmic $\mathrm{ROD}(\ell)$ trajectories for 10 representative couplings ($g \in [1, 4]$), no inset | `results/final_results/` (`MKU_O2`) | $\omega = 1$, MKU, Full-basis DeepCUT, $\mathrm{Order} = 2$, `rod_weighted`, $\mathrm{ROD}_{\mathrm{tol}} = 10^{-8}$, $\mathrm{div\_limit} = 100$ |
| `ROD_MKU_O3_vs_ell.{pdf,png}` | Logarithmic $\mathrm{ROD}(\ell)$ trajectories for 10 representative couplings ($g \in [1, 4]$), no inset | `results/final_results/` (`MKU_O3`) | $\omega = 1$, MKU, Full-basis DeepCUT, $\mathrm{Order} = 3$, `rod_weighted`, $\mathrm{ROD}_{\mathrm{tol}} = 10^{-8}$, $\mathrm{div\_limit} = 100$ |
| `ROD_MKU_O4_vs_ell.{pdf,png}` | Logarithmic $\mathrm{ROD}(\ell)$ trajectories for 10 representative couplings ($g \in [0.6, 1.5]$, showing converged & diverging flows), no inset | `results/final_results/` (`MKU_O4`) | $\omega = 1$, MKU, Full-basis DeepCUT, $\mathrm{Order} = 4$, `rod_weighted`, $\mathrm{ROD}_{\mathrm{tol}} = 10^{-8}$, $\mathrm{div\_limit} = 100$ |

## Datasets Not Currently Present in `results/`

The only cached dataset currently present in `results/` is `results/final_results/` (`MKU_O2`, `MKU_O3`, `MKU_O4`). The following additional studies are **not** currently cached and therefore have no figures in `figures/final_results/` (nothing was fabricated or rerun):
- Higher-order full-basis DeepCUT MKU sweeps (`Order 5–8`).
- $O_{\max}$-pruned DeepCUT runs (`OMAX["mode"] = "compare"` or `"omax_only"`).
- `Reduced(qp=1)` generator runs and `MKU` vs. `Reduced(qp=1)` comparison figures.
- Experimental `Wegner` (`Degree(4)`) comparison runs.
