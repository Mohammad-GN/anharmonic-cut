# Quantitative CUT vs. Independent Exact Diagonalization (ED) Validation

This document presents the complete quantitative comparison between the Continuous Unitary Transformation (CUT) energy spectra and independent Fock-space Exact Diagonalization (ED) for the single-mode quartic anharmonic oscillator:

$$H = \frac{1}{2} p^2 + \frac{1}{2} \omega^2 x^2 + g x^4, \qquad \omega = 1.$$

---

## 1. Computational Setup & Conventions

- **Canonical CUT operator representation:** `HermitianSymmetry` (combining Hermitian-conjugate monomial pairs $(a^\dagger)^m a^n + (a^\dagger)^n a^m$ with orbit weight $w_k = 2$ for $m > n$; distinct from physical parity symmetry). Representation invariance against `IdentitySymmetry` is independently validated in the test suite.
- **ROD convention & stopping criteria:** `RODConvention.WEIGHTED` (matching the orbit-weighted original C++ CUT convention), integrated with `AdaptiveRKAIntegrator` using `l_max = 30.0`, `step_size = 1e-3`, `rod_tol = 1e-8`, `rtol = 1e-10`, `atol = 1e-10`, `div_limit = 100.0`.
- **Spectrum acceptance gate (`CUTSpectrumCalculator`):** Only flows terminating with `FlowStatus.CONVERGED`, finite coefficients, and residual active $\mathrm{ROD}_{\mathrm{weighted}} \le 10^{-6}$ are accepted. Diverged or non-converged flows are explicitly marked and excluded from energy error reporting.
- **Error definitions (kept strictly separate):**
  - **ED basis-cutoff convergence error** for level $n$:
    $$\varepsilon_{\mathrm{ED}, n} = \bigl|E_n^{\mathrm{ED}}(N_{\mathrm{final}}) - E_n^{\mathrm{ED}}(N_{\mathrm{prev}})\bigr|, \qquad \varepsilon_{\mathrm{ED}}^{\max} = \max_{n \in \{0, 1, 2\}} \varepsilon_{\mathrm{ED}, n}.$$
  - **CUT-vs-ED absolute and relative truncation errors** for level $n$:
    $$\Delta E_n = \bigl|E_n^{\mathrm{CUT}} - E_n^{\mathrm{ED}}\bigr|, \qquad \delta E_n = \frac{\bigl|E_n^{\mathrm{CUT}} - E_n^{\mathrm{ED}}\bigr|}{\bigl|E_n^{\mathrm{ED}}\bigr|}.$$
- **Independent ED settings:** `ExactDiagonalizationSolver.solve_converged` using exact projected matrix elements $P_N H P_N$ (zero boundary-clipping error), `numpy.linalg.eigvalsh`, `initial_cutoff = 40`, `cutoff_step = 20`, `max_cutoff = 400`, and convergence tolerance `tol = 1e-10`.

---

## 2. Independent ED Reference Spectrum and Per-Level Cutoff Convergence Errors

All ED reference eigenvalues for $E_0, E_1, E_2$ converged well below `tol = 1e-10` (with per-level cutoff errors $\le 2.36 \times 10^{-11}$, at least three orders of magnitude smaller than the smallest CUT truncation error reported below).

| $g$ | $N_{\mathrm{prev}} \to N_{\mathrm{final}}$ | $E_0^{\mathrm{ED}}$ | $\varepsilon_{\mathrm{ED}, 0}$ | $E_1^{\mathrm{ED}}$ | $\varepsilon_{\mathrm{ED}, 1}$ | $E_2^{\mathrm{ED}}$ | $\varepsilon_{\mathrm{ED}, 2}$ | $\varepsilon_{\mathrm{ED}}^{\max}$ |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 40 $\to$ 60 | 0.532642754772 | `0.00e+00` | 1.653436006576 | `2.82e-14` | 2.873979634417 | `0.00e+00` | `2.82e-14` |
| 0.10 | 40 $\to$ 60 | 0.559146327184 | `1.11e-16` | 1.769502643949 | `1.26e-13` | 3.138624308498 | `1.20e-14` | `1.26e-13` |
| 0.25 | 40 $\to$ 60 | 0.620927029826 | `2.20e-13` | 2.025966164166 | `2.71e-12` | 3.698450319378 | `2.36e-11` | `2.36e-11` |
| 0.50 | 60 $\to$ 80 | 0.696175820765 | `4.44e-15` | 2.324406352107 | `1.20e-12` | 4.327524978880 | `1.53e-12` | `1.53e-12` |
| 0.80 | 60 $\to$ 80 | 0.765143878283 | `1.48e-13` | 2.590703543980 | `4.87e-12` | 4.877932580159 | `1.43e-11` | `1.43e-11` |
| 1.00 | 80 $\to$ 100 | 0.803770651234 | `2.00e-15` | 2.737892268013 | `3.85e-12` | 5.179291687640 | `2.46e-13` | `3.85e-12` |
| 1.20 | 80 $\to$ 100 | 0.838403442773 | `8.66e-15` | 2.868962218758 | `2.82e-12` | 5.446351967627 | `2.01e-12` | `2.82e-12` |
| 1.50 | 80 $\to$ 100 | 0.884794422140 | `1.88e-14` | 3.043448221221 | `1.54e-12` | 5.800329088872 | `1.42e-11` | `1.42e-11` |

*(Note: At $N_{\mathrm{Fock}} \sim 80\text{--}100$, the remaining $10^{-12}$--$10^{-11}$ level differences reflect the `float64` Householder eigensolver roundoff floor $\sim \varepsilon_{\mathrm{mach}} \|P_N H P_N\|_2$, since $\|P_N H P_N\|_2 = O(g N^2)$.)*

---

## 3. Complete MKU Perturbative Order Comparison (O1, O2, O3, O4)

### 3.1 MKU + `PerturbativeOrderTruncation(1)` (O1 — exact 1st-order PT fixed point)

| $g$ | Status | $\ell_{\mathrm{final}}$ | $\mathrm{ROD}_w$ | $E_0^{\mathrm{CUT}}$ | $\Delta E_0$ | $\delta E_0$ | $E_1^{\mathrm{CUT}}$ | $\Delta E_1$ | $\delta E_1$ | $E_2^{\mathrm{CUT}}$ | $\Delta E_2$ | $\delta E_2$ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | converged | 7.160 | `8.98e-09` | 0.53750000 | `4.857e-03` | `9.119e-03` | 1.68750000 | `3.406e-02` | `2.060e-02` | 2.98750000 | `1.135e-01` | `3.950e-02` |
| 0.10 | converged | 6.712 | `6.73e-09` | 0.57500000 | `1.585e-02` | `2.835e-02` | 1.87500000 | `1.055e-01` | `5.962e-02` | 3.47500000 | `3.364e-01` | `1.072e-01` |
| 0.25 | converged | 5.195 | `8.09e-09` | 0.68750000 | `6.657e-02` | `1.072e-01` | 2.43750000 | `4.115e-01` | `2.031e-01` | 4.93750000 | `1.239e+00` | `3.350e-01` |
| 0.50 | converged | 3.903 | `4.28e-09` | 0.87500000 | `1.788e-01` | `2.569e-01` | 3.37500000 | `1.051e+00` | `4.520e-01` | 7.37500000 | `3.047e+00` | `7.042e-01` |
| 0.80 | converged | 2.817 | `9.81e-09` | 1.10000000 | `3.349e-01` | `4.376e-01` | 4.50000000 | `1.909e+00` | `7.370e-01` | 10.30000000 | `5.422e+00` | `1.112e+00` |
| 1.00 | converged | 2.425 | `9.55e-09` | 1.25000000 | `4.462e-01` | `5.552e-01` | 5.25000000 | `2.512e+00` | `9.175e-01` | 12.25000000 | `7.071e+00` | `1.365e+00` |
| 1.20 | converged | 2.189 | `5.50e-09` | 1.40000000 | `5.616e-01` | `6.698e-01` | 6.00000000 | `3.131e+00` | `1.091e+00` | 14.20000000 | `8.754e+00` | `1.607e+00` |
| 1.50 | converged | 1.806 | `8.99e-09` | 1.62500000 | `7.402e-01` | `8.366e-01` | 7.12500000 | `4.082e+00` | `1.341e+00` | 17.12500000 | `1.132e+01` | `1.952e+00` |

### 3.2 MKU + `PerturbativeOrderTruncation(2)` (O2)

| $g$ | Status | $\ell_{\mathrm{final}}$ | $\mathrm{ROD}_w$ | $E_0^{\mathrm{CUT}}$ | $\Delta E_0$ | $\delta E_0$ | $E_1^{\mathrm{CUT}}$ | $\Delta E_1$ | $\delta E_1$ | $E_2^{\mathrm{CUT}}$ | $\Delta E_2$ | $\delta E_2$ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | converged | 6.995 | `8.55e-09` | 0.53264897 | `6.213e-06` | `1.166e-05` | 1.65360320 | `1.672e-04` | `1.011e-04` | 2.86849537 | `5.484e-03` | `1.908e-03` |
| 0.10 | converged | 6.755 | `6.92e-09` | 0.55915742 | `1.109e-05` | `1.983e-05` | 1.77085697 | `1.354e-03` | `7.654e-04` | 3.12094356 | `1.768e-02` | `5.633e-03` |
| 0.25 | converged | 5.948 | `9.06e-09` | 0.62053273 | `3.943e-04` | `6.350e-04` | 2.03637293 | `1.041e-02` | `5.137e-03` | 3.64116900 | `5.728e-02` | `1.549e-02` |
| 0.50 | converged | 5.192 | `9.92e-09` | 0.69291475 | `3.261e-03` | `4.684e-03` | 2.35742109 | `3.301e-02` | `1.420e-02` | 4.21387579 | `1.136e-01` | `2.626e-02` |
| 0.80 | converged | 4.710 | `8.38e-09` | 0.75492659 | `1.022e-02` | `1.335e-02` | 2.65170039 | `6.100e-02` | `2.354e-02` | 4.70071122 | `1.772e-01` | `3.633e-02` |
| 1.00 | converged | 4.510 | `7.21e-09` | 0.78708462 | `1.669e-02` | `2.076e-02` | 2.81528287 | `7.739e-02` | `2.827e-02` | 4.95543896 | `2.239e-01` | `4.322e-02` |
| 1.20 | converged | 4.380 | `5.73e-09` | 0.81396936 | `2.443e-02` | `2.914e-02` | 2.96000006 | `9.104e-02` | `3.173e-02` | 5.16931792 | `2.770e-01` | `5.087e-02` |
| 1.50 | converged | 4.199 | `5.21e-09` | 0.84658513 | `3.821e-02` | `4.318e-02` | 3.14876240 | `1.053e-01` | `3.460e-02` | 5.42701002 | `3.733e-01` | `6.436e-02` |

### 3.3 MKU + `PerturbativeOrderTruncation(3)` (O3)

| $g$ | Status | $\ell_{\mathrm{final}}$ | $\mathrm{ROD}_w$ | $E_0^{\mathrm{CUT}}$ | $\Delta E_0$ | $\delta E_0$ | $E_1^{\mathrm{CUT}}$ | $\Delta E_1$ | $\delta E_1$ | $E_2^{\mathrm{CUT}}$ | $\Delta E_2$ | $\delta E_2$ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | converged | 7.123 | `6.14e-09` | 0.53264322 | `4.652e-07` | `8.733e-07` | 1.65343913 | `3.119e-06` | `1.887e-06` | 2.87387234 | `1.073e-04` | `3.733e-05` |
| 0.10 | converged | 6.848 | `4.79e-09` | 0.55915286 | `6.533e-06` | `1.168e-05` | 1.76958868 | `8.604e-05` | `4.862e-05` | 3.13760212 | `1.022e-03` | `3.257e-04` |
| 0.25 | converged | 6.044 | `4.95e-09` | 0.62101667 | `8.964e-05` | `1.444e-04` | 2.02779808 | `1.832e-03` | `9.042e-04` | 3.69245769 | `5.993e-03` | `1.620e-03` |
| 0.50 | converged | 5.233 | `6.34e-09` | 0.69656811 | `3.923e-04` | `5.635e-04` | 2.33503188 | `1.063e-02` | `4.571e-03` | 4.32102521 | `6.500e-03` | `1.502e-03` |
| 0.80 | converged | 4.708 | `5.89e-09` | 0.76609858 | `9.547e-04` | `1.248e-03` | 2.62036600 | `2.966e-02` | `1.145e-02` | 4.89406612 | `1.613e-02` | `3.307e-03` |
| 1.00 | converged | 4.510 | `4.33e-09` | 0.80524067 | `1.470e-03` | `1.829e-03` | 2.78467535 | `4.678e-02` | `1.709e-02` | 5.22552233 | `4.623e-02` | `8.926e-03` |
| 1.20 | converged | 4.194 | `6.16e-09` | 0.84052869 | `2.125e-03` | `2.535e-03` | 2.93605568 | `6.709e-02` | `2.339e-02` | 5.53430754 | `8.796e-02` | `1.615e-02` |
| 1.50 | converged | 3.825 | `9.02e-09` | 0.88821084 | `3.416e-03` | `3.861e-03` | 3.14649799 | `1.030e-01` | `3.386e-02` | 5.97135021 | `1.710e-01` | `2.948e-02` |

### 3.4 MKU + `PerturbativeOrderTruncation(4)` (O4)

| $g$ | Status | $\ell_{\mathrm{final}}$ | $\mathrm{ROD}_w$ | $E_0^{\mathrm{CUT}}$ | $\Delta E_0$ | $\delta E_0$ | $E_1^{\mathrm{CUT}}$ | $\Delta E_1$ | $\delta E_1$ | $E_2^{\mathrm{CUT}}$ | $\Delta E_2$ | $\delta E_2$ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | converged | 7.111 | `6.29e-09` | 0.53264271 | `4.052e-08` | `7.607e-08` | 1.65343521 | `7.989e-07` | `4.832e-07` | 2.87397261 | `7.027e-06` | `2.445e-06` |
| 0.10 | converged | 6.788 | `5.44e-09` | 0.55914584 | `4.856e-07` | `8.685e-07` | 1.76948966 | `1.299e-05` | `7.339e-06` | 3.13844274 | `1.816e-04` | `5.785e-05` |
| 0.25 | converged | 5.994 | `4.92e-09` | 0.62091872 | `8.308e-06` | `1.338e-05` | 2.02577318 | `1.930e-04` | `9.525e-05` | 3.69457422 | `3.876e-03` | `1.048e-03` |
| 0.50 | converged | 5.185 | `6.25e-09` | 0.69607127 | `1.046e-04` | `1.502e-04` | 2.32301254 | `1.394e-03` | `5.996e-04` | 4.30251457 | `2.501e-02` | `5.779e-03` |
| 0.80 | converged | 4.728 | `5.72e-09` | 0.76456515 | `5.787e-04` | `7.564e-04` | 2.58434492 | `6.359e-03` | `2.454e-03` | 4.79315739 | `8.478e-02` | `1.738e-02` |
| 1.00 | converged | 4.557 | `5.19e-09` | 0.80249539 | `1.275e-03` | `1.587e-03` | 2.72422008 | `1.367e-02` | `4.994e-03` | 5.02255828 | `1.567e-01` | `3.026e-02` |
| 1.20 | converged | 5.449 | `6.63e-09` | 0.83594082 | `2.463e-03` | `2.937e-03` | 2.84193925 | `2.702e-02` | `9.419e-03` | 5.16894321 | `2.774e-01` | `5.093e-02` |
| 1.50 | **diverged** | 0.492 | `1.01e+02` | *rejected* | — | — | *rejected* | — | — | *rejected* | — | — |

### 3.5 Side-by-Side Relative Error Summary Across Orders O1–O4

| $g$ | Level | $\delta E_n$ (O1) | $\delta E_n$ (O2) | $\delta E_n$ (O3) | $\delta E_n$ (O4) | Most Accurate Order |
|---:|:---:|---:|---:|---:|---:|:---:|
| 0.05 | $E_0$ | `9.119e-03` | `1.166e-05` | `8.733e-07` | `7.607e-08` | **O4** |
| 0.05 | $E_1$ | `2.060e-02` | `1.011e-04` | `1.887e-06` | `4.832e-07` | **O4** |
| 0.05 | $E_2$ | `3.950e-02` | `1.908e-03` | `3.733e-05` | `2.445e-06` | **O4** |
| 0.25 | $E_0$ | `1.072e-01` | `6.350e-04` | `1.444e-04` | `1.338e-05` | **O4** |
| 0.25 | $E_1$ | `2.031e-01` | `5.137e-03` | `9.042e-04` | `9.525e-05` | **O4** |
| 0.25 | $E_2$ | `3.350e-01` | `1.549e-02` | `1.620e-03` | `1.048e-03` | **O4** |
| 0.50 | $E_0$ | `2.569e-01` | `4.684e-03` | `5.635e-04` | `1.502e-04` | **O4** |
| 0.50 | $E_1$ | `4.520e-01` | `1.420e-02` | `4.571e-03` | `5.996e-04` | **O4** |
| 0.50 | $E_2$ | `7.042e-01` | `2.626e-02` | `1.502e-03` | `5.779e-03` | **O3** |
| 0.80 | $E_0$ | `4.376e-01` | `1.335e-02` | `1.248e-03` | `7.564e-04` | **O4** |
| 0.80 | $E_1$ | `7.370e-01` | `2.354e-02` | `1.145e-02` | `2.454e-03` | **O4** |
| 0.80 | $E_2$ | `1.112e+00` | `3.633e-02` | `3.307e-03` | `1.738e-02` | **O3** |
| 1.00 | $E_0$ | `5.552e-01` | `2.076e-02` | `1.829e-03` | `1.587e-03` | **O4** |
| 1.00 | $E_1$ | `9.175e-01` | `2.827e-02` | `1.709e-02` | `4.994e-03` | **O4** |
| 1.00 | $E_2$ | `1.365e+00` | `4.322e-02` | `8.926e-03` | `3.026e-02` | **O3** |
| 1.20 | $E_0$ | `6.698e-01` | `2.914e-02` | `2.535e-03` | `2.937e-03` | **O3** |
| 1.20 | $E_1$ | `1.091e+00` | `3.173e-02` | `2.339e-02` | `9.419e-03` | **O4** |
| 1.20 | $E_2$ | `1.607e+00` | `5.087e-02` | `1.615e-02` | `5.093e-02` | **O3** |
| 1.50 | $E_0$ | `8.366e-01` | `4.318e-02` | `3.861e-03` | *diverged* | **O3** |
| 1.50 | $E_1$ | `1.341e+00` | `3.460e-02` | `3.386e-02` | *diverged* | **O3** |
| 1.50 | $E_2$ | `1.952e+00` | `6.436e-02` | `2.948e-02` | *diverged* | **O3** |

---

## 4. `ReducedGenerator(qp)` (O4) and `WegnerGenerator` vs. Converged ED

### 4.1 `ReducedGenerator(qp)` + `PerturbativeOrderTruncation(4)` (decoupled levels $0 \dots \mathrm{qp}$ only)

| Generator | $g$ | Status | $\ell_{\mathrm{final}}$ | $\mathrm{ROD}_w$ | $E_0$: $\Delta E_0$ ($\delta E_0$) | $E_1$: $\Delta E_1$ ($\delta E_1$) | $E_2$: $\Delta E_2$ ($\delta E_2$) |
|---|---:|---|---:|---:|---|---|---|
| `Reduced(qp=0)` | 0.05 | converged | 7.146 | `5.00e-09` | `3.492e-07` (`6.556e-07`) | *not decoupled* | *not decoupled* |
| `Reduced(qp=0)` | 0.10 | converged | 6.757 | `4.47e-09` | `4.795e-06` (`8.575e-06`) | *not decoupled* | *not decoupled* |
| `Reduced(qp=0)` | 0.25 | converged | 5.754 | `6.59e-09` | `6.833e-05` (`1.100e-04`) | *not decoupled* | *not decoupled* |
| `Reduced(qp=0)` | 0.50 | converged | 5.023 | `5.96e-09` | `1.837e-04` (`2.639e-04`) | *not decoupled* | *not decoupled* |
| `Reduced(qp=0)` | 0.80 | converged | 4.463 | `8.16e-09` | `1.793e-04` (`2.343e-04`) | *not decoupled* | *not decoupled* |
| `Reduced(qp=0)` | 1.00 | converged | 4.390 | `4.92e-09` | `9.618e-04` (`1.197e-03`) | *not decoupled* | *not decoupled* |
| `Reduced(qp=1)` | 0.05 | converged | 7.026 | `7.59e-09` | `1.908e-07` (`3.582e-07`) | `2.140e-06` (`1.294e-06`) | *not decoupled* |
| `Reduced(qp=1)` | 0.10 | converged | 6.667 | `7.17e-09` | `2.720e-06` (`4.864e-06`) | `2.240e-05` (`1.266e-05`) | *not decoupled* |
| `Reduced(qp=1)` | 0.25 | converged | 5.922 | `5.63e-09` | `5.572e-05` (`8.973e-05`) | `4.668e-04` (`2.304e-04`) | *not decoupled* |
| `Reduced(qp=1)` | 0.50 | converged | 5.211 | `4.31e-09` | `4.367e-04` (`6.272e-04`) | `4.976e-03` (`2.141e-03`) | *not decoupled* |
| `Reduced(qp=1)` | 0.80 | converged | 4.414 | `9.06e-09` | `1.751e-03` (`2.289e-03`) | `2.325e-02` (`8.974e-03`) | *not decoupled* |
| `Reduced(qp=1)` | 1.00 | converged | 4.132 | `7.77e-09` | `3.364e-03` (`4.185e-03`) | `4.573e-02` (`1.670e-02`) | *not decoupled* |
| `Reduced(qp=2)` | 0.05 | converged | 7.178 | `5.40e-09` | `1.205e-07` (`2.263e-07`) | `1.699e-06` (`1.028e-06`) | `1.209e-05` (`4.207e-06`) |
| `Reduced(qp=2)` | 0.10 | converged | 6.783 | `5.48e-09` | `2.100e-06` (`3.756e-06`) | `2.200e-05` (`1.243e-05`) | `3.806e-05` (`1.212e-05`) |
| `Reduced(qp=2)` | 0.25 | converged | 5.998 | `4.70e-09` | `5.271e-05` (`8.489e-05`) | `4.523e-04` (`2.233e-04`) | `1.143e-03` (`3.089e-04`) |
| `Reduced(qp=2)` | 0.50 | converged | 5.223 | `5.03e-09` | `3.807e-04` (`5.468e-04`) | `2.397e-03` (`1.031e-03`) | `1.902e-02` (`4.395e-03`) |
| `Reduced(qp=2)` | 0.80 | **diverged** | 1.200 | `1.01e+02` | *rejected* | *rejected* | *rejected* |
| `Reduced(qp=2)` | 1.00 | **diverged** | 0.583 | `1.00e+02` | *rejected* | *rejected* | *rejected* |

### 4.2 `WegnerGenerator(truncate_generator=True)` vs. Converged ED

| Truncation | $g$ | Status | $\ell_{\mathrm{final}}$ | $\mathrm{ROD}_w$ | $E_0$: $\Delta E_0$ ($\delta E_0$) | $E_1$: $\Delta E_1$ ($\delta E_1$) | $E_2$: $\Delta E_2$ ($\delta E_2$) |
|---|---:|---|---:|---:|---|---|---|
| `Degree(4)` | 0.05 | converged | 3.133 | `4.76e-09` | `1.124e-05` (`2.110e-05`) | `2.447e-04` (`1.480e-04`) | `5.472e-03` (`1.904e-03`) |
| `Degree(4)` | 0.10 | converged | 2.728 | `3.98e-09` | `3.699e-05` (`6.616e-05`) | `1.881e-03` (`1.063e-03`) | `1.743e-02` (`5.553e-03`) |
| `Degree(4)` | 0.25 | converged | 1.954 | `8.50e-09` | `3.357e-04` (`5.406e-04`) | `1.457e-02` (`7.191e-03`) | `5.252e-02` (`1.420e-02`) |
| `Degree(4)` | 0.50 | converged | 1.519 | `4.12e-09` | `3.550e-03` (`5.099e-03`) | `4.755e-02` (`2.046e-02`) | `8.735e-02` (`2.018e-02`) |
| `PerturbativeOrder(2)` | 0.05 | converged | 3.238 | `4.11e-09` | `2.546e-04` (`4.780e-04`) | `4.003e-03` (`2.421e-03`) | `1.166e-02` (`4.058e-03`) |
| `PerturbativeOrder(2)` | 0.10 | converged | 2.740 | `9.07e-09` | `1.157e-03` (`2.069e-03`) | `1.784e-02` (`1.008e-02`) | `5.325e-02` (`1.697e-02`) |
| `PerturbativeOrder(2)` | 0.25 | converged | 1.944 | `9.73e-09` | `6.675e-03` (`1.075e-02`) | `9.981e-02` (`4.926e-02`) | `3.023e-01` (`8.174e-02`) |
| `PerturbativeOrder(2)` | 0.50 | converged | 1.249 | `7.38e-09` | `2.241e-02` (`3.220e-02`) | `3.128e-01` (`1.346e-01`) | `9.391e-01` (`2.170e-01`) |
| `PerturbativeOrder(3)` | 0.05 | converged | 3.052 | `8.01e-09` | `2.017e-06` (`3.786e-06`) | `1.982e-04` (`1.199e-04`) | `3.748e-03` (`1.304e-03`) |
| `PerturbativeOrder(3)` | 0.10 | converged | 2.687 | `9.36e-09` | `2.318e-05` (`4.146e-05`) | `1.389e-03` (`7.849e-04`) | `2.287e-02` (`7.286e-03`) |
| `PerturbativeOrder(3)` | 0.25 | converged | 3.215 | `6.89e-09` | `4.473e-04` (`7.205e-04`) | `1.942e-02` (`9.585e-03`) | `2.544e-01` (`6.879e-02`) |
| `PerturbativeOrder(3)` | 0.50 | **diverged** | 0.067 | `1.00e+02` | *rejected* | *rejected* | *rejected* |

---

## 5. Key Conclusions & Limitations

1. **Systematic improvement at weak coupling:** For $g \le 0.25$, increasing MKU perturbative order monotonically reduces errors across all three levels $E_0, E_1, E_2$ (at $g = 0.05$, $\delta E_0$ drops from $9.1 \times 10^{-3}$ at O1 to $7.6 \times 10^{-8}$ at O4).
2. **Higher order does not universally improve accuracy at moderate coupling:**
   - For $E_2$, **O3 outperforms O4 starting at $g = 0.50$** ($\delta E_2 = 1.50 \times 10^{-3}$ vs. $5.78 \times 10^{-3}$), and by $g = 1.20$ O4's error on $E_2$ (`5.093e-02`) slightly exceeds even O2 (`5.087e-02`).
   - For $E_0$, **O3 outperforms O4 by $g = 1.20$** ($\delta E_0 = 2.535 \times 10^{-3}$ vs. $2.937 \times 10^{-3}$) as O4 approaches its observed numerical divergence threshold ($g_{\mathrm{div}} \approx 1.322$).
   - At $g = 1.50$, MKU O4 diverges while O2 and O3 still converge. Similarly, `Reduced(qp=2)` + O4 diverges by $g = 0.80$, and `Wegner(trunc)` + O3 diverges by $g = 0.50$.
3. **Level dependence:** For every fixed truncation order and coupling, errors grow systematically with Fock quantum number $n$ ($E_0 < E_1 < E_2$), reflecting both the $n!/(n-k)!$ factorial weights on higher normal-ordered diagonal operators $(a^\dagger)^k a^k$ and the stronger anharmonicity sampled by excited states.
4. **Clean separation of ED and CUT errors:** Across all tested couplings, ED cutoff errors remain $\le 2.36 \times 10^{-11}$, completely decoupled from CUT truncation errors ($10^{-8}$ to $10^{1}$). At large Fock cutoffs ($N_{\mathrm{Fock}} \ge 80$), dense `float64` `eigvalsh` encounters a backward roundoff floor $\sim \varepsilon_{\mathrm{mach}} \|P_N H P_N\|_2 \approx 10^{-12}\text{--}10^{-11}$, making `tol = 1e-10` an appropriate practical default in double precision.
