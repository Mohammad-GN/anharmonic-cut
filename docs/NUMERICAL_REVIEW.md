# Numerical Architecture, Conventions, and Validation Review

This document records the mathematical conventions, numerical algorithms, validation results, and known limitations of `anharmonic_cut` through Milestone 4 (algebra, generators, truncations, ROD monitoring, and ODE integration).

---

## 1. ROD Conventions and Symmetry Consistency

In an infinite-dimensional bosonic Fock space, the matrix Frobenius norm $\sqrt{\sum_{n \neq m} |\langle n | H(\ell) | m \rangle|^2}$ diverges for any nonzero polynomial off-diagonal operator. Following the original C++ CUT implementation (`integration/include/ROD_calculator.h`), `RODCalculator` evaluates the Residual Off-Diagonality directly on the normal-ordered operator coefficients.

### 1.1 Exact Definitions
Let $\mathrm{Gen} = \{g \mid \text{basis}[g].\text{in\_generator}\}$ be the active off-diagonal basis indices targeted by the generator, and let $w_g = |G| / |\mathrm{Stab}_G(A_g)|$ be the exact symmetry orbit weight (`HermitianSymmetry`: $w_g = 2$ for off-diagonal pairs $m > n$, $w_g = 1$ for diagonal $m = n$; `IdentitySymmetry`: $w_g = 1$ for all monomials).

1. **Orbit-weighted ROD (`RODConvention.WEIGHTED`, default stopping criterion):**
   $$\mathrm{ROD}_{\text{weighted}}(\ell) = \sqrt{\sum_{g \in \mathrm{Gen}} w_g\, |h_g(\ell)|^2}.$$
   - Matches C++ `ROD_calculator.h` (`rodx[0]`) and `main_2DIHM_RHS.cpp`.
   - **Strictly basis-invariant:** yields the exact same numerical value under `HermitianSymmetry` and `IdentitySymmetry` (verified to $\le 10^{-12}$ across full integrated trajectories for MKU, Reduced, and Wegner, and $\le 2.22 \times 10^{-16}$ at $t = 0$).

2. **Representative ROD (`RODConvention.REPRESENTATIVE`):**
   $$\mathrm{ROD}_{\text{rep}}(\ell) = \sqrt{\sum_{g \in \mathrm{Gen}} |h_g(\ell)|^2}.$$
   - Matches the existing oscillator reference scripts `ROD.py` and `aqo4o.py` and Thesis Eq. (2.70).
   - Under `HermitianSymmetry`, every off-diagonal representative has $m > n$ and $w_g = 2$, yielding the exact identity:
     $$\mathrm{ROD}_{\text{weighted}}(\ell) = \sqrt{2}\,\mathrm{ROD}_{\text{rep}}(\ell).$$
   - Because `rod_tol` is applied directly to the selected convention, stopping at `rod_weighted < tol` corresponds to `rod_rep < tol / sqrt(2)` (integrating slightly further in $\ell$ than `rod_rep < tol`).

3. **Individual and Order-Resolved RODs:**
   - Individual weighted magnitudes $\sqrt{w_g}\,|h_g(\ell)|$ and representative magnitudes $|h_g(\ell)|$.
   - Order-resolved partial RODs for every minimal order $m$ present in $\mathrm{Gen}$:
     $$\mathrm{ROD}_{\text{weighted}}^{(m)}(\ell) = \sqrt{\sum_{\substack{g \in \mathrm{Gen} \\ O_{\min}(g) = m}} w_g\, |h_g(\ell)|^2}, \qquad \sum_m \bigl(\mathrm{ROD}_{\text{weighted}}^{(m)}(\ell)\bigr)^2 = \mathrm{ROD}_{\text{weighted}}(\ell)^2.$$
     This generalizes C++ `rodx[1..5]` without dropping even orders or orders $> 9$.

### 1.2 Generator-Specific ROD Semantics

| Generator | Active Set $\mathrm{Gen}$ | Off-Diagonal ROD vs. Generator Norm $\|\eta\|$ | Recommended Stopping Monitor |
| :--- | :--- | :--- | :--- |
| **`MKUGenerator`** | All $m \neq n$ | $\|\eta_g\| = \|h_g\| \implies \|\eta\|_{\text{weighted}} \equiv \mathrm{ROD}_{\text{weighted}}$ identically. | `RODConvention.WEIGHTED` (default) |
| **`ReducedGenerator(qp)`** | $m \neq n$ with $\min(m, n) \le \mathrm{qp}$ | $\|\eta_g\| = \|h_g\|$ on $\mathrm{Gen}$; inactive higher-sector off-diagonal terms ($\min(m, n) > \mathrm{qp}$) are excluded, matching C++ `New_generator.dat`. | `RODConvention.WEIGHTED` (default) |
| **`WegnerGenerator`** | All $m \neq n$ ($H_{nd}$) | **Strictly distinct quantities:** $\mathrm{ROD}_{\text{weighted}}$ measures $H_{nd}$ (linear in $h$, units of energy), whereas $\|\eta_W\|_{\text{weighted}} = \sqrt{\sum_p w_p^{\text{gen}} |\eta_p|^2}$ measures $\eta_W = [H_d, H_{nd}]$ (quadratic in $h$, units of energy$^2$, weighted by energy gaps $\Delta\epsilon$). At $g = 0.6$ (`Degree(4)`), $\mathrm{ROD}_{\text{weighted}}(0) = 1.5443$ while $\|\eta_W(0)\|_{\text{weighted}} = 17.4397$ (`truncate_generator=True`) or $17.7709$ (`False`). Both norms are basis-invariant to $\le 3.55 \times 10^{-15}$. | `RODConvention.WEIGHTED` (default): guarantees complete elimination of $H_{nd}$, whereas $\|\eta_W\| \to 0$ only guarantees $[H_d, H_{nd}] \to 0$ (which can stall in degenerate subspaces). `RODConvention.GENERATOR_NORM` is also selectable. |

---

## 2. Numerical Integrator Algorithms (`RK4Integrator` & `AdaptiveRKAIntegrator`)

Both integrators consume any `BaseFlowEquationSystem` (bilinear MKU/Reduced or cubic Wegner) polymorphically through `CompiledFlowRHS`, which builds vectorized NumPy evaluators directly from `system.polynomial_terms()`.

### 2.1 Classical Fixed-Step RK4 (`RK4Integrator`)
Implements standard 4-stage classical RK4 matching C++ `integration/include/rk4.h`, `aqo4o.py`, and `ROD.py`. Uses exact multiplication $\ell_n = \ell_0 + n\,\Delta\ell$ (matching `aqo4o.py` and avoiding the $\sim 4 \times 10^{-12}$ cumulative float-addition drift present in `ROD.py`'s `l = l + h_step`).

### 2.2 Adaptive Step-Doubling RKA (`AdaptiveRKAIntegrator`)
Implements the step-doubling RK4 algorithm of C++ `integration/include/rka.h`:
1. Computes two half-steps of size $\tau / 2$ (`x_small`) and one full step of size $\tau$ (`x_big`) without Richardson extrapolation (12 RHS evaluations per attempt).
2. Evaluates the $L_\infty$ scaled error ratio:
   $$\mathrm{scale}_i = \mathrm{rtol}\cdot\frac{|x_{\text{small}, i}| + |x_{\text{big}, i}|}{2}, \qquad \mathrm{error\_ratio} = \max_{0 \le i < N} \frac{|x_{\text{small}, i} - x_{\text{big}, i}|}{\mathrm{scale}_i + \mathrm{atol}}.$$
3. Rescales $\tau_{\text{new}} = \mathrm{clamp}\bigl(0.9\,\tau\,\mathrm{error\_ratio}^{-0.20},\; \tau / 4,\; 4\tau\bigr)$ (with $\mathrm{error\_ratio} = 0 \mapsto 4\tau$).
4. Accepts `y = x_small` iff `error_ratio < 1.0`; otherwise retries with $\tau_{\text{new}}$ up to `max_step_attempts`.

### 2.3 Intentional Differences from Original C++ `rka.h` / `main_2DIHM_RHS.cpp`

| Behavior | Original C++ Code | `anharmonic_cut` Implementation | Rationale & Reproducibility |
| :--- | :--- | :--- | :--- |
| Absolute error floor `eps` | Hardcoded `1e-9` (dominating `RKa_error = 1e-14`) | Configurable `FlowConfig.atol` (default `1e-10`) | Allows both tighter control (`atol = rtol = 1e-12`) and verbatim C++ settings (`rtol = 1e-14, atol = 1e-9`). |
| Exhausting `maxTry` / step underflow | Prints to `stdout` and returns silently with `t` incremented and `x` unchanged | Returns `FlowStatus.STEP_FAILED`, keeping `y` and `ell` at last accepted state | Prevents silent corruption of trajectories. |
| Overflow during trial step | Unchecked inside `rka.h` | Detects non-finite `x_small`/`x_big`, shrinks $\tau$ by `max_step_scale`, and retries cleanly | Prevents spurious `NaN` propagation on stiff steps. |
| Final step at `l_max` | Does not clamp final step | Configurable `clamp_final_step` (default `True`) | Lands cleanly at `l_max`; set `False` to mirror C++. |
| Convergence guard `min_ell` & `div_limit` | Hardcoded `ell > 20` and `rod > 5` | Configurable `min_ell` (default `0.0`) and `div_limit` (default `1e2`) | Oscillator flows at $g \in [0, 4]$ start with $\mathrm{ROD}_{\text{weighted}}(0)$ up to $10.3 > 5$ and converge by $\ell \approx 2.4$–$8$; C++ defaults remain selectable via `FlowConfig`. |

---

## 3. Numerical Validation Summary

1. **Coefficient trajectories vs. `aqo4o.py` (`RK4`, $\Delta\ell = 10^{-3}$, `tol = 1e-8`, `div_limit = 1e2`, `rod_rep`):**
   - Orders 2, 3, and 4 across $g \in \{0.5, 1.0, 1.2, 3.0, 3.5\}$: $|\Delta \ell_{\text{stop}}| = 0$, $\max_k |h_k - h_k^{\text{ref}}| \le 2.66 \times 10^{-15}$, $|\Delta \mathrm{ROD}_{\text{rep}}| \le 9.96 \times 10^{-22}$.
   - Divergence at Order 4, $g = 1.5$: matches `aqo4o.py` identically (`status = DIVERGED`, $\ell_{\text{stop}} = 0.4930$, $|\Delta \ell| = 0$).
2. **Full ROD trajectories vs. `ROD.py` (`RK4`, exact `h_step = 1e-4`, `rod_rep`, 33,643–43,180 steps):**
   - O1 (`Degree(4)`, $g=2$), O2 ($g=2$), O3 ($g=2$), O4 ($g=1$): $\max |\Delta \mathrm{ROD}_{\text{rep}}| \le 6.66 \times 10^{-16}$, $\max |\mathrm{ROD}_{\text{weighted}} - \sqrt{2}\,\mathrm{ROD}_{\text{rep}}| \le 8.88 \times 10^{-16}$.
   - $\ell$-grid difference $\le 4.02 \times 10^{-12}$, solely attributable to iterative float addition in `ROD.py`.
3. **Thesis Table 2.1 ($g = 3.9, \ell = 100$, `Degree(4)`):**
   - `AdaptiveRKAIntegrator` (1,351 accepted steps, `rtol = atol = 1e-12`) reproduces all six tabulated coefficients to all reported significant digits ($h_0 = 0.904596$, $h_1 = 2.805592$, $h_2 = -0.924165$, $h_3 = -1.852 \times 10^{-13}$, $h_4 = 4.917 \times 10^{-6}$, $h_5 = 2.772 \times 10^{-9}$).
4. **RK4 vs. Adaptive RKA:**
   - MKU Order 1 (`Degree(4)`, $g=1.0$) and Cubic Wegner (`Degree(4)`, $g=0.5$) both exhibit $O(\Delta\ell^4)$ convergence of fixed-step RK4 toward `AdaptiveRKAIntegrator` (reaching $3.38 \times 10^{-11}$ for MKU and $1.07 \times 10^{-10}$ for Wegner), while RKA requires 15–50x fewer steps on stiff cubic Wegner flows.
   - Running `AdaptiveRKAIntegrator` on MKU Order 4 ($g = 1.0$) with C++ `rka.h` parameters (`rtol = 1e-14, atol = 1e-9`) agrees with `rtol = atol = 1e-12` to `2.50e-09` (confirming the expected $O(\text{atol})$ accuracy floor).

---

## 4. DeepCUT $O_{\max}$ Convergence Analysis (`DeepCUTOmaxPruner(4, target_qp=1)`)

### 4.1 Removed Operators and Terms
Applying the exact fixed-point $O_{\max}$ algorithm (Thesis Eqs. 2.54–2.59) to the 15-operator / 111-term 4th-order MKU system with target $Q = \{A_0, A_1\}$ (`target_qp = 1`) yields:
$$O_{\max} = (4, 4, 2, 3, 3, 3, 2, 2, 3, 2, 2, 1, 0, 0, 0), \qquad O_{\min} = (0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4).$$
- **Rule 1 drops 6 operators** ($A_9, A_{10}, A_{11}, A_{12}, A_{13}, A_{14}$, removing 41 combined ODE terms).
- **Rule 2 drops 32 additional terms** from the 9 retained equations:
  - `dh_2/dl` ($O_{\max}[2] = 2$): retains only 3/9 terms ($\mathcal{O}_2$ only), removing all 6 $\mathcal{O}_3/\mathcal{O}_4$ terms.
  - `dh_6/dl` ($O_{\max}[6] = 2$): retains only 2/10 terms ($\mathcal{O}_2$ only), removing all 8 $\mathcal{O}_3/\mathcal{O}_4$ terms.
  - `dh_7/dl` ($O_{\max}[7] = 2$): retains only 3/16 terms, removing 13 $\mathcal{O}_3/\mathcal{O}_4$ terms.
  - `dh_4/dl` (10/12), `dh_5/dl` (3/4), `dh_8/dl` (4/6): drop their $\mathcal{O}_4$ terms.
  - `dh_0/dl` (2/2) and `dh_1/dl` (6/6, $O_{\max} = 4$): retain **all** terms through $\mathcal{O}_4$, including $-480 h_5 h_8 - 240 h_8^2$ in `dh_1/dl`.

### 4.2 Why Convergence Is Lost Earlier at Larger $g$
Observed numerical divergence thresholds $g_{\mathrm{div}}$ under the stated integration and detection settings (`AdaptiveRKAIntegrator`, `l_max = 80.0`, `step_size = 5e-3`, `rod_tol = 1e-8`, `div_limit = 1e3`, `rtol = atol = 1e-10`, `RODConvention.WEIGHTED`) — note that these are numerical flow-divergence thresholds for the truncated ODEs under these settings rather than universal or physical critical couplings:
- `Full O4` (15 ops, 111 terms): $g_{\mathrm{div}} \approx 1.3221$
- `Omax(4, target_qp=0)` (8 ops, 27 terms): $g_{\mathrm{div}} \approx 0.8385$
- `Omax(4, target_qp=2)` (10 ops, 53 terms): $g_{\mathrm{div}} \approx 0.3882$
- `Omax(4, target_qp=1)` (9 ops, 38 terms): $g_{\mathrm{div}} \approx 0.3427$

**Dynamical mechanism (verified by trajectory trace at $g = 0.45$):**
1. In `Omax(4, qp=1)`, stripping the $\mathcal{O}_3/\mathcal{O}_4$ terms from `dh_2/dl` and `dh_6/dl` leaves both strictly negative ($\dot{h}_2 = -24 h_3 h_4 - 36 h_4^2 - 144 h_5^2 \le 0$, $\dot{h}_6 = -16 h_4^2 - 32 h_5^2 \le 0$), driving $h_2$ negative ($+0.675 \to -0.099$ by $\ell = 0.22$) and $h_6$ strongly negative ($0 \to -0.158$). In Full O4 at $g = 0.45$, the $\mathcal{O}_3$ terms keep $h_2 > 0$ ($+0.170$) and $h_6 \approx -0.018$.
2. Negative $h_2$ and $h_6$ reverse the effective damping of $h_5$ ($\dot{h}_5 = -(4 h_1 + 12 h_2 + 24 h_6) h_5$) and create a positive source $-8 h_2 h_5 - 36 h_5 h_6 > 0$ in $\dot{h}_8$, driving both $h_5 > 0$ and $h_8 > 0$.
3. Because `dh_1/dl` retains its full $\mathcal{O}_4$ sink $-480 h_5 h_8 - 240 h_8^2$, $h_1$ is driven negative ($\ell \approx 0.61$), flipping every off-diagonal damping rate ($-2 h_1, -4 h_1$) into exponential growth and producing a finite-time blow-up at $\ell \approx 0.714$.
4. In `Omax(4, qp=0)`, $O_{\max}[8] = 1 < O_{\min}[8] = 2$ drops $A_8$ entirely, removing the $-480 h_5 h_8 - 240 h_8^2$ sink from `dh_1/dl` and extending the observed divergence threshold to $g_{\mathrm{div}} \approx 0.8385$.

### 4.3 Consistency with the Intended $O_{\max}$ Approximation
This behavior is **completely consistent with the mathematical definition of deepCUT $O_{\max}$ pruning** (Thesis §2.4.1–2.4.2):
- Perturbative exactness through $O(g^4)$ holds identically: both exact formal Taylor derivatives $\frac{d^r h_0}{d\ell^r}|_0, \frac{d^r h_1}{d\ell^r}|_0$ ($r = 0\dots 4$) and numerical weak-coupling differences $|h_{0,1}^{\text{pruned}}(\infty) - h_{0,1}^{\text{full}}(\infty)|$ (log-log slope $4.68 / 4.62$ at $g \in [0.005, 0.01]$, approaching $O(g^5)$ as $g \to 0$) confirm exact agreement through fourth order.
- Direct non-perturbative ODE evaluation of an $O_{\max}$-pruned system resums higher-order $O(g^{\ge 5})$ terms asymmetrically across operators with different $O_{\max}[k]$; for the strongly anharmonic bosonic $x^4$ perturbation, this asymmetric truncation naturally reduces the finite-$g$ ODE convergence radius without invalidating the $O_{\max}$ rule.

---

## 5. Known Limitations (Current Scope through Milestone 4)

1. **Finite-coupling ODE divergence in truncated bosonic CUT:** Truncated perturbative MKU flows diverge beyond truncation-dependent numerical divergence thresholds ($g_{\mathrm{div}} \approx 1.322$ at Order 4; $g_{\mathrm{div}} \approx 0.343$ for `Omax(4, qp=1)` under the stated RKA/detection settings), reflecting the asymptotic nature of the quartic bosonic perturbation rather than integrator error.
2. **Stiffness of cubic Wegner flows:** Wegner's generator scales with $(\Delta\epsilon)^2$ (quadratic in $h$), producing much stiffer initial decay than MKU (e.g., $-16 h_1^2 h_5$ vs. $-4 h_1 h_5$). Fixed-step RK4 therefore requires small $\Delta\ell$ ($\lesssim 10^{-4}$), making `AdaptiveRKAIntegrator` strongly preferable for Wegner flows.
3. **Performance of pure-Python exact symbolic phase:** Exact rational (`Fraction`) expansion is instantaneous for single-mode oscillator orders $\le 4$–$6$ (milliseconds to ~1 second), while numerical integration uses vectorized NumPy (`CompiledFlowRHS`). Very high symbolic orders (e.g., Wegner Order $\ge 5$ or Degree $\ge 12$) would grow cubically in triple count.
4. **Effective Hamiltonian & spectrum extraction (Milestone 5):** Not yet implemented; will be added next without altering the validated Milestone 1–4 modules.
