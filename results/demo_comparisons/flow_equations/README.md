# Flow Equations and Unified Raw Commutator Constants (`flow_equations/`)

This directory contains the self-contained human-readable flow equation TXT files and the single consolidated exact raw commutator table `raw_constants.csv`.

## Reading `raw_constants.csv`

`raw_constants.csv` begins with `#`-prefixed explanatory comment lines followed immediately by the CSV header:

```python
import csv

with open("raw_constants.csv", encoding="utf-8") as fh:
    rows = list(csv.DictReader(line for line in fh if not line.lstrip().startswith("#") and line.strip()))
```

## Exact Reconstruction Rule

- **Bilinear systems (`equation_degree = 2`, MKU and Reduced):**
  - Diagonal pair ($i = j$): $C_{k;\,i,i} = D_{k,i,i}$.
  - Off-diagonal pair ($i < j$): $C_{k;\,i,j} = D_{k,i,j} + D_{k,j,i}$ (omitting exact zero sums).
  - Ordered pairs $(i, j)$ and $(j, i)$ are preserved separately because $[\eta(A_i), A_j] \neq [\eta(A_j), A_i]$ in general.
- **Cubic systems (`equation_degree = 3`, Wegner):**
  - For cubic Wegner systems (`equation_degree = 3`), ordered triples `(i=a in H_d, j=b in H_nd, c=c in H)` from `[[A_a, A_b], A_c]` are combined by summing `C_{kabc}` over all ordered triples sharing the same sorted multiset `(g0, g1, g2) = tuple(sorted((a, b, c)))`.

## Column-by-Column Data Dictionary (`raw_constants.csv`)

| Column | Role | Interpretation |
|---|---|---|
| `contribution_id` | Provenance ID | Sequential positive integer across all rows. |
| `run_id` | Run identifier | Matches the corresponding equation TXT file and `manifest.json` entry. |
| `generator` | Generator name | Exact generator identifier (`MKU`, `Reduced(qp=...)`, `Wegner(...)`). |
| `truncation` | Truncation name | Exact truncation identifier (including DeepCUT Omax when pruned). |
| `variant` | Variant label | `full` for unpruned runs or `omax_qpN` for Omax-pruned runs. |
| `order` | Truncation order | Overall perturbative truncation order of the run (blank for non-perturbative schemes). |
| `equation_degree` | Polynomial degree | `2` for bilinear MKU/Reduced; `3` for cubic Wegner. |
| `pair_order` | Perturbative pair order | $O_{\min}(i) + O_{\min}(j)$ for perturbative bilinear rows (blank otherwise). |
| `triple_order` | Perturbative triple order | $O_{\min}(a) + O_{\min}(b) + O_{\min}(c)$ for perturbative cubic rows (blank otherwise). |
| `k` | Output operator index | Equation index `dh_k/dl` in the run's operator basis. |
| `i` | First input index | Generator slot $A_i$ (bilinear) or diagonal $A_a \in H_d$ (Wegner). |
| `j` | Second input index | Hamiltonian slot $A_j$ (bilinear) or off-diagonal $A_b \in H_{nd}$ (Wegner). |
| `c` | Third input index | Hamiltonian slot $A_c \in H$ for Wegner (blank for bilinear). |
| `operator_k`, `operator_i`, `operator_j`, `operator_c` | Canonical operator labels | Human-readable normal-ordered representations (`operator_c` blank for bilinear). |
| `coeff_num`, `coeff_den`, `coeff_exact` | Exact rational coefficient | Authoritative reduced fraction `coeff_num / coeff_den`. |
| `coeff_float` | Floating-point value | IEEE 754 `float64` convenience value. |
