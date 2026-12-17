"""Top-level Numba nopython kernels (imported lazily ONLY by numba_kernels.py).

Keeping ``@numba.njit(cache=True, fastmath=False)`` functions at module top level allows
Numba's on-disk compilation cache to work cleanly across Python processes while still
keeping ``numba`` completely optional and lazily imported.
"""

from __future__ import annotations

import numba  # type: ignore[import-not-found]
import numpy as np


@numba.njit(cache=True, fastmath=False)
def _rhs_bilinear(
    y: np.ndarray,
    k_idx: np.ndarray,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    coeffs: np.ndarray,
    out: np.ndarray,
) -> None:
    out[:] = 0.0
    for m in range(k_idx.shape[0]):
        out[k_idx[m]] += coeffs[m] * y[i_idx[m]] * y[j_idx[m]]


@numba.njit(cache=True, fastmath=False)
def _rhs_cubic(
    y: np.ndarray,
    k_idx: np.ndarray,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    l_idx: np.ndarray,
    coeffs: np.ndarray,
    out: np.ndarray,
) -> None:
    out[:] = 0.0
    for m in range(k_idx.shape[0]):
        out[k_idx[m]] += coeffs[m] * y[i_idx[m]] * y[j_idx[m]] * y[l_idx[m]]


@numba.njit(cache=True, fastmath=False)
def _rk4_step_bilinear(
    y: np.ndarray,
    dt: float,
    k_idx: np.ndarray,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    coeffs: np.ndarray,
    k1: np.ndarray,
    k2: np.ndarray,
    k3: np.ndarray,
    k4: np.ndarray,
    tmp: np.ndarray,
    out: np.ndarray,
) -> None:
    n = y.shape[0]
    half_dt = 0.5 * dt
    _rhs_bilinear(y, k_idx, i_idx, j_idx, coeffs, k1)
    for p in range(n):
        tmp[p] = y[p] + half_dt * k1[p]
    _rhs_bilinear(tmp, k_idx, i_idx, j_idx, coeffs, k2)
    for p in range(n):
        tmp[p] = y[p] + half_dt * k2[p]
    _rhs_bilinear(tmp, k_idx, i_idx, j_idx, coeffs, k3)
    for p in range(n):
        tmp[p] = y[p] + dt * k3[p]
    _rhs_bilinear(tmp, k_idx, i_idx, j_idx, coeffs, k4)
    c = dt / 6.0
    for p in range(n):
        out[p] = y[p] + c * (k1[p] + 2.0 * (k2[p] + k3[p]) + k4[p])


@numba.njit(cache=True, fastmath=False)
def _rk4_step_cubic(
    y: np.ndarray,
    dt: float,
    k_idx: np.ndarray,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    l_idx: np.ndarray,
    coeffs: np.ndarray,
    k1: np.ndarray,
    k2: np.ndarray,
    k3: np.ndarray,
    k4: np.ndarray,
    tmp: np.ndarray,
    out: np.ndarray,
) -> None:
    n = y.shape[0]
    half_dt = 0.5 * dt
    _rhs_cubic(y, k_idx, i_idx, j_idx, l_idx, coeffs, k1)
    for p in range(n):
        tmp[p] = y[p] + half_dt * k1[p]
    _rhs_cubic(tmp, k_idx, i_idx, j_idx, l_idx, coeffs, k2)
    for p in range(n):
        tmp[p] = y[p] + half_dt * k2[p]
    _rhs_cubic(tmp, k_idx, i_idx, j_idx, l_idx, coeffs, k3)
    for p in range(n):
        tmp[p] = y[p] + dt * k3[p]
    _rhs_cubic(tmp, k_idx, i_idx, j_idx, l_idx, coeffs, k4)
    c = dt / 6.0
    for p in range(n):
        out[p] = y[p] + c * (k1[p] + 2.0 * (k2[p] + k3[p]) + k4[p])


@numba.njit(cache=True, fastmath=False)
def _compute_rod_totals(
    y: np.ndarray,
    gen_idx: np.ndarray,
    gen_w: np.ndarray,
    is_wegner: bool,
    eta_w: np.ndarray,
    w_p: np.ndarray,
    w_a: np.ndarray,
    w_b: np.ndarray,
    w_c: np.ndarray,
    eta_buf: np.ndarray,
) -> tuple[float, float, float]:
    sw = 0.0
    sr = 0.0
    for m in range(gen_idx.shape[0]):
        v = y[gen_idx[m]]
        vv = v * v
        sw += gen_w[m] * vv
        sr += vv
    rod_w = np.sqrt(sw)
    rod_r = np.sqrt(sr)
    if is_wegner:
        if eta_w.shape[0] == 0:
            gen_norm = 0.0
        else:
            eta_buf[:] = 0.0
            for m in range(w_p.shape[0]):
                eta_buf[w_p[m]] += w_c[m] * y[w_a[m]] * y[w_b[m]]
            se = 0.0
            for p in range(eta_w.shape[0]):
                ev = eta_buf[p]
                se += eta_w[p] * ev * ev
            gen_norm = np.sqrt(se)
    else:
        gen_norm = rod_w
    return rod_w, rod_r, gen_norm


@numba.njit(cache=True, fastmath=False)
def _select_monitor(conv_code: int, rod_w: float, rod_r: float, gen_norm: float) -> float:
    if conv_code == 0:
        return rod_w
    if conv_code == 1:
        return rod_r
    return gen_norm


@numba.njit(cache=True, fastmath=False)
def _all_finite(arr: np.ndarray) -> bool:
    for p in range(arr.shape[0]):
        if not np.isfinite(arr[p]):
            return False
    return True


@numba.njit(cache=True, fastmath=False)
def _grow_1d(arr: np.ndarray) -> np.ndarray:
    new_arr = np.empty(arr.shape[0] * 2, dtype=np.float64)
    new_arr[: arr.shape[0]] = arr
    return new_arr


@numba.njit(cache=True, fastmath=False)
def _grow_2d(arr: np.ndarray) -> np.ndarray:
    new_arr = np.empty((arr.shape[0] * 2, arr.shape[1]), dtype=np.float64)
    new_arr[: arr.shape[0], :] = arr
    return new_arr


@numba.njit(cache=True, fastmath=False)
def rka_kernel(
    y0: np.ndarray,
    degree: int,
    k_idx: np.ndarray,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    l_idx: np.ndarray,
    coeffs: np.ndarray,
    gen_idx: np.ndarray,
    gen_w: np.ndarray,
    is_wegner: bool,
    eta_w: np.ndarray,
    w_p: np.ndarray,
    w_a: np.ndarray,
    w_b: np.ndarray,
    w_c: np.ndarray,
    conv_code: int,
    l_start: float,
    l_max: float,
    step_size: float,
    has_max_step: bool,
    max_step: float,
    min_step: float,
    clamp_final: bool,
    rod_tol: float,
    min_ell: float,
    div_limit: float,
    rtol: float,
    atol: float,
    safe1: float,
    safe2: float,
    max_attempts: int,
    record_history: bool,
    record_stride: int,
    record_y_hist: bool,
) -> tuple[
    np.ndarray,
    float,
    int,
    int,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    n = y0.shape[0]
    y = y0.copy()
    k1 = np.empty(n, dtype=np.float64)
    k2 = np.empty(n, dtype=np.float64)
    k3 = np.empty(n, dtype=np.float64)
    k4 = np.empty(n, dtype=np.float64)
    tmp = np.empty(n, dtype=np.float64)
    y_mid = np.empty(n, dtype=np.float64)
    x_small = np.empty(n, dtype=np.float64)
    x_big = np.empty(n, dtype=np.float64)
    eta_buf = np.empty(eta_w.shape[0], dtype=np.float64)

    cap = 512 if record_history else 2
    h_ell = np.empty(cap, dtype=np.float64)
    h_rw = np.empty(cap, dtype=np.float64)
    h_rr = np.empty(cap, dtype=np.float64)
    h_gw = np.empty(cap, dtype=np.float64)
    h_y = np.empty((cap if record_y_hist else 1, n), dtype=np.float64)
    h_len = 0
    last_rec_step = -1

    ell = l_start
    tau = step_size
    if has_max_step and tau > max_step:
        tau = max_step

    accepted_steps = 0
    rejected_steps = 0
    status = 2  # MAX_ELL_REACHED
    ell_limit = l_max - 1e-15 * max(1.0, abs(l_max))
    half_rtol = 0.5 * rtol

    rod_w, rod_r, gen_w_val = _compute_rod_totals(
        y, gen_idx, gen_w, is_wegner, eta_w, w_p, w_a, w_b, w_c, eta_buf
    )
    if record_history:
        h_ell[0] = ell
        h_rw[0] = rod_w
        h_rr[0] = rod_r
        h_gw[0] = gen_w_val
        if record_y_hist:
            h_y[0, :] = y
        h_len = 1
        last_rec_step = 0

    mon_rod = _select_monitor(conv_code, rod_w, rod_r, gen_w_val)
    if (not _all_finite(y)) or (not np.isfinite(mon_rod)) or mon_rod > div_limit:
        status = 1
        if last_rec_step != accepted_steps:
            h_ell[h_len] = ell
            h_rw[h_len] = rod_w
            h_rr[h_len] = rod_r
            h_gw[h_len] = gen_w_val
            if record_y_hist:
                h_y[h_len, :] = y
            h_len += 1
        return (
            y, ell, accepted_steps, rejected_steps, status,
            h_ell[:h_len], h_rw[:h_len], h_rr[:h_len], h_gw[:h_len],
            h_y[: (h_len if record_y_hist else 0), :],
        )

    if ell >= min_ell and mon_rod < rod_tol:
        status = 0
        if last_rec_step != accepted_steps:
            h_ell[h_len] = ell
            h_rw[h_len] = rod_w
            h_rr[h_len] = rod_r
            h_gw[h_len] = gen_w_val
            if record_y_hist:
                h_y[h_len, :] = y
            h_len += 1
        return (
            y, ell, accepted_steps, rejected_steps, status,
            h_ell[:h_len], h_rw[:h_len], h_rr[:h_len], h_gw[:h_len],
            h_y[: (h_len if record_y_hist else 0), :],
        )

    while ell < ell_limit:
        if clamp_final and ell + tau > l_max:
            tau_try = l_max - ell
            clamped = True
        else:
            tau_try = tau
            clamped = False

        step_accepted = False
        step_failed = False

        for _ in range(max_attempts):
            half_tau = 0.5 * tau_try
            if degree == 2:
                _rk4_step_bilinear(
                    y, half_tau, k_idx, i_idx, j_idx, coeffs, k1, k2, k3, k4, tmp, y_mid
                )
                _rk4_step_bilinear(
                    y_mid, half_tau, k_idx, i_idx, j_idx, coeffs, k1, k2, k3, k4, tmp, x_small
                )
                _rk4_step_bilinear(
                    y, tau_try, k_idx, i_idx, j_idx, coeffs, k1, k2, k3, k4, tmp, x_big
                )
            else:
                _rk4_step_cubic(
                    y, half_tau, k_idx, i_idx, j_idx, l_idx, coeffs, k1, k2, k3, k4, tmp, y_mid
                )
                _rk4_step_cubic(
                    y_mid, half_tau, k_idx, i_idx, j_idx, l_idx, coeffs, k1, k2, k3, k4, tmp, x_small
                )
                _rk4_step_cubic(
                    y, tau_try, k_idx, i_idx, j_idx, l_idx, coeffs, k1, k2, k3, k4, tmp, x_big
                )

            all_fin = True
            err_ratio = 0.0
            for p in range(n):
                xs = x_small[p]
                xb = x_big[p]
                if (not np.isfinite(xs)) or (not np.isfinite(xb)):
                    all_fin = False
                    break
                sc = half_rtol * (abs(xs) + abs(xb)) + atol
                er = abs(xs - xb) / sc
                if er > err_ratio:
                    err_ratio = er

            if (not all_fin) or (not np.isfinite(err_ratio)):
                rejected_steps += 1
                tau_try = tau_try / safe2
                tau = tau_try
                clamped = False
                if tau_try < min_step:
                    step_failed = True
                    break
                continue

            if err_ratio == 0.0:
                tau_new = tau_try * safe2
            else:
                tau_new = safe1 * tau_try * (err_ratio ** (-0.20))
                lo = tau_try / safe2
                hi = tau_try * safe2
                if tau_new < lo:
                    tau_new = lo
                elif tau_new > hi:
                    tau_new = hi
            if has_max_step and tau_new > max_step:
                tau_new = max_step

            if err_ratio < 1.0:
                for p in range(n):
                    y[p] = x_small[p]
                ell = l_max if clamped else (ell + tau_try)
                if not clamped:
                    tau = tau_new
                accepted_steps += 1
                step_accepted = True
                break

            rejected_steps += 1
            tau_try = tau_new
            tau = tau_new
            clamped = False
            if tau_try < min_step:
                step_failed = True
                break

        if step_failed or (not step_accepted):
            status = 3
            break

        rod_w, rod_r, gen_w_val = _compute_rod_totals(
            y, gen_idx, gen_w, is_wegner, eta_w, w_p, w_a, w_b, w_c, eta_buf
        )
        mon_rod = _select_monitor(conv_code, rod_w, rod_r, gen_w_val)
        if (not _all_finite(y)) or (not np.isfinite(mon_rod)) or mon_rod > div_limit:
            status = 1
            break

        if record_history and (accepted_steps % record_stride == 0):
            if h_len >= h_ell.shape[0]:
                h_ell = _grow_1d(h_ell)
                h_rw = _grow_1d(h_rw)
                h_rr = _grow_1d(h_rr)
                h_gw = _grow_1d(h_gw)
                if record_y_hist:
                    h_y = _grow_2d(h_y)
            h_ell[h_len] = ell
            h_rw[h_len] = rod_w
            h_rr[h_len] = rod_r
            h_gw[h_len] = gen_w_val
            if record_y_hist:
                h_y[h_len, :] = y
            h_len += 1
            last_rec_step = accepted_steps

        if ell >= min_ell and mon_rod < rod_tol:
            status = 0
            break

    if last_rec_step != accepted_steps:
        rod_w, rod_r, gen_w_val = _compute_rod_totals(
            y, gen_idx, gen_w, is_wegner, eta_w, w_p, w_a, w_b, w_c, eta_buf
        )
        if h_len >= h_ell.shape[0]:
            h_ell = _grow_1d(h_ell)
            h_rw = _grow_1d(h_rw)
            h_rr = _grow_1d(h_rr)
            h_gw = _grow_1d(h_gw)
            if record_y_hist:
                h_y = _grow_2d(h_y)
        h_ell[h_len] = ell
        h_rw[h_len] = rod_w
        h_rr[h_len] = rod_r
        h_gw[h_len] = gen_w_val
        if record_y_hist:
            h_y[h_len, :] = y
        h_len += 1

    return (
        y, ell, accepted_steps, rejected_steps, status,
        h_ell[:h_len], h_rw[:h_len], h_rr[:h_len], h_gw[:h_len],
        h_y[: (h_len if record_y_hist else 0), :],
    )


@numba.njit(cache=True, fastmath=False)
def rk4_kernel(
    y0: np.ndarray,
    degree: int,
    k_idx: np.ndarray,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    l_idx: np.ndarray,
    coeffs: np.ndarray,
    gen_idx: np.ndarray,
    gen_w: np.ndarray,
    is_wegner: bool,
    eta_w: np.ndarray,
    w_p: np.ndarray,
    w_a: np.ndarray,
    w_b: np.ndarray,
    w_c: np.ndarray,
    conv_code: int,
    l_start: float,
    l_max: float,
    step_size: float,
    n_full_steps: int,
    remainder: float,
    do_remainder: bool,
    rod_tol: float,
    min_ell: float,
    div_limit: float,
    record_history: bool,
    record_stride: int,
    record_y_hist: bool,
) -> tuple[
    np.ndarray,
    float,
    int,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    n = y0.shape[0]
    y = y0.copy()
    y_next = np.empty(n, dtype=np.float64)
    k1 = np.empty(n, dtype=np.float64)
    k2 = np.empty(n, dtype=np.float64)
    k3 = np.empty(n, dtype=np.float64)
    k4 = np.empty(n, dtype=np.float64)
    tmp = np.empty(n, dtype=np.float64)
    eta_buf = np.empty(eta_w.shape[0], dtype=np.float64)

    cap = 512 if record_history else 2
    h_ell = np.empty(cap, dtype=np.float64)
    h_rw = np.empty(cap, dtype=np.float64)
    h_rr = np.empty(cap, dtype=np.float64)
    h_gw = np.empty(cap, dtype=np.float64)
    h_y = np.empty((cap if record_y_hist else 1, n), dtype=np.float64)
    h_len = 0
    last_rec_step = -1

    ell = l_start
    accepted_steps = 0
    status = 2

    rod_w, rod_r, gen_w_val = _compute_rod_totals(
        y, gen_idx, gen_w, is_wegner, eta_w, w_p, w_a, w_b, w_c, eta_buf
    )
    if record_history:
        h_ell[0] = ell
        h_rw[0] = rod_w
        h_rr[0] = rod_r
        h_gw[0] = gen_w_val
        if record_y_hist:
            h_y[0, :] = y
        h_len = 1
        last_rec_step = 0

    mon_rod = _select_monitor(conv_code, rod_w, rod_r, gen_w_val)
    if (not _all_finite(y)) or (not np.isfinite(mon_rod)) or mon_rod > div_limit:
        status = 1
        if last_rec_step != accepted_steps:
            h_ell[h_len] = ell
            h_rw[h_len] = rod_w
            h_rr[h_len] = rod_r
            h_gw[h_len] = gen_w_val
            if record_y_hist:
                h_y[h_len, :] = y
            h_len += 1
        return (
            y, ell, accepted_steps, status,
            h_ell[:h_len], h_rw[:h_len], h_rr[:h_len], h_gw[:h_len],
            h_y[: (h_len if record_y_hist else 0), :],
        )

    if ell >= min_ell and mon_rod < rod_tol:
        status = 0
        if last_rec_step != accepted_steps:
            h_ell[h_len] = ell
            h_rw[h_len] = rod_w
            h_rr[h_len] = rod_r
            h_gw[h_len] = gen_w_val
            if record_y_hist:
                h_y[h_len, :] = y
            h_len += 1
        return (
            y, ell, accepted_steps, status,
            h_ell[:h_len], h_rw[:h_len], h_rr[:h_len], h_gw[:h_len],
            h_y[: (h_len if record_y_hist else 0), :],
        )

    stopped_early = False
    for step_idx in range(1, n_full_steps + 1):
        if degree == 2:
            _rk4_step_bilinear(
                y, step_size, k_idx, i_idx, j_idx, coeffs, k1, k2, k3, k4, tmp, y_next
            )
        else:
            _rk4_step_cubic(
                y, step_size, k_idx, i_idx, j_idx, l_idx, coeffs, k1, k2, k3, k4, tmp, y_next
            )
        for p in range(n):
            y[p] = y_next[p]
        ell = l_start + step_idx * step_size
        accepted_steps += 1

        rod_w, rod_r, gen_w_val = _compute_rod_totals(
            y, gen_idx, gen_w, is_wegner, eta_w, w_p, w_a, w_b, w_c, eta_buf
        )
        mon_rod = _select_monitor(conv_code, rod_w, rod_r, gen_w_val)
        if (not _all_finite(y)) or (not np.isfinite(mon_rod)) or mon_rod > div_limit:
            status = 1
            stopped_early = True
            break

        if record_history and (accepted_steps % record_stride == 0):
            if h_len >= h_ell.shape[0]:
                h_ell = _grow_1d(h_ell)
                h_rw = _grow_1d(h_rw)
                h_rr = _grow_1d(h_rr)
                h_gw = _grow_1d(h_gw)
                if record_y_hist:
                    h_y = _grow_2d(h_y)
            h_ell[h_len] = ell
            h_rw[h_len] = rod_w
            h_rr[h_len] = rod_r
            h_gw[h_len] = gen_w_val
            if record_y_hist:
                h_y[h_len, :] = y
            h_len += 1
            last_rec_step = accepted_steps

        if ell >= min_ell and mon_rod < rod_tol:
            status = 0
            stopped_early = True
            break

    if (not stopped_early) and do_remainder:
        if degree == 2:
            _rk4_step_bilinear(
                y, remainder, k_idx, i_idx, j_idx, coeffs, k1, k2, k3, k4, tmp, y_next
            )
        else:
            _rk4_step_cubic(
                y, remainder, k_idx, i_idx, j_idx, l_idx, coeffs, k1, k2, k3, k4, tmp, y_next
            )
        for p in range(n):
            y[p] = y_next[p]
        ell = l_max
        accepted_steps += 1
        rod_w, rod_r, gen_w_val = _compute_rod_totals(
            y, gen_idx, gen_w, is_wegner, eta_w, w_p, w_a, w_b, w_c, eta_buf
        )
        mon_rod = _select_monitor(conv_code, rod_w, rod_r, gen_w_val)
        if (not _all_finite(y)) or (not np.isfinite(mon_rod)) or mon_rod > div_limit:
            status = 1
        elif ell >= min_ell and mon_rod < rod_tol:
            status = 0

    if last_rec_step != accepted_steps:
        rod_w, rod_r, gen_w_val = _compute_rod_totals(
            y, gen_idx, gen_w, is_wegner, eta_w, w_p, w_a, w_b, w_c, eta_buf
        )
        if h_len >= h_ell.shape[0]:
            h_ell = _grow_1d(h_ell)
            h_rw = _grow_1d(h_rw)
            h_rr = _grow_1d(h_rr)
            h_gw = _grow_1d(h_gw)
            if record_y_hist:
                h_y = _grow_2d(h_y)
        h_ell[h_len] = ell
        h_rw[h_len] = rod_w
        h_rr[h_len] = rod_r
        h_gw[h_len] = gen_w_val
        if record_y_hist:
            h_y[h_len, :] = y
        h_len += 1

    return (
        y, ell, accepted_steps, status,
        h_ell[:h_len], h_rw[:h_len], h_rr[:h_len], h_gw[:h_len],
        h_y[: (h_len if record_y_hist else 0), :],
    )
