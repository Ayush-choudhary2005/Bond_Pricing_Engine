"""Vectorized NumPy float64 pricing, risk, and yield-solver kernels (Fast Engine)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class BatchArrays:
    """Padded 2-D representation of a bond portfolio at a settlement date."""

    times: NDArray[np.float64]  # (B, K) in years
    cashflows: NDArray[np.float64]  # (B, K)
    mask: NDArray[np.bool_]  # (B, K)
    w: NDArray[np.float64]  # (B,)
    ai: NDArray[np.float64]  # (B,)
    freq: NDArray[np.float64]  # (B,)
    is_last_period: NDArray[np.bool_]  # (B,)


@dataclass(frozen=True, slots=True)
class BatchPriceResult:
    """Vectorized pricing output."""

    clean: NDArray[np.float64]
    dirty: NDArray[np.float64]
    accrued: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BatchRiskResult:
    """Vectorized risk output."""

    clean: NDArray[np.float64]
    dirty: NDArray[np.float64]
    accrued: NDArray[np.float64]
    macaulay_duration: NDArray[np.float64]
    modified_duration: NDArray[np.float64]
    convexity: NDArray[np.float64]
    dv01: NDArray[np.float64]
    yield_elasticity: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BatchYieldResult:
    """Vectorized yield-solver output."""

    yields: NDArray[np.float64]
    converged: NDArray[np.bool_]
    iterations: NDArray[np.int32]


def _discount_factors_and_derivs(
    arrays: BatchArrays,
    y: NDArray[np.float64],
    convention: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Compute ``(dirty, d_dirty_dy, d2_dirty_dy2, valid_mask)`` with no Python bond loops."""
    times = arrays.times
    cfs = arrays.cashflows
    mask = arrays.mask
    freq = arrays.freq
    simple_last = arrays.is_last_period

    if convention == "continuous":
        with np.errstate(over="ignore", invalid="ignore"):
            dfs = np.where(mask, np.exp(-y[:, None] * times), 0.0)
        pvs = cfs * dfs
        dirty = np.sum(pvs, axis=1)
        d1 = -np.sum(times * pvs, axis=1)
        d2 = np.sum((times * times) * pvs, axis=1)
        valid = np.isfinite(dirty) & (dirty > 0.0)
        return dirty, d1, d2, valid

    if convention == "simple":
        denom = 1.0 + y[:, None] * times
        valid_rows = np.all((~mask) | (denom > 0.0), axis=1)
        safe_denom = np.where(mask & (denom > 0.0), denom, 1.0)
        dfs = np.where(mask, 1.0 / safe_denom, 0.0)
        pvs = cfs * dfs
        dirty = np.where(valid_rows, np.sum(pvs, axis=1), np.nan)
        d1 = np.where(valid_rows, -np.sum(times * pvs * dfs, axis=1), np.nan)
        d2 = np.where(valid_rows, 2.0 * np.sum((times * times) * pvs * dfs * dfs, axis=1), np.nan)
        return dirty, d1, d2, valid_rows

    if convention == "annual":
        valid_ann = (1.0 + y) > 0.0
        safe_base_ann = np.where(valid_ann, 1.0 + y, 1.0)
        y_per = freq * (np.power(safe_base_ann, 1.0 / freq) - 1.0)
    elif convention == "periodic":
        valid_ann = np.ones_like(y, dtype=bool)
        y_per = y
    else:
        raise ValueError(f"Unsupported yield convention: {convention!r}")

    base = 1.0 + y_per / freq
    # For simple_last rows, domain is 1 + t_0 * y_per > 0; otherwise 1 + y_per / freq > 0
    t0 = times[:, 0]
    last_denom = 1.0 + t0 * y_per
    valid_domain = valid_ann & np.where(simple_last, last_denom > 0.0, base > 0.0)

    safe_base = np.where((~simple_last) & valid_domain, base, 1.0)
    exps = times * freq[:, None]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        dfs_comp = np.where(mask, np.power(safe_base[:, None], -exps), 0.0)

        safe_last_denom = np.where(simple_last & valid_domain, last_denom, 1.0)
        dfs_last = np.zeros_like(dfs_comp)
        dfs_last[:, 0] = np.where(mask[:, 0], 1.0 / safe_last_denom, 0.0)

        dfs = np.where(simple_last[:, None], dfs_last, dfs_comp)
        pvs = cfs * dfs
        dirty = np.where(valid_domain, np.sum(pvs, axis=1), np.nan)

        if convention == "annual":
            # P(y) = sum CF_k * (1 + y)^(-t_k) for compound rows
            d1_comp = -np.sum(times * pvs, axis=1) / safe_base_ann
            d2_comp = np.sum(times * (times + 1.0) * pvs, axis=1) / (safe_base_ann * safe_base_ann)
            # For last-period simple rows: u = 1 + t0 * y_per, dy_per/dy = (1 + y_per/f) / (1 + y)
            dy_per_dy = base / safe_base_ann
            du_dy = t0 * dy_per_dy
            d2u_dy2 = t0 * (1.0 / freq - 1.0) * dy_per_dy / safe_base_ann
            d1_last = -pvs[:, 0] * du_dy / safe_last_denom
            d2_last = pvs[:, 0] * (
                2.0 * (du_dy * du_dy) / (safe_last_denom * safe_last_denom)
                - d2u_dy2 / safe_last_denom
            )
        else:
            d1_comp = -np.sum(times * pvs, axis=1) / safe_base
            inv_f = 1.0 / freq[:, None]
            d2_comp = np.sum(times * (times + inv_f) * pvs, axis=1) / (safe_base * safe_base)
            d1_last = -t0 * pvs[:, 0] / safe_last_denom
            d2_last = 2.0 * (t0 * t0) * pvs[:, 0] / (safe_last_denom * safe_last_denom)

    d1 = np.where(valid_domain, np.where(simple_last, d1_last, d1_comp), np.nan)
    d2 = np.where(valid_domain, np.where(simple_last, d2_last, d2_comp), np.nan)
    return dirty, d1, d2, valid_domain


def price_from_yield_batch(
    arrays: BatchArrays,
    yields: NDArray[np.float64] | float,
    convention: str = "periodic",
) -> BatchPriceResult:
    """Vectorized clean, dirty, and accrued prices for a batch of bonds."""
    y = np.broadcast_to(np.asarray(yields, dtype=np.float64), arrays.w.shape).copy()
    dirty, _d1, _d2, _valid = _discount_factors_and_derivs(arrays, y, convention)
    clean = dirty - arrays.ai
    return BatchPriceResult(clean=clean, dirty=dirty, accrued=arrays.ai)


def risk_from_yield_batch(
    arrays: BatchArrays,
    yields: NDArray[np.float64] | float,
    convention: str = "periodic",
) -> BatchRiskResult:
    """Vectorized analytic duration, convexity, DV01, and yield elasticity."""
    y = np.broadcast_to(np.asarray(yields, dtype=np.float64), arrays.w.shape).copy()
    dirty, d1, d2, valid = _discount_factors_and_derivs(arrays, y, convention)

    # Macaulay duration = sum(t * PV) / dirty
    if convention == "continuous":
        mac_dur = np.where(valid & (dirty > 0.0), -d1 / dirty, np.nan)
    elif convention == "simple":
        denom = 1.0 + y[:, None] * arrays.times
        safe_denom = np.where(arrays.mask & (denom > 0.0), denom, 1.0)
        dfs = np.where(arrays.mask, 1.0 / safe_denom, 0.0)
        pvs = arrays.cashflows * dfs
        mac_dur = np.where(valid & (dirty > 0.0), np.sum(arrays.times * pvs, axis=1) / dirty, np.nan)
    elif convention == "annual":
        mac_dur = np.where(valid & (dirty > 0.0), -d1 * (1.0 + y) / dirty, np.nan)
    else:
        y_per = y
        base = 1.0 + y_per / arrays.freq
        t0 = arrays.times[:, 0]
        last_denom = 1.0 + t0 * y_per
        mac_last = t0
        mac_comp = np.where(valid & (dirty > 0.0), -d1 * base / dirty, np.nan)
        mac_dur = np.where(arrays.is_last_period, mac_last, mac_comp)

    mod_dur = np.where(valid & (dirty > 0.0), -d1 / dirty, np.nan)
    convexity = np.where(valid & (dirty > 0.0), d2 / dirty, np.nan)
    dv01 = mod_dur * dirty * 1e-4
    yield_elasticity = -mod_dur * y
    clean = dirty - arrays.ai

    return BatchRiskResult(
        clean=clean,
        dirty=dirty,
        accrued=arrays.ai,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
        yield_elasticity=yield_elasticity,
    )


def yield_from_price_batch(
    arrays: BatchArrays,
    prices: NDArray[np.float64] | float,
    price_type: str = "clean",
    convention: str = "periodic",
    *,
    initial_guess: NDArray[np.float64] | float = 0.05,
    tol: float = 1e-12,
    max_newton_iter: int = 30,
    max_bisect_iter: int = 60,
) -> BatchYieldResult:
    """Vectorized yield solver: Newton-Raphson with masked bisection fallback."""
    p_arr = np.broadcast_to(np.asarray(prices, dtype=np.float64), arrays.w.shape).copy()
    target_dirty = p_arr + arrays.ai if price_type == "clean" else p_arr

    n_bonds = arrays.w.shape[0]
    y = np.broadcast_to(np.asarray(initial_guess, dtype=np.float64), (n_bonds,)).copy()
    converged = np.zeros(n_bonds, dtype=bool)
    iters = np.zeros(n_bonds, dtype=np.int32)

    valid_target = np.isfinite(target_dirty) & (target_dirty > 0.0) & (p_arr > 0.0)

    # Phase 1: Vectorized Newton-Raphson
    for it in range(1, max_newton_iter + 1):
        active = valid_target & (~converged)
        if not np.any(active):
            break

        dirty, d1, _d2, valid_dom = _discount_factors_and_derivs(arrays, y, convention)
        err = dirty - target_dirty
        newly_conv = active & valid_dom & (np.abs(err) <= tol)
        converged |= newly_conv
        iters = np.where(newly_conv, it - 1, iters)

        still_active = valid_target & (~converged)
        if not np.any(still_active):
            break

        can_step = still_active & valid_dom & np.isfinite(d1) & (d1 != 0.0)
        y_next = np.where(can_step, y - err / np.where(can_step, d1, 1.0), y)
        y = np.where(still_active, y_next, y)
        iters = np.where(still_active, it, iters)

    # Phase 2: Vectorized bisection fallback for any unconverged valid rows
    need_bisect = valid_target & (~converged)
    if np.any(need_bisect):
        if convention == "periodic":
            y_inf = np.where(
                arrays.is_last_period,
                -arrays.freq / np.maximum(arrays.w, 1e-12),
                -arrays.freq,
            )
            lo = y_inf + 1e-9
        elif convention == "annual":
            lo = np.full(n_bonds, -1.0 + 1e-9, dtype=np.float64)
        elif convention == "simple":
            t_max = np.max(np.where(arrays.mask, arrays.times, 0.0), axis=1)
            lo = np.where(t_max > 0.0, -1.0 / np.maximum(t_max, 1e-12) + 1e-9, -5.0)
        else:
            lo = np.full(n_bonds, -5.0, dtype=np.float64)

        hi = np.full(n_bonds, 10.0, dtype=np.float64)
        # Ensure hi brackets below target_dirty
        for _ in range(15):
            d_hi, _, _, v_hi = _discount_factors_and_derivs(arrays, hi, convention)
            expand = need_bisect & v_hi & (d_hi > target_dirty)
            if not np.any(expand):
                break
            hi = np.where(expand, hi * 2.0, hi)

        d_lo, _, _, v_lo = _discount_factors_and_derivs(arrays, lo, convention)
        d_hi, _, _, v_hi = _discount_factors_and_derivs(arrays, hi, convention)
        bracket_ok = need_bisect & v_lo & v_hi & (d_lo >= target_dirty) & (d_hi <= target_dirty)

        mid = 0.5 * (lo + hi)
        for bit in range(1, max_bisect_iter + 1):
            active_b = bracket_ok & (~converged)
            if not np.any(active_b):
                break
            mid = 0.5 * (lo + hi)
            d_mid, _, _, v_mid = _discount_factors_and_derivs(arrays, mid, convention)
            err_mid = d_mid - target_dirty
            conv_b = active_b & v_mid & ((np.abs(err_mid) <= tol) | ((hi - lo) <= tol))
            converged |= conv_b
            y = np.where(conv_b, mid, y)
            iters = np.where(conv_b, max_newton_iter + bit, iters)

            go_right = active_b & (~conv_b) & v_mid & (err_mid > 0.0)
            go_left = active_b & (~conv_b) & v_mid & (err_mid <= 0.0)
            lo = np.where(go_right, mid, lo)
            hi = np.where(go_left, mid, hi)

    y = np.where(converged, y, np.nan)
    return BatchYieldResult(yields=y, converged=converged, iterations=iters)
