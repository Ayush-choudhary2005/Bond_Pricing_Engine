"""Unit tests for vectorized NumPy fast kernels (T7.1)."""

from __future__ import annotations

import numpy as np
import pytest

from yubi_bond.fast.kernels import (
    BatchArrays,
    price_from_yield_batch,
    risk_from_yield_batch,
    yield_from_price_batch,
)


def _make_synthetic_batch(n_bonds: int, n_periods: int = 10) -> BatchArrays:
    rng = np.random.default_rng(123)
    times = np.broadcast_to(
        np.arange(1, n_periods + 1, dtype=np.float64)[None, :] * 0.5,
        (n_bonds, n_periods),
    ).copy()
    coupons = rng.uniform(2.0, 5.0, size=(n_bonds, 1))
    cfs = np.broadcast_to(coupons, (n_bonds, n_periods)).copy()
    cfs[:, -1] += 100.0
    mask = np.ones((n_bonds, n_periods), dtype=bool)
    w = np.ones(n_bonds, dtype=np.float64)
    ai = np.zeros(n_bonds, dtype=np.float64)
    freq = np.full(n_bonds, 2.0, dtype=np.float64)
    is_last = np.zeros(n_bonds, dtype=bool)
    return BatchArrays(
        times=times,
        cashflows=cfs,
        mask=mask,
        w=w,
        ai=ai,
        freq=freq,
        is_last_period=is_last,
    )


@pytest.mark.unit
def test_vectorized_100k_bonds_price_risk_and_yield_roundtrip() -> None:
    arrays = _make_synthetic_batch(100_000, n_periods=10)
    y_true = np.random.default_rng(7).uniform(0.01, 0.12, size=100_000)

    p_res = price_from_yield_batch(arrays, y_true, convention="periodic")
    assert p_res.clean.shape == (100_000,)
    assert np.all(np.isfinite(p_res.clean))

    r_res = risk_from_yield_batch(arrays, y_true, convention="periodic")
    assert np.all(r_res.modified_duration > 0.0)
    assert np.all(r_res.convexity > 0.0)

    y_res = yield_from_price_batch(arrays, p_res.clean, price_type="clean", convention="periodic")
    assert np.all(y_res.converged)
    assert np.max(np.abs(y_res.yields - y_true)) < 1e-11
