"""Unit tests for zero-rate curves and par-yield bootstrapping (T5.1)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import pytest

from yubi_bond.config import ctx
from yubi_bond.curves import (
    CurveError,
    InterpolationMethod,
    ZeroCurve,
    bootstrap_par_curve,
    par_instrument_price,
)
from yubi_bond.daycount import DayCount, year_fraction


@pytest.mark.unit
@pytest.mark.parametrize(
    "interp", [InterpolationMethod.LINEAR_ZERO, InterpolationMethod.LOG_LINEAR_DF]
)
def test_zero_curve_reproduces_nodes_and_is_strictly_decreasing(
    interp: InterpolationMethod,
) -> None:
    ref = date(2025, 1, 1)
    nodes = [
        (date(2026, 1, 1), Decimal("0.04")),
        (date(2027, 1, 1), Decimal("0.045")),
        (date(2030, 1, 1), Decimal("0.05")),
    ]
    curve = ZeroCurve(ref, nodes, day_count=DayCount.ACT_365F, interpolation=interp)

    with localcontext(ctx()):
        for d, r in nodes:
            t = year_fraction(ref, d, DayCount.ACT_365F, is_termination=True)
            assert abs(curve.zero_rate(d) - r) < Decimal("1e-35")
            assert abs(curve.discount_factor(d) - (-r * t).exp()) < Decimal("1e-35")

    # DF strictly decreasing for positive rates
    prev_df = curve.discount_factor(ref)
    assert prev_df == Decimal("1")
    for months in range(3, 72, 3):
        d = date(ref.year + months // 12, ((months % 12) + 1), 1)
        df = curve.discount_factor(d)
        assert df < prev_df
        prev_df = df

    # Export numpy arrays
    times, rates, log_dfs = curve.to_numpy()
    assert len(times) == len(rates) == len(log_dfs) == 3


@pytest.mark.unit
@pytest.mark.parametrize(
    "interp", [InterpolationMethod.LINEAR_ZERO, InterpolationMethod.LOG_LINEAR_DF]
)
def test_bootstrap_reprices_every_par_instrument(interp: InterpolationMethod) -> None:
    ref = date(2025, 1, 15)
    par_quotes = [
        (date(2025, 7, 15), Decimal("0.040")),
        (date(2026, 1, 15), Decimal("0.042")),
        (date(2027, 1, 15), Decimal("0.046")),
        (date(2030, 1, 15), Decimal("0.052")),
    ]
    curve = bootstrap_par_curve(
        ref, par_quotes, freq=2, day_count=DayCount.ACT_365F, interpolation=interp
    )
    for mat_d, par_rate in par_quotes:
        p = par_instrument_price(curve, mat_d, par_rate, freq=2)
        assert abs(p - Decimal("100")) < Decimal("1e-12")


@pytest.mark.unit
def test_curve_rejects_malformed_nodes() -> None:
    ref = date(2025, 1, 1)
    with pytest.raises(CurveError):
        ZeroCurve(ref, [])
    with pytest.raises(CurveError):
        ZeroCurve(ref, [(ref, Decimal("0.05"))])
    with pytest.raises(CurveError):
        ZeroCurve(
            ref,
            [(date(2026, 1, 1), Decimal("0.04")), (date(2026, 1, 1), Decimal("0.05"))],
        )
    with pytest.raises(CurveError):
        ZeroCurve(ref, [(date(2026, 1, 1), Decimal("NaN"))])
