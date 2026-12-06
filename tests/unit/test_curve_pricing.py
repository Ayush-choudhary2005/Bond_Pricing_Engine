"""Unit tests for curve-based pricing and Z-spread solver (T5.2)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from yubi_bond.curves import ZeroCurve
from yubi_bond.daycount import DayCount
from yubi_bond.models import PriceType, TermSheet, YieldConvention
from yubi_bond.reference.curve_pricing import price_from_curve, z_spread_from_price
from yubi_bond.reference.pricing import price_from_yield


@pytest.mark.unit
def test_flat_curve_equals_continuous_yield_pricing() -> None:
    settle = date(2025, 3, 15)
    ts = TermSheet(
        isin="FLAT1",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
    )
    r = Decimal("0.045")
    spread = Decimal("0.012")
    flat_curve = ZeroCurve(
        settle,
        [(date(2026, 1, 1), r), (date(2030, 1, 1), r)],
    )

    c_res = price_from_curve(ts, settle, flat_curve, spread=spread)
    y_res = price_from_yield(ts, settle, r + spread, YieldConvention.CONTINUOUS)
    assert abs(c_res.dirty - y_res.dirty) < Decimal("1e-35")
    assert abs(c_res.clean - y_res.clean) < Decimal("1e-35")


@pytest.mark.unit
def test_z_spread_roundtrip_on_sloped_curve() -> None:
    settle = date(2025, 3, 15)
    ts = TermSheet(
        isin="ZSP1",
        face_value="100",
        coupon_rate="0.07",
        frequency=2,
        day_count=DayCount.THIRTY_360_US,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2031, 1, 15),
    )
    curve = ZeroCurve(
        settle,
        [
            (date(2026, 3, 15), Decimal("0.04")),
            (date(2028, 3, 15), Decimal("0.048")),
            (date(2032, 3, 15), Decimal("0.055")),
        ],
    )
    for z_true in [Decimal("-0.005"), Decimal("0"), Decimal("0.025")]:
        c_res = price_from_curve(ts, settle, curve, spread=z_true)
        z_res = z_spread_from_price(ts, settle, curve, c_res.clean, PriceType.CLEAN)
        assert z_res.converged
        assert abs(z_res.yield_ - z_true) < Decimal("1e-12")
