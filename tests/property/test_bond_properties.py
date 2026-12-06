"""Hypothesis property-based tests for bond pricing, yield, and risk invariants (T9.3)."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, localcontext

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubi_bond.config import ctx
from yubi_bond.daycount import DayCount
from yubi_bond.fast.batch import BatchItem, run_batch
from yubi_bond.models import CouponType, PriceType, TermSheet, YieldConvention
from yubi_bond.reference.pricing import price_from_yield
from yubi_bond.reference.risk import analytic_risk
from yubi_bond.reference.yield_solver import yield_from_price


@pytest.mark.property
@settings(max_examples=150, derandomize=True)
@given(
    issue=st.dates(min_value=date(2015, 1, 1), max_value=date(2030, 1, 1)),
    span_days=st.integers(min_value=180, max_value=365 * 15),
    settle_frac=st.floats(min_value=0.0, max_value=0.95),
    freq=st.sampled_from([1, 2, 4, 12]),
    dc=st.sampled_from(list(DayCount)),
    yc=st.sampled_from(list(YieldConvention)),
    coupon_bps=st.integers(min_value=0, max_value=1200),
    y_bps=st.integers(min_value=-100, max_value=2000),
    is_zero=st.booleans(),
)
def test_property_pricing_yield_risk_invariants(
    issue: date,
    span_days: int,
    settle_frac: float,
    freq: int,
    dc: DayCount,
    yc: YieldConvention,
    coupon_bps: int,
    y_bps: int,
    is_zero: bool,
) -> None:
    maturity = issue + timedelta(days=span_days)
    settle = issue + timedelta(days=int(span_days * settle_frac))
    if settle >= maturity:
        settle = maturity - timedelta(days=1)

    coupon = Decimal("0") if is_zero else Decimal(coupon_bps) / Decimal("10000")
    ts = TermSheet(
        isin="PROP",
        face_value="100",
        coupon_rate=coupon,
        coupon_type=CouponType.ZERO if is_zero else CouponType.FIXED,
        frequency=freq,
        day_count=dc,
        issue_date=issue,
        maturity_date=maturity,
    )
    y = Decimal(y_bps) / Decimal("10000")

    p1 = price_from_yield(ts, settle, y, yc)
    with localcontext(ctx()):
        assert abs((p1.clean + p1.accrued) - p1.dirty) < Decimal("1e-35")
    assert p1.dirty > Decimal("0")

    # Monotonicity
    p_higher_y = price_from_yield(ts, settle, y + Decimal("0.005"), yc)
    assert p1.dirty > p_higher_y.dirty

    # Positive convexity
    rk = analytic_risk(ts, settle, y, yc)
    assert rk.convexity > Decimal("0")

    # Round trip if clean price is positive
    if p1.clean > Decimal("0.1"):
        yr = yield_from_price(ts, settle, p1.clean, PriceType.CLEAN, yc)
        assert yr.converged
        assert abs(yr.yield_ - y) < Decimal("1e-11")

    # Fast parity
    fst = run_batch([BatchItem(ts, settle, yield_rate=float(y), yield_convention=yc.value)], mode="price")[0]
    assert fst.ok
    rel = abs((fst.dirty_price or 0.0) - float(p1.dirty)) / float(p1.dirty)
    assert rel <= 1e-9
