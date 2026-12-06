"""Unit tests for reference Decimal pricing (T3.1)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import pytest

from yubi_bond.config import ctx
from yubi_bond.daycount import DayCount
from yubi_bond.models import CouponType, TermSheet, YieldConvention
from yubi_bond.reference.pricing import PricingError, price_from_yield


@pytest.mark.unit
def test_par_pricing_at_coupon_date() -> None:
    ts = TermSheet(
        isin="PAR1",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
    )
    # Settle on a coupon date: accrued == 0, clean == dirty == 100
    res = price_from_yield(ts, date(2025, 1, 15), Decimal("0.06"))
    assert res.accrued == Decimal("0")
    assert abs(res.clean - Decimal("100")) < Decimal("1e-35")
    assert abs(res.dirty - Decimal("100")) < Decimal("1e-35")


@pytest.mark.unit
def test_zero_coupon_closed_form() -> None:
    ts = TermSheet(
        isin="ZCB1",
        face_value="100",
        coupon_rate="0",
        coupon_type=CouponType.ZERO,
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
    )
    y = Decimal("0.05")
    settle = date(2024, 1, 1)
    res = price_from_yield(ts, settle, y, YieldConvention.PERIODIC)
    with localcontext(ctx()):
        t = Decimal((date(2029, 1, 1) - settle).days) / Decimal(365)
        expected = Decimal("100") / ((Decimal("1") + y / Decimal(2)) ** (t * Decimal(2)))
        # Compare using ln/exp power
        expected_exact = Decimal("100") / (
            (t * Decimal(2) * (Decimal("1") + y / Decimal(2)).ln()).exp()
        )
        assert abs(res.dirty - expected_exact) < Decimal("1e-35")
        assert abs(res.dirty - expected) < Decimal("1e-25")
        assert res.accrued == Decimal("0")
        assert res.clean == res.dirty


@pytest.mark.unit
def test_clean_plus_accrued_equals_dirty_across_conventions() -> None:
    ts = TermSheet(
        isin="CONV1",
        face_value="100",
        coupon_rate="0.075",
        frequency=2,
        day_count=DayCount.THIRTY_360_US,
        issue_date=date(2024, 3, 1),
        maturity_date=date(2028, 3, 1),
    )
    settle = date(2025, 5, 10)
    with localcontext(ctx()):
        for conv in YieldConvention:
            res = price_from_yield(ts, settle, Decimal("0.065"), conv)
            assert res.clean + res.accrued == res.dirty


@pytest.mark.unit
def test_domain_error_for_extreme_negative_yield() -> None:
    ts = TermSheet(
        isin="DOM1",
        face_value="100",
        coupon_rate="0.05",
        frequency=2,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
    )
    with pytest.raises(PricingError):
        price_from_yield(ts, date(2024, 7, 15), Decimal("-2.0"), YieldConvention.PERIODIC)
