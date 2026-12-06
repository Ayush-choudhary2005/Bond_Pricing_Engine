"""Unit tests for analytic risk measures vs central finite differences (T4.1)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import pytest

from yubi_bond.config import ctx
from yubi_bond.daycount import DayCount
from yubi_bond.models import AmortizationStep, CouponStep, CouponType, TermSheet, YieldConvention
from yubi_bond.reference.pricing import price_from_yield
from yubi_bond.reference.risk import analytic_risk, effective_risk, estimate_price_change


def _fd_risk(
    ts: TermSheet,
    settle: date,
    y: Decimal,
    yc: YieldConvention,
    dy: Decimal,
) -> tuple[Decimal, Decimal]:
    with localcontext(ctx()):
        p0 = price_from_yield(ts, settle, y, yc).dirty
        p_up = price_from_yield(ts, settle, y + dy, yc).dirty
        p_dn = price_from_yield(ts, settle, y - dy, yc).dirty
        mod_dur_fd = -(p_up - p_dn) / (Decimal("2") * dy * p0)
        conv_fd = (p_up - Decimal("2") * p0 + p_dn) / (dy * dy * p0)
        return mod_dur_fd, conv_fd


@pytest.mark.unit
@pytest.mark.parametrize("yc", list(YieldConvention))
@pytest.mark.parametrize("dy", [Decimal("0.0001"), Decimal("0.001")])
def test_analytic_risk_matches_central_finite_differences(
    yc: YieldConvention, dy: Decimal
) -> None:
    bonds = [
        TermSheet(
            isin="FIX_FD",
            face_value="100",
            coupon_rate="0.065",
            frequency=2,
            day_count=DayCount.ACT_ACT_ICMA,
            issue_date=date(2023, 3, 15),
            maturity_date=date(2030, 3, 15),
        ),
        TermSheet(
            isin="AMORT_FD",
            face_value="1000",
            coupon_rate="0.07",
            frequency=2,
            day_count=DayCount.THIRTY_360_US,
            coupon_type=CouponType.AMORTIZING,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2028, 1, 15),
            amortization_schedule=[
                AmortizationStep(date=date(2026, 1, 15), pct="50"),
                AmortizationStep(date=date(2028, 1, 15), pct="50"),
            ],
        ),
        TermSheet(
            isin="STEP_FD",
            face_value="100",
            coupon_rate="0.04",
            frequency=1,
            day_count=DayCount.ACT_365F,
            coupon_type=CouponType.STEP_UP,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2029, 1, 1),
            coupon_steps=[CouponStep(effective_date=date(2026, 1, 1), coupon_rate="0.08")],
        ),
        TermSheet(
            isin="ZERO_FD",
            face_value="100",
            coupon_rate="0",
            coupon_type=CouponType.ZERO,
            frequency=2,
            day_count=DayCount.ACT_365F,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2029, 1, 1),
        ),
    ]
    settle = date(2025, 4, 10)
    y = Decimal("0.055")

    for ts in bonds:
        risk = analytic_risk(ts, settle, y, yc)
        fd_dur, fd_conv = _fd_risk(ts, settle, y, yc, dy)
        assert abs(risk.modified_duration - fd_dur) < Decimal("1e-4")
        assert abs(risk.convexity - fd_conv) < Decimal("1e-2")
        with localcontext(ctx()):
            assert risk.dv01 == risk.modified_duration * risk.dirty_price * Decimal("0.0001")
            assert risk.yield_elasticity == -risk.modified_duration * y


@pytest.mark.unit
def test_effective_risk_and_price_change_estimate() -> None:
    ts = TermSheet(
        isin="EFF1",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
    )
    settle = date(2025, 4, 10)
    y = Decimal("0.055")

    ar = analytic_risk(ts, settle, y)
    er = effective_risk(ts, settle, y)
    assert abs(er.effective_duration - ar.modified_duration) < Decimal("1e-5")
    assert abs(er.effective_convexity - ar.convexity) < Decimal("1e-3")

    # Test 50 bps parallel shift: duration+convexity estimate vs full repricing
    dy = Decimal("0.005")
    delta_p_est, p_est = estimate_price_change(
        ar.dirty_price, ar.modified_duration, ar.convexity, dy
    )
    p_actual = price_from_yield(ts, settle, y + dy).dirty
    assert abs(p_est - p_actual) < Decimal("0.01")
    with localcontext(ctx()):
        assert abs(delta_p_est - (p_est - ar.dirty_price)) < Decimal("1e-36")
