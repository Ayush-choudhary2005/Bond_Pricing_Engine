"""Unit tests for cash-flow builder and settlement slicing (T2.2)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from yubi_bond.cashflows import CashFlowError, build_cashflows, slice_cashflows_for_settlement
from yubi_bond.daycount import DayCount
from yubi_bond.models import AmortizationStep, CouponStep, CouponType, TermSheet


@pytest.mark.unit
def test_fixed_bond_cashflows_conservation() -> None:
    ts = TermSheet(
        isin="FIX1",
        face_value="1000",
        coupon_rate="0.06",
        frequency=2,
        day_count=DayCount.THIRTY_360_US,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
    )
    flows = build_cashflows(ts)
    assert len(flows) == 4
    assert sum(cf.principal for cf in flows) == Decimal("1000")
    # 4 semi-annual coupons of 1000 * 0.06 * 0.5 = 30 each -> 120
    assert sum(cf.interest for cf in flows) == Decimal("120")


@pytest.mark.unit
def test_zero_coupon_single_flow() -> None:
    ts = TermSheet(
        isin="ZERO1",
        face_value="100",
        coupon_rate="0",
        coupon_type=CouponType.ZERO,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
    )
    flows = build_cashflows(ts)
    assert len(flows) == 1
    assert flows[0].interest == Decimal("0")
    assert flows[0].principal == Decimal("100")


@pytest.mark.unit
def test_step_up_and_amortizing_cashflows() -> None:
    step_ts = TermSheet(
        isin="STEP1",
        face_value="100",
        coupon_rate="0.04",
        frequency=1,
        day_count=DayCount.THIRTY_360_US,
        coupon_type=CouponType.STEP_UP,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        coupon_steps=[CouponStep(effective_date=date(2025, 1, 1), coupon_rate="0.06")],
    )
    s_flows = build_cashflows(step_ts)
    assert [cf.interest for cf in s_flows] == [Decimal("4"), Decimal("6")]

    amort_ts = TermSheet(
        isin="AMORT1",
        face_value="1000",
        coupon_rate="0.10",
        frequency=1,
        day_count=DayCount.THIRTY_360_US,
        coupon_type=CouponType.AMORTIZING,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        amortization_schedule=[
            AmortizationStep(date=date(2025, 1, 1), pct="40"),
            AmortizationStep(date=date(2026, 1, 1), pct="60"),
        ],
    )
    a_flows = build_cashflows(amort_ts)
    assert sum(cf.principal for cf in a_flows) == Decimal("1000")
    assert a_flows[0].outstanding_before == Decimal("1000")
    assert a_flows[0].interest == Decimal("100")
    assert a_flows[1].outstanding_before == Decimal("600")
    assert a_flows[1].interest == Decimal("60")


@pytest.mark.unit
def test_ex_coupon_and_settlement_errors() -> None:
    ts = TermSheet(
        isin="EX1",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        day_count=DayCount.THIRTY_360_US,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        ex_coupon_days=7,
    )
    # 2024-07-10 is within 7 days of 2024-07-15 -> ex-coupon
    res = slice_cashflows_for_settlement(ts, date(2024, 7, 10))
    assert res.is_ex_coupon
    assert res.accrued_interest < Decimal("0")
    assert len(res.cashflows) == 3  # first coupon excluded

    with pytest.raises(CashFlowError):
        slice_cashflows_for_settlement(ts, date(2026, 1, 15))
    with pytest.raises(CashFlowError):
        slice_cashflows_for_settlement(ts, date(2026, 2, 1))
