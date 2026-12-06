"""Comprehensive edge-case test suite (T9.2)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import pytest

from yubi_bond.calendars import BusinessDayConvention, HolidayCalendar
from yubi_bond.cashflows import build_cashflows, slice_cashflows_for_settlement
from yubi_bond.config import ctx
from yubi_bond.daycount import DayCount
from yubi_bond.models import AmortizationStep, CouponStep, CouponType, PriceType, TermSheet
from yubi_bond.reference.pricing import price_from_yield
from yubi_bond.reference.yield_solver import yield_from_price
from yubi_bond.schedule import StubType, generate_schedule


@pytest.mark.edge
def test_leap_year_feb29_and_eom_rolling() -> None:
    ts = TermSheet(
        isin="FEB29",
        face_value="100",
        coupon_rate="0.06",
        frequency=1,
        day_count=DayCount.ACT_ACT_ISDA,
        issue_date=date(2024, 2, 29),
        maturity_date=date(2028, 2, 29),
        end_of_month=True,
    )
    sched = generate_schedule(ts.issue_date, None, ts.maturity_date, ts.frequency, end_of_month=True)
    assert [p.unadjusted_end for p in sched] == [
        date(2025, 2, 28),
        date(2026, 2, 28),
        date(2027, 2, 28),
        date(2028, 2, 29),
    ]
    res = price_from_yield(ts, date(2024, 2, 29), Decimal("0.06"))
    yr = yield_from_price(ts, date(2024, 2, 29), res.clean, PriceType.CLEAN)
    assert abs(yr.yield_ - Decimal("0.06")) < Decimal("1e-12")


@pytest.mark.edge
def test_one_day_to_maturity_and_short_zero_coupon() -> None:
    # Zero-coupon with maturity < 1 period (30 days)
    zcb = TermSheet(
        isin="SHORT_ZCB",
        face_value="100",
        coupon_rate="0",
        coupon_type=CouponType.ZERO,
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2025, 1, 31),
    )
    p = price_from_yield(zcb, date(2025, 1, 30), Decimal("0.05"))  # 1 day to maturity
    with localcontext(ctx()):
        expected = Decimal("100") / (Decimal("1") + Decimal("0.05") * Decimal(1) / Decimal(365))
        assert abs(p.dirty - expected) < Decimal("1e-30")

    # Coupon bond in last period (1 day to maturity)
    coup = TermSheet(
        isin="ONE_DAY",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 1, 15),
    )
    p_c = price_from_yield(coup, date(2025, 1, 14), Decimal("0.05"))
    yr = yield_from_price(coup, date(2025, 1, 14), p_c.clean, PriceType.CLEAN)
    assert abs(yr.yield_ - Decimal("0.05")) < Decimal("1e-12")


@pytest.mark.edge
def test_extreme_yields_near_domain_bound_and_500_percent() -> None:
    ts = TermSheet(
        isin="EXT_Y",
        face_value="100",
        coupon_rate="0.05",
        frequency=2,
        day_count=DayCount.THIRTY_360_US,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2027, 1, 15),
    )
    settle = date(2025, 4, 10)
    # Near -f (-2.0): y = -1.90, and very high yield y = 5.0 (500%)
    for y_true in [Decimal("-1.90"), Decimal("-0.50"), Decimal("5.00")]:
        p = price_from_yield(ts, settle, y_true)
        yr = yield_from_price(ts, settle, p.dirty, PriceType.DIRTY)
        assert yr.converged
        assert abs(yr.yield_ - y_true) < Decimal("1e-11")


@pytest.mark.edge
def test_odd_stubs_and_explicit_first_coupon() -> None:
    for stub in (StubType.STUB_SHORT_FIRST, StubType.STUB_LONG_FIRST):
        ts = TermSheet(
            isin=f"STUB_{stub.value}",
            face_value="100",
            coupon_rate="0.06",
            frequency=2,
            day_count=DayCount.ACT_ACT_ICMA,
            issue_date=date(2024, 3, 1),
            maturity_date=date(2026, 7, 15),
            stub=stub,
        )
        res = price_from_yield(ts, date(2024, 4, 1), Decimal("0.055"))
        yr = yield_from_price(ts, date(2024, 4, 1), res.clean, PriceType.CLEAN)
        assert abs(yr.yield_ - Decimal("0.055")) < Decimal("1e-12")

    ts_fc = TermSheet(
        isin="EXPLICIT_FC",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2024, 1, 10),
        first_coupon_date=date(2024, 6, 15),
        maturity_date=date(2026, 9, 1),
        stub=StubType.STUB_SHORT_LAST,
    )
    flows = build_cashflows(ts_fc)
    assert flows[0].accrual_end == date(2024, 6, 15)
    assert flows[-1].accrual_end == date(2026, 9, 1)


@pytest.mark.edge
def test_holiday_calendar_payment_dates_under_all_bdcs() -> None:
    # 2025-07-15 is Tuesday; make it a holiday in JSON? We test calendar directly + TermSheet
    cal = HolidayCalendar([date(2025, 7, 15)])
    assert cal.adjust(date(2025, 7, 15), BusinessDayConvention.FOLLOWING) == date(2025, 7, 16)
    assert cal.adjust(date(2025, 7, 15), BusinessDayConvention.PRECEDING) == date(2025, 7, 14)
    assert cal.adjust(date(2025, 7, 15), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2025, 7, 16)
    assert cal.adjust(date(2025, 7, 15), BusinessDayConvention.UNADJUSTED) == date(2025, 7, 15)


@pytest.mark.edge
def test_amortizing_first_period_stepup_last_period_and_100y_large_face() -> None:
    amort = TermSheet(
        isin="AMORT_FIRST",
        face_value="1000",
        coupon_rate="0.08",
        frequency=1,
        day_count=DayCount.THIRTY_360_US,
        coupon_type=CouponType.AMORTIZING,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        amortization_schedule=[
            AmortizationStep(date=date(2025, 1, 1), pct="50"),
            AmortizationStep(date=date(2026, 1, 1), pct="50"),
        ],
    )
    flows = build_cashflows(amort)
    assert flows[0].principal == Decimal("500")
    assert flows[1].outstanding_before == Decimal("500")

    step_last = TermSheet(
        isin="STEP_LAST",
        face_value="100",
        coupon_rate="0.04",
        frequency=1,
        day_count=DayCount.THIRTY_360_US,
        coupon_type=CouponType.STEP_UP,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        coupon_steps=[CouponStep(effective_date=date(2025, 1, 1), coupon_rate="0.09")],
    )
    s_flows = build_cashflows(step_last)
    assert [f.interest for f in s_flows] == [Decimal("4"), Decimal("9")]

    # 100-year bond with large face value and tiny coupon
    century = TermSheet(
        isin="CENTURY",
        face_value="1000000000000",
        coupon_rate="0.0001",
        frequency=2,
        day_count=DayCount.ACT_365F,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2125, 1, 15),
    )
    p = price_from_yield(century, date(2025, 1, 15), Decimal("0.04"))
    assert p.dirty > Decimal("0")
    sc = slice_cashflows_for_settlement(century, date(2025, 1, 16))
    assert sc.accrued_interest > Decimal("0")
