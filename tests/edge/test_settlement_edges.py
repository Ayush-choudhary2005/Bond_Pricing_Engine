"""Edge-case table tests for settlement dates and accrual boundaries (T3.3)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import pytest

from yubi_bond.cashflows import (
    CashFlowError,
    settlement_date_from_trade,
    slice_cashflows_for_settlement,
)
from yubi_bond.config import ctx
from yubi_bond.daycount import DayCount
from yubi_bond.models import TermSheet
from yubi_bond.reference.pricing import price_from_yield


@pytest.mark.edge
def test_settlement_date_from_trade_skips_weekends() -> None:
    ts = TermSheet(
        isin="LAG1",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        settlement_lag_days=2,
    )
    # Trade on Friday 2025-05-02 + 2 business days -> Tuesday 2025-05-06
    assert settlement_date_from_trade(ts, date(2025, 5, 2)) == date(2025, 5, 6)


@pytest.mark.edge
@pytest.mark.parametrize(
    ("settle", "expected_ai", "expected_ex", "expected_flows"),
    [
        # Before issue: AI = 0, all 4 flows remain
        (date(2024, 1, 1), Decimal("0"), False, 4),
        # Exactly on issue date: AI = 0, 4 flows
        (date(2024, 1, 15), Decimal("0"), False, 4),
        # Exactly on coupon date (2024-07-15): AI = 0, 3 flows remain
        (date(2024, 7, 15), Decimal("0"), False, 3),
        # 1 day before ex-coupon window (2024-07-07, ex_coupon_days=7 -> ex_date=2024-07-08)
        (date(2024, 7, 7), Decimal("2.866666666666666666666666666666666666667"), False, 4),
        # Inside ex-coupon window (2024-07-10): negative AI, 3 flows remain
        (date(2024, 7, 10), Decimal("-0.08333333333333333333333333333333333333333"), True, 3),
    ],
)
def test_settlement_accrual_edge_table(
    settle: date,
    expected_ai: Decimal,
    expected_ex: bool,
    expected_flows: int,
) -> None:
    ts = TermSheet(
        isin="EDGE_S1",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        day_count=DayCount.THIRTY_360_US,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        ex_coupon_days=7,
    )
    sc = slice_cashflows_for_settlement(ts, settle)
    assert sc.is_ex_coupon is expected_ex
    assert len(sc.cashflows) == expected_flows
    assert abs(sc.accrued_interest - expected_ai) < Decimal("1e-30")

    res = price_from_yield(ts, settle, Decimal("0.06"))
    with localcontext(ctx()):
        assert res.clean + res.accrued == res.dirty


@pytest.mark.edge
@pytest.mark.parametrize("bad_settle", [date(2026, 1, 15), date(2026, 1, 16)])
def test_settlement_on_or_after_maturity_raises(bad_settle: date) -> None:
    ts = TermSheet(
        isin="EDGE_MAT",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
    )
    with pytest.raises(CashFlowError):
        price_from_yield(ts, bad_settle, Decimal("0.06"))
