"""Property-based tests for schedule generation (T1.3)."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubi_bond.calendars import BusinessDayConvention, WeekendCalendar
from yubi_bond.schedule import StubType, generate_schedule


@pytest.mark.property
@settings(max_examples=200, derandomize=True)
@given(
    issue=st.dates(min_value=date(2000, 1, 1), max_value=date(2035, 1, 1)),
    span_days=st.integers(min_value=1, max_value=365 * 20),
    freq=st.sampled_from([1, 2, 4, 12]),
    eom=st.booleans(),
    stub=st.sampled_from(list(StubType)),
    bdc=st.sampled_from(list(BusinessDayConvention)),
)
def test_schedule_tiles_interval_without_gaps_or_overlaps(
    issue: date,
    span_days: int,
    freq: int,
    eom: bool,
    stub: StubType,
    bdc: BusinessDayConvention,
) -> None:
    maturity = issue + timedelta(days=span_days)
    periods = generate_schedule(
        issue_date=issue,
        first_coupon_date=None,
        maturity=maturity,
        freq=freq,
        calendar=WeekendCalendar(),
        bdc=bdc,
        end_of_month=eom,
        stub=stub,
    )

    assert len(periods) >= 1
    assert periods[0].accrual_start == issue
    assert periods[-1].unadjusted_end == maturity
    assert periods[-1].accrual_end == maturity

    for i, p in enumerate(periods):
        assert p.accrual_end > p.accrual_start
        if i > 0:
            assert p.accrual_start == periods[i - 1].accrual_end
            assert p.unadjusted_end > periods[i - 1].unadjusted_end
