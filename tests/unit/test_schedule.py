"""Unit tests for coupon schedule generation (T1.3)."""

from __future__ import annotations

from datetime import date

import pytest

from yubi_bond.calendars import BusinessDayConvention, WeekendCalendar
from yubi_bond.schedule import ScheduleError, StubType, generate_schedule


@pytest.mark.unit
def test_regular_semiannual_schedule() -> None:
    sched = generate_schedule(
        issue_date=date(2024, 1, 15),
        first_coupon_date=None,
        maturity=date(2026, 1, 15),
        freq=2,
        calendar=WeekendCalendar(),
        bdc=BusinessDayConvention.MODIFIED_FOLLOWING,
        end_of_month=False,
        stub=StubType.STUB_SHORT_FIRST,
    )
    assert len(sched) == 4
    assert [p.unadjusted_end for p in sched] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2026, 1, 15),
    ]
    assert sched[0].accrual_start == date(2024, 1, 15)
    assert sched[-1].unadjusted_end == date(2026, 1, 15)


@pytest.mark.unit
def test_eom_rolling_aug31_to_feb() -> None:
    sched = generate_schedule(
        issue_date=date(2023, 8, 31),
        first_coupon_date=None,
        maturity=date(2025, 8, 31),
        freq=2,
        end_of_month=True,
    )
    assert [p.unadjusted_end for p in sched] == [
        date(2024, 2, 29),
        date(2024, 8, 31),
        date(2025, 2, 28),
        date(2025, 8, 31),
    ]


@pytest.mark.unit
def test_short_and_long_first_stubs() -> None:
    # Issue 2024-03-01, maturity 2025-07-15, semi-annual -> regular dates 2024-07-15, 2025-01-15, 2025-07-15
    short_sched = generate_schedule(
        date(2024, 3, 1), None, date(2025, 7, 15), freq=2, stub=StubType.STUB_SHORT_FIRST
    )
    assert len(short_sched) == 3
    assert short_sched[0].accrual_start == date(2024, 3, 1)
    assert short_sched[0].unadjusted_end == date(2024, 7, 15)

    long_sched = generate_schedule(
        date(2024, 3, 1), None, date(2025, 7, 15), freq=2, stub=StubType.STUB_LONG_FIRST
    )
    assert len(long_sched) == 2
    assert long_sched[0].accrual_start == date(2024, 3, 1)
    assert long_sched[0].unadjusted_end == date(2025, 1, 15)


@pytest.mark.unit
def test_explicit_first_coupon_and_last_stubs() -> None:
    sched = generate_schedule(
        date(2024, 1, 10),
        date(2024, 6, 15),
        date(2025, 9, 1),
        freq=2,
        stub=StubType.STUB_SHORT_LAST,
    )
    assert [p.unadjusted_end for p in sched] == [
        date(2024, 6, 15),
        date(2024, 12, 15),
        date(2025, 6, 15),
        date(2025, 9, 1),
    ]

    sched_long_last = generate_schedule(
        date(2024, 1, 10),
        date(2024, 6, 15),
        date(2025, 9, 1),
        freq=2,
        stub=StubType.STUB_LONG_LAST,
    )
    assert [p.unadjusted_end for p in sched_long_last] == [
        date(2024, 6, 15),
        date(2024, 12, 15),
        date(2025, 9, 1),
    ]


@pytest.mark.unit
def test_invalid_schedule_inputs() -> None:
    with pytest.raises(ScheduleError):
        generate_schedule(date(2025, 1, 1), None, date(2025, 1, 1), freq=2)
    with pytest.raises(ScheduleError):
        generate_schedule(date(2025, 1, 1), None, date(2026, 1, 1), freq=3)
    with pytest.raises(ScheduleError):
        generate_schedule(date(2025, 1, 1), date(2024, 12, 1), date(2026, 1, 1), freq=2)
