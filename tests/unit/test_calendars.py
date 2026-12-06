"""Unit tests for business-day calendars and conventions (T1.2)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from yubi_bond.calendars import (
    BusinessDayConvention,
    HolidayCalendar,
    JointCalendar,
    WeekendCalendar,
    resolve_calendar,
)


@pytest.mark.unit
def test_weekend_calendar_adjustments() -> None:
    cal = WeekendCalendar()
    # 2025-05-31 is Saturday (month-end!)
    sat_eom = date(2025, 5, 31)
    assert not cal.is_business_day(sat_eom)
    assert cal.adjust(sat_eom, BusinessDayConvention.UNADJUSTED) == sat_eom
    # Following crosses into June
    assert cal.adjust(sat_eom, BusinessDayConvention.FOLLOWING) == date(2025, 6, 2)
    # Modified Following must NOT cross month boundary -> Friday 2025-05-30
    mf = cal.adjust(sat_eom, BusinessDayConvention.MODIFIED_FOLLOWING)
    assert mf == date(2025, 5, 30)
    assert mf.month == sat_eom.month
    # Preceding -> Friday 2025-05-30
    assert cal.adjust(sat_eom, BusinessDayConvention.PRECEDING) == date(2025, 5, 30)


@pytest.mark.unit
def test_holiday_calendar_from_json_and_add_business_days(tmp_path: Path) -> None:
    hol_file = tmp_path / "holidays.json"
    # 2025-01-01 (Wed) New Year, 2025-01-02 (Thu) extra holiday
    hol_file.write_text(json.dumps({"holidays": ["2025-01-01", "2025-01-02"]}), encoding="utf-8")

    cal = HolidayCalendar.from_json(hol_file)
    assert not cal.is_business_day(date(2025, 1, 1))
    assert not cal.is_business_day(date(2025, 1, 2))
    assert cal.is_business_day(date(2025, 1, 3))

    # From Tue 2024-12-31, +1 business day skips Jan 1 & Jan 2 -> Fri 2025-01-03
    assert cal.add_business_days(date(2024, 12, 31), 1) == date(2025, 1, 3)
    # +2 business days skips Sat Jan 4 & Sun Jan 5 -> Mon 2025-01-06
    assert cal.add_business_days(date(2024, 12, 31), 2) == date(2025, 1, 6)
    # Negative shift: from Mon 2025-01-06, -2 business days -> Tue 2024-12-31
    assert cal.add_business_days(date(2025, 1, 6), -2) == date(2024, 12, 31)
    # Zero shift
    assert cal.add_business_days(date(2025, 1, 1), 0) == date(2025, 1, 1)


@pytest.mark.unit
def test_joint_calendar_is_commutative() -> None:
    c1 = HolidayCalendar([date(2025, 5, 1)])
    c2 = HolidayCalendar([date(2025, 5, 2)])
    j12 = JointCalendar([c1, c2])
    j21 = JointCalendar([c2, c1])

    for day in range(1, 10):
        d = date(2025, 5, day)
        assert j12.is_business_day(d) == j21.is_business_day(d)
        for bdc in BusinessDayConvention:
            assert j12.adjust(d, bdc) == j21.adjust(d, bdc)


@pytest.mark.unit
def test_resolve_calendar(tmp_path: Path) -> None:
    assert isinstance(resolve_calendar("weekend"), WeekendCalendar)
    hol_file = tmp_path / "h.json"
    hol_file.write_text('["2025-12-25"]', encoding="utf-8")
    cal = resolve_calendar(hol_file)
    assert not cal.is_business_day(date(2025, 12, 25))
