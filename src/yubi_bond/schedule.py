"""Coupon schedule generation for fixed-income instruments."""

from __future__ import annotations

import calendar as std_calendar
from dataclasses import dataclass
from datetime import date
from enum import Enum

from yubi_bond.calendars import BusinessDayConvention, Calendar, WeekendCalendar


class ScheduleError(ValueError):
    """Raised when a schedule cannot be constructed from the given dates/parameters."""


class StubType(str, Enum):
    """Stub placement and length conventions."""

    STUB_SHORT_FIRST = "short_first"
    STUB_LONG_FIRST = "long_first"
    STUB_SHORT_LAST = "short_last"
    STUB_LONG_LAST = "long_last"


@dataclass(frozen=True, slots=True)
class Period:
    """A single coupon accrual and payment period."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    unadjusted_end: date


def _last_day_of_month(year: int, month: int) -> int:
    return std_calendar.monthrange(year, month)[1]


def _is_end_of_month(d: date) -> bool:
    return d.day == _last_day_of_month(d.year, d.month)


def add_months(anchor: date, months: int, *, end_of_month: bool = False) -> date:
    """Shift ``anchor`` by ``months`` (positive or negative), preserving EOM if enabled."""
    total_months = (anchor.year * 12 + (anchor.month - 1)) + months
    target_year, zero_based_month = divmod(total_months, 12)
    target_month = zero_based_month + 1
    last_day = _last_day_of_month(target_year, target_month)
    if end_of_month and _is_end_of_month(anchor):
        target_day = last_day
    else:
        target_day = min(anchor.day, last_day)
    return date(target_year, target_month, target_day)


def _generate_backward_dates(
    issue_date: date,
    maturity: date,
    step_months: int,
    *,
    eom: bool,
    long_stub: bool,
) -> list[date]:
    dates_desc: list[date] = [maturity]
    k = 1
    while True:
        prev_d = add_months(maturity, -k * step_months, end_of_month=eom)
        if prev_d <= issue_date:
            if prev_d == issue_date:
                dates_desc.append(issue_date)
            else:
                if long_stub and len(dates_desc) >= 2:
                    dates_desc.pop()
                dates_desc.append(issue_date)
            break
        dates_desc.append(prev_d)
        k += 1
    dates_desc.reverse()
    return dates_desc


def _generate_forward_dates(
    start_date: date,
    maturity: date,
    step_months: int,
    *,
    eom: bool,
    long_stub: bool,
) -> list[date]:
    dates: list[date] = [start_date]
    k = 1
    while True:
        next_d = add_months(start_date, k * step_months, end_of_month=eom)
        if next_d >= maturity:
            if next_d == maturity:
                dates.append(maturity)
            else:
                if long_stub and len(dates) >= 2:
                    dates.pop()
                dates.append(maturity)
            break
        dates.append(next_d)
        k += 1
    return dates


def generate_schedule(
    issue_date: date,
    first_coupon_date: date | None,
    maturity: date,
    freq: int,
    calendar: Calendar | None = None,
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
    end_of_month: bool = False,
    stub: StubType = StubType.STUB_SHORT_FIRST,
) -> list[Period]:
    """Generate a strictly increasing sequence of coupon ``Period`` objects.

    Accrual boundaries are unadjusted so periods tile ``[issue_date, maturity]``
    without gaps or overlaps; ``payment_date`` is adjusted using ``calendar`` and ``bdc``.
    """
    if maturity <= issue_date:
        raise ScheduleError(f"maturity ({maturity}) must be strictly after issue_date ({issue_date})")
    if freq not in (1, 2, 4, 12):
        raise ScheduleError(f"Unsupported coupon frequency: {freq}; expected one of 1, 2, 4, 12")

    cal: Calendar = calendar if calendar is not None else WeekendCalendar()
    step_months = 12 // freq

    if first_coupon_date is not None:
        if first_coupon_date <= issue_date or first_coupon_date > maturity:
            raise ScheduleError(
                f"first_coupon_date ({first_coupon_date}) must satisfy "
                f"issue_date ({issue_date}) < first_coupon_date <= maturity ({maturity})"
            )
        if first_coupon_date == maturity:
            unadjusted_dates = [issue_date, maturity]
        else:
            eom = end_of_month and _is_end_of_month(first_coupon_date)
            tail = _generate_forward_dates(
                first_coupon_date,
                maturity,
                step_months,
                eom=eom,
                long_stub=(stub == StubType.STUB_LONG_LAST),
            )
            unadjusted_dates = [issue_date, *tail]
    elif stub in (StubType.STUB_SHORT_LAST, StubType.STUB_LONG_LAST):
        eom = end_of_month and _is_end_of_month(issue_date)
        unadjusted_dates = _generate_forward_dates(
            issue_date,
            maturity,
            step_months,
            eom=eom,
            long_stub=(stub == StubType.STUB_LONG_LAST),
        )
    else:
        eom = end_of_month and _is_end_of_month(maturity)
        unadjusted_dates = _generate_backward_dates(
            issue_date,
            maturity,
            step_months,
            eom=eom,
            long_stub=(stub == StubType.STUB_LONG_FIRST),
        )

    periods: list[Period] = []
    for i in range(len(unadjusted_dates) - 1):
        start_d = unadjusted_dates[i]
        end_d = unadjusted_dates[i + 1]
        if end_d <= start_d:
            raise ScheduleError(f"Non-increasing period generated: {start_d} -> {end_d}")
        pay_d = cal.adjust(end_d, bdc)
        periods.append(
            Period(
                accrual_start=start_d,
                accrual_end=end_d,
                payment_date=pay_d,
                unadjusted_end=end_d,
            )
        )

    return periods
