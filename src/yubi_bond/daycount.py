"""Day-count conventions implemented with exact Decimal arithmetic."""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal, localcontext
from enum import Enum

from yubi_bond.config import ZERO, ctx


class DayCountError(ValueError):
    """Raised on invalid dates or missing reference period for day-count calculations."""


class DayCount(str, Enum):
    """Supported bond and money-market day-count conventions."""

    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360_ISDA"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"


def _is_last_day_of_feb(d: date) -> bool:
    if d.month != 2:
        return False
    return d.day == (29 if calendar.isleap(d.year) else 28)


def _days_in_year(year: int) -> int:
    return 366 if calendar.isleap(year) else 365


def _thirty_360_days(
    d1: date,
    d2: date,
    convention: DayCount,
    *,
    is_termination: bool = False,
) -> int:
    y1, m1, day1 = d1.year, d1.month, d1.day
    y2, m2, day2 = d2.year, d2.month, d2.day

    if convention == DayCount.THIRTY_360_US:
        # ISDA 2006 Section 4.16(f) Bond Basis
        if day1 == 31:
            day1 = 30
        if day2 == 31 and day1 == 30:
            day2 = 30
    elif convention == DayCount.THIRTY_E_360:
        # ISDA 2006 Section 4.16(g) Eurobond Basis
        if day1 == 31:
            day1 = 30
        if day2 == 31:
            day2 = 30
    elif convention == DayCount.THIRTY_E_360_ISDA:
        # ISDA 2006 Section 4.16(h)
        if day1 == 31 or _is_last_day_of_feb(d1):
            day1 = 30
        if day2 == 31 or (_is_last_day_of_feb(d2) and not is_termination):
            day2 = 30
    else:
        raise DayCountError(f"Not a 30/360 convention: {convention}")

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)


def day_count(
    d1: date,
    d2: date,
    convention: DayCount,
    *,
    is_termination: bool = False,
) -> int:
    """Return the integer day count from ``d1`` to ``d2`` under ``convention``."""
    if d2 < d1:
        raise DayCountError(f"End date {d2} precedes start date {d1}")
    if d1 == d2:
        return 0
    if convention in (
        DayCount.THIRTY_360_US,
        DayCount.THIRTY_E_360,
        DayCount.THIRTY_E_360_ISDA,
    ):
        return _thirty_360_days(d1, d2, convention, is_termination=is_termination)
    return (d2 - d1).days


def year_fraction(
    d1: date,
    d2: date,
    convention: DayCount,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int | None = None,
    is_termination: bool = False,
) -> Decimal:
    """Compute exact Decimal year fraction between ``d1`` and ``d2``."""
    if d2 < d1:
        raise DayCountError(f"End date {d2} precedes start date {d1}")
    if d1 == d2:
        return ZERO

    with localcontext(ctx()):
        if convention in (
            DayCount.THIRTY_360_US,
            DayCount.THIRTY_E_360,
            DayCount.THIRTY_E_360_ISDA,
        ):
            days = _thirty_360_days(d1, d2, convention, is_termination=is_termination)
            return Decimal(days) / Decimal(360)

        if convention == DayCount.ACT_360:
            return Decimal((d2 - d1).days) / Decimal(360)

        if convention == DayCount.ACT_365F:
            return Decimal((d2 - d1).days) / Decimal(365)

        if convention == DayCount.ACT_ACT_ISDA:
            if d1.year == d2.year:
                return Decimal((d2 - d1).days) / Decimal(_days_in_year(d1.year))
            first_year_end = date(d1.year + 1, 1, 1)
            last_year_start = date(d2.year, 1, 1)
            part1 = Decimal((first_year_end - d1).days) / Decimal(_days_in_year(d1.year))
            full_years = Decimal(d2.year - d1.year - 1)
            part2 = Decimal((d2 - last_year_start).days) / Decimal(_days_in_year(d2.year))
            return part1 + full_years + part2

        if convention == DayCount.ACT_ACT_ICMA:
            if ref_start is None or ref_end is None or freq is None:
                raise DayCountError(
                    "ACT/ACT ICMA requires ref_start, ref_end, and freq"
                )
            if ref_end <= ref_start:
                raise DayCountError(
                    f"ref_end ({ref_end}) must be strictly after ref_start ({ref_start})"
                )
            if freq not in (1, 2, 4, 12):
                raise DayCountError(f"Unsupported coupon frequency for ICMA: {freq}")
            denom = Decimal(freq) * Decimal((ref_end - ref_start).days)
            return Decimal((d2 - d1).days) / denom

        raise DayCountError(f"Unsupported day-count convention: {convention}")
