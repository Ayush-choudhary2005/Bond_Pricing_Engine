"""Business-day conventions and calendar implementations."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from datetime import date, timedelta
from enum import Enum
from pathlib import Path
from typing import Protocol, runtime_checkable


class BusinessDayConvention(str, Enum):
    """Supported business-day adjustment conventions."""

    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"
    UNADJUSTED = "unadjusted"


@runtime_checkable
class Calendar(Protocol):
    """Protocol for business-day calendars."""

    def is_business_day(self, d: date) -> bool:
        """Return True if ``d`` is a business day."""
        ...

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust ``d`` according to ``convention``."""
        ...

    def add_business_days(self, d: date, n: int) -> date:
        """Shift ``d`` by ``n`` business days (positive, negative, or zero)."""
        ...


class _BaseCalendar:
    """Shared adjustment and business-day arithmetic for concrete calendars."""

    def is_business_day(self, d: date) -> bool:
        raise NotImplementedError

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        if convention == BusinessDayConvention.UNADJUSTED:
            return d
        if self.is_business_day(d):
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.PRECEDING:
            cur = d
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        raise ValueError(f"Unsupported business-day convention: {convention}")

    def add_business_days(self, d: date, n: int) -> date:
        if n == 0:
            return d
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = d
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur


class WeekendCalendar(_BaseCalendar):
    """Calendar treating Saturday (5) and Sunday (6) as non-business days."""

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5


class HolidayCalendar(_BaseCalendar):
    """Weekend calendar augmented with an explicit set of holiday dates."""

    def __init__(self, holidays: Iterable[date] = (), *, include_weekends: bool = True) -> None:
        self.holidays: frozenset[date] = frozenset(holidays)
        self.include_weekends = include_weekends

    @classmethod
    def from_json(cls, path: str | Path) -> HolidayCalendar:
        """Load holiday ISO dates (``YYYY-MM-DD``) from a JSON file.

        Accepts either a JSON list of date strings or ``{"holidays": [...]}``.
        """
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        items = raw["holidays"] if isinstance(raw, dict) else raw
        parsed = [date.fromisoformat(str(item)) for item in items]
        return cls(parsed)

    def is_business_day(self, d: date) -> bool:
        if self.include_weekends and d.weekday() >= 5:
            return False
        return d not in self.holidays


class JointCalendar(_BaseCalendar):
    """Union of multiple calendars: a day is a business day iff all agree."""

    def __init__(self, calendars: Sequence[Calendar]) -> None:
        if not calendars:
            raise ValueError("JointCalendar requires at least one calendar")
        self.calendars: tuple[Calendar, ...] = tuple(calendars)

    def is_business_day(self, d: date) -> bool:
        return all(cal.is_business_day(d) for cal in self.calendars)


def resolve_calendar(spec: str | Path | Calendar) -> Calendar:
    """Resolve a calendar identifier (``'weekend'`` or JSON path) to a Calendar."""
    if isinstance(spec, _BaseCalendar) or (
        not isinstance(spec, (str, Path)) and isinstance(spec, Calendar)
    ):
        return spec
    spec_str = str(spec).strip()
    if spec_str.lower() in ("weekend", "default", ""):
        return WeekendCalendar()
    return HolidayCalendar.from_json(spec_str)
