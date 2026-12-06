"""Unit tests for day-count conventions (T1.1)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import pytest

from yubi_bond.config import ctx
from yubi_bond.daycount import DayCount, DayCountError, day_count, year_fraction


@pytest.mark.unit
def test_date_order_validation() -> None:
    with pytest.raises(DayCountError):
        year_fraction(date(2025, 6, 1), date(2025, 5, 1), DayCount.ACT_365F)
    with pytest.raises(DayCountError):
        day_count(date(2025, 6, 1), date(2025, 5, 1), DayCount.ACT_360)


@pytest.mark.unit
def test_zero_length_period_returns_zero() -> None:
    d = date(2025, 3, 15)
    for conv in DayCount:
        if conv == DayCount.ACT_ACT_ICMA:
            assert (
                year_fraction(
                    d,
                    d,
                    conv,
                    ref_start=date(2025, 1, 1),
                    ref_end=date(2025, 7, 1),
                    freq=2,
                )
                == Decimal("0")
            )
        else:
            assert year_fraction(d, d, conv) == Decimal("0")
        assert day_count(d, d, conv) == 0


@pytest.mark.unit
def test_act_360_and_act_365f() -> None:
    d1, d2 = date(2024, 1, 1), date(2024, 7, 1)  # 2024 is leap year: 31+29+31+30+31+30 = 182
    assert day_count(d1, d2, DayCount.ACT_360) == 182
    with localcontext(ctx()):
        assert year_fraction(d1, d2, DayCount.ACT_360) == Decimal(182) / Decimal(360)
        assert year_fraction(d1, d2, DayCount.ACT_365F) == Decimal(182) / Decimal(365)


@pytest.mark.unit
def test_act_act_isda_leap_and_year_boundary() -> None:
    # Source: ISDA 2006 Section 4.16(b) definition (split across 2024 leap & 2025 non-leap).
    # 2024-07-01 to 2025-07-01:
    # 2024 has 184 days from Jul 1 to Dec 31 inclusive -> (2025-01-01 - 2024-07-01) = 184 / 366
    # 2025 has 181 days from Jan 1 to Jul 1 -> (2025-07-01 - 2025-01-01) = 181 / 365
    d1, d2 = date(2024, 7, 1), date(2025, 7, 1)
    with localcontext(ctx()):
        expected = Decimal(184) / Decimal(366) + Decimal(181) / Decimal(365)
        assert year_fraction(d1, d2, DayCount.ACT_ACT_ISDA) == expected

        # Multi-year span including a full intermediate year (2024)
        d3, d4 = date(2023, 12, 1), date(2025, 2, 1)
        expected_multi = (
            Decimal(31) / Decimal(365) + Decimal(1) + Decimal(31) / Decimal(365)
        )
        assert year_fraction(d3, d4, DayCount.ACT_ACT_ISDA) == expected_multi


@pytest.mark.unit
def test_act_act_icma() -> None:
    # Semi-annual bond period: 2025-01-15 to 2025-07-15 (181 days), settled 2025-04-15 (90 days).
    ref_s, ref_e = date(2025, 1, 15), date(2025, 7, 15)
    yf = year_fraction(
        ref_s,
        date(2025, 4, 15),
        DayCount.ACT_ACT_ICMA,
        ref_start=ref_s,
        ref_end=ref_e,
        freq=2,
    )
    with localcontext(ctx()):
        assert yf == Decimal(90) / (Decimal(2) * Decimal(181))

    # Full period gives 1 / freq = 0.5
    assert year_fraction(
        ref_s, ref_e, DayCount.ACT_ACT_ICMA, ref_start=ref_s, ref_end=ref_e, freq=2
    ) == Decimal("0.5")

    with pytest.raises(DayCountError):
        year_fraction(ref_s, ref_e, DayCount.ACT_ACT_ICMA)


@pytest.mark.unit
def test_thirty_360_variants_isda_examples() -> None:
    # Source: ISDA 2006 / EMU & Swaps 30/360 examples (month-ends & Feb 28/29).
    # 1) 2024-01-31 to 2024-03-31:
    # 30/360 US: d1=31->30, d2=31 & d1==30 -> d2=30 => 30*(3-1) + (30-30) = 60 days
    assert day_count(date(2024, 1, 31), date(2024, 3, 31), DayCount.THIRTY_360_US) == 60
    # 2) 2024-01-30 to 2024-03-31:
    # 30/360 US: d1=30, d2=31 & d1==30 -> d2=30 => 60 days
    assert day_count(date(2024, 1, 30), date(2024, 3, 31), DayCount.THIRTY_360_US) == 60
    # 3) 2024-01-29 to 2024-03-31:
    # 30/360 US: d1=29 (<30), so d2 stays 31 => 30*2 + (31-29) = 62 days
    assert day_count(date(2024, 1, 29), date(2024, 3, 31), DayCount.THIRTY_360_US) == 62
    # 30E/360: d2=31->30 regardless of d1 => 30*2 + (30-29) = 61 days
    assert day_count(date(2024, 1, 29), date(2024, 3, 31), DayCount.THIRTY_E_360) == 61

    # 4) 30E/360 ISDA Feb end-of-month handling (leap year 2024-02-29 vs non-leap 2025-02-28)
    # Not termination: Feb 29 -> 30, Feb 28 -> 30 => 360 days
    assert (
        day_count(
            date(2024, 2, 29),
            date(2025, 2, 28),
            DayCount.THIRTY_E_360_ISDA,
            is_termination=False,
        )
        == 360
    )
    # Termination date on Feb 28 2025: d1(Feb 29)->30, d2(Feb 28) stays 28 => 358 days
    assert (
        day_count(
            date(2024, 2, 29),
            date(2025, 2, 28),
            DayCount.THIRTY_E_360_ISDA,
            is_termination=True,
        )
        == 358
    )
