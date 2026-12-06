"""Unit and seeded round-trip tests for the reference yield solver (T3.2)."""

from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal

import pytest

from yubi_bond.daycount import DayCount
from yubi_bond.models import CouponType, PriceType, TermSheet, YieldConvention
from yubi_bond.reference.pricing import price_from_yield
from yubi_bond.reference.yield_solver import YieldSolverError, yield_from_price


@pytest.mark.unit
def test_yield_solver_basic_and_negative_and_high() -> None:
    ts = TermSheet(
        isin="YS1",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2030, 1, 15),
    )
    settle = date(2025, 3, 20)
    for y_true in [Decimal("-0.05"), Decimal("0"), Decimal("0.06"), Decimal("0.50"), Decimal("2.5")]:
        p_res = price_from_yield(ts, settle, y_true, YieldConvention.PERIODIC)
        y_res = yield_from_price(ts, settle, p_res.clean, PriceType.CLEAN, YieldConvention.PERIODIC)
        assert y_res.converged
        assert abs(y_res.yield_ - y_true) < Decimal("1e-12")


@pytest.mark.unit
def test_yield_solver_rejects_invalid_prices() -> None:
    ts = TermSheet(
        isin="YSBAD",
        face_value="100",
        coupon_rate="0.05",
        frequency=2,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
    )
    settle = date(2024, 7, 15)
    with pytest.raises(YieldSolverError):
        yield_from_price(ts, settle, Decimal("0"), PriceType.DIRTY)
    with pytest.raises(YieldSolverError):
        yield_from_price(ts, settle, Decimal("-10"), PriceType.CLEAN)
    with pytest.raises(YieldSolverError):
        yield_from_price(ts, settle, Decimal("1e100"), PriceType.DIRTY)


@pytest.mark.unit
def test_yield_roundtrip_1000_seeded_random_bonds() -> None:
    rng = random.Random(42)
    day_counts = list(DayCount)
    yield_convs = list(YieldConvention)
    freqs = [1, 2, 4, 12]

    for i in range(1000):
        is_zero = (i % 5 == 0)
        freq = rng.choice(freqs)
        dc = rng.choice(day_counts)
        yc = rng.choice(yield_convs)
        issue = date(2020, 1, 1) + timedelta(days=rng.randint(0, 1000))
        mat = issue + timedelta(days=rng.randint(180, 365 * 15))
        settle = issue + timedelta(days=rng.randint(0, (mat - issue).days - 1))
        coupon = Decimal("0") if is_zero else Decimal(str(round(rng.uniform(0.0, 0.12), 4)))

        ts = TermSheet(
            isin=f"RND{i}",
            face_value="100",
            coupon_rate=coupon,
            coupon_type=CouponType.ZERO if is_zero else CouponType.FIXED,
            frequency=freq,
            day_count=dc,
            issue_date=issue,
            maturity_date=mat,
        )

        # Pick yields within safe domain for all conventions
        y_true = Decimal(str(round(rng.uniform(-0.02, 0.40), 6)))
        p_res = price_from_yield(ts, settle, y_true, yc)
        if p_res.clean <= Decimal("0.01"):
            continue
        y_res = yield_from_price(ts, settle, p_res.clean, PriceType.CLEAN, yc)
        assert y_res.converged
        assert abs(y_res.yield_ - y_true) < Decimal("1e-11"), (
            f"Bond {i} ({dc}, {yc}, zero={is_zero}): {y_res.yield_} vs {y_true}"
        )
