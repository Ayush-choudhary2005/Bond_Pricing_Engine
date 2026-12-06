"""Comprehensive invariant tests (T9.1: all 13 mathematical and financial invariants)."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date, timedelta
from decimal import Decimal, localcontext

import pytest

from yubi_bond.cashflows import build_cashflows, slice_cashflows_for_settlement
from yubi_bond.config import ctx
from yubi_bond.daycount import DayCount, year_fraction
from yubi_bond.fast.batch import BatchItem, run_batch
from yubi_bond.models import PriceType, TermSheet, YieldConvention
from yubi_bond.reference.pricing import price_from_yield
from yubi_bond.reference.risk import analytic_risk
from yubi_bond.reference.yield_solver import YieldSolverError, yield_from_price
from yubi_bond.schedule import generate_schedule


def _sample_fixed(dc: DayCount = DayCount.ACT_ACT_ICMA) -> TermSheet:
    return TermSheet(
        isin="INV1",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        day_count=dc,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
    )


@pytest.mark.invariant
def test_invariant_01_par_at_coupon_date() -> None:
    for dc in (DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_US, DayCount.THIRTY_E_360):
        ts = _sample_fixed(dc)
        res = price_from_yield(ts, date(2025, 1, 15), Decimal("0.06"))
        assert abs(res.clean - Decimal("100")) < Decimal("1e-30")


@pytest.mark.invariant
def test_invariant_02_round_trip_price_yield_price() -> None:
    ts = _sample_fixed()
    settle = date(2025, 4, 10)
    for y in [Decimal("-0.01"), Decimal("0"), Decimal("0.055"), Decimal("0.20")]:
        p1 = price_from_yield(ts, settle, y)
        yr = yield_from_price(ts, settle, p1.clean, PriceType.CLEAN)
        p2 = price_from_yield(ts, settle, yr.yield_)
        rel = abs(p2.clean - p1.clean) / abs(p1.clean)
        assert rel < Decimal("1e-12")


@pytest.mark.invariant
def test_invariant_03_monotonicity_in_yield() -> None:
    ts = _sample_fixed()
    settle = date(2025, 4, 10)
    yields = [Decimal("-0.02"), Decimal("0.0"), Decimal("0.03"), Decimal("0.06"), Decimal("0.15")]
    prices = [price_from_yield(ts, settle, y).dirty for y in yields]
    for i in range(len(prices) - 1):
        assert prices[i] > prices[i + 1]


@pytest.mark.invariant
def test_invariant_04_convexity_positive() -> None:
    ts = _sample_fixed()
    settle = date(2025, 4, 10)
    for y in [Decimal("0.0"), Decimal("0.05"), Decimal("0.12")]:
        rk = analytic_risk(ts, settle, y)
        assert rk.convexity > Decimal("0")


@pytest.mark.invariant
def test_invariant_05_clean_plus_accrued_equals_dirty() -> None:
    ts = _sample_fixed(DayCount.THIRTY_360_US)
    with localcontext(ctx()):
        for offset in (0, 30, 90, 150, 181, 365):
            settle = ts.issue_date + timedelta(days=offset)
            res = price_from_yield(ts, settle, Decimal("0.055"))
            assert abs((res.clean + res.accrued) - res.dirty) < Decimal("1e-36")


@pytest.mark.invariant
def test_invariant_06_pull_to_par_on_coupon_dates() -> None:
    ts = _sample_fixed(DayCount.ACT_ACT_ICMA)
    sched = generate_schedule(ts.issue_date, None, ts.maturity_date, ts.frequency)
    for p in sched[:-1]:
        res = price_from_yield(ts, p.accrual_start, ts.coupon_rate)
        assert abs(res.clean - Decimal("100")) < Decimal("1e-30")


@pytest.mark.invariant
def test_invariant_07_accrued_bounds() -> None:
    ts = _sample_fixed(DayCount.ACT_ACT_ICMA)
    periodic_coupon = Decimal("3")  # 100 * 0.06 / 2
    for offset in range(0, 180, 15):
        settle = ts.issue_date + timedelta(days=offset)
        sc = slice_cashflows_for_settlement(ts, settle)
        assert Decimal("0") <= sc.accrued_interest <= periodic_coupon


@pytest.mark.invariant
def test_invariant_08_cashflow_conservation() -> None:
    ts = _sample_fixed(DayCount.ACT_365F)
    flows = build_cashflows(ts)
    assert sum(cf.principal for cf in flows) == ts.face_value
    with localcontext(ctx()):
        expected_interest = sum(
            ts.face_value
            * ts.coupon_rate
            * year_fraction(
                cf.accrual_start,  # type: ignore[arg-type]
                cf.accrual_end,  # type: ignore[arg-type]
                ts.day_count,
                is_termination=(i == len(flows) - 1),
            )
            for i, cf in enumerate(flows)
        )
        assert abs(sum(cf.interest for cf in flows) - expected_interest) < Decimal("1e-35")


@pytest.mark.invariant
def test_invariant_09_schedule_integrity() -> None:
    ts = _sample_fixed()
    sched = generate_schedule(ts.issue_date, None, ts.maturity_date, ts.frequency)
    assert sched[0].accrual_start == ts.issue_date
    assert sched[-1].unadjusted_end == ts.maturity_date
    for i, p in enumerate(sched):
        assert p.accrual_end > p.accrual_start
        if i > 0:
            assert p.accrual_start == sched[i - 1].accrual_end


@pytest.mark.invariant
def test_invariant_10_determinism() -> None:
    ts = _sample_fixed()
    items = [BatchItem(ts, date(2025, 4, 10), yield_rate=0.055) for _ in range(20)]
    r1 = json.dumps([asdict(r) for r in run_batch(items, workers=1)], sort_keys=True)
    r2 = json.dumps([asdict(r) for r in run_batch(items, workers=2)], sort_keys=True)
    assert r1 == r2


@pytest.mark.invariant
def test_invariant_11_parity_fast_vs_reference() -> None:
    ts = _sample_fixed()
    settle = date(2025, 4, 10)
    y = Decimal("0.055")
    ref = price_from_yield(ts, settle, y)
    fst = run_batch([BatchItem(ts, settle, yield_rate=float(y))], mode="price")[0]
    assert fst.ok
    rel = abs((fst.clean_price or 0.0) - float(ref.clean)) / float(ref.clean)
    assert rel <= 1e-12


@pytest.mark.invariant
def test_invariant_12_derivative_consistency() -> None:
    ts = _sample_fixed()
    settle = date(2025, 4, 10)
    y = Decimal("0.055")
    dy = Decimal("0.0001")
    rk = analytic_risk(ts, settle, y)
    with localcontext(ctx()):
        p0 = price_from_yield(ts, settle, y).dirty
        p_up = price_from_yield(ts, settle, y + dy).dirty
        p_dn = price_from_yield(ts, settle, y - dy).dirty
        fd_dur = -(p_up - p_dn) / (Decimal("2") * dy * p0)
        fd_conv = (p_up - Decimal("2") * p0 + p_dn) / (dy * dy * p0)
    assert abs(rk.modified_duration - fd_dur) < Decimal("1e-5")
    assert abs(rk.convexity - fd_conv) < Decimal("1e-3")


@pytest.mark.invariant
def test_invariant_13_solver_safety() -> None:
    ts = _sample_fixed()
    settle = date(2025, 4, 10)
    with pytest.raises(YieldSolverError):
        yield_from_price(ts, settle, Decimal("-5"), PriceType.CLEAN)
    with pytest.raises(YieldSolverError):
        yield_from_price(ts, settle, Decimal("1e200"), PriceType.DIRTY)

    res = yield_from_price(ts, settle, Decimal("95"), PriceType.CLEAN, YieldConvention.PERIODIC)
    assert res.converged
    assert Decimal("1") + res.yield_ / Decimal(ts.frequency) > Decimal("0")
