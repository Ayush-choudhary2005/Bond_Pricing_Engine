"""Reference (Decimal) vs Fast (NumPy float64) parity suite (T7.3)."""

from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal

import pytest

from yubi_bond.daycount import DayCount
from yubi_bond.fast.batch import BatchItem, run_batch
from yubi_bond.models import CouponType, PriceType, TermSheet, YieldConvention
from yubi_bond.reference.risk import analytic_risk
from yubi_bond.reference.yield_solver import yield_from_price


@pytest.mark.parity
def test_reference_vs_fast_parity_2000_bonds() -> None:
    rng = random.Random(2026)
    day_counts = list(DayCount)
    yield_convs = list(YieldConvention)
    freqs = [1, 2, 4, 12]

    items_risk: list[BatchItem] = []
    bonds: list[tuple[TermSheet, date, Decimal, YieldConvention]] = []

    for i in range(2000):
        is_zero = (i % 5 == 0)
        freq = rng.choice(freqs)
        dc = rng.choice(day_counts)
        yc = rng.choice(yield_convs)
        issue = date(2020, 1, 1) + timedelta(days=rng.randint(0, 1000))
        mat = issue + timedelta(days=rng.randint(120, 365 * 15))
        settle = issue + timedelta(days=rng.randint(0, (mat - issue).days - 1))
        coupon = Decimal("0") if is_zero else Decimal(str(round(rng.uniform(0.01, 0.12), 4)))

        ts = TermSheet(
            isin=f"PAR{i}",
            face_value="100",
            coupon_rate=coupon,
            coupon_type=CouponType.ZERO if is_zero else CouponType.FIXED,
            frequency=freq,
            day_count=dc,
            issue_date=issue,
            maturity_date=mat,
        )
        y = Decimal(str(round(rng.uniform(-0.01, 0.25), 6)))
        bonds.append((ts, settle, y, yc))
        items_risk.append(BatchItem(ts, settle, yield_rate=float(y), yield_convention=yc.value))

    fast_risk = run_batch(items_risk, mode="price_risk", workers=1)

    max_rel_dirty = 0.0
    max_rel_clean = 0.0
    max_rel_dur = 0.0
    max_rel_conv = 0.0
    max_abs_yield = 0.0

    items_yield: list[BatchItem] = []
    ref_prices: list[Decimal] = []

    for idx, (ts, settle, y, yc) in enumerate(bonds):
        ref = analytic_risk(ts, settle, y, yc)
        fst = fast_risk[idx]
        assert fst.ok, f"Fast failed at {idx}: {fst.error_message}"

        r_dirty = float(ref.dirty_price)
        r_clean = float(ref.clean_price)
        r_dur = float(ref.modified_duration)
        r_conv = float(ref.convexity)

        rel_dirty = abs(fst.dirty_price - r_dirty) / max(abs(r_dirty), 1e-12)  # type: ignore[operator]
        rel_clean = abs(fst.clean_price - r_clean) / max(abs(r_clean), 1e-12)  # type: ignore[operator]
        rel_dur = abs(fst.modified_duration - r_dur) / max(abs(r_dur), 1e-12)  # type: ignore[operator]
        rel_conv = abs(fst.convexity - r_conv) / max(abs(r_conv), 1e-12)  # type: ignore[operator]

        max_rel_dirty = max(max_rel_dirty, rel_dirty)
        max_rel_clean = max(max_rel_clean, rel_clean)
        max_rel_dur = max(max_rel_dur, rel_dur)
        max_rel_conv = max(max_rel_conv, rel_conv)

        assert rel_dirty <= 1e-9, f"Dirty parity failed at {idx}: {rel_dirty}"
        assert rel_clean <= 1e-9, f"Clean parity failed at {idx}: {rel_clean}"
        assert rel_dur <= 1e-8, f"Duration parity failed at {idx}: {rel_dur}"
        assert rel_conv <= 1e-7, f"Convexity parity failed at {idx}: {rel_conv}"

        items_yield.append(
            BatchItem(
                ts,
                settle,
                price=float(ref.clean_price),
                price_type="clean",
                yield_convention=yc.value,
            )
        )
        ref_prices.append(ref.clean_price)

    fast_yields = run_batch(items_yield, mode="yield", workers=1)
    for idx in range(0, len(bonds), 10):  # check 200 yield solves against reference solver
        ts, settle, _y, yc = bonds[idx]
        ref_y = yield_from_price(ts, settle, ref_prices[idx], PriceType.CLEAN, yc)
        fst_y = fast_yields[idx]
        assert fst_y.ok
        abs_y = abs((fst_y.yield_rate or 0.0) - float(ref_y.yield_))
        max_abs_yield = max(max_abs_yield, abs_y)
        assert abs_y <= 1e-9, f"Yield parity failed at {idx}: {abs_y}"

    print(
        f"\nParity worst-case errors (2000 bonds): "
        f"dirty={max_rel_dirty:.3e}, clean={max_rel_clean:.3e}, "
        f"mod_dur={max_rel_dur:.3e}, conv={max_rel_conv:.3e}, yield={max_abs_yield:.3e}"
    )
