"""Unit tests for the batch engine, caching, error isolation, and worker determinism (T7.2)."""

from __future__ import annotations

from datetime import date

import pytest

from yubi_bond.daycount import DayCount
from yubi_bond.fast.batch import BatchItem, cache_stats, clear_cache, run_batch
from yubi_bond.models import TermSheet


@pytest.mark.unit
def test_batch_error_isolation_and_order_preservation() -> None:
    clear_cache()
    good1 = TermSheet(
        isin="G1",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
    )
    good2 = TermSheet(
        isin="G2",
        face_value="100",
        coupon_rate="0.05",
        frequency=2,
        day_count=DayCount.THIRTY_360_US,
        issue_date=date(2024, 3, 1),
        maturity_date=date(2028, 3, 1),
    )

    items = [
        BatchItem(good1, date(2025, 4, 10), yield_rate=0.055),
        # Bad term sheet dict
        BatchItem({"isin": "BAD_TS", "issue_date": "2026-01-01", "maturity_date": "2024-01-01"}, date(2025, 1, 1), yield_rate=0.05),
        # Bad settlement (>= maturity)
        BatchItem(good1, date(2029, 1, 15), yield_rate=0.05),
        # Domain error yield
        BatchItem(good2, date(2025, 4, 10), yield_rate=-2.5),
        BatchItem(good2, date(2025, 4, 10), yield_rate=0.05),
    ]

    res = run_batch(items, mode="price_risk", workers=1)
    assert [r.index for r in res] == [0, 1, 2, 3, 4]
    assert res[0].ok and res[0].isin == "G1"
    assert not res[1].ok and res[1].error_code == "INVALID_TERM_SHEET"
    assert not res[2].ok and res[2].error_code == "SETTLEMENT_ERROR"
    assert not res[3].ok and res[3].error_code == "DOMAIN_ERROR"
    assert res[4].ok and res[4].isin == "G2"

    stats = cache_stats()
    assert stats["hits"] >= 1
    assert stats["misses"] >= 1


@pytest.mark.unit
def test_batch_determinism_across_worker_counts() -> None:
    items = [
        BatchItem(
            TermSheet(
                isin=f"B{i}",
                face_value="100",
                coupon_rate=f"0.0{(i % 8) + 2}",
                frequency=2,
                issue_date=date(2024, 1, 15),
                maturity_date=date(2029 + (i % 5), 1, 15),
            ),
            date(2025, 4, 10),
            yield_rate=0.04 + 0.001 * (i % 10),
        )
        for i in range(40)
    ]

    r1 = run_batch(items, mode="price_risk", workers=1)
    r2 = run_batch(items, mode="price_risk", workers=2)
    assert r1 == r2
