"""Adversarial, robustness, anti-hardcoding, and no-float-in-reference tests (T9.4)."""

from __future__ import annotations

import ast
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from yubi_bond.daycount import DayCount
from yubi_bond.fast.batch import BatchItem, run_batch
from yubi_bond.models import PriceType, TermSheet, YieldConvention
from yubi_bond.reference.pricing import price_from_yield
from yubi_bond.reference.yield_solver import yield_from_price
from yubi_bond.schedule import StubType


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"face_value": "NaN"},
        {"face_value": "inf"},
        {"face_value": "-100"},
        {"frequency": 0},
        {"coupon_rate": "not_a_number"},
        {"issue_date": date(2028, 1, 1), "maturity_date": date(2025, 1, 1)},
    ],
)
def test_malformed_inputs_fail_with_validation_error(bad_kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {
        "isin": "ADV_BAD",
        "face_value": "100",
        "coupon_rate": "0.05",
        "frequency": 2,
        "issue_date": date(2024, 1, 1),
        "maturity_date": date(2026, 1, 1),
    }
    base.update(bad_kwargs)
    with pytest.raises(ValidationError):
        TermSheet.model_validate(base)


@pytest.mark.unit
def test_huge_batch_with_5_percent_corrupted_rows() -> None:
    good_ts = TermSheet(
        isin="GOOD",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
    )
    items: list[BatchItem] = []
    for i in range(2000):
        if i % 20 == 0:
            # 5% corrupted rows (mixed bad yields, bad dates, bad term sheets)
            if i % 60 == 0:
                items.append(BatchItem({"isin": "CORRUPT", "frequency": 99}, date(2025, 1, 1), yield_rate=0.05))
            elif i % 40 == 0:
                items.append(BatchItem(good_ts, date(2035, 1, 1), yield_rate=0.05))
            else:
                items.append(BatchItem(good_ts, date(2025, 4, 10), yield_rate=float("nan")))
        else:
            items.append(BatchItem(good_ts, date(2025, 4, 10), yield_rate=0.055))

    results = run_batch(items, mode="price_risk", workers=1)
    assert len(results) == 2000
    ok_rows = [r for r in results if r.ok]
    bad_rows = [r for r in results if not r.ok]
    assert len(ok_rows) == 1900
    assert len(bad_rows) == 100


@pytest.mark.unit
def test_out_of_sample_conventions_not_in_sample_data() -> None:
    # Monthly 30E/360_ISDA with ex-coupon window and long last stub + simple/continuous yields
    ts = TermSheet(
        isin="OOS1",
        face_value="500",
        coupon_rate="0.0525",
        frequency=12,
        day_count=DayCount.THIRTY_E_360_ISDA,
        issue_date=date(2024, 1, 10),
        first_coupon_date=date(2024, 2, 15),
        maturity_date=date(2027, 5, 1),
        stub=StubType.STUB_LONG_LAST,
        ex_coupon_days=5,
    )
    for offset in (10, 45, 200):
        settle = ts.issue_date + timedelta(days=offset)
        for yc in (YieldConvention.SIMPLE, YieldConvention.CONTINUOUS, YieldConvention.ANNUAL):
            p = price_from_yield(ts, settle, Decimal("0.048"), yc)
            yr = yield_from_price(ts, settle, p.clean, PriceType.CLEAN, yc)
            assert abs(yr.yield_ - Decimal("0.048")) < Decimal("1e-11")


@pytest.mark.unit
def test_no_float_in_reference_and_no_hardcoded_tables() -> None:
    ref_dir = Path("src/yubi_bond/reference")
    for py_file in sorted(ref_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                pytest.fail(f"Float literal {node.value} found in reference module {py_file}")
            if isinstance(node, ast.Name) and node.id == "float":
                pytest.fail(f"float() call/type found in reference module {py_file}")

    # Anti-hardcoding guard: no large (>20 element) numeric dict/list literals in src/yubi_bond/
    src_dir = Path("src/yubi_bond")
    for py_file in sorted(src_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.List, ast.Dict, ast.Tuple)):
                elts = node.values if isinstance(node, ast.Dict) else node.elts
                if len(elts) > 20 and all(
                    isinstance(e, ast.Constant) and isinstance(e.value, (int, float))
                    for e in elts
                ):
                    pytest.fail(f"Suspicious large numeric literal table in {py_file}")
