"""Unit tests for market-data ingestion and validation (T5.3)."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from yubi_bond.curves import CurveError, load_curve_csv, load_curve_json


@pytest.mark.unit
def test_load_valid_curve_json_and_csv(tmp_path: Path) -> None:
    jpath = tmp_path / "curve.json"
    jpath.write_text(
        json.dumps(
            {
                "reference_date": "2025-01-15",
                "quote_type": "par",
                "freq": 2,
                "nodes": [
                    {"date": "2025-07-15", "rate": "0.04"},
                    {"date": "2026-01-15", "rate": "0.045"},
                ],
            }
        ),
        encoding="utf-8",
    )
    c1 = load_curve_json(jpath, as_of=date(2025, 1, 16), max_age_days=5)
    assert len(c1.dates) == 2

    cpath = tmp_path / "curve.csv"
    cpath.write_text("date,rate\n2026-01-15,0.04\n2027-01-15,0.045\n", encoding="utf-8")
    c2 = load_curve_csv(cpath, date(2025, 1, 15))
    assert c2.zero_rate(date(2026, 1, 15)) == Decimal("0.04")


@pytest.mark.unit
def test_rejects_malformed_stale_duplicate_unsorted_and_negative_df(tmp_path: Path) -> None:
    # 1. NaN in CSV
    nan_csv = tmp_path / "nan.csv"
    nan_csv.write_text("date,rate\n2026-01-15,NaN\n", encoding="utf-8")
    with pytest.raises(CurveError):
        load_curve_csv(nan_csv, date(2025, 1, 15))

    # 2. Duplicate tenors
    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("date,rate\n2026-01-15,0.04\n2026-01-15,0.05\n", encoding="utf-8")
    with pytest.raises(CurveError):
        load_curve_csv(dup_csv, date(2025, 1, 15))

    # 3. Unsorted dates
    unsorted_csv = tmp_path / "unsorted.csv"
    unsorted_csv.write_text("date,rate\n2027-01-15,0.05\n2026-01-15,0.04\n", encoding="utf-8")
    with pytest.raises(CurveError):
        load_curve_csv(unsorted_csv, date(2025, 1, 15))

    # 4. Negative DF in JSON
    neg_df_json = tmp_path / "neg_df.json"
    neg_df_json.write_text(
        json.dumps(
            {
                "reference_date": "2025-01-15",
                "nodes": [{"date": "2026-01-15", "df": "-0.95"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CurveError):
        load_curve_json(neg_df_json)

    # 5. Stale curve
    stale_json = tmp_path / "stale.json"
    stale_json.write_text(
        json.dumps(
            {
                "reference_date": "2024-01-01",
                "nodes": [{"date": "2026-01-15", "rate": "0.05"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CurveError):
        load_curve_json(stale_json, as_of=date(2025, 1, 15), max_age_days=7)
