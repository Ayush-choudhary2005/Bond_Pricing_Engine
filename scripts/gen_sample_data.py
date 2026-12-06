"""Seeded generator for deterministic sample term sheets, curves, and order data."""

from __future__ import annotations

import csv
import json
import math
import random
from datetime import date, timedelta
from pathlib import Path

from yubi_bond.daycount import DayCount
from yubi_bond.models import AmortizationStep, CouponStep, CouponType, TermSheet


def generate_sample_data(out_dir: Path = Path("data/sample"), seed: int = 2026) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    settle = date(2025, 4, 10)

    # 1. Sample portfolio (25 diverse bonds: fixed, zero, step-up, amortizing)
    portfolio: list[dict[str, object]] = []
    dcs = [
        DayCount.ACT_ACT_ICMA,
        DayCount.ACT_ACT_ISDA,
        DayCount.THIRTY_360_US,
        DayCount.THIRTY_E_360,
        DayCount.ACT_365F,
        DayCount.ACT_360,
    ]
    for i in range(25):
        issue = date(2023, 1, 15) + timedelta(days=rng.randint(0, 365))
        mat = issue + timedelta(days=365 * rng.randint(3, 12))
        freq = rng.choice([1, 2, 4])
        dc = dcs[i % len(dcs)]
        y_rate = round(rng.uniform(0.04, 0.085), 4)

        if i % 6 == 0:
            ts = TermSheet(
                isin=f"YUBI-ZERO-{i:02d}",
                face_value="100",
                coupon_rate="0",
                coupon_type=CouponType.ZERO,
                frequency=freq,
                day_count=DayCount.ACT_365F,
                issue_date=issue,
                maturity_date=mat,
            )
        elif i % 6 == 1:
            ts = TermSheet(
                isin=f"YUBI-STEP-{i:02d}",
                face_value="100",
                coupon_rate="0.045",
                coupon_type=CouponType.STEP_UP,
                frequency=1,
                day_count=DayCount.THIRTY_360_US,
                issue_date=date(2024, 1, 15),
                maturity_date=date(2029, 1, 15),
                coupon_steps=[
                    CouponStep(effective_date=date(2026, 1, 15), coupon_rate="0.065"),
                    CouponStep(effective_date=date(2028, 1, 15), coupon_rate="0.080"),
                ],
            )
        elif i % 6 == 2:
            ts = TermSheet(
                isin=f"YUBI-AMORT-{i:02d}",
                face_value="1000",
                coupon_rate="0.0725",
                coupon_type=CouponType.AMORTIZING,
                frequency=1,
                day_count=DayCount.THIRTY_360_US,
                issue_date=date(2024, 1, 15),
                maturity_date=date(2028, 1, 15),
                amortization_schedule=[
                    AmortizationStep(date=date(2026, 1, 15), pct="30"),
                    AmortizationStep(date=date(2027, 1, 15), pct="30"),
                    AmortizationStep(date=date(2028, 1, 15), pct="40"),
                ],
            )
        else:
            ts = TermSheet(
                isin=f"YUBI-FIX-{i:02d}",
                face_value="100",
                coupon_rate=str(round(rng.uniform(0.045, 0.085), 4)),
                coupon_type=CouponType.FIXED,
                frequency=freq,
                day_count=dc,
                issue_date=issue,
                maturity_date=mat,
            )

        portfolio.append(
            {
                "term_sheet": json.loads(ts.model_dump_json()),
                "settlement_date": settle.isoformat(),
                "yield_rate": str(y_rate),
                "yield_convention": "periodic",
            }
        )

    (out_dir / "portfolio.json").write_text(
        json.dumps(portfolio, indent=2, sort_keys=True), encoding="utf-8"
    )

    # 2. Sample par curve
    par_curve = {
        "reference_date": settle.isoformat(),
        "quote_type": "par",
        "freq": 2,
        "day_count": "ACT/365F",
        "interpolation": "linear_zero",
        "nodes": [
            {"date": "2025-10-10", "rate": "0.0580"},
            {"date": "2026-04-10", "rate": "0.0605"},
            {"date": "2028-04-10", "rate": "0.0640"},
            {"date": "2030-04-10", "rate": "0.0675"},
            {"date": "2035-04-10", "rate": "0.0710"},
        ],
    }
    (out_dir / "par_curve.json").write_text(
        json.dumps(par_curve, indent=2, sort_keys=True), encoding="utf-8"
    )

    # 3. Sample investor order book for demand elasticity (true epsilon = 14.0)
    orders_path = out_dir / "orders.csv"
    with orders_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bond_id", "quote_price", "fair_price", "quantity", "timestamp"])
        for i in range(150):
            r = rng.uniform(0.985, 1.015)
            fair = 100.0
            quote = fair * r
            qty = math.exp(6.5 - 14.0 * math.log(r) + rng.gauss(0.0, 0.04))
            writer.writerow(
                [
                    f"YUBI-FIX-{3 + (i % 5):02d}",
                    f"{quote:.4f}",
                    f"{fair:.4f}",
                    f"{qty:.2f}",
                    f"2025-04-{(i % 9) + 1:02d}T10:{i % 60:02d}:00Z",
                ]
            )


if __name__ == "__main__":
    generate_sample_data()
    print("Generated sample data in data/sample/")
