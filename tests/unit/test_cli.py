"""Smoke tests for every CLI command (T8.1)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from yubi_bond.cli import main


@pytest.mark.unit
def test_cli_all_commands_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bond_file = tmp_path / "bond.json"
    bond_file.write_text(
        json.dumps(
            {
                "isin": "CLI1",
                "face_value": "100",
                "coupon_rate": "0.06",
                "frequency": 2,
                "day_count": "ACT/ACT_ICMA",
                "issue_date": "2024-01-15",
                "maturity_date": "2029-01-15",
            }
        ),
        encoding="utf-8",
    )

    # 1. price
    assert main(["price", "--bond", str(bond_file), "--settlement", "2025-04-10", "--yield", "0.055"]) == 0
    price_out = json.loads(capsys.readouterr().out)
    assert set(price_out.keys()) >= {"clean_price", "dirty_price", "accrued_interest", "isin"}

    # 2. yield
    assert (
        main(
            [
                "yield",
                "--bond",
                str(bond_file),
                "--settlement",
                "2025-04-10",
                "--price",
                price_out["clean_price"],
            ]
        )
        == 0
    )
    yield_out = json.loads(capsys.readouterr().out)
    assert yield_out["converged"] is True

    # 3. risk
    assert main(["risk", "--bond", str(bond_file), "--settlement", "2025-04-10", "--yield", "0.055"]) == 0
    risk_out = json.loads(capsys.readouterr().out)
    assert set(risk_out.keys()) >= {"macaulay_duration", "modified_duration", "convexity", "dv01"}

    # 4. schedule
    assert main(["schedule", "--bond", str(bond_file), "--settlement", "2025-04-10"]) == 0
    sched_out = json.loads(capsys.readouterr().out)
    assert isinstance(sched_out, list) and len(sched_out) == 8

    # 5. batch
    batch_in = tmp_path / "batch.json"
    batch_out = tmp_path / "batch_out.json"
    batch_in.write_text(
        json.dumps(
            [
                {
                    "term_sheet": json.loads(bond_file.read_text(encoding="utf-8")),
                    "settlement_date": "2025-04-10",
                    "yield_rate": 0.055,
                }
            ]
        ),
        encoding="utf-8",
    )
    assert main(["batch", "--input", str(batch_in), "--output", str(batch_out)]) == 0
    _ = capsys.readouterr()
    b_res = json.loads(batch_out.read_text(encoding="utf-8"))
    assert len(b_res) == 1 and b_res[0]["ok"] is True

    # 6. elasticity fit & quote
    orders_csv = tmp_path / "orders.csv"
    rng = random.Random(10)
    lines = ["bond_id,quote_price,fair_price,quantity,timestamp"]
    for i in range(20):
        r = 0.99 + 0.001 * i
        qty = math.exp(6.0 - 8.0 * math.log(r) + rng.gauss(0, 0.01))
        lines.append(f"CLI1,{100 * r:.4f},100.0,{qty:.4f},2025-04-01")
    orders_csv.write_text("\n".join(lines), encoding="utf-8")

    assert main(["elasticity", "fit", "--orders", str(orders_csv)]) == 0
    fit_out = json.loads(capsys.readouterr().out)
    assert "epsilon" in fit_out and "ci_95" in fit_out

    assert (
        main(
            [
                "elasticity",
                "quote",
                "--bond",
                str(bond_file),
                "--settlement",
                "2025-04-10",
                "--fair-price",
                "100",
                "--orders",
                str(orders_csv),
            ]
        )
        == 0
    )
    quote_out = json.loads(capsys.readouterr().out)
    assert "recommended_price" in quote_out

    # 7. curve bootstrap
    curve_json = tmp_path / "par.json"
    curve_json.write_text(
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
    assert main(["curve", "bootstrap", "--input", str(curve_json)]) == 0
    curve_out = json.loads(capsys.readouterr().out)
    assert len(curve_out["nodes"]) == 2

    # 8. error returns non-zero exit code
    assert main(["price", "--bond", str(bond_file), "--settlement", "2035-01-01", "--yield", "0.05"]) != 0
