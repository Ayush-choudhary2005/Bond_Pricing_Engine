"""FastAPI TestClient tests for happy paths and all error codes (T8.2)."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from yubi_bond.api import MAX_BATCH_SIZE, app

client = TestClient(app)

SAMPLE_BOND = {
    "isin": "API1",
    "face_value": "100",
    "coupon_rate": "0.06",
    "frequency": 2,
    "day_count": "ACT/ACT_ICMA",
    "issue_date": "2024-01-15",
    "maturity_date": "2029-01-15",
}


@pytest.mark.unit
def test_api_happy_paths() -> None:
    ui = client.get("/")
    assert ui.status_code == 200
    assert "Yubi High-Precision Bond Pricing Engine" in ui.text

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    p = client.post(
        "/price",
        json={"term_sheet": SAMPLE_BOND, "settlement_date": "2025-04-10", "yield_rate": "0.055"},
    )
    assert p.status_code == 200
    p_data = p.json()
    assert float(p_data["clean_price"]) > 100.0

    y = client.post(
        "/yield",
        json={
            "term_sheet": SAMPLE_BOND,
            "settlement_date": "2025-04-10",
            "price": p_data["clean_price"],
        },
    )
    assert y.status_code == 200
    assert y.json()["converged"] is True
    assert abs(float(y.json()["yield_rate"]) - 0.055) < 1e-12

    r = client.post(
        "/risk",
        json={"term_sheet": SAMPLE_BOND, "settlement_date": "2025-04-10", "yield_rate": "0.055"},
    )
    assert r.status_code == 200
    assert float(r.json()["modified_duration"]) > 0

    s = client.post(
        "/schedule",
        json={"term_sheet": SAMPLE_BOND, "settlement_date": "2025-04-10"},
    )
    assert s.status_code == 200
    assert len(s.json()["cashflows"]) == 8

    b = client.post(
        "/batch",
        json={
            "items": [
                {"term_sheet": SAMPLE_BOND, "settlement_date": "2025-04-10", "yield_rate": 0.055}
            ],
            "mode": "price_risk",
        },
    )
    assert b.status_code == 200
    assert b.json()["count"] == 1 and b.json()["results"][0]["ok"] is True

    obs = [
        {
            "bond_id": "API1",
            "quote_price": 99.0 + 0.2 * i,
            "fair_price": 100.0,
            "quantity": math.exp(6.0 - 10.0 * math.log((99.0 + 0.2 * i) / 100.0)),
            "timestamp": "2025-04-01",
        }
        for i in range(10)
    ]
    ef = client.post("/elasticity/fit", json={"observations": obs})
    assert ef.status_code == 200
    assert abs(ef.json()["epsilon"] - 10.0) < 1e-6

    eq = client.post(
        "/elasticity/quote",
        json={
            "term_sheet": SAMPLE_BOND,
            "settlement_date": "2025-04-10",
            "fair_price": "100",
            "observations": obs,
        },
    )
    assert eq.status_code == 200
    assert "recommended_price" in eq.json()


@pytest.mark.unit
def test_api_error_schemas() -> None:
    # VALIDATION_ERROR (422)
    bad_val = client.post(
        "/price",
        json={
            "term_sheet": {**SAMPLE_BOND, "frequency": 3},
            "settlement_date": "2025-04-10",
            "yield_rate": "0.05",
        },
    )
    assert bad_val.status_code == 422
    assert bad_val.json()["code"] == "VALIDATION_ERROR"

    # SETTLEMENT_OR_SCHEDULE_ERROR (400)
    bad_settle = client.post(
        "/price",
        json={"term_sheet": SAMPLE_BOND, "settlement_date": "2035-01-01", "yield_rate": "0.05"},
    )
    assert bad_settle.status_code == 400
    assert bad_settle.json()["code"] == "SETTLEMENT_OR_SCHEDULE_ERROR"

    # PRICING_DOMAIN_ERROR (400)
    bad_dom = client.post(
        "/price",
        json={"term_sheet": SAMPLE_BOND, "settlement_date": "2025-04-10", "yield_rate": "-2.5"},
    )
    assert bad_dom.status_code == 400
    assert bad_dom.json()["code"] == "PRICING_DOMAIN_ERROR"

    # YIELD_SOLVER_ERROR (400)
    bad_y = client.post(
        "/yield",
        json={"term_sheet": SAMPLE_BOND, "settlement_date": "2025-04-10", "price": "1e200"},
    )
    assert bad_y.status_code == 400
    assert bad_y.json()["code"] == "YIELD_SOLVER_ERROR"

    # ELASTICITY_ERROR (400)
    bad_e = client.post("/elasticity/fit", json={"observations": []})
    assert bad_e.status_code == 400
    assert bad_e.json()["code"] == "ELASTICITY_ERROR"

    # BATCH_LIMIT_EXCEEDED (413)
    too_many = client.post(
        "/batch",
        json={
            "items": [
                {"term_sheet": SAMPLE_BOND, "settlement_date": "2025-04-10", "yield_rate": 0.05}
            ]
            * (MAX_BATCH_SIZE + 1)
        },
    )
    assert too_many.status_code == 413
    assert too_many.json()["code"] == "BATCH_LIMIT_EXCEEDED"
