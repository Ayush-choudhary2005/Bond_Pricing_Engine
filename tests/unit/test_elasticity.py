"""Unit tests for price-yield elasticity (T6.1)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import pytest

from yubi_bond.config import ctx
from yubi_bond.daycount import DayCount
from yubi_bond.elasticity import (
    ElasticityError,
    OrderObservation,
    arc_yield_elasticity,
    fit_demand_elasticity,
    price_yield_elasticity,
    recommend_quote,
)
from yubi_bond.models import TermSheet
from yubi_bond.reference.pricing import price_from_yield


@pytest.mark.unit
def test_point_and_arc_elasticity_match_finite_difference() -> None:
    ts = TermSheet(
        isin="ELAS1",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
    )
    settle = date(2025, 4, 10)
    y = Decimal("0.055")
    dy = Decimal("0.0001")

    py_elas = price_yield_elasticity(ts, settle, y)
    arc_elas = arc_yield_elasticity(ts, settle, y - dy, y + dy)

    with localcontext(ctx()):
        p0 = price_from_yield(ts, settle, y).dirty
        p_up = price_from_yield(ts, settle, y + dy).dirty
        p_dn = price_from_yield(ts, settle, y - dy).dirty
        fd_semi = ((p_up - p_dn) / (Decimal("2") * dy)) / p0
        fd_point = fd_semi * y

    assert abs(py_elas.semi_elasticity - fd_semi) < Decimal("1e-5")
    assert abs(py_elas.point_elasticity - fd_point) < Decimal("1e-6")
    assert abs(py_elas.point_elasticity - arc_elas) < Decimal("1e-5")

    with pytest.raises(ElasticityError):
        arc_yield_elasticity(ts, settle, y, y)


@pytest.mark.unit
@pytest.mark.parametrize("seed", [1, 7, 42, 99])
def test_demand_elasticity_recovers_known_epsilon_and_clamps_quotes(seed: int) -> None:
    import math
    import random

    rng = random.Random(seed)
    true_alpha = 7.0
    true_eps = 12.5
    obs: list[OrderObservation] = []
    for i in range(120):
        r = rng.uniform(0.98, 1.02)
        fair = 100.0
        quote = fair * r
        noise = rng.gauss(0.0, 0.03)
        qty = math.exp(true_alpha - true_eps * math.log(r) + noise)
        obs.append(OrderObservation("BOND1", quote, fair, qty, f"2025-01-{(i % 28) + 1:02d}"))

    est = fit_demand_elasticity(obs)
    assert est.sample_size == 120
    assert est.ci_95[0] <= true_eps <= est.ci_95[1]
    assert est.r_squared > 0.85

    ts = TermSheet(
        isin="BOND1",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
    )
    rec = recommend_quote(
        ts, date(2025, 4, 10), Decimal("100"), est, bounds=Decimal("0.02")
    )
    assert rec.lower_bound <= rec.recommended_price <= rec.upper_bound

    # Inelastic case (eps <= 1) clamps to upper bound
    inelastic = type(est)(
        alpha=5.0, epsilon=0.8, std_error=0.1, ci_95=(0.6, 1.0), r_squared=0.5, sample_size=20
    )
    rec_inel = recommend_quote(
        ts, date(2025, 4, 10), Decimal("100"), inelastic, bounds=Decimal("0.02")
    )
    assert rec_inel.clamped
    assert rec_inel.uncapped_price is None
    assert rec_inel.recommended_price == rec_inel.upper_bound


@pytest.mark.unit
def test_demand_elasticity_rejects_degenerate_inputs() -> None:
    # Too few samples
    with pytest.raises(ElasticityError):
        fit_demand_elasticity(
            [OrderObservation("B", 100.0, 100.0, 10.0, "2025-01-01")] * 3
        )
    # Zero variance in quote/fair ratio
    with pytest.raises(ElasticityError):
        fit_demand_elasticity(
            [OrderObservation("B", 100.0, 100.0, 10.0 + i, "2025-01-01") for i in range(10)]
        )
