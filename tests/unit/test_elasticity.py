"""Unit tests for price-yield elasticity (T6.1)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

import pytest

from yubi_bond.config import ctx
from yubi_bond.daycount import DayCount
from yubi_bond.elasticity import (
    ElasticityError,
    arc_yield_elasticity,
    price_yield_elasticity,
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
