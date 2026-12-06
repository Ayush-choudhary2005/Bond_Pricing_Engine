"""Price elasticity models: (1) price-yield sensitivity and (2) investor demand elasticity."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from yubi_bond.config import ZERO, ctx
from yubi_bond.models import TermSheet, YieldConvention
from yubi_bond.reference.pricing import price_from_yield
from yubi_bond.reference.risk import analytic_risk


class ElasticityError(ValueError):
    """Raised on invalid elasticity inputs or degenerate OLS regression."""


@dataclass(frozen=True, slots=True)
class PriceYieldElasticity:
    """Point and semi-elasticity of bond dirty price with respect to yield."""

    point_elasticity: Decimal  # -ModDur * y
    semi_elasticity: Decimal  # -ModDur


def price_yield_elasticity(
    term_sheet: TermSheet,
    settlement_date: date,
    yield_rate: Decimal,
    yield_convention: YieldConvention = YieldConvention.PERIODIC,
) -> PriceYieldElasticity:
    """Compute point elasticity ``-ModDur * y`` and semi-elasticity ``-ModDur``."""
    with localcontext(ctx()):
        risk = analytic_risk(term_sheet, settlement_date, yield_rate, yield_convention)
        return PriceYieldElasticity(
            point_elasticity=risk.yield_elasticity,
            semi_elasticity=-risk.modified_duration,
        )


def arc_yield_elasticity(
    term_sheet: TermSheet,
    settlement_date: date,
    y1: Decimal,
    y2: Decimal,
    yield_convention: YieldConvention = YieldConvention.PERIODIC,
) -> Decimal:
    """Compute midpoint arc elasticity of dirty price between yields ``y1`` and ``y2``."""
    if y1 == y2:
        raise ElasticityError("y1 and y2 must differ for arc elasticity")
    with localcontext(ctx()):
        p1 = price_from_yield(term_sheet, settlement_date, y1, yield_convention).dirty
        p2 = price_from_yield(term_sheet, settlement_date, y2, yield_convention).dirty
        p_mid = (p1 + p2) / Decimal("2")
        y_mid = (y1 + y2) / Decimal("2")
        if p_mid == ZERO or y_mid == ZERO:
            raise ElasticityError("Midpoint price and midpoint yield must be non-zero")
        return ((p2 - p1) / p_mid) / ((y2 - y1) / y_mid)
