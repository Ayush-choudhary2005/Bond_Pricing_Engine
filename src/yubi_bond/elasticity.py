"""Price elasticity models: (1) price-yield sensitivity and (2) investor demand elasticity."""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from yubi_bond.config import ONE, ZERO, ctx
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


@dataclass(frozen=True, slots=True)
class OrderObservation:
    """Single investor order observation for demand elasticity estimation."""

    bond_id: str
    quote_price: float
    fair_price: float
    quantity: float
    timestamp: str


@dataclass(frozen=True, slots=True)
class DemandElasticityEstimate:
    """OLS fit summary for ``ln Q = alpha - epsilon * ln(P_quote / P_fair)``."""

    alpha: float
    epsilon: float
    std_error: float
    ci_95: tuple[float, float]
    r_squared: float
    sample_size: int


@dataclass(frozen=True, slots=True)
class QuoteRecommendation:
    """Profit-maximizing quote recommendation clamped to spread bounds."""

    recommended_price: Decimal
    uncapped_price: Decimal | None
    lower_bound: Decimal
    upper_bound: Decimal
    clamped: bool
    epsilon: float


def _t_critical_95(df: int) -> float:
    """Two-sided 95% Student-t critical value (exact for small df, Cornish-Fisher for large)."""
    small_df = {
        1: 12.7062,
        2: 4.3027,
        3: 3.1824,
        4: 2.7764,
        5: 2.5706,
        6: 2.4469,
        7: 2.3646,
        8: 2.3060,
        9: 2.2622,
        10: 2.2281,
        15: 2.1314,
        20: 2.0860,
        30: 2.0423,
    }
    if df in small_df:
        return small_df[df]
    z = 1.959963984540054
    # Cornish-Fisher expansion for Student-t quantile
    return z + (z**3 + z) / (4.0 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96.0 * df * df)


def load_orders_csv(path: str | Path) -> list[OrderObservation]:
    """Load and validate order observations from a CSV file."""
    required = {"bond_id", "quote_price", "fair_price", "quantity", "timestamp"}
    obs: list[OrderObservation] = []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ElasticityError(f"Orders CSV must contain columns {sorted(required)}")
        for idx, row in enumerate(reader, start=2):
            try:
                qp = float(row["quote_price"])
                fp = float(row["fair_price"])
                qty = float(row["quantity"])
            except (TypeError, ValueError) as exc:
                raise ElasticityError(f"Malformed numeric value at row {idx}") from exc
            if not (math.isfinite(qp) and math.isfinite(fp) and math.isfinite(qty)):
                raise ElasticityError(f"Non-finite value at row {idx}")
            if qp <= 0.0 or fp <= 0.0 or qty <= 0.0:
                raise ElasticityError(f"Prices and quantity must be positive at row {idx}")
            obs.append(
                OrderObservation(
                    bond_id=str(row["bond_id"]).strip(),
                    quote_price=qp,
                    fair_price=fp,
                    quantity=qty,
                    timestamp=str(row["timestamp"]).strip(),
                )
            )
    return obs


def fit_demand_elasticity(
    observations: Sequence[OrderObservation],
    *,
    min_samples: int = 5,
    min_var_x: float = 1e-12,
) -> DemandElasticityEstimate:
    """Estimate constant demand elasticity ``ln Q = alpha - epsilon * ln(P_quote / P_fair)``."""
    n = len(observations)
    if n < max(min_samples, 3):
        raise ElasticityError(f"Need at least {max(min_samples, 3)} observations; got {n}")

    x = np.array([math.log(o.quote_price / o.fair_price) for o in observations], dtype=np.float64)
    y = np.array([math.log(o.quantity) for o in observations], dtype=np.float64)

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean
    s_xx = float(np.dot(dx, dx))
    if s_xx / n < min_var_x:
        raise ElasticityError(
            f"Near-zero variance in log relative price (var={s_xx / n:.3e} < {min_var_x:.3e})"
        )

    slope = float(np.dot(dx, dy)) / s_xx
    alpha = y_mean - slope * x_mean
    epsilon = -slope

    residuals = dy - slope * dx
    ssr = float(np.dot(residuals, residuals))
    sst = float(np.dot(dy, dy))
    r_squared = 1.0 - (ssr / sst) if sst > 0.0 else 0.0

    df = n - 2
    se = math.sqrt((ssr / df) / s_xx)
    t_crit = _t_critical_95(df)
    ci = (epsilon - t_crit * se, epsilon + t_crit * se)

    return DemandElasticityEstimate(
        alpha=alpha,
        epsilon=epsilon,
        std_error=se,
        ci_95=ci,
        r_squared=r_squared,
        sample_size=n,
    )


def recommend_quote(
    bond: TermSheet,
    settlement: date,
    fair_price: Decimal,
    elasticity_estimate: DemandElasticityEstimate,
    cost: Decimal | None = None,
    bounds: Decimal | tuple[Decimal, Decimal] = Decimal("0.02"),
) -> QuoteRecommendation:
    """Compute profit-maximizing quote ``P* = m * eps / (eps - 1)`` clamped to spread bounds."""
    del bond, settlement  # Context metadata reserved for instrument-specific spreads
    if fair_price <= ZERO:
        raise ElasticityError(f"fair_price must be positive; got {fair_price}")
    m = cost if cost is not None else fair_price
    if m <= ZERO:
        raise ElasticityError(f"cost must be positive; got {m}")

    if isinstance(bounds, tuple):
        low_band, high_band = bounds
    else:
        low_band = high_band = bounds

    with localcontext(ctx()):
        lower_bound = fair_price * (ONE - low_band)
        upper_bound = fair_price * (ONE + high_band)
        if lower_bound > upper_bound:
            raise ElasticityError("Invalid bounds: lower_bound exceeds upper_bound")

        eps = elasticity_estimate.epsilon
        if eps > 1.0:
            eps_d = Decimal(str(eps))
            uncapped: Decimal | None = m * eps_d / (eps_d - ONE)
            if uncapped < lower_bound:
                rec = lower_bound
                clamped = True
            elif uncapped > upper_bound:
                rec = upper_bound
                clamped = True
            else:
                rec = uncapped
                clamped = False
        else:
            uncapped = None
            rec = upper_bound
            clamped = True

        return QuoteRecommendation(
            recommended_price=rec,
            uncapped_price=uncapped,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            clamped=clamped,
            epsilon=eps,
        )
