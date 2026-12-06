"""Analytic and effective risk measures in pure Decimal (Reference Engine)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from yubi_bond.config import BPS, ONE, ZERO, ctx
from yubi_bond.models import CouponType, TermSheet, YieldConvention
from yubi_bond.reference.pricing import (
    PricingError,
    _to_periodic_yield,
    discount_factors_and_times,
    price_from_yield,
)


@dataclass(frozen=True, slots=True)
class RiskResult:
    """Analytic risk measures for a bond at a given yield."""

    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    pv01: Decimal
    yield_elasticity: Decimal


def analytic_risk(
    term_sheet: TermSheet,
    settlement_date: date,
    yield_rate: Decimal,
    yield_convention: YieldConvention = YieldConvention.PERIODIC,
) -> RiskResult:
    """Compute exact analytic duration, convexity, DV01, PV01, and yield elasticity."""
    with localcontext(ctx()):
        sc, times, amounts, dfs = discount_factors_and_times(
            term_sheet, settlement_date, yield_rate, yield_convention
        )
        pvs = [cf * df for cf, df in zip(amounts, dfs, strict=True)]
        dirty = sum(pvs, ZERO)
        if dirty <= ZERO:
            raise PricingError(f"Dirty price must be positive for risk calculation; got {dirty}")
        accrued = sc.accrued_interest
        clean = dirty - accrued

        f = Decimal(term_sheet.frequency)
        n = len(amounts)
        two = Decimal("2")

        macaulay = sum((t * pv for t, pv in zip(times, pvs, strict=True)), ZERO) / dirty

        if yield_convention == YieldConvention.CONTINUOUS:
            mod_dur = macaulay
            convexity = sum((t * t * pv for t, pv in zip(times, pvs, strict=True)), ZERO) / dirty
        elif yield_convention == YieldConvention.SIMPLE or (
            term_sheet.coupon_type == CouponType.ZERO and times[0] * f <= ONE
        ):
            mod_dur = (
                sum(
                    (t * pv / (ONE + yield_rate * t) for t, pv in zip(times, pvs, strict=True)),
                    ZERO,
                )
                / dirty
            )
            convexity = (
                sum(
                    (
                        two * t * t * pv / ((ONE + yield_rate * t) ** 2)
                        for t, pv in zip(times, pvs, strict=True)
                    ),
                    ZERO,
                )
                / dirty
            )
        elif yield_convention == YieldConvention.ANNUAL:
            base_ann = ONE + yield_rate
            mod_dur = macaulay / base_ann
            convexity = (
                sum(
                    (t * (t + ONE) * pv for t, pv in zip(times, pvs, strict=True)),
                    ZERO,
                )
                / (dirty * base_ann * base_ann)
            )
        else:
            # PERIODIC
            y_per = _to_periodic_yield(yield_rate, term_sheet.frequency, yield_convention)
            y_over_f = y_per / f
            if term_sheet.coupon_type != CouponType.ZERO and n == 1 and sc.w <= ONE:
                denom = ONE + sc.w * y_over_f
                t0 = times[0]
                mod_dur = t0 / denom
                convexity = two * t0 * t0 / (denom * denom)
            else:
                base = ONE + y_over_f
                inv_f = ONE / f
                mod_dur = macaulay / base
                convexity = (
                    sum(
                        (t * (t + inv_f) * pv for t, pv in zip(times, pvs, strict=True)),
                        ZERO,
                    )
                    / (dirty * base * base)
                )

        dv01 = mod_dur * dirty * BPS
        pv01 = dv01
        yield_elasticity = -mod_dur * yield_rate

        return RiskResult(
            clean_price=clean,
            dirty_price=dirty,
            accrued_interest=accrued,
            macaulay_duration=macaulay,
            modified_duration=mod_dur,
            convexity=convexity,
            dv01=dv01,
            pv01=pv01,
            yield_elasticity=yield_elasticity,
        )
