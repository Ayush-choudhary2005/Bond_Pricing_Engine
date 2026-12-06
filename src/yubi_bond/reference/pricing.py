"""High-precision Decimal bond pricing from yield (Reference Engine)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from yubi_bond.cashflows import CashFlow, SettlementCashFlows, slice_cashflows_for_settlement
from yubi_bond.config import ONE, ZERO, ctx
from yubi_bond.daycount import DayCount, year_fraction
from yubi_bond.models import CouponType, TermSheet, YieldConvention


class PricingError(ValueError):
    """Raised when pricing fails due to domain, settlement, or convention errors."""


@dataclass(frozen=True, slots=True)
class PriceResult:
    """Reference pricing output (unrounded Decimal values)."""

    clean: Decimal
    dirty: Decimal
    accrued: Decimal
    w: Decimal
    days_in_period: int
    days_to_next_coupon: int
    cashflows: list[CashFlow]
    yield_rate: Decimal
    yield_convention: YieldConvention
    is_ex_coupon: bool


def _decimal_pow(base: Decimal, exp: Decimal) -> Decimal:
    """Compute ``base ** exp`` for positive ``base`` using the active Decimal context."""
    if base <= ZERO:
        raise PricingError(f"Base of power must be positive; got {base}")
    if exp == ZERO:
        return ONE
    if exp == exp.to_integral_value():
        return base ** int(exp)
    return (exp * base.ln()).exp()


def _to_periodic_yield(y: Decimal, freq: int, convention: YieldConvention) -> Decimal:
    """Convert ANNUAL yield to PERIODIC compounding at ``freq``."""
    f = Decimal(freq)
    if convention == YieldConvention.PERIODIC:
        return y
    if convention == YieldConvention.ANNUAL:
        if ONE + y <= ZERO:
            raise PricingError(f"Annual yield {y} violates 1 + y > 0")
        inv_f = ONE / f
        return f * (_decimal_pow(ONE + y, inv_f) - ONE)
    return y


def zero_coupon_time_years(
    settlement_date: date,
    maturity_date: date,
    day_count: DayCount,
) -> Decimal:
    """Time to maturity in years for a zero-coupon bond.

    ACT/ACT ICMA requires a single coupon reference period; for multi-period
    zero-coupon bonds without coupon periods, fall back to ACT/ACT ISDA.
    """
    dc = DayCount.ACT_ACT_ISDA if day_count == DayCount.ACT_ACT_ICMA else day_count
    return year_fraction(settlement_date, maturity_date, dc, is_termination=True)


def discount_factors_and_times(
    term_sheet: TermSheet,
    settlement_date: date,
    yield_rate: Decimal,
    yield_convention: YieldConvention = YieldConvention.PERIODIC,
    *,
    sliced: SettlementCashFlows | None = None,
) -> tuple[SettlementCashFlows, list[Decimal], list[Decimal], list[Decimal]]:
    """Return ``(sliced, times_in_years, cashflow_amounts, discount_factors)`` in Decimal."""
    with localcontext(ctx()):
        sc = (
            sliced
            if sliced is not None
            else slice_cashflows_for_settlement(term_sheet, settlement_date)
        )
        f = Decimal(term_sheet.frequency)
        flows = sc.cashflows
        amounts = [cf.total for cf in flows]

        if term_sheet.coupon_type == CouponType.ZERO:
            t = zero_coupon_time_years(
                settlement_date,
                term_sheet.maturity_date,
                term_sheet.day_count,
            )
            times = [t]
            t_periods = t * f
            if yield_convention == YieldConvention.CONTINUOUS:
                dfs = [(-yield_rate * t).exp()]
            elif yield_convention == YieldConvention.SIMPLE or (
                yield_convention == YieldConvention.PERIODIC and t_periods <= ONE
            ):
                denom = ONE + yield_rate * t
                if denom <= ZERO:
                    raise PricingError(f"Yield {yield_rate} violates 1 + y*t > 0")
                dfs = [ONE / denom]
            else:
                y_per = _to_periodic_yield(yield_rate, term_sheet.frequency, yield_convention)
                base = ONE + y_per / f
                if base <= ZERO:
                    raise PricingError(f"Yield {yield_rate} violates 1 + y/f > 0")
                dfs = [ONE / _decimal_pow(base, t_periods)]
            return sc, times, amounts, dfs

        n = len(flows)
        # Period exponents: w + k - 1 for k = 1..n (i.e. w + idx for idx = 0..n-1)
        times = [(sc.w + Decimal(idx)) / f for idx in range(n)]

        if yield_convention == YieldConvention.CONTINUOUS:
            dfs = [(-yield_rate * t).exp() for t in times]
            return sc, times, amounts, dfs

        if yield_convention == YieldConvention.SIMPLE:
            dfs = []
            for t in times:
                denom = ONE + yield_rate * t
                if denom <= ZERO:
                    raise PricingError(f"Simple yield {yield_rate} violates 1 + y*t > 0")
                dfs.append(ONE / denom)
            return sc, times, amounts, dfs

        y_per = _to_periodic_yield(yield_rate, term_sheet.frequency, yield_convention)
        y_over_f = y_per / f

        # Last coupon period: simple interest P_dirty = CF / (1 + w * y/f)
        if n == 1 and sc.w <= ONE:
            denom = ONE + sc.w * y_over_f
            if denom <= ZERO:
                raise PricingError(f"Yield {yield_rate} violates 1 + w*y/f > 0")
            dfs = [ONE / denom]
        else:
            base = ONE + y_over_f
            if base <= ZERO:
                raise PricingError(f"Yield {yield_rate} violates 1 + y/f > 0")
            w_df = ONE / _decimal_pow(base, sc.w)
            dfs = []
            cur_df = w_df
            for _ in range(n):
                dfs.append(cur_df)
                cur_df = cur_df / base

        return sc, times, amounts, dfs


def price_from_yield(
    term_sheet: TermSheet,
    settlement_date: date,
    yield_rate: Decimal,
    yield_convention: YieldConvention = YieldConvention.PERIODIC,
) -> PriceResult:
    """Compute exact Decimal clean, dirty, and accrued price from yield."""
    with localcontext(ctx()):
        sc, _times, amounts, dfs = discount_factors_and_times(
            term_sheet, settlement_date, yield_rate, yield_convention
        )
        dirty = sum((cf * df for cf, df in zip(amounts, dfs, strict=True)), ZERO)
        accrued = sc.accrued_interest
        clean = dirty - accrued
        return PriceResult(
            clean=clean,
            dirty=dirty,
            accrued=accrued,
            w=sc.w,
            days_in_period=sc.days_in_period,
            days_to_next_coupon=sc.days_to_next_coupon,
            cashflows=sc.cashflows,
            yield_rate=yield_rate,
            yield_convention=yield_convention,
            is_ex_coupon=sc.is_ex_coupon,
        )
