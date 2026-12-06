"""Curve-based bond pricing and Z-spread solver in pure Decimal (Reference Engine)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from yubi_bond.cashflows import CashFlow, slice_cashflows_for_settlement
from yubi_bond.config import DEFAULT_MAX_ITERATIONS, DEFAULT_SOLVER_TOL, ZERO, ctx
from yubi_bond.curves import ZeroCurve
from yubi_bond.models import CouponType, PriceType, TermSheet
from yubi_bond.reference.pricing import PricingError, zero_coupon_time_years
from yubi_bond.reference.yield_solver import YieldResult, YieldSolverError


@dataclass(frozen=True, slots=True)
class CurvePriceResult:
    """Curve-based pricing output."""

    clean: Decimal
    dirty: Decimal
    accrued: Decimal
    spread: Decimal
    cashflows: list[CashFlow]
    is_ex_coupon: bool


def _curve_times_and_cfs(
    term_sheet: TermSheet,
    settlement_date: date,
) -> tuple[list[Decimal], list[Decimal], Decimal, list[CashFlow], bool]:
    sc = slice_cashflows_for_settlement(term_sheet, settlement_date)
    f = Decimal(term_sheet.frequency)
    amounts = [cf.total for cf in sc.cashflows]
    if term_sheet.coupon_type == CouponType.ZERO:
        t = zero_coupon_time_years(
            settlement_date, term_sheet.maturity_date, term_sheet.day_count
        )
        times = [t]
    else:
        times = [(sc.w + Decimal(idx)) / f for idx in range(len(sc.cashflows))]
    return times, amounts, sc.accrued_interest, sc.cashflows, sc.is_ex_coupon


def price_from_curve(
    term_sheet: TermSheet,
    settlement_date: date,
    curve: ZeroCurve,
    spread: Decimal = ZERO,
) -> CurvePriceResult:
    """Price a bond off ``curve`` with continuous Z-spread: ``DF(t) * exp(-spread * t)``."""
    if settlement_date < curve.reference_date:
        raise PricingError(
            f"settlement_date ({settlement_date}) precedes curve reference_date ({curve.reference_date})"
        )
    with localcontext(ctx()):
        times, amounts, accrued, flows, is_ex = _curve_times_and_cfs(term_sheet, settlement_date)
        dirty = ZERO
        for t, cf in zip(times, amounts, strict=True):
            df = curve.discount_factor_t(t) * (-spread * t).exp()
            dirty += cf * df
        return CurvePriceResult(
            clean=dirty - accrued,
            dirty=dirty,
            accrued=accrued,
            spread=spread,
            cashflows=flows,
            is_ex_coupon=is_ex,
        )


def z_spread_from_price(
    term_sheet: TermSheet,
    settlement_date: date,
    curve: ZeroCurve,
    price: Decimal,
    price_type: PriceType = PriceType.CLEAN,
    *,
    tol: Decimal = DEFAULT_SOLVER_TOL,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> YieldResult:
    """Solve for the continuous Z-spread matching ``price`` using safeguarded Newton."""
    if price <= ZERO:
        raise YieldSolverError(f"Price must be strictly positive; got {price}")
    if settlement_date < curve.reference_date:
        raise YieldSolverError(
            f"settlement_date ({settlement_date}) precedes curve reference_date ({curve.reference_date})"
        )

    with localcontext(ctx()):
        times, amounts, accrued, _flows, _ex = _curve_times_and_cfs(term_sheet, settlement_date)
        target_dirty = price + accrued if price_type == PriceType.CLEAN else price
        if target_dirty <= ZERO:
            raise YieldSolverError(
                f"Implied dirty price must be strictly positive; got {target_dirty}"
            )
        base_dfs = [curve.discount_factor_t(t) for t in times]

        def eval_fn(z: Decimal) -> tuple[Decimal, Decimal]:
            dirty = ZERO
            d_dirty = ZERO
            for t, cf, bdf in zip(times, amounts, base_dfs, strict=True):
                pv = cf * bdf * (-z * t).exp()
                dirty += pv
                d_dirty -= t * pv
            return dirty - target_dirty, d_dirty

        f0, _ = eval_fn(ZERO)
        if abs(f0) <= tol:
            return YieldResult(
                yield_=ZERO, iterations=0, residual=abs(f0), converged=True, method_used="initial_guess"
            )

        if f0 > ZERO:
            lo = ZERO
            hi = Decimal("0.05")
            for _ in range(60):
                f_hi, _ = eval_fn(hi)
                if f_hi <= ZERO:
                    break
                lo = hi
                hi = hi * Decimal("2") + Decimal("0.05")
            else:
                raise YieldSolverError("Failed to bracket upper Z-spread bound")
        else:
            hi = ZERO
            lo = Decimal("-0.05")
            for _ in range(60):
                f_lo, _ = eval_fn(lo)
                if f_lo >= ZERO:
                    break
                hi = lo
                lo = lo * Decimal("2") - Decimal("0.05")
            else:
                raise YieldSolverError("Failed to bracket lower Z-spread bound")

        z = (lo + hi) / Decimal("2")
        used_bisection = False
        for it in range(1, max_iterations + 1):
            f_val, df_val = eval_fn(z)
            if abs(f_val) <= tol:
                return YieldResult(
                    yield_=z,
                    iterations=it,
                    residual=abs(f_val),
                    converged=True,
                    method_used="newton_bisection" if used_bisection else "newton",
                )
            if f_val > ZERO:
                lo = z
            else:
                hi = z
            if (hi - lo) <= tol:
                mid = (lo + hi) / Decimal("2")
                f_mid, _ = eval_fn(mid)
                return YieldResult(
                    yield_=mid,
                    iterations=it,
                    residual=abs(f_mid),
                    converged=True,
                    method_used="newton_bisection" if used_bisection else "newton",
                )
            if df_val != ZERO:
                z_cand = z - f_val / df_val
                if lo < z_cand < hi:
                    z = z_cand
                else:
                    z = (lo + hi) / Decimal("2")
                    used_bisection = True
            else:
                z = (lo + hi) / Decimal("2")
                used_bisection = True

        raise YieldSolverError(f"Z-spread solver failed to converge in {max_iterations} iterations")
