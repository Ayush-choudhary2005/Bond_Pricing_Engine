"""Safeguarded Newton-Raphson + bisection yield solver in pure Decimal."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from yubi_bond.cashflows import SettlementCashFlows, slice_cashflows_for_settlement
from yubi_bond.config import (
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_SOLVER_TOL,
    ONE,
    ZERO,
    ctx,
)
from yubi_bond.models import CouponType, PriceType, TermSheet, YieldConvention
from yubi_bond.reference.pricing import (
    PricingError,
    _decimal_pow,
    _to_periodic_yield,
    discount_factors_and_times,
    zero_coupon_time_years,
)


class YieldSolverError(ValueError):
    """Raised when yield solving fails due to invalid price, domain, or non-convergence."""


@dataclass(frozen=True, slots=True)
class YieldResult:
    """Reference yield-solver output."""

    yield_: Decimal
    iterations: int
    residual: Decimal
    converged: bool
    method_used: str


def _price_and_derivative(
    term_sheet: TermSheet,
    settlement_date: date,
    sc: SettlementCashFlows,
    y: Decimal,
    yield_convention: YieldConvention,
) -> tuple[Decimal, Decimal]:
    """Compute ``(dirty_price, d(dirty_price)/dy)`` in pure Decimal."""
    with localcontext(ctx()):
        _sc, times, amounts, dfs = discount_factors_and_times(
            term_sheet, settlement_date, y, yield_convention, sliced=sc
        )
        dirty = sum((cf * df for cf, df in zip(amounts, dfs, strict=True)), ZERO)
        f = Decimal(term_sheet.frequency)
        n = len(amounts)

        if yield_convention == YieldConvention.CONTINUOUS:
            d_dirty = sum(
                (-t * cf * df for t, cf, df in zip(times, amounts, dfs, strict=True)), ZERO
            )
            return dirty, d_dirty

        if yield_convention == YieldConvention.SIMPLE or (
            term_sheet.coupon_type == CouponType.ZERO
            and yield_convention == YieldConvention.PERIODIC
            and times[0] * f <= ONE
        ):
            d_dirty = sum(
                (-t * cf * df * df for t, cf, df in zip(times, amounts, dfs, strict=True)),
                ZERO,
            )
            return dirty, d_dirty

        # Periodic or Annual
        y_per = _to_periodic_yield(y, term_sheet.frequency, yield_convention)
        y_over_f = y_per / f
        base = ONE + y_over_f

        if term_sheet.coupon_type != CouponType.ZERO and n == 1 and sc.w <= ONE:
            # P = CF / (1 + w * y_per / f)
            d_per = -amounts[0] * (sc.w / f) * dfs[0] * dfs[0]
        else:
            # P = sum CF_k * (1 + y_per/f)^(-t_k * f), dP/dy_per = sum (-t_k) * PV_k / (1 + y_per/f)
            d_per = sum(
                (-t * cf * df for t, cf, df in zip(times, amounts, dfs, strict=True)),
                ZERO,
            ) / base

        if yield_convention == YieldConvention.ANNUAL:
            # dy_per / dy = (1 + y_per/f) / (1 + y)
            d_dirty = d_per * base / (ONE + y)
        else:
            d_dirty = d_per

        return dirty, d_dirty


def _domain_lower_bound(
    term_sheet: TermSheet,
    settlement_date: date,
    sc: SettlementCashFlows,
    yield_convention: YieldConvention,
) -> Decimal | None:
    """Return strict infimum for yield ``y`` (or None if unbounded below)."""
    f = Decimal(term_sheet.frequency)
    if yield_convention == YieldConvention.CONTINUOUS:
        return None
    if yield_convention == YieldConvention.ANNUAL:
        return Decimal("-1")
    if yield_convention == YieldConvention.SIMPLE:
        if term_sheet.coupon_type == CouponType.ZERO:
            t_max = zero_coupon_time_years(
                settlement_date, term_sheet.maturity_date, term_sheet.day_count
            )
        else:
            t_max = (sc.w + Decimal(len(sc.cashflows) - 1)) / f
        return -ONE / t_max if t_max > ZERO else None
    # PERIODIC
    if term_sheet.coupon_type != CouponType.ZERO and len(sc.cashflows) == 1 and sc.w <= ONE:
        return -f / sc.w if sc.w > ZERO else None
    return -f


def yield_from_price(
    term_sheet: TermSheet,
    settlement_date: date,
    price: Decimal,
    price_type: PriceType = PriceType.CLEAN,
    yield_convention: YieldConvention = YieldConvention.PERIODIC,
    *,
    tol: Decimal = DEFAULT_SOLVER_TOL,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> YieldResult:
    """Solve for yield from clean or dirty price using safeguarded Newton-Raphson."""
    if price <= ZERO:
        raise YieldSolverError(f"Price must be strictly positive; got {price}")

    with localcontext(ctx()):
        sc = slice_cashflows_for_settlement(term_sheet, settlement_date)
        target_dirty = price + sc.accrued_interest if price_type == PriceType.CLEAN else price
        if target_dirty <= ZERO:
            raise YieldSolverError(
                f"Implied dirty price must be strictly positive; got {target_dirty}"
            )

        y_inf = _domain_lower_bound(term_sheet, settlement_date, sc, yield_convention)
        eps_bound = Decimal("1e-12")
        y_min = (y_inf + eps_bound) if y_inf is not None else Decimal("-50")

        def eval_fn(y_val: Decimal) -> tuple[Decimal, Decimal]:
            dirty, d_dirty = _price_and_derivative(
                term_sheet, settlement_date, sc, y_val, yield_convention
            )
            return dirty - target_dirty, d_dirty

        # Initial guess
        guess = term_sheet.coupon_rate if term_sheet.coupon_rate > y_min else Decimal("0.05")
        try:
            f0, _ = eval_fn(guess)
        except PricingError as exc:
            raise YieldSolverError(str(exc)) from exc

        if abs(f0) <= tol:
            return YieldResult(
                yield_=guess,
                iterations=0,
                residual=abs(f0),
                converged=True,
                method_used="initial_guess",
            )

        # Bracket [lo, hi] with f(lo) >= 0 >= f(hi)
        if f0 > ZERO:
            lo = guess
            f_lo = f0
            hi = max(guess + Decimal("0.05"), Decimal("0.1"))
            f_hi = ZERO
            for _ in range(60):
                f_hi, _ = eval_fn(hi)
                if f_hi <= ZERO:
                    break
                lo, f_lo = hi, f_hi
                hi = hi * Decimal("2") + Decimal("0.1")
            else:
                raise YieldSolverError(
                    f"Failed to bracket upper yield bound for price {price}"
                )
        else:
            hi = guess
            f_hi = f0
            lo = guess - Decimal("0.05")
            if y_inf is not None and lo <= y_inf:
                lo = (hi + y_inf) / Decimal("2")
            f_lo = ZERO
            for _ in range(60):
                if y_inf is not None and lo <= y_inf:
                    lo = y_inf + eps_bound
                f_lo, _ = eval_fn(lo)
                if f_lo >= ZERO:
                    break
                hi, f_hi = lo, f_lo
                if y_inf is not None:
                    lo = (lo + y_inf) / Decimal("2")
                else:
                    lo = lo * Decimal("2") - Decimal("0.1")
            else:
                raise YieldSolverError(
                    f"Price {price} is above the attainable price within yield domain"
                )

        if abs(f_lo) <= tol:
            return YieldResult(
                yield_=lo, iterations=0, residual=abs(f_lo), converged=True, method_used="bracket"
            )
        if abs(f_hi) <= tol:
            return YieldResult(
                yield_=hi, iterations=0, residual=abs(f_hi), converged=True, method_used="bracket"
            )

        # Safeguarded Newton-Raphson with bisection fallback
        y = (lo + hi) / Decimal("2")
        used_bisection = False
        for it in range(1, max_iterations + 1):
            f_val, df_val = eval_fn(y)
            if abs(f_val) <= tol:
                return YieldResult(
                    yield_=y,
                    iterations=it,
                    residual=abs(f_val),
                    converged=True,
                    method_used="newton_bisection" if used_bisection else "newton",
                )

            if f_val > ZERO:
                lo = y
            else:
                hi = y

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
                y_cand = y - f_val / df_val
                if lo < y_cand < hi:
                    y = y_cand
                else:
                    y = (lo + hi) / Decimal("2")
                    used_bisection = True
            else:
                y = (lo + hi) / Decimal("2")
                used_bisection = True

        raise YieldSolverError(
            f"Yield solver did not converge in {max_iterations} iterations "
            f"(bracket=[{lo}, {hi}])"
        )
