"""Cash-flow generation and settlement-date accrual slicing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, localcontext

from yubi_bond.calendars import resolve_calendar
from yubi_bond.config import HUNDRED, ZERO, ctx
from yubi_bond.daycount import day_count, year_fraction
from yubi_bond.models import CouponType, TermSheet
from yubi_bond.schedule import Period, generate_schedule


class CashFlowError(ValueError):
    """Raised on invalid cash-flow or settlement-date operations."""


@dataclass(frozen=True, slots=True)
class CashFlow:
    """Single scheduled bond cash flow."""

    date: date
    interest: Decimal
    principal: Decimal
    outstanding_before: Decimal
    accrual_start: date | None = None
    accrual_end: date | None = None

    @property
    def total(self) -> Decimal:
        with localcontext(ctx()):
            return self.interest + self.principal


@dataclass(frozen=True, slots=True)
class SettlementCashFlows:
    """Future cash flows and current-period accrual metrics for a settlement date."""

    cashflows: list[CashFlow]
    last_coupon_date: date
    next_coupon_date: date
    days_in_period: int  # E
    days_to_next_coupon: int  # DSC
    w: Decimal  # DSC / E (or > 1 if settlement < issue_date)
    accrued_interest: Decimal
    is_ex_coupon: bool


def _coupon_rate_for_period(ts: TermSheet, period_start: date) -> Decimal:
    if ts.coupon_type != CouponType.STEP_UP or not ts.coupon_steps:
        return ts.coupon_rate
    rate = ts.coupon_rate
    for step in ts.coupon_steps:
        if step.effective_date <= period_start:
            rate = step.coupon_rate
        else:
            break
    return rate


def build_cashflows(term_sheet: TermSheet) -> list[CashFlow]:
    """Build the full lifecycle cash-flow schedule for ``term_sheet``."""
    cal = resolve_calendar(term_sheet.calendar)

    with localcontext(ctx()):
        redemption_factor = term_sheet.redemption_pct / HUNDRED

        if term_sheet.coupon_type == CouponType.ZERO:
            pay_date = cal.adjust(term_sheet.maturity_date, term_sheet.business_day_convention)
            return [
                CashFlow(
                    date=pay_date,
                    interest=ZERO,
                    principal=term_sheet.face_value * redemption_factor,
                    outstanding_before=term_sheet.face_value,
                    accrual_start=term_sheet.issue_date,
                    accrual_end=term_sheet.maturity_date,
                )
            ]

        schedule: list[Period] = generate_schedule(
            issue_date=term_sheet.issue_date,
            first_coupon_date=term_sheet.first_coupon_date,
            maturity=term_sheet.maturity_date,
            freq=term_sheet.frequency,
            calendar=cal,
            bdc=term_sheet.business_day_convention,
            end_of_month=term_sheet.end_of_month,
            stub=term_sheet.stub,
        )

        flows: list[CashFlow] = []
        outstanding = term_sheet.face_value
        n_periods = len(schedule)

        for idx, period in enumerate(schedule):
            is_last = idx == n_periods - 1
            rate = _coupon_rate_for_period(term_sheet, period.accrual_start)
            yf = year_fraction(
                period.accrual_start,
                period.accrual_end,
                term_sheet.day_count,
                ref_start=period.accrual_start,
                ref_end=period.accrual_end,
                freq=term_sheet.frequency,
                is_termination=is_last,
            )
            interest = outstanding * rate * yf

            if term_sheet.coupon_type == CouponType.AMORTIZING and term_sheet.amortization_schedule:
                amort_pct = sum(
                    (
                        step.pct
                        for step in term_sheet.amortization_schedule
                        if period.accrual_start < step.date <= period.accrual_end
                    ),
                    ZERO,
                )
                principal_base = term_sheet.face_value * (amort_pct / HUNDRED)
                principal_paid = principal_base * redemption_factor
                flows.append(
                    CashFlow(
                        date=period.payment_date,
                        interest=interest,
                        principal=principal_paid,
                        outstanding_before=outstanding,
                        accrual_start=period.accrual_start,
                        accrual_end=period.accrual_end,
                    )
                )
                outstanding -= principal_base
            else:
                principal_paid = term_sheet.face_value * redemption_factor if is_last else ZERO
                flows.append(
                    CashFlow(
                        date=period.payment_date,
                        interest=interest,
                        principal=principal_paid,
                        outstanding_before=outstanding,
                        accrual_start=period.accrual_start,
                        accrual_end=period.accrual_end,
                    )
                )

        return flows


def settlement_date_from_trade(term_sheet: TermSheet, trade_date: date) -> date:
    """Compute settlement date as ``trade_date + settlement_lag_days`` business days."""
    cal = resolve_calendar(term_sheet.calendar)
    return cal.add_business_days(trade_date, term_sheet.settlement_lag_days)


def slice_cashflows_for_settlement(
    term_sheet: TermSheet,
    settlement_date: date,
) -> SettlementCashFlows:
    """Return future cash flows and current-period accrual metrics at ``settlement_date``."""
    if settlement_date >= term_sheet.maturity_date:
        raise CashFlowError(
            f"settlement_date ({settlement_date}) must be strictly before "
            f"maturity_date ({term_sheet.maturity_date})"
        )

    all_flows = build_cashflows(term_sheet)

    with localcontext(ctx()):
        if settlement_date < term_sheet.issue_date:
            first = all_flows[0]
            p_start = first.accrual_start or term_sheet.issue_date
            p_end = first.accrual_end or term_sheet.maturity_date
            e_days = day_count(p_start, p_end, term_sheet.day_count)
            dsc_days = day_count(settlement_date, p_end, term_sheet.day_count)
            w = Decimal(dsc_days) / Decimal(e_days)
            return SettlementCashFlows(
                cashflows=all_flows,
                last_coupon_date=term_sheet.issue_date,
                next_coupon_date=p_end,
                days_in_period=e_days,
                days_to_next_coupon=dsc_days,
                w=w,
                accrued_interest=ZERO,
                is_ex_coupon=False,
            )

        # Find the active accrual period containing settlement_date
        active_idx = -1
        for idx, cf in enumerate(all_flows):
            p_start = cf.accrual_start or term_sheet.issue_date
            p_end = cf.accrual_end or term_sheet.maturity_date
            if p_start <= settlement_date < p_end:
                active_idx = idx
                break

        if active_idx == -1:
            raise CashFlowError(
                f"Could not locate accrual period for settlement_date {settlement_date}"
            )

        active = all_flows[active_idx]
        p_start = active.accrual_start or term_sheet.issue_date
        p_end = active.accrual_end or term_sheet.maturity_date
        is_last = active_idx == len(all_flows) - 1

        e_days = day_count(
            p_start, p_end, term_sheet.day_count, is_termination=is_last
        )
        dsc_days = day_count(
            settlement_date, p_end, term_sheet.day_count, is_termination=is_last
        )
        if e_days <= 0:
            raise CashFlowError(f"Non-positive period day count E={e_days}")

        w = Decimal(dsc_days) / Decimal(e_days)
        future_flows = list(all_flows[active_idx:])

        if term_sheet.coupon_type == CouponType.ZERO:
            return SettlementCashFlows(
                cashflows=future_flows,
                last_coupon_date=p_start,
                next_coupon_date=p_end,
                days_in_period=e_days,
                days_to_next_coupon=dsc_days,
                w=w,
                accrued_interest=ZERO,
                is_ex_coupon=False,
            )

        ex_coupon = False
        if term_sheet.ex_coupon_days > 0:
            ex_date = p_end - timedelta(days=term_sheet.ex_coupon_days)
            if settlement_date >= ex_date:
                ex_coupon = True

        if ex_coupon:
            # Buyer does not receive the upcoming coupon; accrued is negative.
            rem_yf = year_fraction(
                settlement_date,
                p_end,
                term_sheet.day_count,
                ref_start=p_start,
                ref_end=p_end,
                freq=term_sheet.frequency,
                is_termination=is_last,
            )
            rate = _coupon_rate_for_period(term_sheet, p_start)
            accrued = -(active.outstanding_before * rate * rem_yf)
            # Strip interest from the next flow (keep principal if any, e.g. final/amortizing)
            first_cf = future_flows[0]
            if first_cf.principal > ZERO:
                future_flows[0] = CashFlow(
                    date=first_cf.date,
                    interest=ZERO,
                    principal=first_cf.principal,
                    outstanding_before=first_cf.outstanding_before,
                    accrual_start=first_cf.accrual_start,
                    accrual_end=first_cf.accrual_end,
                )
            else:
                future_flows = future_flows[1:]
        else:
            accrued_yf = year_fraction(
                p_start,
                settlement_date,
                term_sheet.day_count,
                ref_start=p_start,
                ref_end=p_end,
                freq=term_sheet.frequency,
                is_termination=False,
            )
            rate = _coupon_rate_for_period(term_sheet, p_start)
            accrued = active.outstanding_before * rate * accrued_yf

        return SettlementCashFlows(
            cashflows=future_flows,
            last_coupon_date=p_start,
            next_coupon_date=p_end,
            days_in_period=e_days,
            days_to_next_coupon=dsc_days,
            w=w,
            accrued_interest=accrued,
            is_ex_coupon=ex_coupon,
        )
