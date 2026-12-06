"""Pydantic v2 models for term sheets, pricing/yield/risk requests, and responses."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Annotated, Any

from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    field_validator,
    model_validator,
)

from yubi_bond.calendars import BusinessDayConvention
from yubi_bond.config import HUNDRED, ZERO
from yubi_bond.daycount import DayCount
from yubi_bond.schedule import StubType


def _parse_finite_decimal(value: Any) -> Decimal:
    """Parse a value into a finite Decimal without float-arithmetic drift."""
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid Decimal")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"Non-finite Decimal: {value}")
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float: {value}")
        return Decimal(str(value))
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("Empty string is not a valid Decimal")
        try:
            d = Decimal(stripped)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid Decimal string: {value!r}") from exc
        if not d.is_finite():
            raise ValueError(f"Non-finite Decimal: {value!r}")
        return d
    raise ValueError(f"Cannot convert {type(value).__name__} to Decimal")


FiniteDecimal = Annotated[
    Decimal,
    BeforeValidator(_parse_finite_decimal),
    PlainSerializer(lambda d: str(d), return_type=str, when_used="json"),
]


class CouponType(str, Enum):
    """Supported bond coupon/principal structures."""

    FIXED = "fixed"
    ZERO = "zero"
    STEP_UP = "step_up"
    AMORTIZING = "amortizing"


class YieldConvention(str, Enum):
    """Supported yield compounding conventions."""

    PERIODIC = "periodic"
    ANNUAL = "annual"
    CONTINUOUS = "continuous"
    SIMPLE = "simple"


class PriceType(str, Enum):
    """Quote price convention."""

    CLEAN = "clean"
    DIRTY = "dirty"


class CouponStep(BaseModel):
    """Dated coupon-rate step for step-up bonds."""

    model_config = ConfigDict(frozen=True)

    effective_date: date
    coupon_rate: FiniteDecimal = Field(ge=ZERO)


class AmortizationStep(BaseModel):
    """Dated principal redemption percentage for amortizing/sinking bonds."""

    model_config = ConfigDict(frozen=True)

    date: date
    pct: FiniteDecimal = Field(gt=ZERO, le=HUNDRED)


class TermSheet(BaseModel):
    """Validated bond term sheet."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    isin: str = Field(
        min_length=1,
        validation_alias=AliasChoices("isin", "id"),
    )
    face_value: FiniteDecimal = Field(default=HUNDRED, gt=ZERO)
    coupon_rate: FiniteDecimal = Field(default=ZERO, ge=ZERO)
    frequency: int = Field(default=2)
    day_count: DayCount = Field(default=DayCount.ACT_ACT_ICMA)
    issue_date: date
    maturity_date: date
    first_coupon_date: date | None = None
    business_day_convention: BusinessDayConvention = Field(
        default=BusinessDayConvention.MODIFIED_FOLLOWING
    )
    calendar: str = Field(default="weekend")
    end_of_month: bool = False
    stub: StubType = Field(default=StubType.STUB_SHORT_FIRST)
    settlement_lag_days: int = Field(default=2, ge=0)
    ex_coupon_days: int = Field(default=0, ge=0)
    redemption_pct: FiniteDecimal = Field(default=HUNDRED, gt=ZERO)
    coupon_type: CouponType = Field(default=CouponType.FIXED)
    coupon_steps: list[CouponStep] | None = None
    amortization_schedule: list[AmortizationStep] | None = None

    @field_validator("frequency")
    @classmethod
    def _validate_frequency(cls, v: int) -> int:
        if v not in (1, 2, 4, 12):
            raise ValueError(f"frequency must be one of 1, 2, 4, 12; got {v}")
        return v

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> TermSheet:
        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"maturity_date ({self.maturity_date}) must be after issue_date ({self.issue_date})"
            )

        if self.first_coupon_date is not None and (
            self.first_coupon_date <= self.issue_date
            or self.first_coupon_date > self.maturity_date
        ):
            raise ValueError(
                f"first_coupon_date ({self.first_coupon_date}) must satisfy "
                f"issue_date < first_coupon_date <= maturity_date"
            )

        if self.coupon_type == CouponType.ZERO:
            if self.coupon_rate != ZERO:
                raise ValueError("Zero-coupon bond must have coupon_rate == 0")
            if self.coupon_steps:
                raise ValueError("Zero-coupon bond cannot specify coupon_steps")

        if self.coupon_type == CouponType.STEP_UP:
            if not self.coupon_steps:
                raise ValueError("Step-up bond requires non-empty coupon_steps")
            prev_d: date | None = None
            for step in self.coupon_steps:
                if step.effective_date < self.issue_date or step.effective_date > self.maturity_date:
                    raise ValueError(
                        f"Step date {step.effective_date} must lie within "
                        f"[{self.issue_date}, {self.maturity_date}]"
                    )
                if prev_d is not None and step.effective_date <= prev_d:
                    raise ValueError("coupon_steps must be strictly increasing by effective_date")
                prev_d = step.effective_date

        if self.coupon_type == CouponType.AMORTIZING:
            if not self.amortization_schedule:
                raise ValueError("Amortizing bond requires non-empty amortization_schedule")
            prev_a: date | None = None
            total_pct = ZERO
            for amort in self.amortization_schedule:
                if amort.date <= self.issue_date or amort.date > self.maturity_date:
                    raise ValueError(
                        f"Amortization date {amort.date} must lie within "
                        f"({self.issue_date}, {self.maturity_date}]"
                    )
                if prev_a is not None and amort.date <= prev_a:
                    raise ValueError("amortization_schedule dates must be strictly increasing")
                prev_a = amort.date
                total_pct += amort.pct
            if total_pct != HUNDRED:
                raise ValueError(
                    f"amortization_schedule percentages must sum to 100; got {total_pct}"
                )

        return self


class PriceRequest(BaseModel):
    """Request payload for pricing from yield."""

    term_sheet: TermSheet
    settlement_date: date
    yield_rate: FiniteDecimal
    yield_convention: YieldConvention = YieldConvention.PERIODIC


class PriceResponse(BaseModel):
    """Response payload for bond pricing."""

    isin: str
    settlement_date: date
    clean_price: FiniteDecimal
    dirty_price: FiniteDecimal
    accrued_interest: FiniteDecimal
    yield_rate: FiniteDecimal
    yield_convention: YieldConvention


class YieldRequest(BaseModel):
    """Request payload for solving yield from price."""

    term_sheet: TermSheet
    settlement_date: date
    price: FiniteDecimal = Field(gt=ZERO)
    price_type: PriceType = PriceType.CLEAN
    yield_convention: YieldConvention = YieldConvention.PERIODIC


class YieldResponse(BaseModel):
    """Response payload for yield solver."""

    isin: str
    settlement_date: date
    yield_rate: FiniteDecimal
    yield_convention: YieldConvention
    iterations: int
    residual: FiniteDecimal
    converged: bool
    method_used: str


class RiskRequest(BaseModel):
    """Request payload for analytic and effective risk measures."""

    term_sheet: TermSheet
    settlement_date: date
    yield_rate: FiniteDecimal
    yield_convention: YieldConvention = YieldConvention.PERIODIC


class RiskResponse(BaseModel):
    """Response payload for risk measures."""

    isin: str
    settlement_date: date
    clean_price: FiniteDecimal
    dirty_price: FiniteDecimal
    accrued_interest: FiniteDecimal
    macaulay_duration: FiniteDecimal
    modified_duration: FiniteDecimal
    convexity: FiniteDecimal
    dv01: FiniteDecimal
    yield_elasticity: FiniteDecimal


class ScheduleRequest(BaseModel):
    """Request payload for schedule/cashflow inspection."""

    term_sheet: TermSheet
    settlement_date: date | None = None


class ApiError(BaseModel):
    """Consistent error response schema."""

    code: str
    message: str
    field: str | None = None
