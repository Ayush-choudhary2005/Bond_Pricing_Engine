"""Unit tests for Pydantic term-sheet and request/response models (T2.1)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from yubi_bond.daycount import DayCount
from yubi_bond.models import (
    AmortizationStep,
    CouponStep,
    CouponType,
    TermSheet,
)


@pytest.mark.unit
def test_termsheet_decimal_json_roundtrip_is_lossless() -> None:
    ts = TermSheet(
        id="IN0020240019",
        face_value="1000.00000000000000000001",
        coupon_rate="0.07185000000000000000001",
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
    )
    assert ts.isin == "IN0020240019"
    dumped = ts.model_dump_json()
    reloaded = TermSheet.model_validate_json(dumped)
    assert reloaded.face_value == Decimal("1000.00000000000000000001")
    assert reloaded.coupon_rate == Decimal("0.07185000000000000000001")
    assert reloaded == ts


@pytest.mark.unit
def test_termsheet_rejects_invalid_dates_and_frequency() -> None:
    with pytest.raises(ValidationError):
        TermSheet(
            isin="BAD1",
            issue_date=date(2026, 1, 1),
            maturity_date=date(2025, 1, 1),
        )
    with pytest.raises(ValidationError):
        TermSheet(
            isin="BAD2",
            frequency=3,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
        )
    with pytest.raises(ValidationError):
        TermSheet(
            isin="BAD3",
            coupon_rate="nan",
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
        )
    with pytest.raises(ValidationError):
        TermSheet(
            isin="BAD4",
            coupon_rate=float("inf"),
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
        )


@pytest.mark.unit
def test_termsheet_zero_stepup_amortizing_validators() -> None:
    # Zero coupon with non-zero coupon rate fails
    with pytest.raises(ValidationError):
        TermSheet(
            isin="ZBAD",
            coupon_type=CouponType.ZERO,
            coupon_rate="0.05",
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
        )

    # Step-up with out-of-range step date fails
    with pytest.raises(ValidationError):
        TermSheet(
            isin="SBAD",
            coupon_type=CouponType.STEP_UP,
            coupon_rate="0.04",
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
            coupon_steps=[CouponStep(effective_date=date(2027, 1, 1), coupon_rate="0.06")],
        )

    # Amortizing not summing to 100 fails
    with pytest.raises(ValidationError):
        TermSheet(
            isin="ABAD",
            coupon_type=CouponType.AMORTIZING,
            coupon_rate="0.05",
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
            amortization_schedule=[
                AmortizationStep(date=date(2025, 1, 1), pct="40"),
                AmortizationStep(date=date(2026, 1, 1), pct="50"),
            ],
        )

    # Valid amortizing
    ok = TermSheet(
        isin="AOK",
        coupon_type=CouponType.AMORTIZING,
        coupon_rate="0.05",
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        amortization_schedule=[
            AmortizationStep(date=date(2025, 1, 1), pct="40"),
            AmortizationStep(date=date(2026, 1, 1), pct="60"),
        ],
    )
    assert ok.coupon_type == CouponType.AMORTIZING
