"""Unit tests for global numeric configuration (T0.2)."""

from __future__ import annotations

from decimal import (
    ROUND_HALF_EVEN,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)

import pytest

from yubi_bond.config import (
    BPS,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_PRESENTATION_DP,
    DEFAULT_SOLVER_TOL,
    ctx,
    round_presentation,
)


@pytest.mark.unit
def test_context_settings_and_isolation() -> None:
    c = ctx()
    assert c.prec == 40
    assert c.rounding == ROUND_HALF_EVEN
    assert c.traps[InvalidOperation]
    assert c.traps[DivisionByZero]
    assert c.traps[Overflow]

    # Mutating a returned context must not affect subsequent ctx() calls.
    c.prec = 10
    assert ctx().prec == 40


@pytest.mark.unit
def test_context_division_by_zero_trap() -> None:
    with localcontext(ctx()), pytest.raises(DivisionByZero):
        _ = Decimal("1") / Decimal("0")


@pytest.mark.unit
def test_context_invalid_operation_trap() -> None:
    with localcontext(ctx()), pytest.raises(InvalidOperation):
        _ = Decimal("0") / Decimal("0")


@pytest.mark.unit
def test_context_precision_40_digits() -> None:
    with localcontext(ctx()):
        third = Decimal("1") / Decimal("3")
        # 40 significant digits of '3'
        assert len(str(third).split(".")[1]) == 40


@pytest.mark.unit
def test_constants_and_presentation_rounding() -> None:
    assert BPS == Decimal("0.0001")
    assert DEFAULT_SOLVER_TOL == Decimal("1e-14")
    assert DEFAULT_MAX_ITERATIONS >= 50
    assert DEFAULT_PRESENTATION_DP == 6

    val = Decimal("101.1234565")
    # Half-to-even at 6 dp -> 101.123456
    assert round_presentation(val) == Decimal("101.123456")
    assert round_presentation(Decimal("101.1234575")) == Decimal("101.123458")
    assert round_presentation(val, dp=2) == Decimal("101.12")

    with pytest.raises(ValueError):
        round_presentation(val, dp=-1)
