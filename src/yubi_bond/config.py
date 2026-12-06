"""Global numeric configuration for the high-precision reference engine.

Output Rounding Policy
----------------------
Internal calculations in the reference engine NEVER round intermediate or
returned ``Decimal`` values; all arithmetic runs under a dedicated 40-digit
``ROUND_HALF_EVEN`` context with strict arithmetic traps. Rounding is applied
strictly at the presentation/formatting boundary (e.g. CLI tables, UI display,
or explicit ``round_presentation`` calls), defaulting to 6 decimal places for
prices and configurable per caller.
"""

from __future__ import annotations

from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)

DECIMAL_PRECISION: int = 40
DECIMAL_ROUNDING: str = ROUND_HALF_EVEN
DECIMAL_TRAPS = [InvalidOperation, DivisionByZero, Overflow]

BPS: Decimal = Decimal("0.0001")
DEFAULT_SOLVER_TOL: Decimal = Decimal("1e-14")
DEFAULT_MAX_ITERATIONS: int = 100
DEFAULT_PRESENTATION_DP: int = 6

ZERO: Decimal = Decimal("0")
ONE: Decimal = Decimal("1")
HUNDRED: Decimal = Decimal("100")


def ctx() -> Context:
    """Return a fresh copy of the deterministic 40-digit Decimal context."""
    return Context(
        prec=DECIMAL_PRECISION,
        rounding=DECIMAL_ROUNDING,
        traps=list(DECIMAL_TRAPS),
    )


def round_presentation(value: Decimal, dp: int = DEFAULT_PRESENTATION_DP) -> Decimal:
    """Round a Decimal strictly for presentation/display purposes."""
    if dp < 0:
        raise ValueError(f"Decimal places must be non-negative, got {dp}")
    with localcontext(ctx()):
        quantizer = Decimal(10) ** (-dp)
        return value.quantize(quantizer, rounding=ROUND_HALF_EVEN)
