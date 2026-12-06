"""Zero-rate curve construction, interpolation, and par-yield bootstrapping."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from datetime import date
from decimal import Decimal, InvalidOperation, localcontext
from enum import Enum
from pathlib import Path

import numpy as np

from yubi_bond.config import HUNDRED, ONE, ZERO, ctx
from yubi_bond.daycount import DayCount, year_fraction
from yubi_bond.schedule import generate_schedule


class CurveError(ValueError):
    """Raised on invalid curve inputs, non-monotonic dates, or bootstrap failure."""


class InterpolationMethod(str, Enum):
    """Supported zero-curve interpolation schemes."""

    LINEAR_ZERO = "linear_zero"
    LOG_LINEAR_DF = "log_linear_df"


class ZeroCurve:
    """Continuous-compounded zero-rate curve with exact Decimal evaluation.

    Extrapolation beyond the shortest and longest tenor is flat on the
    continuous zero rate ``r(t)``, with ``DF(0) = 1``.
    """

    def __init__(
        self,
        reference_date: date,
        nodes: Sequence[tuple[date, Decimal]],
        *,
        day_count: DayCount = DayCount.ACT_365F,
        interpolation: InterpolationMethod = InterpolationMethod.LINEAR_ZERO,
    ) -> None:
        if not nodes:
            raise CurveError("ZeroCurve requires at least one (date, rate) node")
        if day_count == DayCount.ACT_ACT_ICMA:
            raise CurveError("ZeroCurve day_count cannot be ACT/ACT_ICMA (requires ref period)")

        self.reference_date = reference_date
        self.day_count = day_count
        self.interpolation = interpolation

        parsed_nodes: list[tuple[date, Decimal, Decimal, Decimal]] = []
        prev_d: date | None = None
        with localcontext(ctx()):
            for d, r in nodes:
                if not isinstance(r, Decimal):
                    r = Decimal(str(r))
                if not r.is_finite():
                    raise CurveError(f"Non-finite zero rate at {d}: {r}")
                if abs(r) > Decimal("5"):
                    raise CurveError(f"Zero rate out of reasonable bounds [-5, 5]: {r}")
                if d <= reference_date:
                    raise CurveError(
                        f"Curve node date {d} must be strictly after reference_date {reference_date}"
                    )
                if prev_d is not None and d <= prev_d:
                    raise CurveError(
                        f"Curve dates must be strictly increasing (duplicate/unsorted at {d})"
                    )
                prev_d = d
                t = year_fraction(reference_date, d, day_count, is_termination=True)
                log_df = -r * t
                parsed_nodes.append((d, t, r, log_df))

        self._dates = [x[0] for x in parsed_nodes]
        self._times = [x[1] for x in parsed_nodes]
        self._rates = [x[2] for x in parsed_nodes]
        self._log_dfs = [x[3] for x in parsed_nodes]

    @property
    def dates(self) -> tuple[date, ...]:
        return tuple(self._dates)

    @property
    def times(self) -> tuple[Decimal, ...]:
        return tuple(self._times)

    @property
    def rates(self) -> tuple[Decimal, ...]:
        return tuple(self._rates)

    def zero_rate_t(self, t: Decimal) -> Decimal:
        """Evaluate continuous zero rate at year fraction ``t >= 0``."""
        if t < ZERO:
            raise CurveError(f"Negative time t={t} not allowed")
        with localcontext(ctx()):
            if t == ZERO or t <= self._times[0]:
                return self._rates[0]
            if t >= self._times[-1]:
                return self._rates[-1]

            # Binary search for bracket [i, i+1]
            lo, hi = 0, len(self._times) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if self._times[mid] <= t:
                    lo = mid
                else:
                    hi = mid

            t0, t1 = self._times[lo], self._times[hi]
            if t == t0:
                return self._rates[lo]
            if t == t1:
                return self._rates[hi]

            w = (t - t0) / (t1 - t0)
            if self.interpolation == InterpolationMethod.LINEAR_ZERO:
                r0, r1 = self._rates[lo], self._rates[hi]
                return r0 + w * (r1 - r0)
            # LOG_LINEAR_DF: interpolate ln(DF) = -r*t linearly, then r = -ln(DF)/t
            ld0, ld1 = self._log_dfs[lo], self._log_dfs[hi]
            ld = ld0 + w * (ld1 - ld0)
            return -ld / t

    def discount_factor_t(self, t: Decimal) -> Decimal:
        """Evaluate discount factor ``DF(t)`` at year fraction ``t >= 0``."""
        if t < ZERO:
            raise CurveError(f"Negative time t={t} not allowed")
        if t == ZERO:
            return ONE
        with localcontext(ctx()):
            if t <= self._times[0]:
                return (-self._rates[0] * t).exp()
            if t >= self._times[-1]:
                return (-self._rates[-1] * t).exp()

            if self.interpolation == InterpolationMethod.LOG_LINEAR_DF:
                lo, hi = 0, len(self._times) - 1
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if self._times[mid] <= t:
                        lo = mid
                    else:
                        hi = mid
                t0, t1 = self._times[lo], self._times[hi]
                w = (t - t0) / (t1 - t0)
                ld = self._log_dfs[lo] + w * (self._log_dfs[hi] - self._log_dfs[lo])
                return ld.exp()

            r = self.zero_rate_t(t)
            return (-r * t).exp()

    def zero_rate(self, target_date: date) -> Decimal:
        """Evaluate continuous zero rate at ``target_date >= reference_date``."""
        if target_date < self.reference_date:
            raise CurveError(
                f"target_date {target_date} precedes reference_date {self.reference_date}"
            )
        t = year_fraction(
            self.reference_date, target_date, self.day_count, is_termination=True
        )
        return self.zero_rate_t(t)

    def discount_factor(self, target_date: date) -> Decimal:
        """Evaluate discount factor at ``target_date >= reference_date``."""
        if target_date < self.reference_date:
            raise CurveError(
                f"target_date {target_date} precedes reference_date {self.reference_date}"
            )
        t = year_fraction(
            self.reference_date, target_date, self.day_count, is_termination=True
        )
        return self.discount_factor_t(t)

    def to_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Export ``(times, zero_rates, log_dfs)`` as float64 numpy arrays."""
        times = np.array([float(t) for t in self._times], dtype=np.float64)
        rates = np.array([float(r) for r in self._rates], dtype=np.float64)
        log_dfs = np.array([float(ld) for ld in self._log_dfs], dtype=np.float64)
        return times, rates, log_dfs


def par_instrument_price(
    curve: ZeroCurve,
    maturity_date: date,
    par_rate: Decimal,
    freq: int,
) -> Decimal:
    """Price a par coupon bond (face 100) off ``curve`` for bootstrap verification."""
    with localcontext(ctx()):
        periods = generate_schedule(curve.reference_date, None, maturity_date, freq)
        total = ZERO
        for idx, p in enumerate(periods):
            yf = year_fraction(
                p.accrual_start,
                p.accrual_end,
                curve.day_count,
                is_termination=(idx == len(periods) - 1),
            )
            cf = HUNDRED * par_rate * yf
            if idx == len(periods) - 1:
                cf += HUNDRED
            df = curve.discount_factor(p.accrual_end)
            total += cf * df
        return total


def bootstrap_par_curve(
    reference_date: date,
    par_quotes: Sequence[tuple[date, Decimal]],
    *,
    freq: int = 2,
    day_count: DayCount = DayCount.ACT_365F,
    interpolation: InterpolationMethod = InterpolationMethod.LINEAR_ZERO,
) -> ZeroCurve:
    """Bootstrap a ``ZeroCurve`` from ``(maturity_date, par_rate)`` quotes."""
    if not par_quotes:
        raise CurveError("par_quotes cannot be empty")
    if day_count == DayCount.ACT_ACT_ICMA:
        raise CurveError("Bootstrap day_count cannot be ACT/ACT_ICMA")

    with localcontext(ctx()):
        # Validate monotonic dates upfront
        sorted_quotes = list(par_quotes)
        prev_d: date | None = None
        for d, r in sorted_quotes:
            if d <= reference_date:
                raise CurveError(f"Par quote date {d} must be after {reference_date}")
            if prev_d is not None and d <= prev_d:
                raise CurveError(f"Par quote dates must be strictly increasing at {d}")
            if not r.is_finite() or r < Decimal("-0.5") or r > Decimal("5"):
                raise CurveError(f"Invalid par rate {r} at {d}")
            prev_d = d

        boot_nodes: list[tuple[date, Decimal]] = []
        tol = Decimal("1e-16")

        for mat_d, par_rate in sorted_quotes:
            def eval_err(r_cand: Decimal, _mat: date = mat_d, _rate: Decimal = par_rate) -> Decimal:
                candidate_curve = ZeroCurve(
                    reference_date,
                    [*boot_nodes, (_mat, r_cand)],
                    day_count=day_count,
                    interpolation=interpolation,
                )
                return par_instrument_price(candidate_curve, _mat, _rate, freq) - HUNDRED

            lo = Decimal("-0.5")
            hi = Decimal("2.0")
            f_lo = eval_err(lo)
            f_hi = eval_err(hi)
            if f_lo < ZERO or f_hi > ZERO:
                raise CurveError(f"Failed to bracket zero rate for par quote {mat_d} ({par_rate})")

            for _ in range(120):
                mid = (lo + hi) / Decimal("2")
                f_mid = eval_err(mid)
                if abs(f_mid) <= tol or (hi - lo) <= tol:
                    boot_nodes.append((mat_d, mid))
                    break
                if f_mid > ZERO:
                    lo = mid
                else:
                    hi = mid
            else:
                boot_nodes.append((mat_d, (lo + hi) / Decimal("2")))

        return ZeroCurve(
            reference_date,
            boot_nodes,
            day_count=day_count,
            interpolation=interpolation,
        )


def _parse_rate_decimal(raw: object, context_label: str) -> Decimal:
    if isinstance(raw, bool):
        raise CurveError(f"Invalid boolean rate at {context_label}")
    try:
        d = raw if isinstance(raw, Decimal) else Decimal(str(raw).strip())
    except InvalidOperation as exc:
        raise CurveError(f"Malformed numeric rate {raw!r} at {context_label}") from exc
    if not d.is_finite():
        raise CurveError(f"Non-finite rate {raw!r} at {context_label}")
    return d


def _validate_curve_staleness(
    reference_date: date,
    *,
    as_of: date | None = None,
    max_age_days: int | None = None,
) -> None:
    if as_of is not None and max_age_days is not None:
        age = (as_of - reference_date).days
        if age > max_age_days:
            raise CurveError(
                f"Stale curve: reference_date {reference_date} is {age} days old "
                f"(max {max_age_days})"
            )


def load_curve_json(
    path: str | Path,
    *,
    as_of: date | None = None,
    max_age_days: int | None = None,
) -> ZeroCurve:
    """Load and validate a ``ZeroCurve`` (zero or par quotes) from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "reference_date" not in raw or "nodes" not in raw:
        raise CurveError("Curve JSON must be an object with 'reference_date' and 'nodes'")

    ref_date = date.fromisoformat(str(raw["reference_date"]))
    _validate_curve_staleness(ref_date, as_of=as_of, max_age_days=max_age_days)

    dc = DayCount(raw.get("day_count", DayCount.ACT_365F.value))
    interp = InterpolationMethod(raw.get("interpolation", InterpolationMethod.LINEAR_ZERO.value))
    quote_type = str(raw.get("quote_type", "zero")).lower()
    freq = int(raw.get("freq", 2))

    nodes: list[tuple[date, Decimal]] = []
    for item in raw["nodes"]:
        if not isinstance(item, dict) or "date" not in item:
            raise CurveError("Each curve node must have 'date' and 'rate' (or 'df')")
        d = date.fromisoformat(str(item["date"]))
        if "df" in item:
            df = _parse_rate_decimal(item["df"], str(d))
            if df <= ZERO:
                raise CurveError(f"Discount factor must be positive at {d}; got {df}")
            with localcontext(ctx()):
                t = year_fraction(ref_date, d, dc, is_termination=True)
                if t <= ZERO:
                    raise CurveError(f"Curve node {d} must be after {ref_date}")
                rate = -df.ln() / t
        elif "rate" in item:
            rate = _parse_rate_decimal(item["rate"], str(d))
        else:
            raise CurveError(f"Node at {d} missing 'rate' or 'df'")
        nodes.append((d, rate))

    if quote_type == "par":
        return bootstrap_par_curve(
            ref_date, nodes, freq=freq, day_count=dc, interpolation=interp
        )
    if quote_type == "zero":
        return ZeroCurve(ref_date, nodes, day_count=dc, interpolation=interp)
    raise CurveError(f"Unsupported quote_type: {quote_type!r}")


def load_curve_csv(
    path: str | Path,
    reference_date: date,
    *,
    day_count: DayCount = DayCount.ACT_365F,
    interpolation: InterpolationMethod = InterpolationMethod.LINEAR_ZERO,
    quote_type: str = "zero",
    freq: int = 2,
    as_of: date | None = None,
    max_age_days: int | None = None,
) -> ZeroCurve:
    """Load and validate a ``ZeroCurve`` from a CSV file with ``date,rate`` columns."""
    _validate_curve_staleness(reference_date, as_of=as_of, max_age_days=max_age_days)
    nodes: list[tuple[date, Decimal]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "date" not in reader.fieldnames or "rate" not in reader.fieldnames:
            raise CurveError("Curve CSV must contain 'date' and 'rate' columns")
        for row_idx, row in enumerate(reader, start=2):
            try:
                d = date.fromisoformat(str(row["date"]).strip())
            except Exception as exc:
                raise CurveError(f"Malformed date at CSV row {row_idx}: {row.get('date')!r}") from exc
            rate = _parse_rate_decimal(row["rate"], f"row {row_idx}")
            nodes.append((d, rate))

    if quote_type == "par":
        return bootstrap_par_curve(
            reference_date, nodes, freq=freq, day_count=day_count, interpolation=interpolation
        )
    if quote_type == "zero":
        return ZeroCurve(
            reference_date, nodes, day_count=day_count, interpolation=interpolation
        )
    raise CurveError(f"Unsupported quote_type: {quote_type!r}")
