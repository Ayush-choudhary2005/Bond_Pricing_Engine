"""Batch pricing/risk/yield engine with bounded schedule cache and deterministic sharding."""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

import numpy as np

from yubi_bond.cashflows import CashFlow, CashFlowError, build_cashflows, slice_cashflows_for_settlement
from yubi_bond.models import CouponType, TermSheet, YieldConvention
from yubi_bond.reference.pricing import zero_coupon_time_years
from yubi_bond.fast.kernels import (
    BatchArrays,
    price_from_yield_batch,
    risk_from_yield_batch,
    yield_from_price_batch,
)

_CACHE_MAXSIZE = 4096
_CASHFLOW_CACHE: OrderedDict[str, list[CashFlow]] = OrderedDict()
_CACHE_HITS = 0
_CACHE_MISSES = 0


def _schedule_key(ts: TermSheet) -> str:
    payload = {
        "face_value": str(ts.face_value),
        "coupon_rate": str(ts.coupon_rate),
        "frequency": ts.frequency,
        "day_count": ts.day_count.value,
        "issue_date": ts.issue_date.isoformat(),
        "maturity_date": ts.maturity_date.isoformat(),
        "first_coupon_date": ts.first_coupon_date.isoformat() if ts.first_coupon_date else None,
        "bdc": ts.business_day_convention.value,
        "calendar": ts.calendar,
        "eom": ts.end_of_month,
        "stub": ts.stub.value,
        "redemption_pct": str(ts.redemption_pct),
        "coupon_type": ts.coupon_type.value,
        "coupon_steps": (
            [(s.effective_date.isoformat(), str(s.coupon_rate)) for s in ts.coupon_steps]
            if ts.coupon_steps
            else None
        ),
        "amortization_schedule": (
            [(a.date.isoformat(), str(a.pct)) for a in ts.amortization_schedule]
            if ts.amortization_schedule
            else None
        ),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def get_cached_cashflows(ts: TermSheet) -> list[CashFlow]:
    """Return cached full-lifecycle cash flows for ``ts`` (bounded LRU)."""
    global _CACHE_HITS, _CACHE_MISSES
    key = _schedule_key(ts)
    cached = _CASHFLOW_CACHE.get(key)
    if cached is not None:
        _CACHE_HITS += 1
        _CASHFLOW_CACHE.move_to_end(key)
        return cached
    _CACHE_MISSES += 1
    flows = build_cashflows(ts)
    _CASHFLOW_CACHE[key] = flows
    if len(_CASHFLOW_CACHE) > _CACHE_MAXSIZE:
        _CASHFLOW_CACHE.popitem(last=False)
    return flows


def cache_stats() -> dict[str, int]:
    """Return schedule-cache hits, misses, and current size."""
    return {"hits": _CACHE_HITS, "misses": _CACHE_MISSES, "size": len(_CASHFLOW_CACHE)}


def clear_cache() -> None:
    """Clear the bounded cash-flow schedule cache and reset counters."""
    global _CACHE_HITS, _CACHE_MISSES
    _CASHFLOW_CACHE.clear()
    _CACHE_HITS = 0
    _CACHE_MISSES = 0


@dataclass(frozen=True, slots=True)
class BatchItem:
    """Single item in a batch pricing/risk/yield job."""

    term_sheet: TermSheet | dict[str, Any]
    settlement_date: date | str
    yield_rate: float | Decimal | None = None
    price: float | Decimal | None = None
    price_type: str = "clean"
    yield_convention: str = YieldConvention.PERIODIC.value


@dataclass(frozen=True, slots=True)
class BatchRowResult:
    """Per-bond batch output preserving input index and error isolation."""

    index: int
    isin: str
    ok: bool
    error_code: str | None = None
    error_message: str | None = None
    clean_price: float | None = None
    dirty_price: float | None = None
    accrued_interest: float | None = None
    yield_rate: float | None = None
    macaulay_duration: float | None = None
    modified_duration: float | None = None
    convexity: float | None = None
    dv01: float | None = None
    yield_elasticity: float | None = None


def _prepare_row(
    idx: int,
    item: BatchItem,
    mode: str,
) -> tuple[
    TermSheet | None,
    list[float] | None,
    list[float] | None,
    float,
    float,
    float,
    bool,
    float,
    str,
    BatchRowResult | None,
]:
    isin = ""
    try:
        ts = (
            item.term_sheet
            if isinstance(item.term_sheet, TermSheet)
            else TermSheet.model_validate(item.term_sheet)
        )
        isin = ts.isin
    except Exception as exc:
        return (
            None,
            None,
            None,
            0.0,
            0.0,
            0.0,
            False,
            0.0,
            "periodic",
            BatchRowResult(
                index=idx,
                isin=str(item.term_sheet.get("isin", "")) if isinstance(item.term_sheet, dict) else "",
                ok=False,
                error_code="INVALID_TERM_SHEET",
                error_message=str(exc),
            ),
        )

    try:
        settle = (
            item.settlement_date
            if isinstance(item.settlement_date, date)
            else date.fromisoformat(str(item.settlement_date))
        )
    except Exception as exc:
        return (
            None,
            None,
            None,
            0.0,
            0.0,
            0.0,
            False,
            0.0,
            "periodic",
            BatchRowResult(
                index=idx,
                isin=isin,
                ok=False,
                error_code="INVALID_SETTLEMENT_DATE",
                error_message=str(exc),
            ),
        )

    # Warm schedule cache for valid term sheets
    _ = get_cached_cashflows(ts)

    try:
        sc = slice_cashflows_for_settlement(ts, settle)
    except CashFlowError as exc:
        return (
            None,
            None,
            None,
            0.0,
            0.0,
            0.0,
            False,
            0.0,
            "periodic",
            BatchRowResult(
                index=idx,
                isin=isin,
                ok=False,
                error_code="SETTLEMENT_ERROR",
                error_message=str(exc),
            ),
        )

    conv = str(item.yield_convention).lower()
    if conv not in ("periodic", "annual", "continuous", "simple"):
        return (
            None,
            None,
            None,
            0.0,
            0.0,
            0.0,
            False,
            0.0,
            conv,
            BatchRowResult(
                index=idx,
                isin=isin,
                ok=False,
                error_code="INVALID_CONVENTION",
                error_message=f"Unsupported yield_convention: {conv!r}",
            ),
        )

    raw_val = item.price if mode == "yield" else item.yield_rate
    if raw_val is None:
        return (
            None,
            None,
            None,
            0.0,
            0.0,
            0.0,
            False,
            0.0,
            conv,
            BatchRowResult(
                index=idx,
                isin=isin,
                ok=False,
                error_code="MISSING_INPUT",
                error_message=f"Missing {'price' if mode == 'yield' else 'yield_rate'}",
            ),
        )
    val_f = float(raw_val)
    if not math.isfinite(val_f):
        return (
            None,
            None,
            None,
            0.0,
            0.0,
            0.0,
            False,
            0.0,
            conv,
            BatchRowResult(
                index=idx,
                isin=isin,
                ok=False,
                error_code="NON_FINITE_INPUT",
                error_message="Input yield/price must be finite",
            ),
        )

    f = float(ts.frequency)
    w_f = float(sc.w)
    ai_f = float(sc.accrued_interest)
    amounts_f = [float(cf.total) for cf in sc.cashflows]

    if ts.coupon_type == CouponType.ZERO:
        t0 = float(zero_coupon_time_years(settle, ts.maturity_date, ts.day_count))
        times_f = [t0]
        is_last = (t0 * f) <= 1.0 and conv == "periodic"
    else:
        times_f = [(w_f + k) / f for k in range(len(amounts_f))]
        is_last = len(amounts_f) == 1 and w_f <= 1.0

    return ts, times_f, amounts_f, w_f, ai_f, f, is_last, val_f, conv, None


def _run_chunk(args: tuple[int, list[BatchItem], str]) -> list[BatchRowResult]:
    offset, items, mode = args
    results: list[BatchRowResult | None] = [None] * len(items)

    # Group valid rows by (yield_convention, price_type if yield) for vectorized execution
    groups: dict[tuple[str, str], list[tuple[int, str, list[float], list[float], float, float, float, bool, float]]] = {}

    for local_i, item in enumerate(items):
        ts, times_f, amounts_f, w_f, ai_f, f, is_last, val_f, conv, err_row = _prepare_row(
            offset + local_i, item, mode
        )
        if err_row is not None or ts is None or times_f is None or amounts_f is None:
            results[local_i] = err_row
            continue
        p_type = item.price_type.lower() if mode == "yield" else "clean"
        groups.setdefault((conv, p_type), []).append(
            (local_i, ts.isin, times_f, amounts_f, w_f, ai_f, f, is_last, val_f)
        )

    for (conv, p_type), rows in groups.items():
        b = len(rows)
        k_max = max(len(r[2]) for r in rows)
        times = np.zeros((b, k_max), dtype=np.float64)
        cfs = np.zeros((b, k_max), dtype=np.float64)
        mask = np.zeros((b, k_max), dtype=bool)
        w_arr = np.empty(b, dtype=np.float64)
        ai_arr = np.empty(b, dtype=np.float64)
        f_arr = np.empty(b, dtype=np.float64)
        last_arr = np.empty(b, dtype=bool)
        vals_arr = np.empty(b, dtype=np.float64)

        for r_idx, row in enumerate(rows):
            _li, _isin, t_list, c_list, w_f, ai_f, f, is_last, val_f = row
            k = len(t_list)
            times[r_idx, :k] = t_list
            cfs[r_idx, :k] = c_list
            mask[r_idx, :k] = True
            w_arr[r_idx] = w_f
            ai_arr[r_idx] = ai_f
            f_arr[r_idx] = f
            last_arr[r_idx] = is_last
            vals_arr[r_idx] = val_f

        arrays = BatchArrays(
            times=times,
            cashflows=cfs,
            mask=mask,
            w=w_arr,
            ai=ai_arr,
            freq=f_arr,
            is_last_period=last_arr,
        )

        if mode == "price":
            p_res = price_from_yield_batch(arrays, vals_arr, convention=conv)
            for r_idx, row in enumerate(rows):
                local_i, isin = row[0], row[1]
                clean_v = float(p_res.clean[r_idx])
                dirty_v = float(p_res.dirty[r_idx])
                if not (math.isfinite(clean_v) and math.isfinite(dirty_v)):
                    results[local_i] = BatchRowResult(
                        index=offset + local_i,
                        isin=isin,
                        ok=False,
                        error_code="DOMAIN_ERROR",
                        error_message="Yield outside pricing domain",
                    )
                else:
                    results[local_i] = BatchRowResult(
                        index=offset + local_i,
                        isin=isin,
                        ok=True,
                        clean_price=clean_v,
                        dirty_price=dirty_v,
                        accrued_interest=float(p_res.accrued[r_idx]),
                        yield_rate=float(vals_arr[r_idx]),
                    )
        elif mode == "price_risk":
            rk_res = risk_from_yield_batch(arrays, vals_arr, convention=conv)
            for r_idx, row in enumerate(rows):
                local_i, isin = row[0], row[1]
                clean_v = float(rk_res.clean[r_idx])
                dirty_v = float(rk_res.dirty[r_idx])
                if not (math.isfinite(clean_v) and math.isfinite(dirty_v)):
                    results[local_i] = BatchRowResult(
                        index=offset + local_i,
                        isin=isin,
                        ok=False,
                        error_code="DOMAIN_ERROR",
                        error_message="Yield outside pricing domain",
                    )
                else:
                    results[local_i] = BatchRowResult(
                        index=offset + local_i,
                        isin=isin,
                        ok=True,
                        clean_price=clean_v,
                        dirty_price=dirty_v,
                        accrued_interest=float(rk_res.accrued[r_idx]),
                        yield_rate=float(vals_arr[r_idx]),
                        macaulay_duration=float(rk_res.macaulay_duration[r_idx]),
                        modified_duration=float(rk_res.modified_duration[r_idx]),
                        convexity=float(rk_res.convexity[r_idx]),
                        dv01=float(rk_res.dv01[r_idx]),
                        yield_elasticity=float(rk_res.yield_elasticity[r_idx]),
                    )
        elif mode == "yield":
            y_res = yield_from_price_batch(
                arrays, vals_arr, price_type=p_type, convention=conv
            )
            for r_idx, row in enumerate(rows):
                local_i, isin = row[0], row[1]
                if not bool(y_res.converged[r_idx]):
                    results[local_i] = BatchRowResult(
                        index=offset + local_i,
                        isin=isin,
                        ok=False,
                        error_code="SOLVER_NOT_CONVERGED",
                        error_message="Yield solver failed to converge for target price",
                    )
                else:
                    results[local_i] = BatchRowResult(
                        index=offset + local_i,
                        isin=isin,
                        ok=True,
                        yield_rate=float(y_res.yields[r_idx]),
                        accrued_interest=float(ai_arr[r_idx]),
                    )
        else:
            raise ValueError(f"Unsupported batch mode: {mode!r}")

    return [r for r in results if r is not None]


def run_batch(
    items: Sequence[BatchItem],
    *,
    mode: str = "price_risk",
    workers: int = 1,
    chunk_size: int = 5000,
) -> list[BatchRowResult]:
    """Execute a batch pricing, risk, or yield-solve job deterministically."""
    if not items:
        return []
    item_list = list(items)
    if workers <= 1 or len(item_list) <= 1:
        return _run_chunk((0, item_list, mode))

    chunks: list[tuple[int, list[BatchItem], str]] = []
    eff_chunk = max(1, min(chunk_size, math.ceil(len(item_list) / workers)))
    for start in range(0, len(item_list), eff_chunk):
        chunks.append((start, item_list[start : start + eff_chunk], mode))

    merged: list[BatchRowResult] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk_res in pool.map(_run_chunk, chunks):
            merged.extend(chunk_res)
    merged.sort(key=lambda r: r.index)
    return merged
