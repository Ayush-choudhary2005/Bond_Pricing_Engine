"""Command-line interface for yubi_bond (using stdlib argparse)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from yubi_bond.cashflows import build_cashflows, slice_cashflows_for_settlement
from yubi_bond.curves import InterpolationMethod, load_curve_csv, load_curve_json
from yubi_bond.daycount import DayCount
from yubi_bond.elasticity import (
    fit_demand_elasticity,
    load_orders_csv,
    recommend_quote,
)
from yubi_bond.fast.batch import BatchItem, run_batch
from yubi_bond.models import PriceType, TermSheet, YieldConvention
from yubi_bond.reference.pricing import price_from_yield
from yubi_bond.reference.risk import analytic_risk
from yubi_bond.reference.yield_solver import yield_from_price


def _load_term_sheet(source: str) -> TermSheet:
    p = Path(source)
    if p.exists() and p.is_file():
        return TermSheet.model_validate_json(p.read_text(encoding="utf-8"))
    return TermSheet.model_validate_json(source)


def _dump_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, indent=2, default=str)


def _print_output(data: Any, fmt: str) -> None:
    if fmt == "json":
        print(_dump_json(data))
        return
    if isinstance(data, list):
        if not data:
            print("(empty)")
            return
        keys = list(data[0].keys())
        print(" | ".join(keys))
        print("-" * (len(" | ".join(keys)) + 4))
        for row in data:
            print(" | ".join(str(row.get(k, "")) for k in keys))
        return
    if isinstance(data, dict):
        for k in sorted(data.keys()):
            print(f"{k}: {data[k]}")
        return
    print(data)


def _cmd_price(args: argparse.Namespace) -> int:
    ts = _load_term_sheet(args.bond)
    settle = date.fromisoformat(args.settlement)
    y = Decimal(args.yield_rate)
    yc = YieldConvention(args.convention)
    res = price_from_yield(ts, settle, y, yc)
    out = {
        "accrued_interest": str(res.accrued),
        "clean_price": str(res.clean),
        "dirty_price": str(res.dirty),
        "is_ex_coupon": res.is_ex_coupon,
        "isin": ts.isin,
        "settlement_date": settle.isoformat(),
        "yield_convention": yc.value,
        "yield_rate": str(y),
    }
    _print_output(out, args.format)
    return 0


def _cmd_yield(args: argparse.Namespace) -> int:
    ts = _load_term_sheet(args.bond)
    settle = date.fromisoformat(args.settlement)
    p = Decimal(args.price)
    pt = PriceType(args.price_type)
    yc = YieldConvention(args.convention)
    res = yield_from_price(ts, settle, p, pt, yc)
    out = {
        "converged": res.converged,
        "isin": ts.isin,
        "iterations": res.iterations,
        "method_used": res.method_used,
        "price": str(p),
        "price_type": pt.value,
        "residual": str(res.residual),
        "settlement_date": settle.isoformat(),
        "yield_convention": yc.value,
        "yield_rate": str(res.yield_),
    }
    _print_output(out, args.format)
    return 0


def _cmd_risk(args: argparse.Namespace) -> int:
    ts = _load_term_sheet(args.bond)
    settle = date.fromisoformat(args.settlement)
    y = Decimal(args.yield_rate)
    yc = YieldConvention(args.convention)
    res = analytic_risk(ts, settle, y, yc)
    out = {
        "accrued_interest": str(res.accrued_interest),
        "clean_price": str(res.clean_price),
        "convexity": str(res.convexity),
        "dirty_price": str(res.dirty_price),
        "dv01": str(res.dv01),
        "isin": ts.isin,
        "macaulay_duration": str(res.macaulay_duration),
        "modified_duration": str(res.modified_duration),
        "settlement_date": settle.isoformat(),
        "yield_convention": yc.value,
        "yield_elasticity": str(res.yield_elasticity),
        "yield_rate": str(y),
    }
    _print_output(out, args.format)
    return 0


def _cmd_schedule(args: argparse.Namespace) -> int:
    ts = _load_term_sheet(args.bond)
    if args.settlement:
        settle = date.fromisoformat(args.settlement)
        sc = slice_cashflows_for_settlement(ts, settle)
        flows = sc.cashflows
    else:
        flows = build_cashflows(ts)
    out = [
        {
            "date": cf.date.isoformat(),
            "interest": str(cf.interest),
            "outstanding_before": str(cf.outstanding_before),
            "principal": str(cf.principal),
            "total": str(cf.total),
        }
        for cf in flows
    ]
    _print_output(out, args.format)
    return 0


def _load_batch_items(path: Path) -> list[BatchItem]:
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        rows = raw["items"] if isinstance(raw, dict) and "items" in raw else raw
        items: list[BatchItem] = []
        for row in rows:
            items.append(
                BatchItem(
                    term_sheet=row["term_sheet"],
                    settlement_date=row["settlement_date"],
                    yield_rate=row.get("yield_rate"),
                    price=row.get("price"),
                    price_type=row.get("price_type", "clean"),
                    yield_convention=row.get("yield_convention", "periodic"),
                )
            )
        return items

    if path.suffix.lower() == ".csv":
        items = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts_dict = {
                    "isin": row["isin"],
                    "face_value": row.get("face_value", "100"),
                    "coupon_rate": row.get("coupon_rate", "0"),
                    "frequency": int(row.get("frequency", 2)),
                    "day_count": row.get("day_count", DayCount.ACT_ACT_ICMA.value),
                    "issue_date": row["issue_date"],
                    "maturity_date": row["maturity_date"],
                    "coupon_type": row.get("coupon_type", "fixed"),
                }
                items.append(
                    BatchItem(
                        term_sheet=ts_dict,
                        settlement_date=row["settlement_date"],
                        yield_rate=row.get("yield_rate") or None,
                        price=row.get("price") or None,
                        price_type=row.get("price_type", "clean"),
                        yield_convention=row.get("yield_convention", "periodic"),
                    )
                )
        return items

    raise ValueError(f"Unsupported batch input format: {path.suffix}")


def _cmd_batch(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output)
    items = _load_batch_items(in_path)
    results = run_batch(items, mode=args.mode, workers=args.workers)
    payload = [
        {
            "accrued_interest": r.accrued_interest,
            "clean_price": r.clean_price,
            "convexity": r.convexity,
            "dirty_price": r.dirty_price,
            "dv01": r.dv01,
            "error_code": r.error_code,
            "error_message": r.error_message,
            "index": r.index,
            "isin": r.isin,
            "macaulay_duration": r.macaulay_duration,
            "modified_duration": r.modified_duration,
            "ok": r.ok,
            "yield_elasticity": r.yield_elasticity,
            "yield_rate": r.yield_rate,
        }
        for r in results
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_dump_json(payload), encoding="utf-8")
    ok_count = sum(1 for r in results if r.ok)
    print(f"Processed {len(results)} items ({ok_count} ok, {len(results) - ok_count} errors) -> {out_path}")
    return 0


def _cmd_elasticity_fit(args: argparse.Namespace) -> int:
    obs = load_orders_csv(args.orders)
    est = fit_demand_elasticity(obs)
    out = {
        "alpha": est.alpha,
        "ci_95": list(est.ci_95),
        "epsilon": est.epsilon,
        "r_squared": est.r_squared,
        "sample_size": est.sample_size,
        "std_error": est.std_error,
    }
    _print_output(out, args.format)
    return 0


def _cmd_elasticity_quote(args: argparse.Namespace) -> int:
    ts = _load_term_sheet(args.bond)
    settle = date.fromisoformat(args.settlement)
    fair_price = Decimal(args.fair_price)
    cost = Decimal(args.cost) if args.cost is not None else None
    band = Decimal(args.band)
    obs = load_orders_csv(args.orders)
    est = fit_demand_elasticity(obs)
    rec = recommend_quote(ts, settle, fair_price, est, cost=cost, bounds=band)
    out = {
        "clamped": rec.clamped,
        "epsilon": rec.epsilon,
        "isin": ts.isin,
        "lower_bound": str(rec.lower_bound),
        "recommended_price": str(rec.recommended_price),
        "uncapped_price": str(rec.uncapped_price) if rec.uncapped_price is not None else None,
        "upper_bound": str(rec.upper_bound),
    }
    _print_output(out, args.format)
    return 0


def _cmd_curve_bootstrap(args: argparse.Namespace) -> int:
    p = Path(args.input)
    if p.suffix.lower() == ".json":
        curve = load_curve_json(p)
    else:
        if not args.reference_date:
            raise ValueError("--reference-date is required for CSV curve bootstrap")
        ref_d = date.fromisoformat(args.reference_date)
        curve = load_curve_csv(
            p,
            ref_d,
            day_count=DayCount(args.day_count),
            interpolation=InterpolationMethod(args.interpolation),
            quote_type="par",
            freq=args.freq,
        )
    out = {
        "day_count": curve.day_count.value,
        "interpolation": curve.interpolation.value,
        "nodes": [
            {
                "date": d.isoformat(),
                "df": str(curve.discount_factor(d)),
                "zero_rate": str(r),
            }
            for d, r in zip(curve.dates, curve.rates, strict=True)
        ],
        "reference_date": curve.reference_date.isoformat(),
    }
    _print_output(out, args.format)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="yubi-bond", description="High-Precision Bond Pricing CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Price a bond from yield")
    p_price.add_argument("--bond", required=True, help="TermSheet JSON path or inline JSON")
    p_price.add_argument("--settlement", required=True, help="Settlement date YYYY-MM-DD")
    p_price.add_argument("--yield", dest="yield_rate", required=True, help="Yield rate (decimal)")
    p_price.add_argument("--convention", default="periodic", choices=[c.value for c in YieldConvention])
    p_price.add_argument("--format", default="json", choices=["json", "table"])
    p_price.set_defaults(func=_cmd_price)

    p_yield = sub.add_parser("yield", help="Solve yield from price")
    p_yield.add_argument("--bond", required=True, help="TermSheet JSON path or inline JSON")
    p_yield.add_argument("--settlement", required=True, help="Settlement date YYYY-MM-DD")
    p_yield.add_argument("--price", required=True, help="Target price")
    p_yield.add_argument("--price-type", default="clean", choices=[p.value for p in PriceType])
    p_yield.add_argument("--convention", default="periodic", choices=[c.value for c in YieldConvention])
    p_yield.add_argument("--format", default="json", choices=["json", "table"])
    p_yield.set_defaults(func=_cmd_yield)

    p_risk = sub.add_parser("risk", help="Compute analytic risk measures")
    p_risk.add_argument("--bond", required=True, help="TermSheet JSON path or inline JSON")
    p_risk.add_argument("--settlement", required=True, help="Settlement date YYYY-MM-DD")
    p_risk.add_argument("--yield", dest="yield_rate", required=True, help="Yield rate (decimal)")
    p_risk.add_argument("--convention", default="periodic", choices=[c.value for c in YieldConvention])
    p_risk.add_argument("--format", default="json", choices=["json", "table"])
    p_risk.set_defaults(func=_cmd_risk)

    p_sched = sub.add_parser("schedule", help="Generate bond cash-flow schedule")
    p_sched.add_argument("--bond", required=True, help="TermSheet JSON path or inline JSON")
    p_sched.add_argument("--settlement", default=None, help="Optional settlement date YYYY-MM-DD")
    p_sched.add_argument("--format", default="json", choices=["json", "table"])
    p_sched.set_defaults(func=_cmd_schedule)

    p_batch = sub.add_parser("batch", help="Run batch pricing/risk/yield")
    p_batch.add_argument("--input", required=True, help="Input JSON or CSV file")
    p_batch.add_argument("--output", required=True, help="Output JSON file")
    p_batch.add_argument("--mode", default="price_risk", choices=["price", "price_risk", "yield"])
    p_batch.add_argument("--workers", type=int, default=1)
    p_batch.set_defaults(func=_cmd_batch)

    p_elas = sub.add_parser("elasticity", help="Demand elasticity fit and quote recommendation")
    elas_sub = p_elas.add_subparsers(dest="elas_cmd", required=True)

    p_fit = elas_sub.add_parser("fit", help="Fit constant-elasticity OLS from orders CSV")
    p_fit.add_argument("--orders", required=True, help="Orders CSV path")
    p_fit.add_argument("--format", default="json", choices=["json", "table"])
    p_fit.set_defaults(func=_cmd_elasticity_fit)

    p_quote = elas_sub.add_parser("quote", help="Recommend optimal quote")
    p_quote.add_argument("--bond", required=True, help="TermSheet JSON path or inline JSON")
    p_quote.add_argument("--settlement", required=True, help="Settlement date YYYY-MM-DD")
    p_quote.add_argument("--fair-price", required=True, help="Fair price")
    p_quote.add_argument("--orders", required=True, help="Orders CSV path")
    p_quote.add_argument("--cost", default=None, help="Marginal cost (defaults to fair price)")
    p_quote.add_argument("--band", default="0.02", help="Relative spread band")
    p_quote.add_argument("--format", default="json", choices=["json", "table"])
    p_quote.set_defaults(func=_cmd_elasticity_quote)

    p_curve = sub.add_parser("curve", help="Yield curve operations")
    curve_sub = p_curve.add_subparsers(dest="curve_cmd", required=True)
    p_boot = curve_sub.add_parser("bootstrap", help="Bootstrap ZeroCurve from par quotes")
    p_boot.add_argument("--input", required=True, help="Par quotes JSON or CSV")
    p_boot.add_argument("--reference-date", default=None, help="Reference date for CSV input")
    p_boot.add_argument("--freq", type=int, default=2)
    p_boot.add_argument("--day-count", default=DayCount.ACT_365F.value)
    p_boot.add_argument("--interpolation", default=InterpolationMethod.LINEAR_ZERO.value)
    p_boot.add_argument("--format", default="json", choices=["json", "table"])
    p_boot.set_defaults(func=_cmd_curve_bootstrap)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        return int(args.func(args))
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
