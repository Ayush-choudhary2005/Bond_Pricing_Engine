"""End-to-end demo runner executed by `make run` and `make run-local`."""

from __future__ import annotations

import json
import sys
import time
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from yubi_bond.config import round_presentation
from yubi_bond.curves import load_curve_json
from yubi_bond.elasticity import fit_demand_elasticity, load_orders_csv, recommend_quote
from yubi_bond.fast.batch import BatchItem, clear_cache, run_batch
from yubi_bond.fast.kernels import (
    BatchArrays,
    price_from_yield_batch,
    risk_from_yield_batch,
    yield_from_price_batch,
)
from yubi_bond.models import TermSheet, YieldConvention
from yubi_bond.reference.curve_pricing import price_from_curve, z_spread_from_price
from yubi_bond.reference.risk import analytic_risk


def run_demo(
    data_dir: Path = Path("data/sample"),
    results_dir: Path = Path("results"),
) -> dict[str, object]:
    t0 = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)

    portfolio_raw = json.loads((data_dir / "portfolio.json").read_text(encoding="utf-8"))
    clear_cache()

    batch_items: list[BatchItem] = []
    ref_rows: list[dict[str, object]] = []

    for row in portfolio_raw:
        ts = TermSheet.model_validate(row["term_sheet"])
        settle = date.fromisoformat(row["settlement_date"])
        y = Decimal(str(row["yield_rate"]))
        yc = YieldConvention(row.get("yield_convention", "periodic"))
        rk = analytic_risk(ts, settle, y, yc)
        ref_rows.append(
            {
                "isin": ts.isin,
                "type": ts.coupon_type.value,
                "clean": rk.clean_price,
                "dirty": rk.dirty_price,
                "accrued": rk.accrued_interest,
                "mod_dur": rk.modified_duration,
                "convexity": rk.convexity,
                "dv01": rk.dv01,
                "ts": ts,
                "settle": settle,
                "yield": y,
            }
        )
        batch_items.append(BatchItem(ts, settle, yield_rate=float(y), yield_convention=yc.value))

    fast_rows = run_batch(batch_items, mode="price_risk", workers=1)

    max_rel_clean = 0.0
    max_rel_dirty = 0.0
    max_rel_dur = 0.0
    max_rel_conv = 0.0
    summary_table: list[dict[str, object]] = []

    for ref, fst in zip(ref_rows, fast_rows, strict=True):
        assert fst.ok
        r_clean = float(ref["clean"])  # type: ignore[arg-type]
        r_dirty = float(ref["dirty"])  # type: ignore[arg-type]
        r_dur = float(ref["mod_dur"])  # type: ignore[arg-type]
        r_conv = float(ref["convexity"])  # type: ignore[arg-type]

        max_rel_clean = max(max_rel_clean, abs((fst.clean_price or 0.0) - r_clean) / max(abs(r_clean), 1e-12))
        max_rel_dirty = max(max_rel_dirty, abs((fst.dirty_price or 0.0) - r_dirty) / max(abs(r_dirty), 1e-12))
        max_rel_dur = max(max_rel_dur, abs((fst.modified_duration or 0.0) - r_dur) / max(abs(r_dur), 1e-12))
        max_rel_conv = max(max_rel_conv, abs((fst.convexity or 0.0) - r_conv) / max(abs(r_conv), 1e-12))

        summary_table.append(
            {
                "isin": ref["isin"],
                "type": ref["type"],
                "clean_price": str(round_presentation(ref["clean"])),  # type: ignore[arg-type]
                "dirty_price": str(round_presentation(ref["dirty"])),  # type: ignore[arg-type]
                "accrued": str(round_presentation(ref["accrued"])),  # type: ignore[arg-type]
                "mod_dur": str(round_presentation(ref["mod_dur"], 4)),  # type: ignore[arg-type]
                "convexity": str(round_presentation(ref["convexity"], 4)),  # type: ignore[arg-type]
                "dv01": str(round_presentation(ref["dv01"], 6)),  # type: ignore[arg-type]
            }
        )

    # Curve pricing + Z-spread example
    curve = load_curve_json(data_dir / "par_curve.json")
    sample_ts: TermSheet = ref_rows[3]["ts"]  # type: ignore[assignment]
    sample_settle: date = ref_rows[3]["settle"]  # type: ignore[assignment]
    curve_res = price_from_curve(sample_ts, sample_settle, curve, spread=Decimal("0.0050"))
    z_res = z_spread_from_price(sample_ts, sample_settle, curve, curve_res.clean)

    # Demand elasticity fit + quote recommendation
    obs = load_orders_csv(data_dir / "orders.csv")
    elas_est = fit_demand_elasticity(obs)
    quote_rec = recommend_quote(
        sample_ts,
        sample_settle,
        ref_rows[3]["clean"],  # type: ignore[arg-type]
        elas_est,
        bounds=Decimal("0.02"),
    )

    # Short fast-engine benchmark (100k bonds)
    n_bench = 100_000
    k_periods = 10
    rng = np.random.default_rng(42)
    times = np.broadcast_to(
        np.arange(1, k_periods + 1, dtype=np.float64)[None, :] * 0.5, (n_bench, k_periods)
    ).copy()
    cfs = np.full((n_bench, k_periods), 3.25, dtype=np.float64)
    cfs[:, -1] += 100.0
    arrays = BatchArrays(
        times=times,
        cashflows=cfs,
        mask=np.ones((n_bench, k_periods), dtype=bool),
        w=np.ones(n_bench, dtype=np.float64),
        ai=np.zeros(n_bench, dtype=np.float64),
        freq=np.full(n_bench, 2.0, dtype=np.float64),
        is_last_period=np.zeros(n_bench, dtype=bool),
    )
    y_bench = rng.uniform(0.02, 0.10, size=n_bench)
    _ = price_from_yield_batch(arrays, y_bench)  # warmup

    tp0 = time.perf_counter()
    p_bench = price_from_yield_batch(arrays, y_bench)
    price_sec = time.perf_counter() - tp0

    tr0 = time.perf_counter()
    _ = risk_from_yield_batch(arrays, y_bench)
    risk_sec = time.perf_counter() - tr0

    ty0 = time.perf_counter()
    _ = yield_from_price_batch(arrays, p_bench.clean)
    yield_sec = time.perf_counter() - ty0

    total_sec = time.perf_counter() - t0
    summary = {
        "portfolio_count": len(summary_table),
        "parity": {
            "max_rel_clean": max_rel_clean,
            "max_rel_dirty": max_rel_dirty,
            "max_rel_mod_dur": max_rel_dur,
            "max_rel_convexity": max_rel_conv,
        },
        "curve_example": {
            "isin": sample_ts.isin,
            "curve_clean_price_at_50bps": str(round_presentation(curve_res.clean)),
            "solved_z_spread_bps": str(round_presentation(z_res.yield_ * Decimal("10000"), 4)),
        },
        "elasticity_example": {
            "sample_size": elas_est.sample_size,
            "epsilon": round(elas_est.epsilon, 4),
            "ci_95": [round(elas_est.ci_95[0], 4), round(elas_est.ci_95[1], 4)],
            "r_squared": round(elas_est.r_squared, 4),
            "recommended_quote": str(round_presentation(quote_rec.recommended_price)),
        },
        "benchmark_100k": {
            "price_bonds_per_sec": round(n_bench / price_sec, 1),
            "risk_bonds_per_sec": round(n_bench / risk_sec, 1),
            "yield_solve_bonds_per_sec": round(n_bench / yield_sec, 1),
        },
        "elapsed_seconds": round(total_sec, 3),
        "portfolio_summary": summary_table,
    }

    (results_dir / "demo_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    md_lines = [
        "# Yubi Bond Pricing Engine — Demo Summary",
        "",
        f"- **Portfolio size:** {len(summary_table)} bonds",
        f"- **Max parity error (clean/dirty):** {max_rel_clean:.3e} / {max_rel_dirty:.3e}",
        f"- **Max parity error (mod_dur/convexity):** {max_rel_dur:.3e} / {max_rel_conv:.3e}",
        f"- **Elasticity OLS fit:** epsilon={elas_est.epsilon:.3f} (95% CI {elas_est.ci_95[0]:.3f}..{elas_est.ci_95[1]:.3f}, R²={elas_est.r_squared:.3f})",
        f"- **100k fast throughput:** price={summary['benchmark_100k']['price_bonds_per_sec']:,.0f}/s, "  # type: ignore[index]
        f"risk={summary['benchmark_100k']['risk_bonds_per_sec']:,.0f}/s, "  # type: ignore[index]
        f"yield={summary['benchmark_100k']['yield_solve_bonds_per_sec']:,.0f}/s",  # type: ignore[index]
        f"- **Total runtime:** {total_sec:.3f}s",
        "",
        "| ISIN | Type | Clean | Dirty | Accrued | ModDur | Convexity | DV01 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_table[:10]:
        md_lines.append(
            f"| {r['isin']} | {r['type']} | {r['clean_price']} | {r['dirty_price']} | "
            f"{r['accrued']} | {r['mod_dur']} | {r['convexity']} | {r['dv01']} |"
        )
    (results_dir / "demo_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Console output
    print("=== Yubi High-Precision Bond Pricing Engine Demo ===")
    print(f"Portfolio ({len(summary_table)} bonds) | First 8 shown:")
    print(f"{'ISIN':<16} {'Type':<10} {'Clean':>11} {'Dirty':>11} {'ModDur':>9} {'DV01':>10}")
    for r in summary_table[:8]:
        print(
            f"{r['isin']:<16} {r['type']:<10} {r['clean_price']:>11} {r['dirty_price']:>11} "
            f"{r['mod_dur']:>9} {r['dv01']:>10}"
        )
    print(
        f"\nParity (Ref Decimal vs Fast float64): clean={max_rel_clean:.3e}, "
        f"dirty={max_rel_dirty:.3e}, mod_dur={max_rel_dur:.3e}, conv={max_rel_conv:.3e}"
    )
    print(
        f"Curve Z-spread check ({sample_ts.isin}): clean={summary['curve_example']['curve_clean_price_at_50bps']}, "  # type: ignore[index]
        f"solved_z={summary['curve_example']['solved_z_spread_bps']} bps"  # type: ignore[index]
    )
    print(
        f"Demand Elasticity (n={elas_est.sample_size}): epsilon={elas_est.epsilon:.3f} "
        f"(R^2={elas_est.r_squared:.3f}), recommended quote={summary['elasticity_example']['recommended_quote']}"  # type: ignore[index]
    )
    print(
        f"100k Fast Benchmark: price={summary['benchmark_100k']['price_bonds_per_sec']:,.0f}/s | "  # type: ignore[index]
        f"risk={summary['benchmark_100k']['risk_bonds_per_sec']:,.0f}/s | "  # type: ignore[index]
        f"yield={summary['benchmark_100k']['yield_solve_bonds_per_sec']:,.0f}/s"  # type: ignore[index]
    )
    print(f"Results written to {results_dir}/demo_summary.{{json,md}} in {total_sec:.3f}s")
    return summary


def main() -> int:
    run_demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
