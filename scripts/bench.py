"""Reproducible benchmark and accuracy harness for yubi_bond (T10.1 & T10.2)."""

from __future__ import annotations

import json
import os
import platform
import random
import statistics
import time
from datetime import date, timedelta
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from yubi_bond.config import ctx
from yubi_bond.daycount import DayCount
from yubi_bond.fast.batch import BatchItem, clear_cache, get_cached_cashflows, run_batch
from yubi_bond.fast.kernels import (
    BatchArrays,
    price_from_yield_batch,
    risk_from_yield_batch,
    yield_from_price_batch,
)
from yubi_bond.models import PriceType, TermSheet, YieldConvention
from yubi_bond.reference.pricing import price_from_yield
from yubi_bond.reference.risk import analytic_risk
from yubi_bond.reference.yield_solver import yield_from_price


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024 * 1024), 2)
    except OSError:
        pass
    return 0.0


def _pct(values: list[float], p: float) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _make_batch_arrays(n_bonds: int, n_periods: int = 10, seed: int = 42) -> tuple[BatchArrays, np.ndarray]:
    rng = np.random.default_rng(seed)
    times = np.broadcast_to(
        np.arange(1, n_periods + 1, dtype=np.float64)[None, :] * 0.5,
        (n_bonds, n_periods),
    ).copy()
    cfs = np.broadcast_to(rng.uniform(2.0, 5.0, size=(n_bonds, 1)), (n_bonds, n_periods)).copy()
    cfs[:, -1] += 100.0
    arrays = BatchArrays(
        times=times,
        cashflows=cfs,
        mask=np.ones((n_bonds, n_periods), dtype=bool),
        w=np.ones(n_bonds, dtype=np.float64),
        ai=np.zeros(n_bonds, dtype=np.float64),
        freq=np.full(n_bonds, 2.0, dtype=np.float64),
        is_last_period=np.zeros(n_bonds, dtype=bool),
    )
    yields = rng.uniform(0.02, 0.10, size=n_bonds)
    return arrays, yields


def run_benchmarks(results_dir: Path = Path("results")) -> dict[str, object]:
    results_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "cpu_model": _cpu_model(),
        "logical_cores": os.cpu_count() or 1,
        "ram_gb": _ram_gb(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "runtime": "docker" if Path("/.dockerenv").exists() else "native",
    }

    # 1. Reference engine latency (200 iterations after warmup)
    ref_ts = TermSheet(
        isin="BENCH_REF",
        face_value="100",
        coupon_rate="0.06",
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
    )
    settle = date(2025, 4, 10)
    y_ref = Decimal("0.055")
    p_target = price_from_yield(ref_ts, settle, y_ref).clean

    for _ in range(10):
        price_from_yield(ref_ts, settle, y_ref)
        yield_from_price(ref_ts, settle, p_target, PriceType.CLEAN)

    ref_price_ms: list[float] = []
    ref_yield_ms: list[float] = []
    for _ in range(200):
        t0 = time.perf_counter()
        price_from_yield(ref_ts, settle, y_ref)
        ref_price_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        yield_from_price(ref_ts, settle, p_target, PriceType.CLEAN)
        ref_yield_ms.append((time.perf_counter() - t1) * 1000.0)

    ref_stats = {
        "price_p50_ms": round(_pct(ref_price_ms, 50), 4),
        "price_p95_ms": round(_pct(ref_price_ms, 95), 4),
        "price_p99_ms": round(_pct(ref_price_ms, 99), 4),
        "price_per_sec": round(1000.0 / statistics.median(ref_price_ms), 1),
        "yield_p50_ms": round(_pct(ref_yield_ms, 50), 4),
        "yield_p95_ms": round(_pct(ref_yield_ms, 95), 4),
        "yield_p99_ms": round(_pct(ref_yield_ms, 99), 4),
        "yield_per_sec": round(1000.0 / statistics.median(ref_yield_ms), 1),
    }

    # 2. Fast engine batch throughput (1k, 10k, 100k, 1M)
    fast_stats: dict[str, dict[str, float]] = {}
    for n in (1_000, 10_000, 100_000, 1_000_000):
        arrays, y_arr = _make_batch_arrays(n)
        # Warmup
        p_warm = price_from_yield_batch(arrays, y_arr)
        _ = risk_from_yield_batch(arrays, y_arr)
        _ = yield_from_price_batch(arrays, p_warm.clean)

        p_times, r_times, y_times = [], [], []
        for _ in range(5):
            t0 = time.perf_counter()
            p_out = price_from_yield_batch(arrays, y_arr)
            p_times.append(time.perf_counter() - t0)

            t1 = time.perf_counter()
            _ = risk_from_yield_batch(arrays, y_arr)
            r_times.append(time.perf_counter() - t1)

            t2 = time.perf_counter()
            _ = yield_from_price_batch(arrays, p_out.clean)
            y_times.append(time.perf_counter() - t2)

        fast_stats[str(n)] = {
            "price_median_ms": round(statistics.median(p_times) * 1000.0, 3),
            "price_bonds_per_sec": round(n / statistics.median(p_times), 1),
            "risk_median_ms": round(statistics.median(r_times) * 1000.0, 3),
            "risk_bonds_per_sec": round(n / statistics.median(r_times), 1),
            "yield_median_ms": round(statistics.median(y_times) * 1000.0, 3),
            "yield_bonds_per_sec": round(n / statistics.median(y_times), 1),
        }

    # 3. Worker scaling (10k batch items across 1, 2, 4 workers)
    items_10k = [BatchItem(ref_ts, settle, yield_rate=0.05 + 1e-5 * (i % 100)) for i in range(10_000)]
    worker_scaling: dict[str, float] = {}
    for w in (1, 2, 4):
        if w > (os.cpu_count() or 1):
            continue
        t_list: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            _ = run_batch(items_10k, mode="price_risk", workers=w)
            t_list.append(time.perf_counter() - t0)
        worker_scaling[str(w)] = round(10_000 / statistics.median(t_list), 1)

    # 4. Schedule cache hit vs miss (500 unique bonds)
    unique_bonds = [
        TermSheet(
            isin=f"CACHE{i}",
            face_value="100",
            coupon_rate="0.05",
            frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026 + (i % 10), 1, 15 + (i % 14)),
        )
        for i in range(500)
    ]
    clear_cache()
    t0 = time.perf_counter()
    for b in unique_bonds:
        get_cached_cashflows(b)
    miss_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    for b in unique_bonds:
        get_cached_cashflows(b)
    hit_ms = (time.perf_counter() - t1) * 1000.0

    # 5. Accuracy & solver iteration distribution on 500 random bonds
    rng = random.Random(99)
    rel_price_errs: list[float] = []
    rel_dur_errs: list[float] = []
    fd_dur_errs: list[float] = []
    solver_iters: list[int] = []
    fallback_count = 0
    residuals: list[float] = []

    sample_items: list[BatchItem] = []
    sample_meta: list[tuple[TermSheet, date, Decimal, YieldConvention]] = []
    dcs = list(DayCount)
    ycs = list(YieldConvention)
    for i in range(500):
        issue = date(2021, 1, 1) + timedelta(days=rng.randint(0, 700))
        mat = issue + timedelta(days=rng.randint(200, 365 * 12))
        s_d = issue + timedelta(days=rng.randint(0, (mat - issue).days - 1))
        ts = TermSheet(
            isin=f"ACC{i}",
            face_value="100",
            coupon_rate=str(round(rng.uniform(0.01, 0.10), 4)),
            frequency=rng.choice([1, 2, 4]),
            day_count=rng.choice(dcs),
            issue_date=issue,
            maturity_date=mat,
        )
        y = Decimal(str(round(rng.uniform(0.0, 0.20), 6)))
        yc = rng.choice(ycs)
        sample_meta.append((ts, s_d, y, yc))
        sample_items.append(BatchItem(ts, s_d, yield_rate=float(y), yield_convention=yc.value))

    fast_acc = run_batch(sample_items, mode="price_risk", workers=1)
    for idx, (ts, s_d, y, yc) in enumerate(sample_meta):
        rk = analytic_risk(ts, s_d, y, yc)
        fst = fast_acc[idx]
        r_p = float(rk.clean_price)
        r_d = float(rk.modified_duration)
        rel_price_errs.append(abs((fst.clean_price or 0.0) - r_p) / max(abs(r_p), 1e-12))
        rel_dur_errs.append(abs((fst.modified_duration or 0.0) - r_d) / max(abs(r_d), 1e-12))

        yr = yield_from_price(ts, s_d, rk.clean_price, PriceType.CLEAN, yc)
        solver_iters.append(yr.iterations)
        residuals.append(float(yr.residual))
        if "bisection" in yr.method_used:
            fallback_count += 1

        if idx < 100:
            with localcontext(ctx()):
                dy = Decimal("0.0001")
                p0 = rk.dirty_price
                pu = price_from_yield(ts, s_d, y + dy, yc).dirty
                pd = price_from_yield(ts, s_d, y - dy, yc).dirty
                fd_d = float(-(pu - pd) / (Decimal("2") * dy * p0))
                fd_dur_errs.append(abs(fd_d - r_d) / max(abs(r_d), 1e-12))

    report = {
        "environment": env,
        "reference_single_bond": ref_stats,
        "fast_vectorized": fast_stats,
        "worker_scaling_10k_bonds_per_sec": worker_scaling,
        "schedule_cache_500_bonds": {
            "cold_miss_ms": round(miss_ms, 3),
            "warm_hit_ms": round(hit_ms, 3),
            "speedup": round(miss_ms / max(hit_ms, 1e-6), 1),
        },
        "solver_distribution_500_bonds": {
            "median_iterations": statistics.median(solver_iters),
            "max_iterations": max(solver_iters),
            "bisection_fallback_rate": round(fallback_count / len(solver_iters), 4),
            "max_residual": max(residuals),
        },
        "accuracy_500_bonds": {
            "fast_vs_ref_clean_price_mean_rel_err": statistics.mean(rel_price_errs),
            "fast_vs_ref_clean_price_max_rel_err": max(rel_price_errs),
            "fast_vs_ref_mod_dur_mean_rel_err": statistics.mean(rel_dur_errs),
            "fast_vs_ref_mod_dur_max_rel_err": max(rel_dur_errs),
            "analytic_vs_fd_1bp_dur_max_rel_err": max(fd_dur_errs),
        },
    }

    (results_dir / "bench.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )

    md = [
        "# Yubi Bond Pricing Engine — Benchmark & Accuracy Report",
        "",
        f"- **CPU:** {env['cpu_model']} ({env['logical_cores']} cores, {env['ram_gb']} GB RAM)",
        f"- **Runtime:** Python {env['python_version']}, NumPy {env['numpy_version']} ({env['runtime']})",
        "",
        "## Reference Engine (Pure Decimal, 40-digit precision)",
        f"- Single-bond price: p50={ref_stats['price_p50_ms']} ms ({ref_stats['price_per_sec']:,.0f}/s), p95={ref_stats['price_p95_ms']} ms, p99={ref_stats['price_p99_ms']} ms",
        f"- Single-bond yield solve: p50={ref_stats['yield_p50_ms']} ms ({ref_stats['yield_per_sec']:,.0f}/s), p95={ref_stats['yield_p95_ms']} ms, p99={ref_stats['yield_p99_ms']} ms",
        "",
        "## Fast Engine (Vectorized NumPy float64)",
        "| Batch Size | Price (bonds/s) | Price+Risk (bonds/s) | Yield Solve (bonds/s) |",
        "|---:|---:|---:|---:|",
    ]
    for n_str, row in fast_stats.items():
        md.append(
            f"| {int(n_str):,} | {row['price_bonds_per_sec']:,.0f} | "
            f"{row['risk_bonds_per_sec']:,.0f} | {row['yield_bonds_per_sec']:,.0f} |"
        )
    md.extend(
        [
            "",
            "## Schedule Cache & Accuracy",
            f"- Schedule cache (500 unique bonds): cold={miss_ms:.2f} ms vs warm={hit_ms:.2f} ms ({miss_ms / max(hit_ms, 1e-6):.1f}x speedup)",
            f"- Fast vs Reference max rel error (clean price): {max(rel_price_errs):.3e} (mean {statistics.mean(rel_price_errs):.3e})",
            f"- Fast vs Reference max rel error (mod duration): {max(rel_dur_errs):.3e}",
            f"- Solver median iterations: {statistics.median(solver_iters)}, fallback rate: {fallback_count / len(solver_iters):.2%}",
        ]
    )
    (results_dir / "bench.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return report


if __name__ == "__main__":
    run_benchmarks()
