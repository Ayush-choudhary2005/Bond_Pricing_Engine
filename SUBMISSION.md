# Submission — Problem 1: High-Precision Bond Pricing Engine

- **Problem:** Problem 1 — High-Precision Bond Pricing Engine
- **Candidate:** `[PLACEHOLDER: Full Name]`
- **Institution | Roll:** `[PLACEHOLDER: Institution | Roll Number]`
- **Repository:** `[PLACEHOLDER: Repo URL]`
- **Commit SHA:** `[PLACEHOLDER: Frozen Commit SHA]`

## 1. Problem Definition
Fixed-income desks require exact, convention-faithful valuation (day counts, stubs, ex-coupon windows, curves) alongside high-throughput batch analytics. Floating-point shortcuts introduce rounding drift in accrued interest and duration, while pure arbitrary-precision loops cannot scale to large portfolios. This engine solves both with a two-tier architecture and models price elasticity of demand under both market sensitivity and dealer quoting interpretations.

## 2. Solution Approach
We separate **exactness** from **throughput**:
1. **Reference Engine (`Decimal`, prec=40, `ROUND_HALF_EVEN`):** Pure `decimal.Decimal` with zero `float` usage, strict arithmetic traps (`InvalidOperation`, `DivisionByZero`, `Overflow`), and safeguarded Newton-Raphson + bisection solvers.
2. **Fast Engine (`numpy.float64`):** Vectorized `(B, K)` kernels with masked bisection fallback, bounded LRU schedule caching, and deterministic `ProcessPoolExecutor` sharding.

**Use Case:** A fixed-income desk prices a mixed portfolio (fixed, zero-coupon, step-up, amortizing), bootstraps a par curve, computes Z-spreads and analytic risk, and calibrates a constant-elasticity demand model (`ln Q = alpha - epsilon * ln(P_quote / P_fair)`) to recommend spread-bounded quotes (`P* = m * eps / (eps - 1)`).

## 3. UI Design
A single-page static HTML/JS interface (`src/yubi_bond/web/index.html`, zero external CDNs) served by FastAPI at `/`. Users edit term sheets, compute clean/dirty/accrued prices, duration, convexity, and DV01, solve yields, inspect future cash flows, and view an inline SVG price–yield curve with inline validation errors.

## 4. System Architecture & Technical Approach
Pydantic v2 (`TermSheet`) validates inputs losslessly. `daycount.py` implements 7 ISDA/ICMA conventions; `calendars.py` handles Following, Modified Following, Preceding, Unadjusted, JSON holidays, and joint calendars; `schedule.py` builds gap-free backward/forward schedules with EOM and 4 stub modes; `cashflows.py` handles fixed, zero, step-up, amortizing, and ex-coupon windows. `curves.py` implements linear-zero and log-linear-DF interpolation with par bootstrapping. CLI (`argparse`) and FastAPI (`/price`, `/yield`, `/risk`, `/schedule`, `/batch`, `/elasticity/fit|quote`) expose all capabilities.

## 5. Invariants, Concurrency & Edge Conditions
- **13 Tested Invariants:** Par at coupon date, price–yield round-trip (`< 1e-12`), yield monotonicity, positive convexity, `clean + accrued = dirty`, pull-to-par, accrued bounds, cash-flow conservation, schedule tiling, worker determinism, fast-vs-reference parity (`<= 1e-9`), finite-difference derivative consistency, and solver domain safety.
- **Concurrency & Isolation:** `run_batch` shards chunks across workers and merges by input index; per-row errors return typed `error_code`s without poisoning valid rows.
- **Edge Cases:** Leap-year Feb 29, EOM rolling, 1-day-to-maturity, short zero-coupons, negative/500% yields, ex-coupon windows, 100-year bonds, and 5%-corrupted batches.

## 6. Empirical Benchmarks
Measured natively on **11th Gen Intel Core i5-1135G7 @ 2.40GHz (8 cores, 14.82 GB RAM), Python 3.14.4, NumPy 2.5.4** (`results/bench.json`):
- **Reference Engine (Decimal 40):** Single-bond price p50 = `0.2032 ms` (`4,922/s`); yield solve p50 = `0.6821 ms` (`1,466/s`).
- **Fast Engine (Vectorized float64):**
  - 10k batch: `4,340,609` prices/s, `4,296,417` price+risk/s, `881,763` yield-solves/s.
  - 1M batch: `3,249,971` prices/s, `3,035,920` price+risk/s, `623,720` yield-solves/s.
- **Accuracy (500 random bonds):** Max relative error vs Reference: clean price `2.844e-15` (mean `2.147e-16`), modified duration `6.697e-16`.
- **Test Suite:** 104 tests passing, `92%` line coverage on `src/yubi_bond/`.

## 7. Trade-offs & Scalability Limits
- **Two-tier vs single engine:** Avoids float drift in Reference while retaining NumPy speed in Fast, at the cost of maintaining parallel formulas verified by parity tests.
- **10× Bottlenecks (`docs/PROFILE.md`):** `cProfile` on 5,000 end-to-end `BatchItem`s (`1.92s`) showed 97% of time in Python cash-flow slicing (`build_cashflows` uncached in `slice_cashflows_for_settlement`), vs `<0.1%` in NumPy kernels. Remediation: pass cached flows into slicing, bucket padding lengths, shared-memory sharding, and Arrow/Parquet IO.

## 8. AI Assistance Audit Log
**Tools used:** Antigravity coding agent. Documented flaws caught and fixed (`docs/AI_AUDIT_NOTES.md`):
1. **Last-period domain guard ordering (`reference/pricing.py`):** Checked `1 + y/f > 0` before the `n == 1, w <= 1` branch, failing on valid negative yields (`RND32`); fixed by scoping the guard to multi-period branches.
2. **Zero-coupon `ACT/ACT_ICMA` (`reference/pricing.py`):** Passed `ACT/ACT_ICMA` without reference periods, raising `DayCountError`; fixed via `ACT/ACT_ISDA` fallback for zero-coupon bonds.
3. **Last-period `ANNUAL` risk derivatives (`reference/risk.py`, `fast/kernels.py`):** `reference/risk.py` missed the simple-interest branch for `ANNUAL`, and `fast/kernels.py` omitted the second-derivative chain-rule term (`2%` duration gap caught by 2,000-bond parity); both fixed and verified to `1e-15`.
4. **Short zero-coupon `ANNUAL` parity (`reference/pricing.py`):** Applied simple-interest rule to `ANNUAL` (`4.8e-7` gap); scoped `t*f <= 1` simple rule to `PERIODIC`.
