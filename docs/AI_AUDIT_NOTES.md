# AI Assistance Audit Log

Honest log of AI-generated errors, wrong assumptions, or subtle bugs caught during development and testing, along with how each was diagnosed and fixed.

## 1. Last-period domain check ordering in `reference/pricing.py` (T3.2)
- **What was wrong:** `discount_factors_and_times` checked `1 + y/f > 0` before checking `n == 1 and sc.w <= 1` (the last-period simple-interest branch), whereas `_domain_lower_bound` in `yield_solver.py` used `-f / w`.
- **How it was diagnosed:** The 1,000-bond seeded round-trip test (`RND32`, `freq=1`, `w=0.475`) bracketed `lo = -1.0267...`, which is valid under `1 + w * y/f > 0` (`y > -2.105`) but triggered `PricingError` on `1 + y/f > 0`.
- **How it was fixed:** Moved the `1 + y/f > 0` guard into the `else` branch so last-period simple-interest pricing checks `1 + w * y/f > 0` consistently with the solver domain bound.

## 2. Zero-coupon bonds with `ACT/ACT_ICMA` day count (T3.2)
- **What was wrong:** `discount_factors_and_times` and `_domain_lower_bound` called `year_fraction(..., DayCount.ACT_ACT_ICMA)` for zero-coupon bonds without `ref_start`/`ref_end`/`freq`, raising `DayCountError`.
- **How it was diagnosed:** The 1,000-bond seeded round-trip test generated a zero-coupon bond with `DayCount.ACT_ACT_ICMA`.
- **How it was fixed:** Added `zero_coupon_time_years` in `reference/pricing.py`, which maps `ACT/ACT_ICMA` to `ACT/ACT_ISDA` for zero-coupon bonds lacking coupon reference periods, and shared it with `yield_solver.py`.

## 3. Last-period `YieldConvention.ANNUAL` analytic duration/convexity mismatch (T7.3)
- **What was wrong:** `reference/risk.py` used `macaulay / (1 + y)` for `YieldConvention.ANNUAL` even in the last coupon period (`n == 1 and w <= 1`), where pricing uses simple interest `1 + w * y_per / f` rather than compound `(1 + y)^(-t)`.
- **How it was diagnosed:** The 2,000-bond Reference-vs-Fast parity suite flagged a 2.0% duration discrepancy on a last-period `ANNUAL` bond (`PAR32`), because `fast/kernels.py` differentiated the simple-interest formula while `reference/risk.py` used the compound formula.
- **How it was fixed:** Added the exact last-period `ANNUAL` first/second derivative branch to `reference/risk.py` (and aligned `fast/kernels.py` second derivative).

## 4. Short zero-coupon bond `ANNUAL` convention parity (T7.3)
- **What was wrong:** For zero-coupon bonds with `t * f <= 1` under `YieldConvention.ANNUAL`, `reference/pricing.py` used `1 + y * t` while `fast/kernels.py` converted `y` to `y_per` first.
- **How it was diagnosed:** The 2,000-bond parity suite flagged a `4.8e-7` price discrepancy on short zero-coupon `ANNUAL` bond `PAR210`.
- **How it was fixed:** Scoped the `t * f <= 1` simple-interest branch for zero-coupon bonds to `YieldConvention.PERIODIC` in both reference and fast engines, so `ANNUAL` consistently uses `(1 + y)^(-t)`.
