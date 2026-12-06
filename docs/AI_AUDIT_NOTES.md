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
