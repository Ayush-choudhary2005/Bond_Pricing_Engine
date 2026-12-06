# Live-Defense Cheat Sheet (`docs/DEFENSE.md`)

## 1. Why Two Engines (`Decimal` Reference vs `NumPy` Fast)?
- **Reference (`src/yubi_bond/reference/`):** Uses `decimal.Decimal` with `prec=40`, `ROUND_HALF_EVEN`, and strict traps (`config.ctx()`). Zero `float` usage (enforced by AST test in `tests/unit/test_adversarial.py`). Eliminates binary floating-point representation drift (e.g. `0.07185` or `1/3` coupon fractions).
- **Fast (`src/yubi_bond/fast/`):** Vectorized `(B, K)` `float64` NumPy kernels (`kernels.py`) + bounded LRU schedule cache + deterministic `ProcessPoolExecutor` sharding (`batch.py`). Achieves 3.25M–4.45M prices/s with `< 3e-15` mean/max relative parity vs Reference.

## 2. Solver Safeguards (`reference/yield_solver.py`, `fast/kernels.py`)
- Pure Newton-Raphson can jump outside `1 + y/f > 0` or diverge on flat/steep tails.
- We bracket `[lo, hi]` with `f(lo) >= 0 >= f(hi)`, use Newton only when the candidate lies strictly inside `(lo, hi)`, and fall back to bisection otherwise. Unattainable prices (`<= 0` or above domain limit) raise `YieldSolverError` rather than returning an unconverged guess.

## 3. ACT/ACT Edge Cases (`daycount.py`, `reference/pricing.py`)
- **ACT/ACT ISDA:** Splits `[d1, d2)` at Jan 1 boundaries, dividing each segment by `365` or `366`.
- **ACT/ACT ICMA:** Uses `(d2 - d1).days / (freq * (ref_end - ref_start).days)`. Zero-coupon bonds lack coupon reference periods, so `zero_coupon_time_years` falls back to `ACT/ACT_ISDA`.

## 4. Ex-Coupon Logic (`cashflows.py:slice_cashflows_for_settlement`)
- If `settlement_date >= p_end - timedelta(days=ex_coupon_days)`, the upcoming coupon belongs to the seller:
  - Interest on the next flow is stripped (if `principal > 0`, principal is retained).
  - Accrued interest is negative: `AI = -outstanding * rate * year_fraction(settlement_date, p_end)`.

## 5. Price Elasticity of Demand (`elasticity.py`)
- **Market sensitivity (`price_yield_elasticity`, `arc_yield_elasticity`):** `eps_{P,y} = -ModDur * y` and semi-elasticity `-ModDur`.
- **Investor demand (`fit_demand_elasticity`, `recommend_quote`):** OLS on `ln Q = alpha - eps * ln(P_quote / P_fair)`. Profit-maximizing quote `P* = m * eps / (eps - 1)` for `eps > 1`, clamped to `[fair*(1-band), fair*(1+band)]` (and clamped to upper bound when `eps <= 1`).

## 6. "What Changes If We Ask You To..."
| Change Request | Exact Files & Functions to Modify |
|---|---|
| **Make it callable (yield-to-worst)** | Add `call_schedule` to `models.py:TermSheet`; add `yield_to_worst()` in `reference/yield_solver.py` looping over call dates (truncating `cashflows.py:build_cashflows` at each call date with call price) and returning `min(yields)`; add `effective_risk` option-adjusted bumps in `reference/risk.py`. |
| **Switch to `ACT/365F`** | Pass `day_count=DayCount.ACT_365F` in `TermSheet` (or `ZeroCurve`); handled automatically in `daycount.py:year_fraction`. |
| **Add a holiday calendar** | Create a JSON list of ISO dates and pass its path as `TermSheet.calendar` (resolved by `calendars.py:resolve_calendar` -> `HolidayCalendar.from_json`), or compose with `JointCalendar`. |
| **Double the frequency** | Change `TermSheet.frequency` from `2` to `4` (or `1` to `2`); `schedule.py:generate_schedule`, `cashflows.py`, and `pricing.py` parameterize `step_months = 12 // freq` and `y / f`. |
| **Price 10M bonds** | Pass cached `CashFlow`s into `slice_cashflows_for_settlement` inside `fast/batch.py:_prepare_row`, bucket `BatchArrays` by `K`, and shard over `ProcessPoolExecutor` with `shared_memory` (see `docs/PROFILE.md`). |
