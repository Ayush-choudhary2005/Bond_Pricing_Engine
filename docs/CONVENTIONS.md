# Financial Conventions Reference

Every convention implemented in `yubi_bond`, with exact formulas and standard market references.

## 1. Day-Count Conventions (`src/yubi_bond/daycount.py`)

Let `d1 = (y1, m1, day1)` and `d2 = (y2, m2, day2)` with `d2 >= d1`.

| Convention | Rule / Formula | Source Reference |
|---|---|---|
| `30/360_US` (Bond Basis) | If `day1 == 31`, `day1 = 30`. If `day2 == 31` and `day1 == 30`, `day2 = 30`. `DCF = (360*(y2-y1) + 30*(m2-m1) + (day2-day1)) / 360`. | ISDA 2006 Definitions §4.16(f) |
| `30E/360` (Eurobond) | If `day1 == 31`, `day1 = 30`. If `day2 == 31`, `day2 = 30`. `DCF = (360*(y2-y1) + 30*(m2-m1) + (day2-day1)) / 360`. | ISDA 2006 Definitions §4.16(g) |
| `30E/360_ISDA` | If `day1 == 31` or `d1` is last day of Feb, `day1 = 30`. If `day2 == 31` or (`d2` is last day of Feb and not termination), `day2 = 30`. | ISDA 2006 Definitions §4.16(h) |
| `ACT/360` | `(d2 - d1).days / 360`. | ISDA 2006 Definitions §4.16(e) |
| `ACT/365F` | `(d2 - d1).days / 365`. | ISDA 2006 Definitions §4.16(d) |
| `ACT/ACT_ISDA` | Split `[d1, d2)` across calendar years: `sum(days_in_year_y / (366 if leap(y) else 365))`. | ISDA 2006 Definitions §4.16(b) |
| `ACT/ACT_ICMA` | `(d2 - d1).days / (freq * (ref_end - ref_start).days)`. Zero-coupon multi-year spans fall back to `ACT/ACT_ISDA`. | ISDA 2006 Definitions §4.16(c), ICMA Rule 251 |

## 2. Business-Day Conventions (`src/yubi_bond/calendars.py`)

- **Following:** Next business day on or after `d`.
- **Modified Following:** Next business day on or after `d`, unless it crosses into the next calendar month, in which case the preceding business day.
- **Preceding:** Preceding business day on or before `d`.
- **Unadjusted:** `d` unchanged.

## 3. Pricing, Yield & Risk Formulas (`src/yubi_bond/reference/`)

Let `f` = frequency, `y` = yield, `E` = days in current period, `DSC` = days from settlement to next coupon, `w = DSC / E`, `t_k = (w + k - 1) / f`.

- **Periodic (`N > 1` or `w > 1`):** `P_dirty = sum_{k=1..N} CF_k / (1 + y/f)^(w + k - 1)`.
- **Periodic last period (`N == 1`, `w <= 1`):** `P_dirty = CF_1 / (1 + w * y/f)`.
- **Annual effective:** `y_per = f * ((1 + y)^(1/f) - 1)`, then periodic discounting.
- **Continuous:** `P_dirty = sum CF_k * exp(-y * t_k)`.
- **Simple (money-market):** `P_dirty = sum CF_k / (1 + y * t_k)`.
- **Accrued interest:** `AI = outstanding * rate * year_fraction(p_start, settlement)`. Inside `ex_coupon_days` before `p_end`, next coupon belongs to seller and `AI = -outstanding * rate * year_fraction(settlement, p_end)`.
- **Clean price:** `P_clean = P_dirty - AI`.
- **Macaulay duration:** `D_mac = sum(t_k * PV_k) / P_dirty`.
- **Modified duration:** `D_mod = -(1 / P_dirty) * dP_dirty / dy` (`D_mac / (1 + y/f)` for regular periodic).
- **Convexity:** `C = (1 / P_dirty) * d^2 P_dirty / dy^2`.
- **DV01:** `D_mod * P_dirty * 1e-4`.
- **Yield elasticity of price:** `eps_{P,y} = -D_mod * y`.

## 4. Curves & Spreads (`src/yubi_bond/curves.py`, `curve_pricing.py`)

- **Linear on zero rate:** `r(t)` interpolated linearly between `(t_i, r_i)`, `DF(t) = exp(-r(t) * t)`.
- **Log-linear on DF:** `ln DF(t)` interpolated linearly between `(t_i, -r_i * t_i)`.
- **Extrapolation:** Flat on continuous zero rate beyond ends; `DF(0) = 1`.
- **Z-spread:** Continuous additive spread `DF_adj(t) = DF(t) * exp(-z * t)`.
