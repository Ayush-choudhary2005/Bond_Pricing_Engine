# Design Decisions

| Topic | Decision | Rationale | Alternatives Considered |
|---|---|---|---|
| CLI framework | `argparse` (stdlib) | Zero extra runtime dependencies; keeps Docker image and lockfile minimal. | `typer`, `click` |
| Python version | `>=3.12` in Docker (`3.12.x-slim`), compatible with `3.12+` | Matches target spec (`Python 3.12`) while allowing local Python `3.14` dev/test if 3.12 is not installed natively. | Strict `<3.13` locally |
| Docker base image | `python:3.12.9-slim-bookworm` | Exact pinned Python 3.12 Debian slim tag for reproducible builds; Docker is not installed in the local dev container so `make run-local` is used locally. | `python:3.12-slim` (unpinned minor) |
| Schedule accrual dates | Unadjusted accrual dates (`accrual_start`, `accrual_end`), adjusted `payment_date` | Guarantees gap-free/overlap-free tiling of `[issue_date, maturity]` and prevents period collapse on holidays; standard for fixed-rate bonds. | Business-day adjusted accrual dates |
| Ex-coupon window | Calendar days prior to `accrual_end` | Matches common corporate/sovereign convention where `ex_coupon_days` is a calendar-day record window; negative AI equals `-coupon * rem_yf`. | Business-day lookback |
| Curve extrapolation | Flat on continuous zero rate beyond ends (`DF(0) = 1`) | Prevents negative forward rates or explosive DFs at long tenors while preserving `DF(0) = 1`. | Linear extrapolation on zero rates |
| Z-spread convention | Continuous spread `DF(t) * exp(-z * t)` with `t = (w+k-1)/f` | Matches continuous zero-rate curve representation and ensures exact parity with `YieldConvention.CONTINUOUS` on a flat curve. | Periodic Z-spread |
| Price elasticity of demand | Both interpretations implemented: (1) yield elasticity of price `-ModDur * y` + arc elasticity, (2) constant-elasticity demand OLS `ln Q = alpha - eps * ln(P_quote / P_fair)` | Covers both fixed-income market sensitivity and dealer quoting optimization; OLS uses log-relative price so `alpha` is scale-invariant across bonds. | Single interpretation only |
| Reference vs Fast parity | Fast path (`float64`) agrees with Reference (`Decimal(prec=40)`) to `<= 1e-9` relative price | IEEE-754 float64 has ~15-16 significant digits and accumulates ~1e-14 to 1e-11 rounding in multi-period powers/sums, well within `1e-9`. | `float32` (insufficient precision) |
| Two-tier engine | Pure `Decimal(prec=40)` reference + vectorized `numpy.float64` fast engine | Guarantees exact auditability without float drift while achieving >3M bond prices/sec in batch mode. | Single Decimal-only or float-only engine |
| Presentation rounding | Internal values unrounded; presentation rounds to 6 dp (`ROUND_HALF_EVEN`) | Prevents intermediate rounding accumulation across multi-step pricing, risk, and curve bootstrapping. | Rounding intermediate results |
