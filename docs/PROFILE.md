# Profiling & 10× Scale Bottleneck Analysis (T10.3)

## 1. Empirical `cProfile` Findings (5,000-bond end-to-end `run_batch`)

Measured via `cProfile` on `run_batch(items, mode="price_risk", workers=1)` with 5,000 10-year semi-annual fixed-rate bonds:

- **Total runtime:** `1.920s` (3,215,580 function calls)
- **`_prepare_row` (validation + schedule/cashflow prep):** `1.863s` (**97.0%** of total)
  - `slice_cashflows_for_settlement`: `1.456s` (**75.8%**)
  - `build_cashflows` (uncached inside `slice_cashflows_for_settlement`): `1.377s` (**71.7%**)
  - `generate_schedule`: `0.665s` (**34.6%**)
  - `daycount.year_fraction` (105,020 calls): `0.414s` (**21.6%**)
  - `config.ctx()` (205,021 calls): `0.186s` (**9.7%**)
- **NumPy vectorized kernel (`risk_from_yield_batch`):** `< 0.002s` (**0.1%**)

### Key Takeaway
The vectorized NumPy kernels already sustain **3.0M–4.4M bonds/sec** (pricing/risk) and **623k–881k bonds/sec** (yield solving). At 10× load (10M+ bonds or high-QPS API traffic), the bottleneck is **not** floating-point math — it is **Python-side per-row object construction, uncached schedule slicing, `Decimal` context allocation, and JSON serialization**.

## 2. 10× Scale Bottlenecks & Remediation Plan

| Bottleneck at 10× Load | Root Cause | Remediation Plan |
|---|---|---|
| **Schedule & cash-flow rebuilding** | `slice_cashflows_for_settlement` calls `build_cashflows` on every row instead of reusing `get_cached_cashflows(ts)`. | Pass pre-cached `CashFlow` lists into `slice_cashflows_for_settlement`, and back the store with a shared-memory / Redis precomputed schedule cache keyed by ISIN/term-sheet hash. |
| **Array padding memory `(B, K)`** | Heterogeneous maturities pad every row to `K_max` (e.g., 100-year monthly bond forces `K=1200` for 2-year bonds). | Bucket batches by `(K_bucket)` (e.g. `<=8, <=32, <=128, >128`) or use CSR ragged arrays (`indptr`, `times`, `cfs`) in a Numba/Rust kernel. |
| **Python `Decimal` overhead in Reference path** | `localcontext(ctx())` and pure-Python `Decimal` loops limit single-core reference throughput to ~4.9k prices/sec. | Cache `Context` per thread via `threading.local()` instead of constructing a new `Context` on every call; offload batch reference checks to worker pools. |
| **Multiprocessing IPC & JSON IO** | `ProcessPoolExecutor` pickles Python `BatchItem` lists; FastAPI serializes huge JSON arrays synchronously. | Use Arrow/Parquet columnar IO, `multiprocessing.shared_memory` for `BatchArrays`, and an async job queue for batches >10k bonds. |
