# Yubi Bond Pricing Engine — Benchmark & Accuracy Report

- **CPU:** 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz (8 cores, 14.82 GB RAM)
- **Runtime:** Python 3.14.4, NumPy 2.5.4 (native)

## Reference Engine (Pure Decimal, 40-digit precision)
- Single-bond price: p50=0.2032 ms (4,922/s), p95=0.2541 ms, p99=0.2915 ms
- Single-bond yield solve: p50=0.6821 ms (1,466/s), p95=0.8226 ms, p99=0.9327 ms

## Fast Engine (Vectorized NumPy float64)
| Batch Size | Price (bonds/s) | Price+Risk (bonds/s) | Yield Solve (bonds/s) |
|---:|---:|---:|---:|
| 1,000 | 4,452,974 | 4,078,054 | 828,193 |
| 10,000 | 4,340,609 | 4,296,417 | 881,763 |
| 100,000 | 3,659,753 | 3,456,557 | 723,794 |
| 1,000,000 | 3,249,971 | 3,035,920 | 623,720 |

## Schedule Cache & Accuracy
- Schedule cache (500 unique bonds): cold=13.84 ms vs warm=6.20 ms (2.2x speedup)
- Fast vs Reference max rel error (clean price): 2.844e-15 (mean 2.147e-16)
- Fast vs Reference max rel error (mod duration): 6.697e-16
- Solver median iterations: 5.0, fallback rate: 7.40%
