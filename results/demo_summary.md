# Yubi Bond Pricing Engine — Demo Summary

- **Portfolio size:** 25 bonds
- **Max parity error (clean/dirty):** 2.741e-15 / 2.741e-15
- **Max parity error (mod_dur/convexity):** 4.218e-16 / 7.004e-16
- **Elasticity OLS fit:** epsilon=13.501 (95% CI 12.846..14.157, R²=0.918)
- **100k fast throughput:** price=3,633,432/s, risk=3,391,995/s, yield=747,106/s
- **Total runtime:** 0.303s

| ISIN | Type | Clean | Dirty | Accrued | ModDur | Convexity | DV01 |
|---|---|---:|---:|---:|---:|---:|---:|
| YUBI-ZERO-00 | zero | 61.514939 | 61.514939 | 0.000000 | 5.8085 | 35.1617 | 0.035731 |
| YUBI-STEP-01 | step_up | 94.856730 | 95.919230 | 1.062500 | 3.2011 | 13.7211 | 0.030705 |
| YUBI-AMORT-02 | amortizing | 994.881565 | 1011.999621 | 17.118056 | 1.6391 | 4.8120 | 0.165875 |
| YUBI-FIX-03 | fixed | 90.237492 | 91.252242 | 1.014750 | 6.8526 | 55.3770 | 0.062532 |
| YUBI-FIX-04 | fixed | 97.624954 | 98.401666 | 0.776712 | 1.7189 | 3.8736 | 0.016914 |
| YUBI-FIX-05 | fixed | 105.326478 | 105.546395 | 0.219917 | 6.7552 | 54.7504 | 0.071298 |
| YUBI-ZERO-06 | zero | 59.425784 | 59.425784 | 0.000000 | 5.9972 | 38.8424 | 0.035639 |
| YUBI-STEP-07 | step_up | 102.963062 | 104.025562 | 1.062500 | 3.2899 | 14.4524 | 0.034223 |
| YUBI-AMORT-08 | amortizing | 1033.297104 | 1050.415160 | 17.118056 | 1.6878 | 5.0787 | 0.177294 |
| YUBI-FIX-09 | fixed | 126.176328 | 126.482161 | 0.305833 | 7.4013 | 68.3404 | 0.093613 |
