# High-Precision Bond Pricing Engine

Two-tier fixed-income pricing, risk, yield-curve, and demand-elasticity engine built for **Yubi Challenge — Problem 1**.

- **Reference Engine (`src/yubi_bond/reference/`):** Pure `decimal.Decimal` (40-digit precision, `ROUND_HALF_EVEN`, strict traps), zero `float` usage, exact day-count and schedule conventions.
- **Fast Engine (`src/yubi_bond/fast/`):** Vectorized `numpy` (`float64`) kernels with bounded LRU schedule caching and deterministic multiprocessing sharding, sustaining **3.25M–4.45M bond prices/sec** and **< 3e-15** relative parity against the reference engine.

## Architecture

```
                +---------------------------+
                |  CLI / FastAPI / Web UI   |
                +-------------+-------------+
                              |
                +-------------v-------------+
                |  Pydantic v2 TermSheet    |
                |  & Market-Data Validation |
                +------+-------------+------+
                       |             |
         +-------------v---+     +---v--------------+
         | Schedule &      |     | ZeroCurve &      |
         | CashFlow Builder|     | Par Bootstrapper |
         +---+---------+---+     +---------+--------+
             |         |                   |
   +---------v---+   +-v-------------------v---+
   | Reference   |   | Fast Batch Engine       |
   | Engine      |   | (NumPy float64 kernels  |
   | (Decimal40) |   |  + LRU cache + shards)  |
   +-------------+   +-------------------------+
```

## Quick Start (One Command)

```bash
# Docker (pinned python:3.12.9-slim-bookworm)
make run

# Local Python environment
make run-local
```

Both execute `python -m yubi_bond.demo`, pricing the sample portfolio on both engines, verifying parity, running a 100k-bond throughput benchmark, fitting demand elasticity, and writing outputs to `results/demo_summary.{json,md}`.

## Tests, Benchmarks, CLI, API & Web UI

```bash
# Full test suite with line coverage (92%+)
make test

# Fast subset (excludes property & slow tests)
make test-fast

# Full benchmark & accuracy report (1k to 1M bonds -> results/bench.{json,md})
make bench

# Start FastAPI service + single-page Web UI at http://127.0.0.1:8000/
PYTHONPATH=src uvicorn yubi_bond.api:app --reload

# CLI examples
PYTHONPATH=src python -m yubi_bond.cli price --bond data/sample/portfolio.json ...
PYTHONPATH=src python -m yubi_bond.cli --help
```

## Input Formats

- **Term sheets (`TermSheet` JSON):** `isin`, `face_value`, `coupon_rate` (decimal, e.g. `"0.06"`), `frequency` (`1|2|4|12`), `day_count`, `issue_date`, `maturity_date`, `coupon_type` (`fixed|zero|step_up|amortizing`), `ex_coupon_days`, `settlement_lag_days`, optional `coupon_steps` / `amortization_schedule`.
- **Curves (`JSON` / `CSV`):** `reference_date`, `quote_type` (`zero|par`), `nodes` (`date`, `rate` or `df`).
- **Orders (`CSV`):** `bond_id,quote_price,fair_price,quantity,timestamp`.

## Repository Map

- `src/yubi_bond/config.py`: 40-digit `Decimal` context, traps, presentation rounding policy.
- `src/yubi_bond/daycount.py`, `calendars.py`, `schedule.py`, `cashflows.py`: Fixed-income conventions & cash-flow generation.
- `src/yubi_bond/reference/`: Pure `Decimal` pricing, safeguarded Newton-Bisection yield solver, analytic/effective risk, curve pricing & Z-spread.
- `src/yubi_bond/fast/`: Vectorized NumPy kernels & deterministic batch engine.
- `src/yubi_bond/elasticity.py`: Price-yield elasticity & constant-elasticity OLS demand model + bounded quote recommender.
- `src/yubi_bond/api.py`, `cli.py`, `demo.py`, `web/index.html`: Interfaces.
- `tests/`: `unit/`, `invariants/`, `edge/`, `property/`, `parity/`.
- `docs/`: `CONVENTIONS.md`, `DECISIONS.md`, `AI_AUDIT_NOTES.md`, `PROFILE.md`, `DEFENSE.md`.

## Pinned-Dependency Policy

All runtime and dev dependencies are pinned with SHA-256 hashes in `requirements.lock` and `requirements-dev.lock` via `pip-compile --generate-hashes`. The `Dockerfile` pins `python:3.12.9-slim-bookworm` and installs with `pip install --require-hashes`.
