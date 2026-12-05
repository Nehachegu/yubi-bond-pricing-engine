# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

Deterministic, high-throughput fixed-coupon bond pricer covering term-sheet conventions,
day-count fractions, cash-flow schedules, zero-curve / z-spread market data, yield-shock
sensitivity analysis, and order-book price elasticity of demand. Details: [`SUBMISSION.md`](SUBMISSION.md).

## One-command execution (< 1 min)
```bash
make run            # isolated .venv + pinned deps + sample parity/sensitivity + benchmark (~20 s)
make test           # 70 unit / QuantLib-verified / adversarial / workload tests (~8 s)
```
Containerized equivalent (`Dockerfile` with pinned `python:3.12.7-slim` and `requirements.txt`):
```bash
docker build -t yubi-p1 . && docker run --rm yubi-p1
```
Price or run sensitivity analysis on your own data:
```bash
PYTHONPATH=src .venv/bin/python -m bondengine price --bonds bonds.json --quotes quotes.json [--exact]
PYTHONPATH=src .venv/bin/python -m bondengine sensitivity --bonds bonds.json --quotes quotes.json [--exact]
```
`--exact` runs the 50-digit `Decimal` reference oracle instead of the `float64` fast engine.
Input schema: see `data/sample_bonds.json` and `data/sample_quotes.json` (a quote supplies
exactly one of `yield` or `clean_price`; `settle_date` is optional and otherwise derived as
`trade_date` + `settle_lag` business days).

## Architecture: Reference Oracle vs Fast Engine
```
bonds.json ─► Bond (strictly validated term sheet) ─► schedule.py (backward from maturity,
                 │                                       short first stub, EOM, BDC pay dates)
quote ─► settlement (calendar T+n) ─► instrument.remaining_flows (50-digit Decimal w, accrued, flows)
                 ├─► reference.py  50-digit Decimal oracle (direct DCF summation + bracketed Newton)
                 └─► fast.py       float64 O(1) closed-form + RTSAFE Newton + vectorized NumPy Batch
curve.py   zero curve, curve PV, z-spread           elasticity.py  demand fit, arc/point elasticity, pricing
sensitivity.py  -100/-50/0/+50/+100 bps shock repricing vs duration-only & duration+convexity Taylor approximations
```
- **Reference engine (`reference.py`)**: Evaluates every remaining cash flow directly at
  50-digit `Decimal` precision (`PREC = 50`) and solves yield via bracketed safeguarded
  Newton-Raphson (`tol = 1e-30`). Used for `--exact` mode and continuous parity auditing.
- **Fast engine (`fast.py`)**: Uses an $O(1)$ closed-form geometric series in `expm1`/`log1p`
  per bond (`FastBond`) with direct summation near `r = 0`, safeguarded RTSAFE Newton with
  overflow-safe bracketing, and a struct-of-arrays NumPy `Batch` kernel with analytic
  derivatives. Verified within `< 3e-14` relative error of the 50-digit oracle and
  cross-checked against QuantLib 1.44.

## Supported Conventions
- **Day-count conventions (`daycount.py`)**:
  - `30/360US` (SIA / ISDA 4.16(f) US Bond Basis, Feb-end adjustments)
  - `30E/360` (Eurobond basis, ISDA 4.16(g) / ICMA 251.1(ii))
  - `ACT/360` (Actual / 360)
  - `ACT/365F` (Actual / 365 Fixed)
  - `ACT/ACT ISDA` (calendar-year split across 365/366-day leap years)
  - `ACT/ACT ICMA` (ICMA Rule 251 reference coupon period `(ref_start, ref_end, freq)`)
- **Business-day conventions (`calendar.py`)**: `None`, `Following`, `ModifiedFollowing`, `Preceding`
  with injectable holiday calendars.
- **Yield, price, risk & sensitivity**: Periodic street yield compounding, `clean = dirty - accrued`,
  Macaulay duration, Modified duration, convexity, DV01 (per 100 face, dirty basis), and
  yield-shock tables (`-100`, `-50`, `0`, `+50`, `+100` bps).

## Explicit Limitations
- Level regular coupons (`100 * coupon / frequency`); day-count governs accrued interest and
  short-stub pro-rating, while payment date BDC shifts do not alter street-yield discounting.
- Short first stubs only (validated optionally via `first_coupon`); long first stubs, back
  stubs, ex-coupon periods, and amortising/floating/callable features are rejected or out of scope.
- `ZeroCurve` uses linear interpolation in continuously-compounded zero rates with flat
  extrapolation on an `ACT/365F` time axis.
- `elasticity.py` fits constant-elasticity demand (`ln Q = a + E ln P`), under which proceeds
  `P * Q` are monotone in `P` and peak on a price-band boundary (no demand kinks or caps).

## Layout
`src/bondengine/` engine · `tests/` test suites · `data/` sample inputs · `results/` generated demo output
