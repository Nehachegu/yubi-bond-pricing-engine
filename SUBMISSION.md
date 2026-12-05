# Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Chegu Neha Satya
**Institution & Roll Identifier:** VIT-AP University | 23BCE7897
**GitHub Repository Link:** https://github.com/Nehachegu/yubi-bond-pricing-engine
**Target Commit Hash:** See `main` HEAD (code verified at `fc0d1dc`; a commit cannot contain its own SHA, so the final SHA is recorded in the submission form)

## 1. Problem Definition
Price fixed-coupon bonds deterministically and fast from JSON term sheets and quotes: day-count conventions, coupon schedules (short stubs, EOM, BDC), accrued interest, price-yield inversion, risk sensitivities, zero-curve/z-spread pricing, yield-shock analysis, and issuance demand elasticity.

## 2. Solution Approach with use case
1. Ops supplies bond master JSON and quotes (`yield` or `clean_price`, `trade_date`, optional `settle_date`).
2. Engine derives settlement (`T+n` on a holiday calendar), builds the backward schedule, and outputs clean/dirty price, accrued interest, yield, modified/Macaulay duration, convexity, DV01, cash flows, and `-100/-50/0/+50/+100` bps shock comparisons.
3. Curve module computes zero-curve PV and z-spread; elasticity module fits bid ladders and recommends clearing or proceeds-optimal prices within a band.
4. `--exact` switches to the 50-digit `Decimal` reference oracle.

Trade-offs: dual engines (`Decimal` oracle + `float64` fast path) guard against drift via parity audits; $O(1)$ closed-form pricing assumes level regular coupons; short first stubs only.

## 3. User Interface
CLI + JSON I/O (`python -m bondengine price|sensitivity|demo|bench`) plus Python API; no GUI as the brief targets a pricing engine.

## 4. System Architecture & Technical Approach
Street formula: $P_{\text{dirty}} = \sum_{k=0}^{n-1} CF_k (1 + y/f)^{-(w+k)}$, $w = \text{days}(\text{settle}\to\text{next}) / \text{days}(\text{notional period})$. Writing $v = 1/(1+y/f)$, regular coupon $c$, first coupon $a_1$, redemption $R$, $m = n-1$: $P = v^w [a_1 + c \sum_{k=1}^m v^k + R v^m]$, evaluated in $O(1)$ via `expm1`/`log1p` with direct summation near $r=0$. Yield inversion uses bracketed RTSAFE Newton with analytic slopes and overflow-safe bounds above $-f$. `Batch` packs struct-of-arrays `float64` NumPy vectors with a 5-term Taylor derivative fallback for $|mr| < 0.05$. Schedules, ICMA/ISDA/30-360/ACT day-counts, and accrued interest run at 50-digit `Decimal` precision. `ZeroCurve` uses linear zero interpolation, flat extrapolation, and bisected z-spread. `elasticity.py` fits $\ln Q = a + E\ln P$ via centered OLS, reporting standard error, $R^2$, arc elasticities, overflow-safe clearing prices, and yield semi-elasticity $-E D_{\text{mod}}(P_{\text{dirty}}/P_{\text{clean}})$.

## 5. Invariants, Concurrency & Edge Conditions
Invariants verified across 70 tests: par bond on coupon date equals 100; price is strictly decreasing and convex in yield; round trips within `<1e-10` (fast) and `<1e-25` (oracle); fast/oracle parity `2.62e-14`; QuantLib 1.44 cross-checks within `1e-9`–`1e-15` where conventions align; `clean + accrued = dirty`; BDC never shifts street price; batches are bitwise deterministic and permutation invariant; parallel `ProcessPoolExecutor` matches sequential output bitwise.

Edge cases tested: 6 day-count conventions across leap/century boundaries; ICMA multi-period spans; 50-digit short stubs; last-period (`m=0`) bonds; 50-year monthly bonds; yields `-1.5` to `+20`; `NaN`/`Inf`/booleans, malformed JSON, bare JSON `NaN`, invalid dates/frequencies, poisoned batch lanes, and long stubs.

## 6. Empirical Benchmarks
Measured on Apple M5 (10 cores, arm64), macOS 27.2.1, Python 3.14.8, NumPy 2.5.4 (`seed=7`, `settle=2026-12-07`, `20,000` unique bonds, 1–30y, $f\in\{1,2,4,12\}$):
- Cold build (`20k` bonds): single-thread `120.4 µs/bond` (`8,307/s`); 4-worker parallel `20,614/s` (`2.48x` speedup).
- **Unique instruments (`20k` ops)**: scalar price `p50=0.417 µs`, `p95=2.708 µs`, `p99=7.875 µs` (`1.32M/s`); scalar solve `p50=4.292 µs`, `p95=24.167 µs`, `p99=54.083 µs` (`138.6k/s`, err `9.18e-14`); vectorized batch price `p50=245.8 µs`/call (`79.5M/s`); batch solve `p50=7.37 ms`/call (`2.71M/s`); 4-worker scalar IPC `76.0k/s` (pickle-bound).
- **Repeated portfolio repricing** (`20k` tiled to `1M` batch / `100k` scalar / `200k` batch solve): scalar `p50=0.417 µs` (`1.32M/s`); 1M batch `p50=10.83 ms`, `p95=11.80 ms`, `p99=11.85 ms` (`90.97M/s`); 200k batch solve `p50=65.94 ms` (`2.99M/s`, err `9.88e-13`).
- **Memory**: `61.04 MB` for 1M `Batch` arrays; `394.61 MB` peak `tracemalloc`; `1220.2 MB` max RSS.
- **Oracle parity (300 bonds)**: max rel. err `2.62e-14` price, `1.65e-14` risk.
- Clean-env `make test` (70 tests): `11.4 s` (`8.14 s` pytest); `make run`: `20.1 s`.

## 7. Trade-Offs & Scalability
`float64` speed vs 50-digit `Decimal` exactness (`<3e-14` parity). Scaling to 10x: (a) cold `Decimal` flow build (`120.4 µs/bond`) scales 2.48x across 4 processes or via caching; (b) single-process vectorized `Batch` beats IPC-bound parallel scalar pricing by ~1000x; (c) batch Newton synchronizes lanes -> compact active lanes. Constant-elasticity OLS assumes no order-book kinks or allocation caps.

## 8. AI Assistance Audit Log
Used AI assistance (Claude / Gemini) for initial code, audit, and tests; I reviewed and executed all changes.
1. Replaced `/365.25` in `ACT/ACT ICMA` with ICMA Rule 251 reference periods, and separated `ACT/360`, `ACT/365F`, and `ACT/ACT ISDA` accrued math from ICMA ratios.
2. Elevated `remaining_flows` to 50-digit `Decimal` and removed float stub rounding.
3. Added RTSAFE bracketed Newton, vectorized `expm1`, and Taylor derivative fallback—eliminating 30y monthly overflow and a Python-loop bottleneck.
4. Fixed `fit_demand` constant-quantity OLS ULP artifact (`r2=0 -> 1.0`), added shock sensitivity analysis, and isolated `tracemalloc` from timed benchmarks.
