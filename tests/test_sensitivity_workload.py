from concurrent.futures import ProcessPoolExecutor
from datetime import date
from decimal import Decimal
import json
import math
import os
import subprocess
import sys
import tracemalloc
import numpy as np
import pytest

from bondengine import bench, fast, sensitivity
from bondengine.calendar import BDC, Calendar
from bondengine.daycount import DayCount as DC
from bondengine.elasticity import (
    DemandFit,
    clearing_price,
    fit_demand,
    proceeds_maximising_price,
    yield_semi_elasticity,
)
from bondengine.instrument import Bond, remaining_flows

ROOT = os.path.join(os.path.dirname(__file__), "..")
SETTLE = date(2026, 12, 7)


# ---------- Task 5: Sensitivity analysis report ----------
def test_sensitivity_shocks_and_taylor_convexity_properties():
    b = Bond("UST10Y", Decimal("0.0425"), 2, date(2024, 11, 15), date(2034, 11, 15), DC.ACT_ACT_ICMA)
    fl = remaining_flows(b, SETTLE)

    rep_fast = sensitivity.shock_analysis(fl, 0.0418)
    rep_exact = sensitivity.shock_analysis(fl, 0.0418, exact=True)
    shocks = [r["shock_bps"] for r in rep_fast["shocks"]]
    assert shocks == [-100, -50, 0, 50, 100]

    for rf, re in zip(rep_fast["shocks"], rep_exact["shocks"]):
        assert rf["actual_clean"] == pytest.approx(re["actual_clean"], rel=1e-12)
        assert rf["dur_only_clean"] == pytest.approx(re["dur_only_clean"], rel=1e-12)
        assert rf["dur_conv_clean"] == pytest.approx(re["dur_conv_clean"], rel=1e-12)
        if rf["shock_bps"] == 0:
            assert rf["actual_delta"] == 0.0
            assert rf["dur_only_err"] == 0.0
            assert rf["dur_conv_err"] == 0.0
        else:
            # Positive convexity: actual price change always exceeds duration-only tangent
            assert rf["dur_only_err"] > 0.0
            # Adding convexity reduces approximation error substantially
            assert abs(rf["dur_conv_err"]) < abs(rf["dur_only_err"])

    # Cubic scaling check: |dur_conv_err| grows ~8x when shock doubles from 50bp to 100bp
    by_bp = {r["shock_bps"]: r for r in rep_fast["shocks"]}
    ratio_dc = abs(by_bp[100]["dur_conv_err"]) / abs(by_bp[50]["dur_conv_err"])
    assert 7.0 < ratio_dc < 9.0


def test_sensitivity_validation_and_cli(tmp_path):
    b = Bond("S1", Decimal("0.05"), 2, date(2025, 1, 15), date(2030, 1, 15))
    fl = remaining_flows(b, SETTLE)
    with pytest.raises(ValueError):
        sensitivity.shock_analysis(fl, 0.05, shocks_bps=[])
    with pytest.raises(ValueError):
        sensitivity.shock_analysis(fl, 0.05, shocks_bps=[float("nan")])
    with pytest.raises(ValueError):
        sensitivity.shock_analysis(fl, -1.995, shocks_bps=[-100])  # pushes y/f <= -1

    bp, qp = tmp_path / "b.json", tmp_path / "q.json"
    bp.write_text(json.dumps({"bonds": [
        {"isin": "S1", "coupon": "0.05", "frequency": 2, "issue": "2025-01-15", "maturity": "2030-01-15"}
    ]}))
    qp.write_text(json.dumps([{"isin": "S1", "trade_date": "2026-12-04", "yield": "0.05"}]))
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    out = subprocess.run(
        [sys.executable, "-m", "bondengine", "sensitivity", "--bonds", str(bp), "--quotes", str(qp)],
        capture_output=True, text=True, env=env, check=True
    ).stdout
    parsed = json.loads(out)
    assert len(parsed) == 1 and len(parsed[0]["shocks"]) == 5
    text = sensitivity.format_report(parsed)
    assert "S1" in text and "-100bp" in text and "+100bp" in text


# ---------- Task 4: Elasticity edge cases & economic assumptions ----------
def test_elasticity_unit_elastic_point_band_and_semi_elasticity():
    # Exact unit elasticity E == -1.0 -> indifferent across band -> p_max by convention
    exact_unit = DemandFit(-1.0, math.log(1000.0), 1.0, 0.0, 3)
    assert proceeds_maximising_price(exact_unit, 96.0, 104.0) == 104.0
    assert 96.0 * exact_unit.quantity(96.0) == pytest.approx(104.0 * exact_unit.quantity(104.0), rel=1e-12)

    # Empirical unit-elastic book via OLS: proceeds invariant across band within ~1e-12
    unit_book = [(95.0, 1000.0 / 95.0), (100.0, 1000.0 / 100.0), (105.0, 1000.0 / 105.0)]
    fit = fit_demand(unit_book)
    assert fit.elasticity == pytest.approx(-1.0, abs=1e-12)
    p_opt = proceeds_maximising_price(fit, 96.0, 104.0)
    assert p_opt in (96.0, 104.0)
    assert 96.0 * fit.quantity(96.0) == pytest.approx(104.0 * fit.quantity(104.0), rel=1e-12)
    assert proceeds_maximising_price(fit, 100.0, 100.0) == 100.0
    assert clearing_price(fit, 10.0, 100.0, 100.0) == 100.0

    # Zero-elasticity (flat demand): E = 0 -> rejected for clearing / proceeds optimisation
    flat = fit_demand([(98.0, 500.0), (100.0, 500.0), (102.0, 500.0)])
    assert flat.elasticity == pytest.approx(0.0, abs=1e-12) and flat.r2 == pytest.approx(1.0)
    with pytest.raises(ValueError):
        proceeds_maximising_price(flat, 95.0, 105.0)
    with pytest.raises(ValueError):
        clearing_price(flat, 500.0, 95.0, 105.0)

    # Verify yield_semi_elasticity against numerical d(ln Q)/dy on actual bond prices
    b = Bond("E1", Decimal("0.06"), 2, date(2024, 1, 15), date(2031, 1, 15), DC.THIRTY_360_US)
    fl = remaining_flows(b, SETTLE)
    fb = fast.FastBond.from_flows(fl)
    y = 0.055
    p_clean = fast.clean_from_yield(fb, y)
    p_dirty = p_clean + fb.accrued
    rk = fast.risk(fb, y)
    dfit = fit_demand([(98.0, 1e6 * 98.0 ** -2.2), (100.0, 1e6 * 100.0 ** -2.2), (102.0, 1e6 * 102.0 ** -2.2)])
    semi = yield_semi_elasticity(dfit, rk["mod_duration"], dirty_over_clean=p_dirty / p_clean)
    h = 1e-6
    num_semi = (math.log(dfit.quantity(fast.clean_from_yield(fb, y + h)))
                - math.log(dfit.quantity(fast.clean_from_yield(fb, y - h)))) / (2.0 * h)
    assert semi == pytest.approx(num_semi, rel=1e-6)


# ---------- Task 3: Concurrency, large portfolios, memory, failure handling ----------
def test_parallel_cold_build_and_scalar_pricing_match_sequential():
    bonds = bench.synth_bonds(2000, 19, SETTLE)
    fls_seq = [remaining_flows(b, SETTLE) for b in bonds]
    fbs_seq = [fast.FastBond.from_flows(f) for f in fls_seq]
    ys = [0.045 + 0.00001 * i for i in range(len(fbs_seq))]
    p_seq = [fast.clean_from_yield(fb, y) for fb, y in zip(fbs_seq, ys)]

    chunks_b = [(bonds[i:i + 500], SETTLE) for i in range(0, len(bonds), 500)]
    chunks_p = [(fbs_seq[i:i + 500], ys[i:i + 500]) for i in range(0, len(fbs_seq), 500)]
    with ProcessPoolExecutor(max_workers=2) as ex:
        fls_par = [fl for part in ex.map(bench._parallel_build_chunk, chunks_b) for fl in part]
        p_par = [p for part in ex.map(bench._parallel_scalar_chunk, chunks_p) for p in part]

    assert fls_par == fls_seq
    assert p_par == p_seq


def test_large_portfolio_batch_repeated_repricing_memory_and_failure_handling():
    bonds = bench.synth_bonds(10000, 23, SETTLE)
    fbs = [fast.FastBond.from_flows(remaining_flows(b, SETTLE)) for b in bonds]
    # 100,000-element batch (unique portfolio tiled 10x for large repeated repricing)
    large_fbs = fbs * 10
    tracemalloc.start()
    B = fast.Batch(large_fbs)
    curr_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # 8 float64 arrays of 100k elements ≈ 6.1 MB; total allocation must stay compact
    assert peak_bytes < 50 * 1024 * 1024
    assert curr_bytes > 0

    ys = np.linspace(0.01, 0.12, len(large_fbs))
    p1 = B.clean(ys)
    p2 = B.clean(ys)
    assert np.array_equal(p1, p2)
    solved = B.solve_yield(p1)
    assert np.max(np.abs(solved - ys)) < 1e-10

    # Single poisoned lane in a 100k batch must fail loudly
    bad_ys = ys.copy()
    bad_ys[54321] = -12.0  # exceeds -f for any f <= 12
    with pytest.raises(ValueError):
        B.clean(bad_ys)
    bad_ps = p1.copy()
    bad_ps[12345] = -50.0  # non-positive dirty price
    with pytest.raises(ValueError):
        B.solve_yield(bad_ps)
