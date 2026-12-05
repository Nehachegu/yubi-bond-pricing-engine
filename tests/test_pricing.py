import json, os, random, subprocess, sys
from datetime import date, timedelta
from decimal import Decimal, localcontext
import numpy as np
import pytest

from bondengine import fast, reference as ref
from bondengine.bench import synth_bonds
from bondengine.calendar import Calendar, BDC
from bondengine.daycount import DayCount as DC
from bondengine.instrument import Bond, remaining_flows, D
from bondengine.pipeline import price_quote

ROOT = os.path.join(os.path.dirname(__file__), "..")
SETTLE = date(2026, 12, 7)


def mk(c="0.06", f=2, issue=date(2020, 1, 15), mat=date(2030, 1, 15), dc=DC.THIRTY_360_US, **kw):
    return Bond("T", Decimal(c), f, issue, mat, dc, **kw)


# ---------- textbook / closed-form anchors ----------
def test_par_bond_on_coupon_date_is_exactly_100():
    fl = remaining_flows(mk(), date(2026, 7, 15))
    assert fl.accrued == 0 and fl.w == 1
    assert abs(ref.clean_price(fl, "0.06") - 100) < Decimal("1e-40")


def test_textbook_8pct_5y_at_10pct():
    b = mk("0.08", issue=date(2021, 1, 15), mat=date(2031, 1, 15))
    fl = remaining_flows(b, date(2026, 1, 15))
    assert float(ref.clean_price(fl, "0.10")) == pytest.approx(92.2783, abs=5e-5)


def test_zero_coupon_closed_form():
    b = mk("0", mat=date(2030, 1, 15))
    fl = remaining_flows(b, date(2026, 7, 15))
    with localcontext() as ctx:
        ctx.prec = 60                                        # oracle must out-precision the engine (50)
        expect = Decimal(100) / (Decimal("1.025") ** 7)      # 7 semiannual periods left
        assert abs(ref.dirty_price(fl, "0.05") - expect) < Decimal("1e-45")


def test_settlement_on_coupon_date_excludes_that_coupon():
    fl = remaining_flows(mk(), date(2026, 7, 15))
    assert fl.pay_dates[0] > date(2026, 7, 15) and fl.n == 7


def test_accrued_bounds_and_monotone_within_period():
    b = mk()
    prev = Decimal(-1)
    d = date(2026, 7, 15)
    while d < date(2027, 1, 15):
        a = remaining_flows(b, d).accrued
        assert 0 <= a < Decimal(3) and a >= prev
        prev, d = a, d + timedelta(days=1)


# ---------- randomized invariants over all conventions ----------
@pytest.fixture(scope="module")
def universe():
    bonds = synth_bonds(400, 11, SETTLE)
    fls = [remaining_flows(b, SETTLE) for b in bonds]
    return fls, [fast.FastBond.from_flows(f) for f in fls]


def test_fast_matches_reference_price_and_risk(universe):
    fls, fbs = universe
    r = random.Random(5)
    for fl, fb in zip(fls, fbs):
        y = r.uniform(-0.01, 0.20)
        pr = float(ref.clean_price(fl, Decimal(repr(y))))
        assert fast.clean_from_yield(fb, y) == pytest.approx(pr, rel=1e-12, abs=1e-11)
        rr, rf = ref.risk(fl, Decimal(repr(y))), fast.risk(fb, y)
        for k in rr:
            assert rf[k] == pytest.approx(float(rr[k]), rel=1e-11)


def test_price_decreasing_and_convex_in_yield(universe):
    _, fbs = universe
    ys = np.linspace(-0.005, 0.2, 60)
    for fb in fbs[:100]:
        p = np.array([fast.clean_from_yield(fb, y) for y in ys])
        assert np.all(np.diff(p) < 0)
        assert np.all(np.diff(p, 2) > -1e-9)


def test_yield_price_roundtrip(universe):
    fls, fbs = universe
    r = random.Random(6)
    for fl, fb in zip(fls[:150], fbs[:150]):
        y = r.uniform(0.0, 0.18)
        p = fast.clean_from_yield(fb, y)
        assert fast.yield_from_clean(fb, p) == pytest.approx(y, abs=1e-10)
    for fl in fls[:25]:                                        # 50-digit oracle
        y = D(r.uniform(0.0, 0.18))
        assert abs(ref.yield_from_clean(fl, ref.clean_price(fl, y)) - y) < Decimal("1e-25")


def test_risk_matches_finite_differences(universe):
    _, fbs = universe
    h = 1e-5
    for fb in fbs[:60]:
        y = 0.05
        P = lambda yy: fast.clean_from_yield(fb, yy) + fb.accrued
        d1 = (P(y + h) - P(y - h)) / (2 * h)
        d2 = (P(y + h) - 2 * P(y) + P(y - h)) / h ** 2
        rk = fast.risk(fb, y)
        assert rk["mod_duration"] == pytest.approx(-d1 / P(y), rel=1e-6)
        assert rk["convexity"] == pytest.approx(d2 / P(y), rel=1e-4)
        assert rk["dv01"] == pytest.approx(-d1 / 1e4, rel=1e-6)


def test_batch_equals_scalar_including_near_zero_yields(universe):
    _, fbs = universe
    r = random.Random(8)
    ys = [r.choice([0.0, 1e-6, -1e-4, 0.004, r.uniform(-0.01, 0.2)]) for _ in fbs]
    B = fast.Batch(fbs)
    got = B.clean(np.array(ys))
    exp = np.array([fast.clean_from_yield(b, y) for b, y in zip(fbs, ys)])
    assert np.allclose(got, exp, rtol=1e-12, atol=1e-11)
    sol = B.solve_yield(got)
    assert np.max(np.abs(sol - np.array(ys))) < 1e-9


def test_determinism_and_permutation_invariance(universe):
    _, fbs = universe
    ys = np.linspace(0.01, 0.12, len(fbs))
    a = fast.Batch(fbs).clean(ys)
    assert np.array_equal(a, fast.Batch(fbs).clean(ys))        # bitwise repeatable
    perm = np.random.default_rng(0).permutation(len(fbs))
    b = fast.Batch([fbs[i] for i in perm]).clean(ys[perm])
    assert np.array_equal(a[perm], b)                          # order independent


def test_business_day_adjustment_changes_dates_not_street_price():
    kw = dict(c="0.07", issue=date(2024, 3, 1), mat=date(2031, 3, 1))
    a = remaining_flows(mk(bdc=BDC.NONE, **kw), SETTLE)
    b = remaining_flows(mk(bdc=BDC.FOLLOWING, **kw), SETTLE)
    assert ref.clean_price(a, "0.05") == ref.clean_price(b, "0.05")
    assert a.pay_dates != b.pay_dates or all(d.weekday() < 5 for d in a.pay_dates)
    assert all(d.weekday() < 5 for d in b.pay_dates)


def test_short_first_stub_pro_rates_first_coupon():
    b = mk("0.08", f=2, issue=date(2026, 10, 10), mat=date(2030, 8, 15), dc=DC.ACT_360)
    fl = remaining_flows(b, SETTLE)
    assert 0 < fl.a1 < fl.cr and fl.cr == Decimal(4)
    assert fl.pay_dates[-1] >= date(2030, 8, 15)


# ---------- validation / adversarial inputs ----------
def test_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        remaining_flows(mk(), date(2030, 1, 15))                       # settle == maturity
    with pytest.raises(ValueError):
        remaining_flows(mk(), date(2019, 1, 1))                        # before issue
    with pytest.raises(ValueError):
        mk(f=5)
    with pytest.raises(ValueError):
        mk(c="1.5")
    fl = remaining_flows(mk(), SETTLE)
    fb = fast.FastBond.from_flows(fl)
    with pytest.raises(ValueError):
        fast.dirty_from_yield(fb, -2.0)                                # y/f <= -1
    with pytest.raises(ValueError):
        ref.dirty_price(fl, "-2")
    with pytest.raises(ValueError):
        fast.yield_from_clean(fb, -fb.accrued - 1.0)                   # non-positive price
    with pytest.raises(ValueError):
        price_quote(mk(), {"trade_date": "2026-12-04"})                # neither yield nor price
    with pytest.raises(ValueError):
        price_quote(mk(), {"trade_date": "2026-12-04", "yield": "0.05", "clean_price": 100})


def test_extreme_prices_converge():
    fb = fast.FastBond.from_flows(remaining_flows(mk(mat=date(2056, 1, 15)), SETTLE))
    for p in (1.0, 5.0, 40.0, 100.0, 250.0, 900.0):
        y = fast.yield_from_clean(fb, p)
        assert fast.clean_from_yield(fb, y) == pytest.approx(p, rel=1e-9)


def test_longest_monthly_bond_precision():
    b = mk("0.09", f=12, issue=date(1996, 1, 31), mat=date(2056, 1, 31), bdc=BDC.MOD_FOLLOWING, eom=True)
    fl = remaining_flows(b, SETTLE)
    fb = fast.FastBond.from_flows(fl)
    assert fb.m > 300
    assert fast.clean_from_yield(fb, 0.07) == pytest.approx(float(ref.clean_price(fl, "0.07")), rel=1e-12)


# ---------- end-to-end, out-of-sample ----------
def test_cli_end_to_end_on_unseen_data(tmp_path):
    bonds = {"holidays": ["2027-02-15"], "bonds": [
        {"isin": "X1", "coupon": "0.0333", "frequency": 4, "issue": "2025-03-17", "maturity": "2032-09-17",
         "day_count": "ACT/360", "bdc": "ModifiedFollowing"}]}
    quotes = [{"isin": "X1", "trade_date": "2026-11-30", "yield": "0.0412"}]
    bp, qp = tmp_path / "b.json", tmp_path / "q.json"
    bp.write_text(json.dumps(bonds)); qp.write_text(json.dumps(quotes))
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    out = subprocess.run([sys.executable, "-m", "bondengine", "price", "--bonds", str(bp), "--quotes", str(qp)],
                         capture_output=True, text=True, env=env, check=True).stdout
    res = json.loads(out)[0]
    ex = json.loads(subprocess.run([sys.executable, "-m", "bondengine", "price", "--bonds", str(bp),
                                    "--quotes", str(qp), "--exact"], capture_output=True, text=True,
                                   env=env, check=True).stdout)[0]
    assert res["settle_date"] == "2026-12-01"
    assert res["clean_price"] == pytest.approx(float(ex["clean_price"]), abs=1e-10)
    assert res["dirty_price"] == pytest.approx(res["clean_price"] + res["accrued"])


# ---------- extra adversarial cases ----------
def test_leap_day_maturity_and_eom_schedule_consistency():
    b = mk("0.05", f=2, issue=date(2023, 8, 31), mat=date(2028, 2, 29), bdc=BDC.NONE, eom=True)
    per = b.schedule()
    assert per[-1].end == date(2028, 2, 29)
    assert [p.end for p in per][-3:] == [date(2027, 2, 28), date(2027, 8, 31), date(2028, 2, 29)]
    fl = remaining_flows(b, SETTLE)
    fb = fast.FastBond.from_flows(fl)
    assert fast.clean_from_yield(fb, 0.04) == pytest.approx(float(ref.clean_price(fl, "0.04")), rel=1e-12)


def test_every_settlement_day_in_a_year_matches_reference():
    b = mk("0.0575", f=2, issue=date(2024, 5, 31), mat=date(2034, 5, 31), dc=DC.ACT_ACT_ICMA, eom=True)
    d = date(2026, 6, 1)
    while d < date(2027, 6, 1):
        fl = remaining_flows(b, d)
        fb = fast.FastBond.from_flows(fl)
        assert fast.clean_from_yield(fb, 0.049) == pytest.approx(float(ref.clean_price(fl, "0.049")), rel=1e-12)
        assert 0 < fl.w <= 1
        d += timedelta(days=1)


def test_full_price_ex_ante_continuity_at_coupon():
    """At constant yield, dirty price just before a coupon date minus the coupon
    equals dirty price on the coupon date (no arbitrage across the payment)."""
    b = mk("0.06", f=2)
    cpn_date = date(2026, 7, 15)
    before = remaining_flows(b, cpn_date - timedelta(days=1))
    on = remaining_flows(b, cpn_date)
    y = Decimal("0.05")
    dirty_before = ref.dirty_price(before, y)
    dirty_on = ref.dirty_price(on, y)
    # roll one day at yield y: dirty grows by ~ (1+y/2)^(1/180) - 1 before paying 3.0
    growth = (Decimal(1) + y / 2) ** (Decimal(1) / 180)
    assert abs(dirty_before * growth - Decimal(3) - dirty_on) < Decimal("1e-9")


# ---------- independent reference cases & solver / validation regressions ----------
def test_accrued_interest_across_all_six_day_count_conventions():
    # Period 2023-12-15 -> 2024-06-15 (crosses year boundary + leap year 2024, 183 actual days).
    # Settle 2024-03-15: 17 days in 2023 (365-day year), 74 days in 2024 (366-day year), 91 actual days total.
    issue, mat, settle = date(2023, 12, 15), date(2026, 12, 15), date(2024, 3, 15)
    cpn = "0.06"
    with localcontext() as ctx:
        ctx.prec = 60
        expected = {
            DC.THIRTY_360_US: Decimal("6") * Decimal(90) / Decimal(360),
            DC.THIRTY_E_360: Decimal("6") * Decimal(90) / Decimal(360),
            DC.ACT_360: Decimal("6") * Decimal(91) / Decimal(360),
            DC.ACT_365F: Decimal("6") * Decimal(91) / Decimal(365),
            DC.ACT_ACT_ISDA: Decimal("6") * (Decimal(17) / Decimal(365) + Decimal(74) / Decimal(366)),
            DC.ACT_ACT_ICMA: Decimal("3") * Decimal(91) / Decimal(183),
        }
        for dc, exp in expected.items():
            fl = remaining_flows(mk(cpn, f=2, issue=issue, mat=mat, dc=dc), settle)
            assert abs(fl.accrued - exp) < Decimal("1e-45"), dc


def test_short_stub_50_digit_decimal_oracle_precision():
    # Issue 2026-10-10, maturity 2027-05-15, semiannual -> short stub 2026-10-10..2026-11-15 (36d of 184d)
    # Settle 2026-10-28 (18d accrued, 18d remaining in notional 184d period)
    b = mk("0.075", f=2, issue=date(2026, 10, 10), mat=date(2027, 5, 15), dc=DC.ACT_ACT_ICMA)
    fl = remaining_flows(b, date(2026, 10, 28))
    y = Decimal("0.0525")
    with localcontext() as ctx:
        ctx.prec = 60
        cr = Decimal("3.75")
        a1 = cr * Decimal(36) / Decimal(184)
        acc = cr * Decimal(18) / Decimal(184)
        w = Decimal(18) / Decimal(184)
        base = Decimal(1) + y / Decimal(2)
        dirty = a1 * base ** (-w) + (cr + Decimal(100)) * base ** (-(w + 1))
        expect_clean = dirty - acc
        assert abs(fl.a1 - a1) < Decimal("1e-48")
        assert abs(fl.accrued - acc) < Decimal("1e-48")
        assert abs(ref.clean_price(fl, y) - expect_clean) < Decimal("1e-45")


def test_independent_two_period_analytical_price_and_risk():
    # Independent first-principles verification of price, Macaulay/Modified duration, convexity, DV01
    b = mk("0.08", f=2, issue=date(2026, 1, 15), mat=date(2027, 1, 15), dc=DC.THIRTY_360_US)
    settle = date(2026, 4, 15)  # w = 90/180 = 0.5, accrued = 4 * 90/180 = 2.0
    fl = remaining_flows(b, settle)
    fb = fast.FastBond.from_flows(fl)
    y = 0.06
    r = y / 2.0
    base = 1.0 + r
    cf0, cf1 = 4.0, 104.0
    t0, t1 = 0.5, 1.5
    p_dirty = cf0 * base ** (-t0) + cf1 * base ** (-t1)
    dp_dy = -(t0 * cf0 * base ** (-t0 - 1.0) + t1 * cf1 * base ** (-t1 - 1.0)) / 2.0
    d2p_dy2 = (t0 * (t0 + 1.0) * cf0 * base ** (-t0 - 2.0) + t1 * (t1 + 1.0) * cf1 * base ** (-t1 - 2.0)) / 4.0
    mod_dur = -dp_dy / p_dirty
    mac_dur = mod_dur * base
    conv = d2p_dy2 / p_dirty
    dv01 = -dp_dy / 10000.0

    assert fast.clean_from_yield(fb, y) == pytest.approx(p_dirty - 2.0, rel=1e-14)
    rk = fast.risk(fb, y)
    assert rk["mod_duration"] == pytest.approx(mod_dur, rel=1e-14)
    assert rk["macaulay"] == pytest.approx(mac_dur, rel=1e-14)
    assert rk["convexity"] == pytest.approx(conv, rel=1e-14)
    assert rk["dv01"] == pytest.approx(dv01, rel=1e-14)


def test_last_coupon_period_single_cashflow():
    b = mk("0.05", f=2, issue=date(2025, 1, 15), mat=date(2027, 1, 15), dc=DC.ACT_ACT_ICMA)
    fl = remaining_flows(b, date(2026, 10, 15))
    fb = fast.FastBond.from_flows(fl)
    assert fb.m == 0 and fl.n == 1
    p = fast.clean_from_yield(fb, 0.04)
    assert p == pytest.approx(float(ref.clean_price(fl, "0.04")), rel=1e-13)
    assert fast.yield_from_clean(fb, p) == pytest.approx(0.04, abs=1e-12)
    B = fast.Batch([fb])
    assert B.clean([0.04])[0] == pytest.approx(p, rel=1e-13)
    assert B.solve_yield([p])[0] == pytest.approx(0.04, abs=1e-12)


def test_yield_solver_extreme_prices_negative_yields_and_monthly_30y():
    # Regression test: previously crashed with OverflowError/ZeroDivisionError on 30y monthly & extreme prices
    b30m = mk("0.04", f=12, issue=date(2026, 1, 31), mat=date(2056, 1, 31), eom=True)
    fb30m = fast.FastBond.from_flows(remaining_flows(b30m, SETTLE))
    for y in (-0.08, -0.02, -1e-7, 0.0, 1e-7, 0.05, 0.45, 1.5):
        p = fast.clean_from_yield(fb30m, y)
        y_sol = fast.yield_from_clean(fb30m, p)
        assert y_sol == pytest.approx(y, abs=1e-10)
    # Extreme high/low clean prices on 30y monthly
    for p in (0.05, 1.0, 500.0, 1500.0):
        y_sol = fast.yield_from_clean(fb30m, p)
        assert fast.clean_from_yield(fb30m, y_sol) == pytest.approx(p, rel=1e-10)
        assert float(ref.clean_price(remaining_flows(b30m, SETTLE), ref.yield_from_clean(remaining_flows(b30m, SETTLE), p))) == pytest.approx(p, rel=1e-12)


def test_batch_solve_yield_heterogeneous_extreme_mix():
    bonds = [
        mk("0.0", f=2, issue=date(2025, 1, 15), mat=date(2055, 1, 15), dc=DC.ACT_365F),
        mk("0.06", f=12, issue=date(2025, 1, 31), mat=date(2055, 1, 31), eom=True),
        mk("0.08", f=4, issue=date(2026, 10, 10), mat=date(2030, 8, 15), dc=DC.ACT_360),
        mk("0.05", f=2, issue=date(2025, 1, 15), mat=date(2027, 1, 15), dc=DC.ACT_ACT_ICMA),
        mk("0.02", f=1, issue=date(2020, 6, 15), mat=date(2032, 6, 15), dc=DC.ACT_ACT_ISDA),
    ]
    fbs = [fast.FastBond.from_flows(remaining_flows(b, SETTLE)) for b in bonds]
    ys = np.array([0.35, -0.05, 0.0, 1e-8, -0.002], dtype=np.float64)
    B = fast.Batch(fbs)
    prices = B.clean(ys)
    solved = B.solve_yield(prices)
    assert np.allclose(solved, ys, atol=1e-10)


def test_fast_and_reference_reject_nonfinite_and_invalid_inputs():
    fl = remaining_flows(mk(), SETTLE)
    fb = fast.FastBond.from_flows(fl)
    B = fast.Batch([fb])
    for bad in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises((ValueError, TypeError)):
            fast.dirty_from_yield(fb, bad)
        with pytest.raises((ValueError, TypeError)):
            fast.yield_from_clean(fb, bad)
        with pytest.raises((ValueError, TypeError)):
            fast.risk(fb, bad)
        with pytest.raises((ValueError, TypeError)):
            ref.dirty_price(fl, bad)
        with pytest.raises((ValueError, TypeError)):
            ref.yield_from_clean(fl, bad)
        with pytest.raises((ValueError, TypeError)):
            B.dirty([bad])
        with pytest.raises((ValueError, TypeError)):
            B.solve_yield([bad])
    with pytest.raises(ValueError):
        fast.Batch([])
    with pytest.raises(ValueError):
        B.dirty([0.05, 0.06])
    with pytest.raises(ValueError):
        B.solve_yield([100.0, 101.0])
    with pytest.raises(ValueError):
        fast.risk(fb, -2.0)
    with pytest.raises(ValueError):
        fast.risk(fb, -3.0)
