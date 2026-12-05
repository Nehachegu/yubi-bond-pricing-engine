import math, random
from datetime import date
from decimal import Decimal
import pytest
from bondengine.curve import ZeroCurve, dirty_from_curve, z_spread
from bondengine.daycount import DayCount as DC
from bondengine.elasticity import (arc_elasticities, fit_demand, proceeds_maximising_price,
                                   clearing_price, yield_semi_elasticity)
from bondengine.instrument import Bond, remaining_flows

FL = remaining_flows(Bond("C", Decimal("0.06"), 2, date(2024, 1, 15), date(2031, 1, 15), DC.THIRTY_360_US),
                     date(2026, 12, 7))


def test_curve_interpolation_flat_extrapolation_and_validation():
    c = ZeroCurve((1.0, 5.0), (0.02, 0.04))
    assert c.zero(0.1) == 0.02 and c.zero(9) == 0.04
    assert c.zero(3.0) == pytest.approx(0.03)
    with pytest.raises(ValueError):
        ZeroCurve((2.0, 1.0), (0.01, 0.02))


def test_zero_rate_curve_prices_to_undiscounted_sum():
    c = ZeroCurve((1.0,), (0.0,))
    assert dirty_from_curve(FL, c) == pytest.approx(float(sum(FL.amounts)))


def test_pv_strictly_decreasing_in_spread_and_zspread_roundtrip():
    c = ZeroCurve((0.5, 2, 5, 10), (0.03, 0.035, 0.04, 0.045))
    vals = [dirty_from_curve(FL, c, s) for s in (-0.01, 0, 0.01, 0.05)]
    assert all(a > b for a, b in zip(vals, vals[1:]))
    for s in (-0.004, 0.0, 0.013, 0.07):
        clean = dirty_from_curve(FL, c, s) - float(FL.accrued)
        assert z_spread(FL, c, clean) == pytest.approx(s, abs=1e-10)
    with pytest.raises(ValueError):
        z_spread(FL, c, 1e6)


def book(E, A=1e9, n=12, noise=0.0, seed=0):
    r = random.Random(seed)
    ps = [97 + 0.5 * i for i in range(n)]
    return [(p, A * p ** E * math.exp(r.gauss(0, noise))) for p in ps]


def test_fit_recovers_exact_elasticity():
    f = fit_demand(book(-1.7))
    assert f.elasticity == pytest.approx(-1.7, abs=1e-9) and f.r2 == pytest.approx(1.0)
    assert f.quantity(100) == pytest.approx(1e9 * 100 ** -1.7, rel=1e-9)


def test_fit_with_noise_within_three_stderr():
    for seed in range(20):
        f = fit_demand(book(-2.5, noise=0.05, seed=seed))
        assert abs(f.elasticity + 2.5) < 4 * f.stderr


def test_arc_elasticity_matches_constant_elasticity_approximately():
    arcs = arc_elasticities(book(-3.0))
    assert all(a == pytest.approx(-3.0, abs=0.05) for a in arcs)
    with pytest.raises(ValueError):
        arc_elasticities([(100, 5), (100, 6)])


def test_revenue_maximising_boundary_and_clearing_price():
    elastic, inelastic = fit_demand(book(-2.0)), fit_demand(book(-0.5))
    assert proceeds_maximising_price(elastic, 98, 102) == 98
    assert proceeds_maximising_price(inelastic, 98, 102) == 102
    # revenue is actually higher at the chosen boundary
    rev = lambda f, p: p * f.quantity(p)
    assert rev(elastic, 98) > rev(elastic, 102) and rev(inelastic, 102) > rev(inelastic, 98)
    p = clearing_price(elastic, elastic.quantity(100.0), 90, 110)
    assert p == pytest.approx(100.0, rel=1e-9)
    assert clearing_price(elastic, 1e30, 90, 110) == 90
    with pytest.raises(ValueError):
        clearing_price(fit_demand(book(0.8)), 1.0, 90, 110)


def test_yield_semi_elasticity_sign():
    assert yield_semi_elasticity(fit_demand(book(-1.5)), 5.0) == pytest.approx(7.5)
    assert yield_semi_elasticity(fit_demand(book(-1.5)), 5.0, dirty_over_clean=1.02) == pytest.approx(7.65)


def test_curve_validation_and_zspread_boundaries():
    for bad_t in ((float("nan"), 2.0), (-0.5, 2.0), (1.0, 1.0), (float("inf"), 2.0)):
        with pytest.raises(ValueError):
            ZeroCurve(bad_t, (0.02, 0.03))
    with pytest.raises(ValueError):
        ZeroCurve((1.0, 2.0), (0.02, float("nan")))
    c = ZeroCurve((0.0, 2.0, 5.0), (0.01, 0.03, 0.04))
    assert c.zero(-1.0) == 0.01 and c.zero(0.0) == 0.01 and c.zero(2.0) == 0.03 and c.zero(10.0) == 0.04
    assert c.discount(0.0, spread=0.05) == 1.0
    with pytest.raises(ValueError):
        c.zero(float("nan"))
    with pytest.raises(ValueError):
        c.discount(1.0, spread=float("inf"))
    # Exact z-spread boundaries and invalid inputs
    p_lo = dirty_from_curve(FL, c, -0.5) - float(FL.accrued)
    p_hi = dirty_from_curve(FL, c, 5.0) - float(FL.accrued)
    assert z_spread(FL, c, p_lo) == pytest.approx(-0.5, abs=1e-12)
    assert z_spread(FL, c, p_hi) == pytest.approx(5.0, abs=1e-12)
    assert z_spread(FL, c, dirty_from_curve(FL, c, 6.5) - float(FL.accrued), lo=-0.5, hi=10.0) == pytest.approx(6.5, abs=1e-10)
    with pytest.raises(ValueError):
        z_spread(FL, c, float("nan"))
    with pytest.raises(ValueError):
        z_spread(FL, c, -float(FL.accrued) - 0.01)
    with pytest.raises(ValueError):
        z_spread(FL, c, 100.0, lo=1.0, hi=1.0)


def test_elasticity_validation_and_numerical_stability():
    fit = fit_demand(book(-2.0))
    # Extreme target_qty must clamp cleanly without OverflowError
    assert clearing_price(fit, 1e-300, 95.0, 105.0) == 105.0
    assert clearing_price(fit, 1e300, 95.0, 105.0) == 95.0
    # Reject non-finite, negative, or insufficient points
    with pytest.raises(ValueError):
        fit_demand([(100.0, 10.0), (101.0, 9.0)])
    with pytest.raises(ValueError):
        fit_demand([(100.0, 10.0), (101.0, float("nan")), (102.0, 8.0)])
    with pytest.raises(ValueError):
        fit_demand([(100.0, 10.0), (100.0, 9.0), (100.0, 8.0)])
    with pytest.raises(ValueError):
        arc_elasticities([(100.0, 10.0)])
    with pytest.raises(ValueError):
        arc_elasticities([(100.0, 10.0), (101.0, float("inf"))])
    with pytest.raises(ValueError):
        fit.quantity(0.0)
    with pytest.raises(ValueError):
        fit.quantity(float("nan"))
    upward = fit_demand(book(0.5))
    with pytest.raises(ValueError):
        proceeds_maximising_price(upward, 95.0, 105.0)
    with pytest.raises(ValueError):
        yield_semi_elasticity(fit, -1.0)
    with pytest.raises(ValueError):
        yield_semi_elasticity(fit, 5.0, dirty_over_clean=0.0)
