import json
from datetime import date
from decimal import Decimal
import pytest

from bondengine import bench, fast, reference as ref
from bondengine.calendar import BDC, Calendar
from bondengine.daycount import DayCount as DC
from bondengine.instrument import Bond, D, remaining_flows
from bondengine.pipeline import load_bonds, price_file, price_quote


def test_decimal_helper_rejects_nonfinite_and_invalid():
    for bad in (True, False, None, "", "  ", "NaN", "Infinity", "-inf", float("nan"), float("inf"), "abc"):
        with pytest.raises(ValueError):
            D(bad)
    assert D("0.0425") == Decimal("0.0425")
    assert D(0.1) == Decimal("0.1")


def test_bond_validation_rejects_bad_fields():
    kw = dict(isin="B1", coupon=Decimal("0.05"), frequency=2, issue=date(2025, 1, 15), maturity=date(2030, 1, 15))
    with pytest.raises(ValueError):
        Bond(**{**kw, "isin": "  "})
    with pytest.raises(ValueError):
        Bond(**{**kw, "settle_lag": -1})
    with pytest.raises(ValueError):
        Bond(**{**kw, "redemption": Decimal(0)})
    with pytest.raises(TypeError):
        Bond(**{**kw, "frequency": True})
    # Long first stub rejected when first_coupon skips first scheduled date (2026-11-15)
    with pytest.raises(ValueError, match="long first stub"):
        Bond(
            isin="STUB",
            coupon=Decimal("0.05"),
            frequency=4,
            issue=date(2026, 10, 10),
            maturity=date(2030, 8, 15),
            first_coupon=date(2027, 2, 15),
        )


def test_pipeline_rejects_malformed_json_and_invalid_quotes(tmp_path):
    bp = tmp_path / "bonds.json"
    qp = tmp_path / "quotes.json"

    # Malformed JSON syntax
    bp.write_text("{bad json")
    with pytest.raises(ValueError, match="malformed JSON"):
        load_bonds(str(bp))

    # Bare JSON NaN constant must be rejected
    bp.write_text(json.dumps({"bonds": []}))
    qp.write_text('[{"isin": "X", "trade_date": "2026-12-04", "yield": NaN}]')
    with pytest.raises(ValueError, match="NaN/Infinity"):
        price_file(str(bp), str(qp))

    # Valid bond master, invalid quote cases
    valid_bonds = {
        "bonds": [
            {
                "isin": "B1",
                "coupon": "0.05",
                "frequency": 2,
                "issue": "2024-01-15",
                "maturity": "2030-01-15",
                "day_count": "ACT/ACT ICMA",
            }
        ]
    }
    bp.write_text(json.dumps(valid_bonds))

    # Unknown ISIN
    qp.write_text(json.dumps([{"isin": "MISSING", "trade_date": "2026-12-04", "yield": "0.05"}]))
    with pytest.raises(KeyError):
        price_file(str(bp), str(qp))

    # Settle before trade
    qp.write_text(json.dumps([{"isin": "B1", "trade_date": "2026-12-10", "settle_date": "2026-12-07", "yield": "0.05"}]))
    with pytest.raises(ValueError, match="precedes trade_date"):
        price_file(str(bp), str(qp))

    # String NaN / bool yield / float frequency
    b = load_bonds(str(bp))["B1"]
    for bad_q in (
        {"trade_date": "2026-12-04", "yield": "NaN"},
        {"trade_date": "2026-12-04", "clean_price": "Infinity"},
        {"trade_date": "2026-12-04", "yield": True},
        {"trade_date": "2026-12-04", "yield": None},
        {"trade_date": "not-a-date", "yield": "0.05"},
    ):
        with pytest.raises(ValueError):
            price_quote(b, bad_q)
        with pytest.raises(ValueError):
            price_quote(b, bad_q, exact=True)

    # Float frequency or unknown day_count in bonds JSON
    bad_bonds = {"bonds": [{**valid_bonds["bonds"][0], "frequency": 2.5}]}
    bp.write_text(json.dumps(bad_bonds))
    with pytest.raises(ValueError):
        load_bonds(str(bp))

    bad_dc = {"bonds": [{**valid_bonds["bonds"][0], "day_count": "BOGUS"}]}
    bp.write_text(json.dumps(bad_dc))
    with pytest.raises(ValueError, match="unsupported day_count"):
        load_bonds(str(bp))


def test_benchmark_smoke_schema_and_parity():
    res = bench.run(n_build=50, n_batch=200, n_parity=10, seed=7)
    for k in (
        "environment",
        "counts",
        "build_us_per_bond",
        "scalar_price_us",
        "scalar_price_per_sec",
        "scalar_yield_solves_per_sec",
        "unique_instruments",
        "repeated_portfolio_repricing",
        "memory",
        "parity_max_rel_err_price",
        "parity_max_rel_err_risk",
    ):
        assert k in res
    assert res["counts"]["unique_bonds"] == 50
    assert res["counts"]["batch_repeated_ops"] == 200
    assert res["parity_max_rel_err_price"] < 1e-12
    assert res["parity_max_rel_err_risk"] < 1e-11
    assert res["memory"]["batch_1m_arrays_mb"] > 0


# ---------- QuantLib 1.44 cross-verified independent financial cases ----------
@pytest.mark.parametrize(
    "cpn,f,issue,mat,dc,eom,settle,y,ql_acc,ql_clean,ql_mod,ql_mac,ql_conv",
    [
        # UST10Y ACT/ACT ICMA
        ("0.0425", 2, date(2024, 11, 15), date(2034, 11, 15), DC.ACT_ACT_ICMA, False, date(2026, 12, 7),
         0.0418, 0.25828729281767954, 100.46648097359005, 6.6680591961591515, 6.807421633358877, 52.25564568073442),
        # UST10Y on coupon date
        ("0.0425", 2, date(2024, 11, 15), date(2034, 11, 15), DC.ACT_ACT_ICMA, False, date(2026, 11, 15),
         0.0418, 0.0, 100.4718492416, 6.7275885141, 6.8681951140, 53.0822347649),
        # Short first stub ACT/ACT ICMA
        ("0.08", 4, date(2026, 10, 10), date(2030, 8, 15), DC.ACT_ACT_ICMA, False, date(2026, 10, 28),
         0.062, 0.391304347826087, 106.0521724639, 3.2671610007, 3.3178019962, 12.4364621644),
        # Leap-day maturity + EOM ACT/ACT ICMA
        ("0.05", 2, date(2023, 8, 31), date(2028, 2, 29), DC.ACT_ACT_ICMA, True, date(2026, 12, 7),
         0.04, 1.3535911602209945, 101.1818489248, 1.1698789498, 1.1932765288, 1.9697559460),
        # Negative yield 30E/360
        ("0.005", 1, date(2021, 9, 10), date(2031, 9, 10), DC.THIRTY_E_360, False, date(2026, 12, 7),
         -0.004, 0.12083333333333333, 104.33245172120264, 4.729042286009361, 4.7101261168653235, 27.25512332448592),
    ],
)
def test_quantlib_144_cross_verified_cases(
    cpn, f, issue, mat, dc, eom, settle, y, ql_acc, ql_clean, ql_mod, ql_mac, ql_conv
):
    b = Bond("QL", Decimal(cpn), f, issue, mat, dc, BDC.NONE, eom, Decimal(100), Calendar(), 0)
    fl = remaining_flows(b, settle)
    fb = fast.FastBond.from_flows(fl)
    assert float(fl.accrued) == pytest.approx(ql_acc, abs=1e-10)
    assert fast.clean_from_yield(fb, y) == pytest.approx(ql_clean, abs=1e-9)
    assert fast.dirty_from_yield(fb, y) == pytest.approx(ql_clean + ql_acc, abs=1e-9)
    assert fast.yield_from_clean(fb, ql_clean) == pytest.approx(y, abs=1e-10)
    rk = fast.risk(fb, y)
    assert rk["mod_duration"] == pytest.approx(ql_mod, abs=1e-9)
    assert rk["macaulay"] == pytest.approx(ql_mac, abs=1e-9)
    assert rk["convexity"] == pytest.approx(ql_conv, abs=1e-9)
    assert rk["dv01"] == pytest.approx(ql_mod * (ql_clean + ql_acc) / 10000.0, abs=1e-10)


# ---------- Adversarial numerical and malformed-data tests ----------
def test_adversarial_extreme_yields_and_50y_monthly_bond():
    b50m = Bond(
        "M50", Decimal("0.035"), 12, date(2025, 1, 31), date(2075, 1, 31),
        DC.THIRTY_360_US, BDC.MOD_FOLLOWING, True
    )
    fl = remaining_flows(b50m, date(2026, 12, 7))
    fb = fast.FastBond.from_flows(fl)
    assert fb.m > 570
    for y in (-0.5, -0.05, -1e-11, 0.0, 1e-11, 1e-6, 1.0, 5.0, 15.0):
        p = fast.clean_from_yield(fb, y)
        p_ref = float(ref.clean_price(fl, Decimal(repr(y))))
        assert p == pytest.approx(p_ref, rel=1e-11, abs=1e-11)
        if p + fb.accrued > 1e-12:
            assert fast.yield_from_clean(fb, p) == pytest.approx(y, abs=1e-9)

    # Extreme negative yield approaching -f on semiannual bond
    b2 = Bond("B2", Decimal("0.05"), 2, date(2025, 1, 15), date(2028, 1, 15))
    fb2 = fast.FastBond.from_flows(remaining_flows(b2, date(2026, 12, 7)))
    for y in (-1.5, -0.95, 20.0):
        p = fast.clean_from_yield(fb2, y)
        assert fast.yield_from_clean(fb2, p) == pytest.approx(y, abs=1e-9)


def test_adversarial_malformed_dates_frequencies_and_market_data(tmp_path):
    for bad_freq in (0, -2, 5, 7, 24, True):
        with pytest.raises((ValueError, TypeError)):
            Bond("BADF", Decimal("0.05"), bad_freq, date(2025, 1, 1), date(2030, 1, 1))

    bp, qp = tmp_path / "b.json", tmp_path / "q.json"
    # Invalid calendar dates (non-leap Feb 29, month 13)
    for bad_date in ("2026-02-29", "2026-13-01", "2026/01/15", 20260115):
        bp.write_text(json.dumps({
            "bonds": [{"isin": "X", "coupon": "0.05", "frequency": 2, "issue": bad_date, "maturity": "2030-01-15"}]
        }))
        with pytest.raises(ValueError):
            load_bonds(str(bp))

    # Malformed root structures & non-bool eom / bad bdc
    bp.write_text(json.dumps({"bonds": [{"isin": "X", "coupon": "0.05", "frequency": 2,
                                         "issue": "2025-01-15", "maturity": "2030-01-15", "eom": "yes"}]}))
    with pytest.raises(ValueError):
        load_bonds(str(bp))

    bp.write_text(json.dumps({"bonds": [{"isin": "X", "coupon": "0.05", "frequency": 2,
                                         "issue": "2025-01-15", "maturity": "2030-01-15", "bdc": "BadBDC"}]}))
    with pytest.raises(ValueError, match="unsupported bdc"):
        load_bonds(str(bp))

    bp.write_text(json.dumps({"bonds": [{"isin": "X", "coupon": "0.05", "frequency": 2,
                                         "issue": "2025-01-15", "maturity": "2030-01-15"}]}))
    qp.write_text(json.dumps({"not": "a list"}))
    with pytest.raises(ValueError, match="list of quote objects"):
        price_file(str(bp), str(qp))

