import random
from datetime import date, datetime, timedelta
from decimal import Decimal
import pytest
from bondengine.daycount import DayCount as DC, days, year_fraction, year_fraction_decimal
from bondengine.calendar import Calendar, BDC, add_months
from bondengine.schedule import generate_schedule


def test_30_360_us_rules():
    assert days(DC.THIRTY_360_US, date(2007, 1, 31), date(2007, 2, 28)) == 28   # d1 31->30: 30 + (28-30)
    assert days(DC.THIRTY_360_US, date(2007, 1, 31), date(2007, 3, 31)) == 60      # 31->30 both
    assert days(DC.THIRTY_360_US, date(2007, 2, 28), date(2007, 3, 31)) == 30      # d1 Feb-end -> 30, d2 31 -> 30
    assert days(DC.THIRTY_360_US, date(2008, 2, 29), date(2008, 8, 31)) == 180
    assert days(DC.THIRTY_360_US, date(2007, 2, 28), date(2008, 2, 29)) == 360     # both Feb ends
    assert days(DC.THIRTY_360_US, date(2007, 5, 30), date(2007, 7, 31)) == 60


def test_30e_360_differs_from_us():
    # d1=30, d2=31: US -> d2=30 ; E -> d2=30. d1=28Feb: neither snaps in 30E
    assert days(DC.THIRTY_E_360, date(2007, 2, 28), date(2007, 3, 31)) == 32
    assert days(DC.THIRTY_360_US, date(2007, 2, 28), date(2007, 3, 31)) == 30


def test_act_conventions():
    a, b = date(2024, 1, 1), date(2025, 1, 1)
    assert year_fraction(DC.ACT_360, a, b) == pytest.approx(366 / 360)
    assert year_fraction(DC.ACT_365F, a, b) == pytest.approx(366 / 365)
    assert year_fraction(DC.ACT_ACT_ISDA, a, b) == pytest.approx(1.0)


def test_isda_actact_split_year():
    # ISDA 2006 definitions example: 2003-11-01 -> 2004-05-01
    v = year_fraction(DC.ACT_ACT_ISDA, date(2003, 11, 1), date(2004, 5, 1))
    assert v == pytest.approx(61 / 365 + 121 / 366)


def test_year_fraction_antisymmetric_and_additive_30360():
    r = random.Random(1)
    for _ in range(500):
        a = date(2000, 1, 1) + timedelta(days=r.randint(0, 9000))
        b = a + timedelta(days=r.randint(1, 4000))
        for dc in (DC.ACT_360, DC.ACT_365F, DC.ACT_ACT_ISDA):
            assert year_fraction(dc, a, b) == pytest.approx(-year_fraction(dc, b, a))
        c = b + timedelta(days=r.randint(1, 500))
        assert year_fraction(DC.ACT_ACT_ISDA, a, c) == pytest.approx(
            year_fraction(DC.ACT_ACT_ISDA, a, b) + year_fraction(DC.ACT_ACT_ISDA, b, c))


def test_add_months_clamp_and_eom():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)
    assert add_months(date(2024, 2, 29), 12, eom=True) == date(2025, 2, 28)
    assert add_months(date(2024, 2, 29), 1, eom=True) == date(2024, 3, 31)
    assert add_months(date(2024, 2, 29), 1, eom=False) == date(2024, 3, 29)


def test_business_day_conventions():
    cal = Calendar(frozenset({date(2027, 5, 31)}))     # Mon holiday, month end
    sat = date(2026, 12, 5)
    assert cal.adjust(sat, BDC.FOLLOWING) == date(2026, 12, 7)
    assert cal.adjust(sat, BDC.PRECEDING) == date(2026, 12, 4)
    assert cal.adjust(sat, BDC.NONE) == sat
    # modified following must not cross month end
    d = date(2027, 5, 31)
    assert cal.adjust(d, BDC.FOLLOWING) == date(2027, 6, 1)
    assert cal.adjust(d, BDC.MOD_FOLLOWING) == date(2027, 5, 28)


def test_add_business_days_skips_weekend_and_holiday():
    cal = Calendar(frozenset({date(2026, 12, 25)}))
    assert cal.add_business_days(date(2026, 12, 24), 1) == date(2026, 12, 28)
    assert cal.add_business_days(date(2026, 12, 28), -1) == date(2026, 12, 24)


@pytest.mark.parametrize("f", [1, 2, 4, 12])
def test_schedule_properties_random(f):
    r = random.Random(f)
    cal = Calendar()
    for _ in range(300):
        issue = date(2015, 1, 1) + timedelta(days=r.randint(0, 3000))
        mat = issue + timedelta(days=r.randint(30, 365 * 25))
        per = generate_schedule(issue, None, mat, f, DC.THIRTY_360_US, cal, BDC.FOLLOWING, r.random() < .3)
        assert per[0].start == issue and per[-1].end == mat
        assert all(a.end == b.start for a, b in zip(per, per[1:]))       # contiguous
        assert all(p.end > p.start for p in per)                         # strictly increasing
        assert all(0 < p.fraction <= 1 for p in per)                     # short stubs only
        assert all(p.fraction == 1.0 for p in per[1:])
        assert all(cal.is_business_day(p.pay_date) for p in per)


def test_schedule_rejects_bad_inputs():
    with pytest.raises(ValueError):
        generate_schedule(date(2026, 1, 1), None, date(2025, 1, 1), 2, DC.ACT_360, Calendar(), BDC.NONE)
    with pytest.raises(ValueError):
        generate_schedule(date(2025, 1, 1), None, date(2026, 1, 1), 5, DC.ACT_360, Calendar(), BDC.NONE)
    with pytest.raises(TypeError):
        generate_schedule(datetime(2025, 1, 1), None, date(2026, 1, 1), 2, DC.ACT_360, Calendar(), BDC.NONE)


def test_icma_year_fraction_reference_periods_and_validation():
    with pytest.raises(ValueError):
        year_fraction(DC.ACT_ACT_ICMA, date(2024, 1, 15), date(2024, 4, 15))
    # Regular semiannual period: exact 0.5
    assert year_fraction_decimal(
        DC.ACT_ACT_ICMA, date(2024, 1, 15), date(2024, 7, 15),
        ref_start=date(2024, 1, 15), ref_end=date(2024, 7, 15), freq=2
    ) == Decimal("0.5")
    # Partial period inside reference period: 91 / (2 * 182) = 0.25
    assert year_fraction(
        DC.ACT_ACT_ICMA, date(2024, 1, 15), date(2024, 4, 15),
        ref_start=date(2024, 1, 15), ref_end=date(2024, 7, 15), freq=2
    ) == pytest.approx(91 / (2 * 182), rel=1e-15)
    # Short stub period (quarterly): 36 / (4 * 92)
    assert year_fraction(
        DC.ACT_ACT_ICMA, date(2026, 10, 10), date(2026, 11, 15),
        ref_start=date(2026, 8, 15), ref_end=date(2026, 11, 15), freq=4
    ) == pytest.approx(36 / (4 * 92), rel=1e-15)
    # Multi-period ICMA Rule 251 across two semiannual reference periods
    # [2024-03-01, 2024-07-15] (136d in 182d period) + [2024-07-15, 2024-11-01] (109d in 184d period)
    expect = 136 / (2 * 182) + 109 / (2 * 184)
    assert year_fraction(
        DC.ACT_ACT_ICMA, date(2024, 3, 1), date(2024, 11, 1),
        ref_start=date(2024, 1, 15), ref_end=date(2024, 7, 15), freq=2
    ) == pytest.approx(expect, rel=1e-15)


def test_isda_actact_leap_century_and_multiyear_boundaries():
    # Year boundary into leap year 2024
    assert year_fraction(DC.ACT_ACT_ISDA, date(2023, 12, 31), date(2024, 1, 2)) == pytest.approx(
        1 / 365 + 1 / 366, rel=1e-15
    )
    # Full 2-year span covering non-leap 2023, leap 2024, non-leap 2025
    assert year_fraction(DC.ACT_ACT_ISDA, date(2023, 7, 1), date(2025, 7, 1)) == pytest.approx(
        184 / 365 + 1.0 + 181 / 365, rel=1e-15
    )
    # Century leap year (2000) vs century non-leap year (2100)
    assert year_fraction(DC.ACT_ACT_ISDA, date(1999, 12, 31), date(2000, 1, 2)) == pytest.approx(
        1 / 365 + 1 / 366, rel=1e-15
    )
    assert year_fraction(DC.ACT_ACT_ISDA, date(2099, 12, 31), date(2100, 1, 2)) == pytest.approx(
        2 / 365, rel=1e-15
    )


def test_30_360_days_antisymmetry_and_leap_feb28_vs_feb29():
    # In leap year 2008, Feb 28 is NOT the last day of Feb
    assert days(DC.THIRTY_360_US, date(2008, 2, 28), date(2008, 2, 29)) == 1
    assert days(DC.THIRTY_360_US, date(2007, 1, 31), date(2007, 2, 28)) == -days(
        DC.THIRTY_360_US, date(2007, 2, 28), date(2007, 1, 31)
    )
    assert days(DC.THIRTY_E_360, date(2007, 1, 31), date(2007, 3, 30)) == -days(
        DC.THIRTY_E_360, date(2007, 3, 30), date(2007, 1, 31)
    )


def test_schedule_accepts_short_stub_first_coupon_and_rejects_long_stub():
    cal = Calendar()
    # Issue 2026-10-10, maturity 2030-08-15, quarterly -> first regular date is 2026-11-15
    per = generate_schedule(
        date(2026, 10, 10), date(2026, 11, 15), date(2030, 8, 15),
        4, DC.ACT_ACT_ICMA, cal, BDC.NONE
    )
    assert per[0].start == date(2026, 10, 10) and per[0].end == date(2026, 11, 15)
    assert per[0].notional_start == date(2026, 8, 15)
    assert per[0].fraction == pytest.approx(36 / 92)
    # Skipping 2026-11-15 to 2027-02-15 is a long first stub -> must reject
    with pytest.raises(ValueError, match="long first stub"):
        generate_schedule(
            date(2026, 10, 10), date(2027, 2, 15), date(2030, 8, 15),
            4, DC.ACT_ACT_ICMA, cal, BDC.NONE
        )
