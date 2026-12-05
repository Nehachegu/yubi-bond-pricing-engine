"""Day-count conventions.

`days(conv, d1, d2)` returns the day-count numerator between dates.
`year_fraction(conv, d1, d2, ...)` returns the float year fraction.
`year_fraction_decimal(conv, d1, d2, ...)` returns a high-precision Decimal year fraction.

Supported conventions:
- 30/360US: SIA / ISDA 2006 Section 4.16(f) US Bond Basis
- 30E/360: Eurobond basis (ISDA 2006 Section 4.16(g) / ICMA Rule 251.1(ii))
- ACT/360: Actual/360 (Money Market / ISDA 2006 Section 4.16(e))
- ACT/365F: Actual/365 Fixed (ISDA 2006 Section 4.16(d))
- ACT/ACT ISDA: Actual/Actual ISDA (ISDA 2006 Section 4.16(b), calendar-year split)
- ACT/ACT ICMA: Actual/Actual ICMA (ICMA Rule 251, reference coupon period required)
"""
from __future__ import annotations
import calendar
from datetime import date, datetime
from decimal import Decimal, localcontext
from enum import Enum
from typing import Optional


class DayCount(str, Enum):
    THIRTY_360_US = "30/360US"      # Bond Basis (NASD), US corporates/agencies
    THIRTY_E_360 = "30E/360"        # Eurobond basis
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"   # period based; requires reference coupon period


def _require_date(d: date, name: str) -> None:
    if not isinstance(d, date) or isinstance(d, datetime):
        raise TypeError(f"{name} must be a datetime.date, got {type(d).__name__}")


def _last_dom(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def _is_feb_end(d: date) -> bool:
    return d.month == 2 and _last_dom(d)


def days_30_360_us(d1: date, d2: date) -> int:
    """30/360 US (Bond Basis) day count for d1 <= d2."""
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if _is_feb_end(d1) and _is_feb_end(d2):
        dd2 = 30
    if _is_feb_end(d1):
        dd1 = 30
    if dd2 == 31 and dd1 >= 30:
        dd2 = 30
    if dd1 == 31:
        dd1 = 30
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def days_30e_360(d1: date, d2: date) -> int:
    """30E/360 (Eurobond basis) day count for d1 <= d2."""
    dd1, dd2 = min(d1.day, 30), min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def days(conv: DayCount, d1: date, d2: date) -> int:
    """Day-count numerator between d1 and d2 (antisymmetric when d2 < d1)."""
    _require_date(d1, "d1")
    _require_date(d2, "d2")
    if not isinstance(conv, DayCount):
        raise TypeError(f"invalid day_count: {conv!r}")
    if d1 == d2:
        return 0
    if d2 < d1:
        return -days(conv, d2, d1)
    if conv is DayCount.THIRTY_360_US:
        return days_30_360_us(d1, d2)
    if conv is DayCount.THIRTY_E_360:
        return days_30e_360(d1, d2)
    return (d2 - d1).days


def _ydays(y: int) -> int:
    return 366 if calendar.isleap(y) else 365


def _add_months_ref(d: date, months: int, eom: bool) -> date:
    m0 = d.year * 12 + (d.month - 1) + months
    y, m = divmod(m0, 12)
    m += 1
    last = calendar.monthrange(y, m)[1]
    if eom and d.day == calendar.monthrange(d.year, d.month)[1]:
        return date(y, m, last)
    return date(y, m, min(d.day, last))


def _icma_year_fraction_decimal(
    d1: date,
    d2: date,
    ref_start: Optional[date],
    ref_end: Optional[date],
    freq: Optional[int],
    eom: bool = False,
) -> Decimal:
    if ref_start is None or ref_end is None or freq is None:
        raise ValueError("ACT/ACT ICMA year_fraction requires ref_start, ref_end, and freq")
    _require_date(ref_start, "ref_start")
    _require_date(ref_end, "ref_end")
    if isinstance(freq, bool) or not isinstance(freq, int) or freq <= 0 or 12 % freq:
        raise ValueError(f"ACT/ACT ICMA requires valid frequency dividing 12, got {freq!r}")
    if ref_end <= ref_start:
        raise ValueError("ACT/ACT ICMA requires ref_end > ref_start")
    if d1 >= ref_start and d2 <= ref_end:
        return Decimal((d2 - d1).days) / (Decimal(freq) * Decimal((ref_end - ref_start).days))
    # Multi-period ICMA Rule 251: step reference periods of 12//freq months from ref_start/ref_end.
    step = 12 // freq
    anchor_eom = eom or (_last_dom(ref_start) and _last_dom(ref_end))
    # Find k_start such that period k_start starts <= d1 and ends > d1
    k = 0
    cur_start, cur_end = ref_start, ref_end
    while cur_start > d1:
        k -= 1
        cur_end = cur_start
        cur_start = _add_months_ref(ref_start, step * k, anchor_eom)
    while cur_end <= d1:
        k += 1
        cur_start = _add_months_ref(ref_start, step * k, anchor_eom)
        cur_end = _add_months_ref(ref_start, step * (k + 1), anchor_eom)
    total = Decimal(0)
    while cur_start < d2:
        seg_start = max(d1, cur_start)
        seg_end = min(d2, cur_end)
        if seg_end > seg_start:
            total += Decimal((seg_end - seg_start).days) / (
                Decimal(freq) * Decimal((cur_end - cur_start).days)
            )
        k += 1
        cur_start = cur_end
        cur_end = _add_months_ref(ref_start, step * (k + 1), anchor_eom)
    return total


def year_fraction_decimal(
    conv: DayCount,
    d1: date,
    d2: date,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    freq: Optional[int] = None,
    eom: bool = False,
    prec: int = 50,
) -> Decimal:
    """High-precision Decimal year fraction between d1 and d2."""
    _require_date(d1, "d1")
    _require_date(d2, "d2")
    if not isinstance(conv, DayCount):
        raise TypeError(f"invalid day_count: {conv!r}")
    if d1 == d2:
        return Decimal(0)
    if d2 < d1:
        return -year_fraction_decimal(conv, d2, d1, ref_start, ref_end, freq, eom, prec)
    with localcontext() as ctx:
        ctx.prec = prec
        if conv in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360):
            return Decimal(days(conv, d1, d2)) / Decimal(360)
        if conv is DayCount.ACT_360:
            return Decimal((d2 - d1).days) / Decimal(360)
        if conv is DayCount.ACT_365F:
            return Decimal((d2 - d1).days) / Decimal(365)
        if conv is DayCount.ACT_ACT_ISDA:
            if d1.year == d2.year:
                return Decimal((d2 - d1).days) / Decimal(_ydays(d1.year))
            end1 = date(d1.year + 1, 1, 1)
            frac = Decimal((end1 - d1).days) / Decimal(_ydays(d1.year))
            frac += Decimal(d2.year - d1.year - 1)
            frac += Decimal((d2 - date(d2.year, 1, 1)).days) / Decimal(_ydays(d2.year))
            return frac
        if conv is DayCount.ACT_ACT_ICMA:
            return _icma_year_fraction_decimal(d1, d2, ref_start, ref_end, freq, eom)
    raise ValueError(f"unsupported day_count: {conv!r}")


def year_fraction(
    conv: DayCount,
    d1: date,
    d2: date,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    freq: Optional[int] = None,
    eom: bool = False,
) -> float:
    """Year fraction between d1 and d2 as float64."""
    return float(year_fraction_decimal(conv, d1, d2, ref_start, ref_end, freq, eom))
