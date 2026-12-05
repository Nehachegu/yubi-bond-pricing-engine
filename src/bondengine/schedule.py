"""Coupon schedule generation (backward from maturity, short first stub)."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime
from typing import List, Optional

from .calendar import Calendar, BDC, add_months
from .daycount import DayCount, days


@dataclass(frozen=True)
class Period:
    start: date            # unadjusted accrual start
    end: date              # unadjusted accrual end (coupon date)
    notional_start: date   # start of the full regular period this belongs to
    pay_date: date         # business-day adjusted payment date
    fraction: float        # 1.0 for regular, <1 for short stub (coupon scaling)


def _require_date(d: date, name: str) -> None:
    if not isinstance(d, date) or isinstance(d, datetime):
        raise TypeError(f"{name} must be a datetime.date, got {type(d).__name__}")


def generate_schedule(issue: date, first_coupon: Optional[date], maturity: date,
                      frequency: int, dc: DayCount, cal: Calendar,
                      bdc: BDC, eom: bool = False) -> List[Period]:
    _require_date(issue, "issue")
    _require_date(maturity, "maturity")
    if first_coupon is not None:
        _require_date(first_coupon, "first_coupon")
    if isinstance(frequency, bool) or not isinstance(frequency, int) or frequency <= 0 or 12 % frequency:
        raise ValueError("frequency must be a positive integer dividing 12")
    if not isinstance(dc, DayCount):
        raise TypeError(f"invalid day_count: {dc!r}")
    if not isinstance(cal, Calendar):
        raise TypeError(f"invalid calendar: {cal!r}")
    if not isinstance(bdc, BDC):
        raise TypeError(f"invalid bdc: {bdc!r}")
    if maturity <= issue:
        raise ValueError("maturity must be after issue")
    if first_coupon is not None and (first_coupon <= issue or first_coupon > maturity):
        raise ValueError("first_coupon must satisfy issue < first_coupon <= maturity")
    step = 12 // frequency
    dates = [maturity]
    k = 1
    while True:
        d = add_months(maturity, -step * k, eom)
        if d <= issue:
            notional_first = d
            break
        dates.append(d)
        k += 1
    dates.reverse()
    if first_coupon is not None and first_coupon != dates[0]:
        if first_coupon in dates[1:]:
            raise ValueError(
                f"long first stub (first_coupon={first_coupon} skips {dates[0]}) is not supported"
            )
        raise ValueError(
            f"first_coupon {first_coupon} inconsistent with backward schedule (expected {dates[0]})"
        )
    periods: List[Period] = []
    prev = issue
    for i, end in enumerate(dates):
        if i == 0:
            nstart = notional_first
            if prev == nstart:
                frac = 1.0
            else:
                denom = days(dc, nstart, end)
                if denom <= 0:
                    raise ValueError("non-positive notional period length")
                frac = days(dc, prev, end) / denom
        else:
            nstart, frac = prev, 1.0
        periods.append(Period(prev, end, nstart, cal.adjust(end, bdc), frac))
        prev = end
    return periods
