"""Business-day calendar and date adjustment conventions."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import calendar as _cal
from enum import Enum


class BDC(str, Enum):
    NONE = "None"
    FOLLOWING = "Following"
    MOD_FOLLOWING = "ModifiedFollowing"
    PRECEDING = "Preceding"


def _require_date(d: date, name: str) -> None:
    if not isinstance(d, date) or isinstance(d, datetime):
        raise TypeError(f"{name} must be a datetime.date, got {type(d).__name__}")


@dataclass(frozen=True)
class Calendar:
    """Weekends + an explicit holiday set (injectable, no hidden global data)."""
    holidays: frozenset = field(default_factory=frozenset)

    def __post_init__(self):
        if not isinstance(self.holidays, frozenset):
            object.__setattr__(self, "holidays", frozenset(self.holidays))
        for h in self.holidays:
            _require_date(h, "holiday")

    def is_business_day(self, d: date) -> bool:
        _require_date(d, "date")
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, bdc: BDC) -> date:
        _require_date(d, "date")
        if not isinstance(bdc, BDC):
            raise TypeError(f"invalid business-day convention: {bdc!r}")
        if bdc is BDC.NONE or self.is_business_day(d):
            return d
        if bdc is BDC.PRECEDING:
            return self._roll(d, -1)
        out = self._roll(d, +1)
        if bdc is BDC.MOD_FOLLOWING and out.month != d.month:
            out = self._roll(d, -1)
        return out

    def _roll(self, d: date, step: int) -> date:
        while not self.is_business_day(d):
            d += timedelta(days=step)
        return d

    def add_business_days(self, d: date, n: int) -> date:
        _require_date(d, "date")
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(f"business-day offset must be int, got {type(n).__name__}")
        step = 1 if n >= 0 else -1
        left = abs(n)
        while left:
            d += timedelta(days=step)
            if self.is_business_day(d):
                left -= 1
        return d


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Add months; clamp day to month length. eom=True snaps to month end."""
    _require_date(d, "date")
    if isinstance(months, bool) or not isinstance(months, int):
        raise TypeError(f"months must be int, got {type(months).__name__}")
    m0 = d.year * 12 + (d.month - 1) + months
    y, m = divmod(m0, 12)
    m += 1
    last = _cal.monthrange(y, m)[1]
    if eom and d.day == _cal.monthrange(d.year, d.month)[1]:
        return date(y, m, last)
    return date(y, m, min(d.day, last))
