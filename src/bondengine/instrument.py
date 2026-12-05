"""Term sheet model + validation + exact (Decimal) cash-flow structure."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, localcontext
from functools import lru_cache
from typing import List, Optional, Tuple

from .calendar import Calendar, BDC
from .daycount import DayCount, days, year_fraction_decimal
from .schedule import generate_schedule, Period

VALID_FREQ = (1, 2, 3, 4, 6, 12)
DECIMAL_PREC = 50


def D(x) -> Decimal:
    """Exact finite Decimal from Decimal/str/int/float (rejects bool, None, NaN, Inf)."""
    if isinstance(x, bool) or x is None:
        raise ValueError(f"expected finite number, got {x!r}")
    if isinstance(x, Decimal):
        d = x
    elif isinstance(x, float):
        d = Decimal(repr(x))
    elif isinstance(x, (int, str)):
        if isinstance(x, str) and not x.strip():
            raise ValueError("empty numeric string")
        try:
            d = Decimal(x) if isinstance(x, int) else Decimal(x.strip())
        except InvalidOperation as exc:
            raise ValueError(f"invalid numeric value {x!r}") from exc
    else:
        raise TypeError(f"unsupported numeric type {type(x).__name__}")
    if not d.is_finite():
        raise ValueError(f"non-finite numeric value {x!r}")
    return d


def _require_date(d: date, name: str) -> None:
    if not isinstance(d, date) or isinstance(d, datetime):
        raise TypeError(f"{name} must be a datetime.date, got {type(d).__name__}")


@dataclass(frozen=True)
class Bond:
    isin: str
    coupon: Decimal                 # annual rate, e.g. Decimal("0.0675")
    frequency: int
    issue: date
    maturity: date
    day_count: DayCount = DayCount.THIRTY_360_US
    bdc: BDC = BDC.FOLLOWING
    eom: bool = False
    redemption: Decimal = Decimal(100)
    calendar: Calendar = field(default_factory=Calendar)
    settle_lag: int = 1             # business days (T+n)
    first_coupon: Optional[date] = None

    def __post_init__(self):
        if not isinstance(self.isin, str) or not self.isin.strip():
            raise ValueError("isin must be a non-empty string")
        if isinstance(self.frequency, bool) or not isinstance(self.frequency, int):
            raise TypeError(f"{self.isin}: frequency must be int")
        if self.frequency not in VALID_FREQ:
            raise ValueError(f"{self.isin}: frequency {self.frequency} unsupported")
        if not isinstance(self.coupon, Decimal) or not self.coupon.is_finite():
            raise ValueError(f"{self.isin}: coupon must be a finite Decimal")
        if not (Decimal(0) <= self.coupon < Decimal(1)):
            raise ValueError(f"{self.isin}: coupon must be in [0,1)")
        if not isinstance(self.redemption, Decimal) or not self.redemption.is_finite():
            raise ValueError(f"{self.isin}: redemption must be a finite Decimal")
        if self.redemption <= 0:
            raise ValueError(f"{self.isin}: redemption must be > 0")
        _require_date(self.issue, f"{self.isin}.issue")
        _require_date(self.maturity, f"{self.isin}.maturity")
        if self.maturity <= self.issue:
            raise ValueError(f"{self.isin}: maturity must follow issue")
        if self.first_coupon is not None:
            _require_date(self.first_coupon, f"{self.isin}.first_coupon")
            if self.first_coupon <= self.issue or self.first_coupon > self.maturity:
                raise ValueError(
                    f"{self.isin}: first_coupon must satisfy issue < first_coupon <= maturity"
                )
        if not isinstance(self.day_count, DayCount):
            raise TypeError(f"{self.isin}: invalid day_count {self.day_count!r}")
        if not isinstance(self.bdc, BDC):
            raise TypeError(f"{self.isin}: invalid bdc {self.bdc!r}")
        if not isinstance(self.eom, bool):
            raise TypeError(f"{self.isin}: eom must be bool")
        if not isinstance(self.calendar, Calendar):
            raise TypeError(f"{self.isin}: invalid calendar")
        if isinstance(self.settle_lag, bool) or not isinstance(self.settle_lag, int) or self.settle_lag < 0:
            raise ValueError(f"{self.isin}: settle_lag must be a non-negative integer")
        if self.first_coupon is not None:
            _cached_schedule(self)  # validate first_coupon against backward schedule immediately

    def schedule(self) -> List[Period]:
        return list(_cached_schedule(self))   # cached: repricing never rebuilds it

    def settlement_for(self, trade: date) -> date:
        _require_date(trade, "trade")
        return self.calendar.add_business_days(trade, self.settle_lag)


@lru_cache(maxsize=65536)
def _cached_schedule(b: "Bond") -> Tuple[Period, ...]:
    return tuple(generate_schedule(b.issue, b.first_coupon, b.maturity, b.frequency,
                                   b.day_count, b.calendar, b.bdc, b.eom))


@dataclass(frozen=True)
class Flows:
    """Exact remaining cash flows at a settlement date (per 100 face)."""
    settle: date
    freq: int
    w: Decimal                       # periods from settle to next coupon
    accrued: Decimal
    pay_dates: Tuple[date, ...]
    amounts: Tuple[Decimal, ...]     # coupons, last includes redemption
    a1: Decimal                      # first remaining coupon
    cr: Decimal                      # regular coupon
    redemption: Decimal

    @property
    def n(self) -> int:
        return len(self.amounts)

    def times(self) -> List[Decimal]:
        return [self.w + k for k in range(self.n)]


def remaining_flows(bond: Bond, settle: date) -> Flows:
    if not isinstance(bond, Bond):
        raise TypeError("bond must be a Bond instance")
    _require_date(settle, "settle")
    if settle < bond.issue:
        raise ValueError("settlement precedes issue date")
    if settle >= bond.maturity:
        raise ValueError("settlement on/after maturity: nothing to price")
    per = _cached_schedule(bond)
    idx = next(i for i, p in enumerate(per) if p.end > settle)
    p = per[idx]
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        cr = bond.coupon * Decimal(100) / Decimal(bond.frequency)
        E = Decimal(days(bond.day_count, p.notional_start, p.end))
        if E <= 0:
            raise ValueError("non-positive notional coupon period")
        w = Decimal(days(bond.day_count, settle, p.end)) / E
        if p.start == p.notional_start:
            a1 = cr
        else:
            a1 = cr * Decimal(days(bond.day_count, p.start, p.end)) / E
        yf_accr = year_fraction_decimal(
            bond.day_count,
            p.start,
            settle,
            ref_start=p.notional_start,
            ref_end=p.end,
            freq=bond.frequency,
            eom=bond.eom,
            prec=DECIMAL_PREC,
        )
        accrued = bond.coupon * Decimal(100) * yf_accr
        rest = per[idx:]
        amounts = []
        for j, _q in enumerate(rest):
            amt = a1 if j == 0 else cr
            if j == len(rest) - 1:
                amt += bond.redemption
            amounts.append(amt)
    return Flows(settle, bond.frequency, w, accrued,
                 tuple(q.pay_date for q in rest), tuple(amounts), a1, cr,
                 bond.redemption)
