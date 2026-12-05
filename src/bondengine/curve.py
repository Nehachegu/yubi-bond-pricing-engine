"""Market data: zero curve (continuous compounding, linear interpolation in zero
rate, flat extrapolation) and curve/z-spread pricing."""
from __future__ import annotations
import bisect
import math
from dataclasses import dataclass
from typing import Tuple

from .daycount import DayCount, year_fraction
from .instrument import Flows


def _finite_float(x, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return v


@dataclass(frozen=True)
class ZeroCurve:
    tenors: Tuple[float, ...]     # years >= 0, strictly increasing
    zeros: Tuple[float, ...]      # continuously-compounded zero rates

    def __post_init__(self):
        tenors = tuple(_finite_float(t, "tenor") for t in self.tenors)
        zeros = tuple(_finite_float(z, "zero") for z in self.zeros)
        object.__setattr__(self, "tenors", tenors)
        object.__setattr__(self, "zeros", zeros)
        if len(tenors) != len(zeros) or not tenors:
            raise ValueError("curve needs matching non-empty tenors/zeros")
        if tenors[0] < 0.0:
            raise ValueError("tenors must be non-negative")
        if any(b <= a for a, b in zip(tenors, tenors[1:])):
            raise ValueError("tenors must be strictly increasing")

    def zero(self, t: float) -> float:
        tf = _finite_float(t, "tenor")
        ts, zs = self.tenors, self.zeros
        if tf <= ts[0]:
            return zs[0]
        if tf >= ts[-1]:
            return zs[-1]
        i = bisect.bisect_right(ts, tf)
        w = (tf - ts[i - 1]) / (ts[i] - ts[i - 1])
        return zs[i - 1] * (1.0 - w) + zs[i] * w

    def discount(self, t: float, spread: float = 0.0) -> float:
        tf = _finite_float(t, "tenor")
        sf = _finite_float(spread, "spread")
        exponent = -(self.zero(tf) + sf) * max(tf, 0.0)
        if exponent > 709.0:
            raise ValueError("discount factor overflows float64")
        return math.exp(exponent)


def dirty_from_curve(fl: Flows, curve: ZeroCurve, spread: float = 0.0) -> float:
    """PV of remaining flows on actual payment dates (ACT/365F time axis)."""
    if not isinstance(fl, Flows):
        raise TypeError("fl must be a Flows instance")
    if not isinstance(curve, ZeroCurve):
        raise TypeError("curve must be a ZeroCurve instance")
    sf = _finite_float(spread, "spread")
    pv = 0.0
    for d, c in zip(fl.pay_dates, fl.amounts):
        t = year_fraction(DayCount.ACT_365F, fl.settle, d)
        pv += float(c) * curve.discount(t, sf)
    return pv


def z_spread(
    fl: Flows,
    curve: ZeroCurve,
    clean: float,
    lo: float = -0.5,
    hi: float = 5.0,
) -> float:
    """Spread s.t. curve PV (dirty) equals market dirty price. Bracketed bisection
    (PV is strictly decreasing in spread -> unique root)."""
    clean_f = _finite_float(clean, "clean_price")
    lo_f = _finite_float(lo, "lo")
    hi_f = _finite_float(hi, "hi")
    if lo_f >= hi_f:
        raise ValueError("z_spread bracket requires lo < hi")
    target = clean_f + float(fl.accrued)
    if target <= 0.0:
        raise ValueError("dirty price must be positive")
    pv_hi = dirty_from_curve(fl, curve, hi_f)
    pv_lo = dirty_from_curve(fl, curve, lo_f)
    if not (pv_hi <= target <= pv_lo):
        raise ValueError("price outside representable z-spread range")
    if target == pv_lo:
        return lo_f
    if target == pv_hi:
        return hi_f
    for _ in range(200):
        mid = 0.5 * (lo_f + hi_f)
        if dirty_from_curve(fl, curve, mid) > target:
            lo_f = mid
        else:
            hi_f = mid
        if hi_f - lo_f < 1e-14:
            break
    return 0.5 * (lo_f + hi_f)
