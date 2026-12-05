"""Reference implementation: 50-digit Decimal, direct summation.

Slow but exact enough to act as the oracle for the float fast path.
"""
from __future__ import annotations
from decimal import Decimal, localcontext
from .instrument import Flows, D

PREC = 50


def _pv_terms(fl: Flows, y: Decimal):
    if not y.is_finite():
        raise ValueError("yield must be finite")
    r = y / fl.freq
    if r <= -1:
        raise ValueError("yield/frequency must exceed -1")
    base = Decimal(1) + r
    return base, [(t, c) for t, c in zip(fl.times(), fl.amounts)]


def dirty_price(fl: Flows, y) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC
        base, terms = _pv_terms(fl, D(y))
        return sum((c * base ** (-t) for t, c in terms), Decimal(0))


def clean_price(fl: Flows, y) -> Decimal:
    return dirty_price(fl, y) - fl.accrued


def _price_and_slope(fl: Flows, y: Decimal):
    base, terms = _pv_terms(fl, y)
    f = Decimal(fl.freq)
    p = Decimal(0)
    dp = Decimal(0)
    for t, c in terms:
        disc = base ** (-t)
        p += c * disc
        dp -= t * c * disc / (base * f)
    return p, dp


def yield_from_clean(fl: Flows, clean, tol=Decimal("1e-30"), maxit: int = 250) -> Decimal:
    clean_d = D(clean)
    tol_d = D(tol)
    if tol_d <= 0:
        raise ValueError("tol must be positive")
    target = clean_d + fl.accrued
    if target <= 0:
        raise ValueError("dirty price must be positive")
    with localcontext() as ctx:
        ctx.prec = PREC
        f = Decimal(fl.freq)
        y0 = fl.cr * f / 100 if fl.cr > 0 else Decimal("0.03")

        # Establish strict bracket [lo, hi] with P(lo) >= target >= P(hi)
        p0, d0 = _price_and_slope(fl, y0)
        if p0 == target:
            return y0

        if p0 > target:
            lo, hi = y0, max(y0 + Decimal("0.1"), Decimal("0.25"))
            while dirty_price(fl, hi) > target:
                lo = hi
                hi = hi * 2 + Decimal(1)
                if hi > Decimal("1e12"):
                    raise RuntimeError("reference yield solver failed to bracket upper bound")
            y = y0
        else:
            hi = y0
            step = Decimal("0.05")
            lo = max(-f * Decimal("0.999999999999"), y0 - step)
            while dirty_price(fl, lo) < target:
                hi = lo
                step *= 2
                cand_lo = lo - step
                if cand_lo <= -f:
                    lo = (lo - f) / 2
                else:
                    lo = cand_lo
                if lo <= -f:
                    raise RuntimeError("reference yield solver failed to bracket lower bound")
            y = (lo + hi) / 2

        prev_step = hi - lo
        for _ in range(maxit):
            p, d = _price_and_slope(fl, y)
            err = p - target
            if err == 0:
                return y
            if err > 0:
                lo = y
            else:
                hi = y
            used_newton = d < 0
            if used_newton:
                cand = y - err / d
                step_size = abs(cand - y)
                if lo < cand < hi and step_size <= prev_step * Decimal("0.75"):
                    ynew = cand
                    prev_step = step_size
                else:
                    ynew = (lo + hi) / 2
                    prev_step = hi - lo
                    used_newton = False
            else:
                ynew = (lo + hi) / 2
                prev_step = hi - lo
            if (hi - lo) < tol_d or (
                used_newton
                and abs(ynew - y) < tol_d
                and abs(err) <= tol_d * max(Decimal(1), target) * (Decimal(1) + abs(d))
            ):
                return ynew
            y = ynew
        raise RuntimeError("reference yield solver did not converge")


def risk(fl: Flows, y) -> dict:
    """Modified/Macaulay duration, convexity, DV01 (per 100 face, dirty basis)."""
    with localcontext() as ctx:
        ctx.prec = PREC
        y = D(y)
        base, terms = _pv_terms(fl, y)
        f = Decimal(fl.freq)
        P = sum((c * base ** (-t) for t, c in terms), Decimal(0))
        if P <= 0:
            raise ValueError("dirty price must be positive for risk calculation")
        dP = -sum((t * c * base ** (-t - 1) for t, c in terms), Decimal(0)) / f
        d2P = sum((t * (t + 1) * c * base ** (-t - 2) for t, c in terms), Decimal(0)) / (f * f)
        mod = -dP / P
        return {"mod_duration": mod, "macaulay": mod * base,
                "convexity": d2P / P, "dv01": -dP / 10000}
