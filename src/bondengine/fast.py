"""Float fast path: O(1) closed-form pricing per bond, safeguarded bracketed Newton
yield solve, and a NumPy batch kernel. Parity-tested against reference.py."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .instrument import Flows


def _finite_float(x, name: str = "value") -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return v


@dataclass(frozen=True, slots=True)
class FastBond:
    """Pre-computed numeric kernel for one (bond, settlement)."""
    f: int
    w: float
    a1: float
    cr: float
    m: int          # number of regular coupons after the first (n-1)
    R: float
    accrued: float

    def __post_init__(self):
        if isinstance(self.f, bool) or not isinstance(self.f, int) or self.f <= 0:
            raise ValueError(f"frequency must be positive int, got {self.f!r}")
        if isinstance(self.m, bool) or not isinstance(self.m, int) or self.m < 0:
            raise ValueError(f"m must be non-negative int, got {self.m!r}")
        for name in ("w", "a1", "cr", "R", "accrued"):
            v = _finite_float(getattr(self, name), name)
            object.__setattr__(self, name, v)
        if self.w < 0 or self.R <= 0 or self.a1 < 0 or self.cr < 0 or self.accrued < 0:
            raise ValueError("FastBond parameters out of valid non-negative range")

    @staticmethod
    def from_flows(fl: Flows) -> "FastBond":
        return FastBond(fl.freq, float(fl.w), float(fl.a1), float(fl.cr),
                        fl.n - 1, float(fl.redemption), float(fl.accrued))


def _geo(r: float, m: int):
    """S1 = sum_{k=1..m} v^k, Sk = sum k v^k with v=1/(1+r). Stable near r=0."""
    if m == 0:
        return 0.0, 0.0, 1.0
    if abs(r) < 5e-3:  # avoid cancellation: direct summation
        v = 1.0 / (1.0 + r)
        s1 = sk = 0.0
        vk = 1.0
        for k in range(1, m + 1):
            vk *= v
            s1 += vk
            sk += k * vk
        return s1, sk, vk
    lv = -math.log1p(r)
    vm = math.exp(m * lv)
    s1 = -math.expm1(m * lv) / r
    v = math.exp(lv)
    sk = v * (1.0 - (m + 1) * vm + m * vm * v) / ((1.0 - v) ** 2)
    return s1, sk, vm


def _safe_min_yield(b: FastBond) -> float:
    """Lowest yield strictly above -f that does not overflow float64 exp()."""
    horizon = max(b.m + b.w, 1.0)
    r_min = max(-1.0 + 1e-12, math.expm1(-690.0 / horizon))
    return b.f * r_min


def dirty_from_yield(b: FastBond, y: float) -> float:
    yf = _finite_float(y, "yield")
    r = yf / b.f
    if r <= -1.0:
        raise ValueError("yield/frequency must exceed -1")
    s1, _, vm = _geo(r, b.m)
    G = b.a1 + b.cr * s1 + b.R * vm
    return G * math.exp(-b.w * math.log1p(r))


def clean_from_yield(b: FastBond, y: float) -> float:
    return dirty_from_yield(b, y) - b.accrued


def _price_and_slope(b: FastBond, y: float):
    r = y / b.f
    s1, sk, vm = _geo(r, b.m)
    G = b.a1 + b.cr * s1 + b.R * vm
    vw = math.exp(-b.w * math.log1p(r))
    P = G * vw
    dPdr = -(vw / (1.0 + r)) * (b.w * G + b.cr * sk + b.R * b.m * vm)
    return P, dPdr / b.f


def yield_from_clean(b: FastBond, clean: float, tol: float = 1e-13, maxit: int = 100) -> float:
    clean_f = _finite_float(clean, "clean_price")
    tol_f = _finite_float(tol, "tol")
    if tol_f <= 0:
        raise ValueError("tol must be positive")
    target = clean_f + b.accrued
    if target <= 0:
        raise ValueError("dirty price must be positive")

    y0 = b.cr * b.f / 100.0 if b.cr > 0 else 0.03
    lo_floor = _safe_min_yield(b)
    if y0 <= lo_floor:
        y0 = 0.5 * lo_floor

    p0, _ = _price_and_slope(b, y0)
    if p0 == target:
        return y0

    if p0 > target:
        lo = y0
        hi = max(y0 + 0.1, 0.25)
        while dirty_from_yield(b, hi) > target:
            lo = hi
            hi = hi * 2.0 + 1.0
            if hi > 1e9:
                raise ValueError("price too small to invert yield within float64 range")
        y = y0
    else:
        hi = y0
        step = 0.05
        lo = max(lo_floor, y0 - step)
        p_lo = dirty_from_yield(b, lo)
        while p_lo < target:
            if lo <= lo_floor:
                raise ValueError("price exceeds representable yield range near -frequency")
            hi = lo
            step *= 2.0
            lo = max(lo_floor, lo - step)
            if lo <= lo_floor:
                lo = lo_floor
            p_lo = dirty_from_yield(b, lo)
        # Start near the tighter end (hi if hi is close, or midpoint of tight bracket)
        y = 0.5 * (lo + hi)

    ptol = 1e-13 * max(1.0, target)
    prev_step = hi - lo
    for _ in range(maxit):
        P, d = _price_and_slope(b, y)
        err = P - target
        if abs(err) <= ptol and abs(err) <= tol_f * max(1.0, abs(d)):
            return y
        if err > 0:
            lo = y
        else:
            hi = y
        used_newton = d < 0.0 and math.isfinite(d)
        if used_newton:
            cand = y - err / d
            step_size = abs(cand - y)
            if lo < cand < hi and step_size <= 0.75 * prev_step:
                ynew = cand
                prev_step = step_size
            else:
                ynew = 0.5 * (lo + hi)
                prev_step = hi - lo
                used_newton = False
        else:
            ynew = 0.5 * (lo + hi)
            prev_step = hi - lo
        if (hi - lo) < tol_f or (
            used_newton
            and abs(ynew - y) < tol_f
            and abs(dirty_from_yield(b, ynew) - target) <= max(ptol, 1e-10 * max(1.0, abs(d)) * tol_f)
        ):
            return ynew
        y = ynew
    raise RuntimeError("yield solver did not converge")


def risk(b: FastBond, y: float) -> dict:
    """Direct-sum risk measures (O(n)); dirty basis per 100 face."""
    yf = _finite_float(y, "yield")
    f, r = b.f, yf / b.f
    if r <= -1.0:
        raise ValueError("yield/frequency must exceed -1")
    P = d1 = d2 = 0.0
    base = 1.0 + r
    for k in range(b.m + 1):
        c = b.a1 if k == 0 else b.cr
        if k == b.m:
            c += b.R
        t = b.w + k
        disc = base ** (-t)
        P += c * disc
        d1 += t * c * disc / base
        d2 += t * (t + 1) * c * disc / (base * base)
    if not (math.isfinite(P) and P > 0.0 and math.isfinite(d1) and math.isfinite(d2)):
        raise ValueError("price/risk overflow or underflow at extreme yield")
    mod = d1 / P / f
    return {"mod_duration": mod, "macaulay": mod * base,
            "convexity": d2 / P / (f * f), "dv01": d1 / f / 10000.0}


# ----------------------------- NumPy batch kernel -----------------------------

class Batch:
    """Struct-of-arrays view of many FastBonds for vectorised repricing."""
    def __init__(self, bonds: Sequence[FastBond]):
        if not bonds:
            raise ValueError("Batch requires at least one FastBond")
        self.n = len(bonds)
        self.f = np.array([b.f for b in bonds], dtype=np.float64)
        self.w = np.array([b.w for b in bonds], dtype=np.float64)
        self.a1 = np.array([b.a1 for b in bonds], dtype=np.float64)
        self.cr = np.array([b.cr for b in bonds], dtype=np.float64)
        self.m = np.array([b.m for b in bonds], dtype=np.float64)
        self.R = np.array([b.R for b in bonds], dtype=np.float64)
        self.acc = np.array([b.accrued for b in bonds], dtype=np.float64)
        horizon = np.maximum(self.m + self.w, 1.0)
        self._lo_floor = self.f * np.maximum(-1.0 + 1e-12, np.expm1(-690.0 / horizon))

    def _validate_vec(self, arr, name: str) -> np.ndarray:
        raw = np.asarray(arr)
        if raw.dtype == np.bool_:
            raise TypeError(f"{name} must be numeric, not boolean")
        v = np.asarray(raw, dtype=np.float64)
        if v.ndim == 0:
            v = np.broadcast_to(v, (self.n,))
        elif v.shape != (self.n,):
            raise ValueError(f"{name} shape {v.shape} does not match batch size ({self.n},)")
        if not np.all(np.isfinite(v)):
            raise ValueError(f"{name} must contain only finite values")
        return v

    def _dirty_and_slope(self, y: np.ndarray):
        r = y / self.f
        if np.any(r <= -1.0):
            raise ValueError("yield/frequency must exceed -1")
        lv = -np.log1p(r)
        vm = np.exp(self.m * lv)
        zero = r == 0.0
        rs = np.where(zero, 1.0, r)
        s1 = np.where(zero, self.m, -np.expm1(self.m * lv) / rs)
        small = np.abs(self.m * r) < 0.05
        v = np.exp(lv)
        one_minus_v = np.where(small, 1.0, 1.0 - v)
        sk = v * (1.0 - (self.m + 1.0) * vm + self.m * vm * v) / (one_minus_v ** 2)
        if np.any(small):
            # 5-term Taylor expansion around r=0 for sum_{k=1..m} k*(1+r)^(-k);
            # exact at r=0 and <1e-10 relative error for |m*r| < 0.05.
            ms = self.m[small]
            rs_s = r[small]
            m1 = ms + 1.0
            c0 = 0.5 * ms * m1
            c1 = -(ms * m1 * (2.0 * ms + 1.0)) / 6.0
            m2 = ms * ms
            c2 = (m2 * m1 * m1 / 4.0 + ms * m1 * (2.0 * ms + 1.0) / 6.0) * 0.5
            s_k4 = ms * m1 * (2.0 * ms + 1.0) * (3.0 * m2 + 3.0 * ms - 1.0) / 30.0
            s_k3 = m2 * m1 * m1 / 4.0
            s_k2 = ms * m1 * (2.0 * ms + 1.0) / 6.0
            c3 = -(s_k4 + 3.0 * s_k3 + 2.0 * s_k2) / 6.0
            sk[small] = c0 + rs_s * (c1 + rs_s * (c2 + rs_s * c3))
        G = self.a1 + self.cr * s1 + self.R * vm
        vw = np.exp(self.w * lv)
        P = G * vw
        dPdy = -(vw / (1.0 + r)) * (self.w * G + self.cr * sk + self.R * self.m * vm) / self.f
        return P, dPdy

    def dirty(self, y) -> np.ndarray:
        yv = self._validate_vec(y, "yield")
        r = yv / self.f
        if np.any(r <= -1.0):
            raise ValueError("yield/frequency must exceed -1")
        lv = -np.log1p(r)
        vm = np.exp(self.m * lv)
        zero = r == 0.0
        rs = np.where(zero, 1.0, r)
        s1 = np.where(zero, self.m, -np.expm1(self.m * lv) / rs)
        G = self.a1 + self.cr * s1 + self.R * vm
        return G * np.exp(self.w * lv)

    def clean(self, y) -> np.ndarray:
        return self.dirty(y) - self.acc

    def solve_yield(self, clean, tol: float = 1e-12, maxit: int = 100) -> np.ndarray:
        """Vectorised safeguarded bracketed Newton with analytic derivative."""
        tol_f = _finite_float(tol, "tol")
        if tol_f <= 0:
            raise ValueError("tol must be positive")
        clean_v = self._validate_vec(clean, "clean_price")
        target = clean_v + self.acc
        if np.any(target <= 0):
            raise ValueError("dirty price must be positive")

        y = np.where(self.cr > 0, self.cr * self.f / 100.0, 0.03)
        y = np.maximum(y, 0.5 * self._lo_floor)

        P0, _ = self._dirty_and_slope(y)
        lo = np.where(P0 >= target, y, self._lo_floor)
        hi = np.where(P0 <= target, y, np.maximum(y + 0.1, 0.25))

        # Expand upper bracket for any lanes with very low prices (high yields)
        need_hi = P0 > target
        if np.any(need_hi):
            for _ in range(40):
                p_hi = self.dirty(hi)
                need_hi = p_hi > target
                if not np.any(need_hi):
                    break
                lo = np.where(need_hi, hi, lo)
                hi = np.where(need_hi, hi * 2.0 + 1.0, hi)
            if np.any(need_hi):
                raise ValueError("price too small to invert yield within float64 range")

        # Validate/tighten lower bracket for any lanes with P0 < target (price > coupon-par)
        need_lo = P0 < target
        if np.any(need_lo):
            step = np.full(self.n, 0.05)
            lo = np.where(need_lo, np.maximum(self._lo_floor, y - step), lo)
            for _ in range(40):
                p_lo = self.dirty(lo)
                still = need_lo & (p_lo < target)
                if not np.any(still):
                    break
                if np.any(still & (lo <= self._lo_floor)):
                    raise ValueError("price exceeds representable yield range near -frequency")
                hi = np.where(still, lo, hi)
                step = np.where(still, step * 2.0, step)
                lo = np.where(still, np.maximum(self._lo_floor, lo - step), lo)
            y = np.where(need_lo, 0.5 * (lo + hi), y)

        ptol = 1e-12 * np.maximum(1.0, target)
        prev_step = hi - lo
        done = np.zeros(self.n, dtype=bool)
        for _ in range(maxit):
            P, slope = self._dirty_and_slope(y)
            err = P - target
            y_res_ok = (np.abs(err) <= ptol) & (np.abs(err) <= tol_f * np.maximum(1.0, np.abs(slope)))
            done = done | y_res_ok | ((hi - lo) < tol_f)
            if np.all(done):
                return y
            lo = np.where(err > 0.0, y, lo)
            hi = np.where(err < 0.0, y, hi)
            good_slope = (slope < 0.0) & np.isfinite(slope)
            safe_slope = np.where(good_slope, slope, -1.0)
            cand = y - err / safe_slope
            cand_step = np.abs(cand - y)
            newton_ok = (
                good_slope
                & np.isfinite(cand)
                & (cand > lo)
                & (cand < hi)
                & (cand_step <= 0.75 * prev_step)
            )
            ynew = np.where(done, y, np.where(newton_ok, cand, 0.5 * (lo + hi)))
            prev_step = np.where(done, prev_step, np.where(newton_ok, cand_step, hi - lo))
            step_ok = newton_ok & (np.abs(ynew - y) < tol_f) & (np.abs(err) <= 1e-8 * np.maximum(1.0, target))
            done = done | step_ok
            y = ynew
            if np.all(done):
                return y
        raise RuntimeError("batch yield solver did not converge")
