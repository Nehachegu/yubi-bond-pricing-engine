"""Price elasticity of demand from an order book / bid ladder.

Model: ln Q = a + E ln P (constant-elasticity demand), E = dlnQ/dlnP (<0 normally).
Issuer proceeds = P*Q = e^a P^(1+E): strictly increasing in P when E > -1 (inelastic)
and strictly decreasing when E < -1 (elastic).

Economic assumptions & limitations:
- Constant elasticity over [p_min, p_max] implies proceeds are monotone in price
  (no interior optimum except the degenerate unit-elastic case E = -1 where proceeds
  are constant). Real order books with demand kinks, allocation caps, or investor
  reservation thresholds can exhibit interior optima not captured by log-linear OLS.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple


def _finite_float(x, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return v


@dataclass(frozen=True)
class DemandFit:
    elasticity: float
    intercept: float
    r2: float
    stderr: float
    n: int

    def __post_init__(self):
        for name in ("elasticity", "intercept", "r2", "stderr"):
            object.__setattr__(self, name, _finite_float(getattr(self, name), name))
        if self.stderr < 0.0:
            raise ValueError("stderr must be non-negative")
        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n < 3:
            raise ValueError("n must be an integer >= 3")

    def quantity(self, price: float) -> float:
        p = _finite_float(price, "price")
        if p <= 0.0:
            raise ValueError("price must be positive")
        log_q = self.intercept + self.elasticity * math.log(p)
        if log_q > 709.0:
            raise ValueError("predicted quantity overflows float64")
        return math.exp(log_q)


def arc_elasticities(book: Sequence[Tuple[float, float]]) -> List[float]:
    """Midpoint (arc) elasticity between consecutive (price, quantity) points."""
    if len(book) < 2:
        raise ValueError("need >= 2 points for arc elasticities")
    validated = []
    for p, q in book:
        pf = _finite_float(p, "price")
        qf = _finite_float(q, "quantity")
        if pf <= 0.0 or qf <= 0.0:
            raise ValueError("prices and quantities must be positive")
        validated.append((pf, qf))
    pts = sorted(validated)
    out = []
    for (p0, q0), (p1, q1) in zip(pts, pts[1:]):
        if p0 == p1:
            raise ValueError("prices must be distinct")
        out.append(((q1 - q0) / ((q1 + q0) / 2.0)) / ((p1 - p0) / ((p1 + p0) / 2.0)))
    return out


def fit_demand(book: Sequence[Tuple[float, float]]) -> DemandFit:
    if len(book) < 3:
        raise ValueError("need >= 3 points for a fit with a standard error")
    x = []
    y = []
    for p, q in book:
        pf = _finite_float(p, "price")
        qf = _finite_float(q, "quantity")
        if pf <= 0.0 or qf <= 0.0:
            raise ValueError("prices and quantities must be positive")
        x.append(math.log(pf))
        y.append(math.log(qf))
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    dx = [a - mx for a in x]
    sxx = sum(da * da for da in dx)
    if sxx <= 0.0:
        raise ValueError("all prices identical")
    if all(b == y[0] for b in y):
        return DemandFit(0.0, y[0], 1.0, 0.0, n)
    dy = [b - my for b in y]
    sxy = sum(da * db for da, db in zip(dx, dy))
    e = sxy / sxx
    a0 = my - e * mx
    sse = max(0.0, sum((db - e * da) ** 2 for da, db in zip(dx, dy)))
    sst = sum(db * db for db in dy)
    r2 = max(0.0, min(1.0, 1.0 - sse / sst)) if sst > 0.0 else 1.0
    se = math.sqrt(sse / (n - 2) / sxx)
    return DemandFit(e, a0, r2, se, n)


def proceeds_maximising_price(fit: DemandFit, p_min: float, p_max: float) -> float:
    """Proceeds P*Q(P) is monotone under constant elasticity, so the optimum sits
    on the boundary of the permitted price band (E == -1: indifferent -> p_max)."""
    lo = _finite_float(p_min, "p_min")
    hi = _finite_float(p_max, "p_max")
    if not 0.0 < lo <= hi:
        raise ValueError("invalid price band")
    if fit.elasticity >= 0.0:
        raise ValueError("non-downward-sloping demand fit")
    return lo if fit.elasticity < -1.0 else hi


def clearing_price(fit: DemandFit, target_qty: float, p_min: float, p_max: float) -> float:
    """Highest price in band at which demand still covers target_qty."""
    qty = _finite_float(target_qty, "target_qty")
    lo = _finite_float(p_min, "p_min")
    hi = _finite_float(p_max, "p_max")
    if qty <= 0.0:
        raise ValueError("target_qty must be positive")
    if not 0.0 < lo <= hi:
        raise ValueError("invalid price band")
    if fit.elasticity >= 0.0:
        raise ValueError("non-downward-sloping demand fit")
    ln_p = (math.log(qty) - fit.intercept) / fit.elasticity
    if ln_p <= math.log(lo):
        return lo
    if ln_p >= math.log(hi):
        return hi
    return math.exp(ln_p)


def yield_semi_elasticity(fit: DemandFit, mod_duration: float, dirty_over_clean: float = 1.0) -> float:
    """d lnQ / d y  = E * d lnP / d y = -E * D_mod * (dirty/clean)."""
    dm = _finite_float(mod_duration, "mod_duration")
    ratio = _finite_float(dirty_over_clean, "dirty_over_clean")
    if dm < 0.0:
        raise ValueError("mod_duration must be non-negative")
    if ratio <= 0.0:
        raise ValueError("dirty_over_clean must be positive")
    return -fit.elasticity * dm * ratio
