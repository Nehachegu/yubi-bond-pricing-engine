"""Yield-shock sensitivity analysis: actual repricing vs duration-only and
duration-plus-convexity Taylor approximations."""
from __future__ import annotations
import math
from decimal import Decimal
from typing import Dict, List, Sequence

from . import fast, pipeline, reference
from .instrument import Bond, D, Flows, remaining_flows

DEFAULT_SHOCKS_BPS = (-100, -50, 0, 50, 100)


def _finite_float(x, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return v


def shock_analysis(
    fl: Flows,
    y: float,
    shocks_bps: Sequence[float] = DEFAULT_SHOCKS_BPS,
    exact: bool = False,
) -> Dict[str, object]:
    """Compare actual repricing under yield shocks against duration-only and
    duration-plus-convexity approximations (per 100 face)."""
    if not isinstance(fl, Flows):
        raise TypeError("fl must be a Flows instance")
    if not shocks_bps:
        raise ValueError("shocks_bps must be non-empty")
    shocks = [_finite_float(s, "shock_bps") for s in shocks_bps]

    if exact:
        y0 = D(y)
        p0_clean = reference.clean_price(fl, y0)
        p0_dirty = p0_clean + fl.accrued
        rk = reference.risk(fl, y0)
        mod_dur = rk["mod_duration"]
        conv = rk["convexity"]
        rows = []
        for bps in shocks:
            dy = D(bps) / Decimal(10000)
            y_shock = y0 + dy
            p_clean = reference.clean_price(fl, y_shock)
            p_dirty = p_clean + fl.accrued
            d_actual = p_dirty - p0_dirty
            d_dur = -mod_dur * p0_dirty * dy
            d_dc = p0_dirty * (-mod_dur * dy + Decimal("0.5") * conv * dy * dy)
            c_dur = p0_clean + d_dur
            c_dc = p0_clean + d_dc
            rows.append({
                "shock_bps": bps,
                "yield": float(y_shock),
                "actual_clean": float(p_clean),
                "actual_dirty": float(p_dirty),
                "actual_delta": float(d_actual),
                "dur_only_clean": float(c_dur),
                "dur_only_delta": float(d_dur),
                "dur_only_err": float(p_clean - c_dur),
                "dur_conv_clean": float(c_dc),
                "dur_conv_delta": float(d_dc),
                "dur_conv_err": float(p_clean - c_dc),
            })
        return {
            "base_yield": float(y0),
            "base_clean": float(p0_clean),
            "base_dirty": float(p0_dirty),
            "accrued": float(fl.accrued),
            "mod_duration": float(mod_dur),
            "macaulay": float(rk["macaulay"]),
            "convexity": float(conv),
            "dv01": float(rk["dv01"]),
            "shocks": rows,
        }

    fb = fast.FastBond.from_flows(fl)
    y0_f = _finite_float(y, "yield")
    p0_dirty_f = fast.dirty_from_yield(fb, y0_f)
    p0_clean_f = p0_dirty_f - fb.accrued
    rk_f = fast.risk(fb, y0_f)
    mod_f = rk_f["mod_duration"]
    conv_f = rk_f["convexity"]
    rows = []
    for bps in shocks:
        dy = bps * 1e-4
        y_shock = y0_f + dy
        p_dirty = fast.dirty_from_yield(fb, y_shock)
        p_clean = p_dirty - fb.accrued
        d_actual = p_dirty - p0_dirty_f
        d_dur = -mod_f * p0_dirty_f * dy
        d_dc = p0_dirty_f * (-mod_f * dy + 0.5 * conv_f * dy * dy)
        c_dur = p0_clean_f + d_dur
        c_dc = p0_clean_f + d_dc
        rows.append({
            "shock_bps": bps,
            "yield": y_shock,
            "actual_clean": p_clean,
            "actual_dirty": p_dirty,
            "actual_delta": d_actual,
            "dur_only_clean": c_dur,
            "dur_only_delta": d_dur,
            "dur_only_err": p_clean - c_dur,
            "dur_conv_clean": c_dc,
            "dur_conv_delta": d_dc,
            "dur_conv_err": p_clean - c_dc,
        })
    return {
        "base_yield": y0_f,
        "base_clean": p0_clean_f,
        "base_dirty": p0_dirty_f,
        "accrued": fb.accrued,
        "mod_duration": mod_f,
        "macaulay": rk_f["macaulay"],
        "convexity": conv_f,
        "dv01": rk_f["dv01"],
        "shocks": rows,
    }


def sensitivity_from_quote(
    bond: Bond,
    q: dict,
    shocks_bps: Sequence[float] = DEFAULT_SHOCKS_BPS,
    exact: bool = False,
) -> Dict[str, object]:
    """Run shock_analysis for one validated (bond, quote) pair."""
    priced = pipeline.price_quote(bond, q, exact=exact)
    settle = pipeline._d(priced["settle_date"], f"{bond.isin}.settle_date")
    fl = remaining_flows(bond, settle)
    out = shock_analysis(fl, priced["yield"], shocks_bps=shocks_bps, exact=exact)
    out["isin"] = bond.isin
    out["settle_date"] = priced["settle_date"]
    return out


def sensitivity_file(
    bonds_path: str,
    quotes_path: str,
    shocks_bps: Sequence[float] = DEFAULT_SHOCKS_BPS,
    exact: bool = False,
) -> List[Dict[str, object]]:
    """Run yield-shock sensitivity analysis across bonds/quotes JSON files."""
    bonds = pipeline.load_bonds(bonds_path)
    quotes = pipeline._load_json(quotes_path)
    if not isinstance(quotes, list):
        raise ValueError(f"{quotes_path}: quotes JSON must be a list of quote objects")
    out = []
    for idx, q in enumerate(quotes):
        if not isinstance(q, dict) or "isin" not in q or not isinstance(q["isin"], str):
            raise ValueError(f"{quotes_path}: quote entry [{idx}] missing valid 'isin'")
        if q["isin"] not in bonds:
            raise KeyError(f"quote for unknown ISIN {q['isin']}")
        out.append(sensitivity_from_quote(bonds[q["isin"]], q, shocks_bps=shocks_bps, exact=exact))
    return out


def format_report(reports: Sequence[Dict[str, object]]) -> str:
    """Format a human-readable yield-shock sensitivity table."""
    lines = []
    for rep in reports:
        isin = rep.get("isin", "BOND")
        lines.append(
            f"{isin} (y={rep['base_yield']:.5f}, modDur={rep['mod_duration']:.4f}, conv={rep['convexity']:.4f})"
        )
        lines.append(
            f"  {'shock':>7} {'actual_dP':>11} {'dur_dP':>11} {'dur_err':>11} {'dur+conv_dP':>12} {'dc_err':>11}"
        )
        for row in rep["shocks"]:
            lines.append(
                f"  {row['shock_bps']:>+6.0f}bp {row['actual_delta']:>+11.6f} "
                f"{row['dur_only_delta']:>+11.6f} {row['dur_only_err']:>+11.6f} "
                f"{row['dur_conv_delta']:>+12.6f} {row['dur_conv_err']:>+11.6f}"
            )
    return "\n".join(lines)
