"""JSON in -> priced results out. Strict validation; no hidden defaults beyond
those documented in README."""
from __future__ import annotations
import json
import math
from datetime import date
from decimal import Decimal
from typing import Dict, List

from .calendar import BDC, Calendar
from .daycount import DayCount
from .instrument import Bond, D, remaining_flows
from . import fast, reference


def _reject_json_constant(val: str):
    raise ValueError(f"invalid JSON numeric constant {val!r} (NaN/Infinity not allowed)")


def _load_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: malformed JSON ({exc})") from exc


def _d(s: object, field: str = "date") -> date:
    if not isinstance(s, str):
        raise ValueError(f"{field}: expected ISO date string YYYY-MM-DD, got {type(s).__name__}")
    try:
        return date.fromisoformat(s)
    except ValueError as exc:
        raise ValueError(f"{field}: invalid ISO date {s!r}") from exc


def _require_int(v: object, field: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"{field}: expected integer, got {v!r}")
    return v


def _require_bool(v: object, field: str) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"{field}: expected boolean, got {v!r}")
    return v


def _require_finite_float(v: object, field: str) -> float:
    d = D(v)
    f = float(d)
    if not math.isfinite(f):
        raise ValueError(f"{field}: value {v!r} overflows float64")
    return f


def load_bonds(path: str) -> Dict[str, Bond]:
    raw = _load_json(path)
    hol = frozenset()
    if isinstance(raw, dict):
        hol_raw = raw.get("holidays", [])
        if not isinstance(hol_raw, list):
            raise ValueError(f"{path}: 'holidays' must be a list of ISO date strings")
        hol = frozenset(_d(x, "holidays[]") for x in hol_raw)
        if "bonds" not in raw:
            raise ValueError(f"{path}: missing required key 'bonds'")
        raw = raw["bonds"]
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected list of bonds or object with 'bonds' list")

    cal = Calendar(hol)
    out: Dict[str, Bond] = {}
    for idx, r in enumerate(raw):
        if not isinstance(r, dict):
            raise ValueError(f"{path}: bond entry [{idx}] must be an object")
        for req in ("isin", "coupon", "frequency", "issue", "maturity"):
            if req not in r:
                raise ValueError(f"{path}: bond entry [{idx}] missing required field '{req}'")
        isin = r["isin"]
        if not isinstance(isin, str) or not isin.strip():
            raise ValueError(f"{path}: bond entry [{idx}] invalid 'isin': {isin!r}")

        dc_raw = r.get("day_count", "30/360US")
        try:
            dc = DayCount(dc_raw)
        except ValueError as exc:
            valid_dc = ", ".join(x.value for x in DayCount)
            raise ValueError(f"{isin}: unsupported day_count {dc_raw!r} (expected one of: {valid_dc})") from exc

        bdc_raw = r.get("bdc", "Following")
        try:
            bdc = BDC(bdc_raw)
        except ValueError as exc:
            valid_bdc = ", ".join(x.value for x in BDC)
            raise ValueError(f"{isin}: unsupported bdc {bdc_raw!r} (expected one of: {valid_bdc})") from exc

        first_cpn = _d(r["first_coupon"], f"{isin}.first_coupon") if r.get("first_coupon") is not None else None
        b = Bond(
            isin=isin,
            coupon=D(r["coupon"]),
            frequency=_require_int(r["frequency"], f"{isin}.frequency"),
            issue=_d(r["issue"], f"{isin}.issue"),
            maturity=_d(r["maturity"], f"{isin}.maturity"),
            day_count=dc,
            bdc=bdc,
            eom=_require_bool(r.get("eom", False), f"{isin}.eom"),
            redemption=D(r.get("redemption", 100)),
            calendar=cal,
            settle_lag=_require_int(r.get("settle_lag", 1), f"{isin}.settle_lag"),
            first_coupon=first_cpn,
        )
        if b.isin in out:
            raise ValueError(f"duplicate ISIN {b.isin}")
        out[b.isin] = b
    return out


def price_quote(bond: Bond, q: dict, exact: bool = False) -> dict:
    if not isinstance(q, dict):
        raise ValueError(f"{bond.isin}: quote must be a JSON object")
    if "trade_date" not in q:
        raise ValueError(f"{bond.isin}: quote missing required field 'trade_date'")
    trade = _d(q["trade_date"], f"{bond.isin}.trade_date")
    settle = _d(q["settle_date"], f"{bond.isin}.settle_date") if "settle_date" in q else bond.settlement_for(trade)
    if settle < trade:
        raise ValueError(f"{bond.isin}: settle_date ({settle}) precedes trade_date ({trade})")
    fl = remaining_flows(bond, settle)
    has_y, has_p = "yield" in q, "clean_price" in q
    if has_y == has_p:
        raise ValueError(f"{bond.isin}: give exactly one of yield / clean_price")
    res = {"isin": bond.isin, "trade_date": str(trade), "settle_date": str(settle),
           "accrued": float(fl.accrued)}
    if exact:
        y = D(q["yield"]) if has_y else reference.yield_from_clean(fl, q["clean_price"])
        clean = reference.clean_price(fl, y)
        rk = reference.risk(fl, y)
        res.update(yield_=str(y), clean_price=str(clean), dirty_price=str(clean + fl.accrued),
                   **{k: str(v) for k, v in rk.items()})
    else:
        fb = fast.FastBond.from_flows(fl)
        y = (
            _require_finite_float(q["yield"], f"{bond.isin}.yield")
            if has_y
            else fast.yield_from_clean(fb, _require_finite_float(q["clean_price"], f"{bond.isin}.clean_price"))
        )
        clean = fast.clean_from_yield(fb, y)
        res.update(yield_=y, clean_price=clean, dirty_price=clean + fb.accrued,
                   **fast.risk(fb, y))
    res["yield"] = res.pop("yield_")
    res["cashflows"] = [{"date": str(d), "amount": float(a)}
                        for d, a in zip(fl.pay_dates, fl.amounts)]
    return res


def price_file(bonds_path: str, quotes_path: str, exact: bool = False) -> List[dict]:
    bonds = load_bonds(bonds_path)
    quotes = _load_json(quotes_path)
    if not isinstance(quotes, list):
        raise ValueError(f"{quotes_path}: quotes JSON must be a list of quote objects")
    out = []
    for idx, q in enumerate(quotes):
        if not isinstance(q, dict):
            raise ValueError(f"{quotes_path}: quote entry [{idx}] must be an object")
        if "isin" not in q or not isinstance(q["isin"], str):
            raise ValueError(f"{quotes_path}: quote entry [{idx}] missing valid 'isin'")
        if q["isin"] not in bonds:
            raise KeyError(f"quote for unknown ISIN {q['isin']}")
        out.append(price_quote(bonds[q["isin"]], q, exact))
    return out
