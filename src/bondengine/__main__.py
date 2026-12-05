"""CLI:  python -m bondengine demo | price | bench | sensitivity"""
from __future__ import annotations
import argparse
import json
import os
import sys

from . import bench, pipeline, sensitivity


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bondengine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("price", help="price quotes against a bond master file")
    pr.add_argument("--bonds", required=True)
    pr.add_argument("--quotes", required=True)
    pr.add_argument("--out", default="-")
    pr.add_argument("--exact", action="store_true", help="50-digit Decimal path")
    sv = sub.add_parser("sensitivity", help="yield-shock sensitivity report (-100/-50/0/+50/+100 bps)")
    sv.add_argument("--bonds", required=True)
    sv.add_argument("--quotes", required=True)
    sv.add_argument("--out", default="-")
    sv.add_argument("--exact", action="store_true", help="50-digit Decimal path")
    d = sub.add_parser("demo", help="sample data + benchmark + parity audit")
    d.add_argument("--data", default="data")
    d.add_argument("--out", default="results")
    b = sub.add_parser("bench")
    b.add_argument("--batch", type=int, default=1_000_000)
    a = ap.parse_args(argv)

    if a.cmd == "price":
        res = pipeline.price_file(a.bonds, a.quotes, a.exact)
        txt = json.dumps(res, indent=2)
        if a.out == "-":
            sys.stdout.write(txt + "\n")
        else:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        return 0
    if a.cmd == "sensitivity":
        res = sensitivity.sensitivity_file(a.bonds, a.quotes, exact=a.exact)
        txt = json.dumps(res, indent=2)
        if a.out == "-":
            sys.stdout.write(txt + "\n")
        else:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        return 0
    if a.cmd == "bench":
        print(json.dumps(bench.run(n_batch=a.batch), indent=2))
        return 0
    os.makedirs(a.out, exist_ok=True)
    bp, qp = os.path.join(a.data, "sample_bonds.json"), os.path.join(a.data, "sample_quotes.json")
    fastr = pipeline.price_file(bp, qp)
    exact = pipeline.price_file(bp, qp, exact=True)
    print(f"{'ISIN':<10}{'settle':<12}{'yield':>9}{'clean':>11}{'accrued':>10}{'modDur':>9}{'DV01':>9}  exact-clean")
    for f, e in zip(fastr, exact):
        diff = abs(float(e["clean_price"]) - f["clean_price"])
        assert diff < 1e-9, (f["isin"], diff)       # fail loudly on parity drift
        print(f"{f['isin']:<10}{f['settle_date']:<12}{f['yield']:>9.5f}{f['clean_price']:>11.5f}"
              f"{f['accrued']:>10.5f}{f['mod_duration']:>9.4f}{f['dv01']:>9.5f}  {float(e['clean_price']):.10f}")
    with open(os.path.join(a.out, "priced_sample.json"), "w", encoding="utf-8") as f:
        json.dump(fastr, f, indent=2)
    sres = sensitivity.sensitivity_file(bp, qp)
    with open(os.path.join(a.out, "sensitivity_sample.json"), "w", encoding="utf-8") as f:
        json.dump(sres, f, indent=2)
    print("\nSENSITIVITY (sample bonds, -100/-50/0/+50/+100 bps)")
    print(sensitivity.format_report(sres[:2]))


    bres = bench.run(n_batch=1_000_000)
    with open(os.path.join(a.out, "benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(bres, f, indent=2)
    print("\nBENCHMARK"); print(json.dumps(bres, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
