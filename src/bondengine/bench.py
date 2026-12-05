"""Seeded synthetic portfolio + throughput/latency/memory benchmark + parity audit."""
from __future__ import annotations
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from decimal import Decimal
from typing import Dict, List

import numpy as np

from .calendar import BDC, Calendar
from .daycount import DayCount
from .instrument import Bond, remaining_flows, _cached_schedule
from . import fast, reference

DCS = list(DayCount)
BDCS = list(BDC)


def _parallel_build_chunk(args):
    bonds_chunk, settle = args
    return [remaining_flows(b, settle) for b in bonds_chunk]


def _parallel_scalar_chunk(args):
    fbs_chunk, ys_chunk = args
    return [fast.clean_from_yield(b, y) for b, y in zip(fbs_chunk, ys_chunk)]


def _cpu_model() -> str:
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _max_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _quantiles_us(lat_ns: List[int]) -> Dict[str, float]:
    s = sorted(lat_ns)
    q = lambda p: s[int(p * (len(s) - 1))] / 1000.0
    return {"p50": q(0.50), "p95": q(0.95), "p99": q(0.99)}


def synth_bonds(n: int, seed: int, settle: date):
    rng = random.Random(seed)
    cal = Calendar()
    out = []
    for i in range(n):
        f = rng.choice([1, 2, 2, 2, 4, 12])
        mat = settle + timedelta(days=rng.randint(40, 365 * 30))
        issue = mat - timedelta(days=rng.randint(365 * 2, 365 * 35))
        issue = min(issue, settle - timedelta(days=rng.randint(1, 365)))
        cpn = Decimal(rng.choice([0, 0, 1, 2, 3, 4, 5, 6, 7, 9, 12])) / 100 + Decimal(rng.randint(0, 99)) / 10000
        out.append(Bond(f"SYN{i:06d}", cpn, f, issue, mat, rng.choice(DCS), rng.choice(BDCS),
                        rng.random() < 0.1, Decimal(100), cal, 1))
    return out


def run(n_build: int = 20000, n_batch: int = 1_000_000, n_parity: int = 300, seed: int = 7,
        settle: date = date(2026, 12, 7)) -> dict:
    res = {
        "seed": seed,
        "settle": str(settle),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "os": platform.platform(),
            "arch": platform.machine(),
            "cpu": _cpu_model(),
            "cpu_count": os.cpu_count(),
        },
        "counts": {
            "unique_bonds": n_build,
            "scalar_unique_ops": n_build,
            "batch_unique_ops": n_build,
            "scalar_repeated_ops": n_build * 5,
            "batch_repeated_ops": n_batch,
            "batch_yield_solve_unique_ops": n_build,
            "batch_yield_solve_repeated_ops": 200_000,
        },
    }

    # Measure cold build + allocation footprint AFTER clearing schedule cache so
    # build_us_per_bond reflects genuine cold schedule/flow construction.
    _cached_schedule.cache_clear()
    bonds = synth_bonds(n_build, seed, settle)
    t0 = time.perf_counter()
    fls = [remaining_flows(b, settle) for b in bonds]
    res["build_us_per_bond"] = (time.perf_counter() - t0) / n_build * 1e6
    fbs = [fast.FastBond.from_flows(f) for f in fls]
    rng = random.Random(seed + 1)
    ys = [rng.uniform(0.005, 0.15) for _ in fbs]
    yv_unique = np.array(ys, dtype=np.float64)

    # 1. Unique instruments — scalar pricing & yield solve
    lat_sp = []
    for b, y in zip(fbs, ys):
        s = time.perf_counter_ns()
        fast.clean_from_yield(b, y)
        lat_sp.append(time.perf_counter_ns() - s)
    res["scalar_price_us"] = _quantiles_us(lat_sp)
    res["scalar_price_per_sec"] = 1e6 / statistics.mean(l / 1000.0 for l in lat_sp)

    prices = [fast.clean_from_yield(b, y) for b, y in zip(fbs, ys)]
    lat_sy = []
    sol = []
    for b, p in zip(fbs, prices):
        s = time.perf_counter_ns()
        sol.append(fast.yield_from_clean(b, p))
        lat_sy.append(time.perf_counter_ns() - s)
    res["scalar_yield_solves_per_sec"] = 1e6 / statistics.mean(l / 1000.0 for l in lat_sy)
    res["yield_roundtrip_max_abs_err"] = max(abs(a - b) for a, b in zip(sol, ys))

    # 2. Unique instruments — NumPy Batch (20k distinct bonds)
    B_unique = fast.Batch(fbs)
    B_unique.clean(yv_unique)  # warm
    lat_bu = []
    for _ in range(50):
        s = time.perf_counter_ns()
        B_unique.clean(yv_unique)
        lat_bu.append(time.perf_counter_ns() - s)
    pv_unique = B_unique.clean(yv_unique)
    B_unique.solve_yield(pv_unique)  # warm
    lat_byu = []
    yy_u = None
    for _ in range(25):
        s = time.perf_counter_ns()
        yy_u = B_unique.solve_yield(pv_unique)
        lat_byu.append(time.perf_counter_ns() - s)

    res["unique_instruments"] = {
        "unique_bonds": n_build,
        "scalar_price_us": res["scalar_price_us"],
        "scalar_price_per_sec": res["scalar_price_per_sec"],
        "scalar_yield_solve_us": _quantiles_us(lat_sy),
        "scalar_yield_solves_per_sec": res["scalar_yield_solves_per_sec"],
        "batch_call_us": _quantiles_us(lat_bu),
        "batch_price_per_sec": n_build / (statistics.mean(lat_bu) / 1e9),
        "batch_yield_solve_call_us": _quantiles_us(lat_byu),
        "batch_yield_solves_per_sec": n_build / (statistics.mean(lat_byu) / 1e9),
        "batch_yield_roundtrip_max_abs_err": float(np.max(np.abs(yy_u - yv_unique))),
    }

    # 3. Repeated portfolio repricing (20k portfolio tiled to n_batch = 1M ops; scalar 5x = 100k ops)
    lat_sr = []
    for _ in range(5):
        for b, y in zip(fbs, ys):
            s = time.perf_counter_ns()
            fast.clean_from_yield(b, y)
            lat_sr.append(time.perf_counter_ns() - s)

    base = fbs * (n_batch // len(fbs) + 1)
    base = base[:n_batch]
    B = fast.Batch(base)
    yv = np.array((ys * (n_batch // len(ys) + 1))[:n_batch], dtype=np.float64)
    B.clean(yv)  # warm
    lat_br = []
    for _ in range(25):
        s = time.perf_counter_ns()
        B.clean(yv)
        lat_br.append(time.perf_counter_ns() - s)
    res["batch_price_per_sec"] = n_batch / (statistics.mean(lat_br) / 1e9)

    pv = B.clean(yv)
    B2 = fast.Batch(base[:200_000])
    B2.solve_yield(pv[:200_000])  # warm
    lat_byr = []
    yy = None
    for _ in range(20):
        s = time.perf_counter_ns()
        yy = B2.solve_yield(pv[:200_000])
        lat_byr.append(time.perf_counter_ns() - s)
    res["batch_yield_solves_per_sec"] = 200_000 / (statistics.mean(lat_byr) / 1e9)
    res["batch_yield_roundtrip_max_abs_err"] = float(np.max(np.abs(yy - yv[:200_000])))

    res["repeated_portfolio_repricing"] = {
        "portfolio_bonds": n_build,
        "scalar_ops": len(lat_sr),
        "scalar_price_us": _quantiles_us(lat_sr),
        "scalar_price_per_sec": 1e6 / statistics.mean(l / 1000.0 for l in lat_sr),
        "batch_ops": n_batch,
        "batch_call_us": _quantiles_us(lat_br),
        "batch_price_per_sec": res["batch_price_per_sec"],
        "batch_yield_solve_ops": 200_000,
        "batch_yield_solve_call_us": _quantiles_us(lat_byr),
        "batch_yield_solves_per_sec": res["batch_yield_solves_per_sec"],
    }

    batch_1m_bytes = sum(
        arr.nbytes for arr in (B.f, B.w, B.a1, B.cr, B.m, B.R, B.acc, B._lo_floor)
    )
    del B, B2, B_unique, base, pv, yv

    # 4. Single-threaded vs parallel (ProcessPoolExecutor) comparison on cold build + scalar repricing
    workers = min(4, os.cpu_count() or 1)
    if workers > 1 and n_build >= 1000:
        chunk_sz = max(1, (n_build + workers - 1) // workers)
        build_chunks = [(bonds[i:i + chunk_sz], settle) for i in range(0, n_build, chunk_sz)]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            # Warm worker processes before timing pure execution vs IPC
            list(ex.map(_parallel_build_chunk, [(bonds[:10], settle)] * workers))
            t0 = time.perf_counter()
            par_fls = [fl for part in ex.map(_parallel_build_chunk, build_chunks) for fl in part]
            dt_par_build = time.perf_counter() - t0
            assert len(par_fls) == n_build

            scalar_chunks = [(fbs[i:i + chunk_sz], ys[i:i + chunk_sz]) for i in range(0, n_build, chunk_sz)]
            t0 = time.perf_counter()
            par_prices = [p for part in ex.map(_parallel_scalar_chunk, scalar_chunks) for p in part]
            dt_par_scalar = time.perf_counter() - t0
            assert len(par_prices) == n_build
        res["parallel"] = {
            "workers": workers,
            "cold_build_ops": n_build,
            "cold_build_per_sec_single_thread": n_build / (res["build_us_per_bond"] * n_build / 1e6),
            "cold_build_per_sec_parallel": n_build / dt_par_build,
            "cold_build_speedup": (res["build_us_per_bond"] * n_build / 1e6) / dt_par_build,
            "scalar_price_ops": n_build,
            "scalar_price_per_sec_parallel_with_ipc": n_build / dt_par_scalar,
        }

    # Measure allocation footprint in a clean pass after timed loops
    _cached_schedule.cache_clear()
    tracemalloc.start()
    bonds_mem = synth_bonds(n_build, seed, settle)
    fls_mem = [remaining_flows(b, settle) for b in bonds_mem]
    fbs_mem = [fast.FastBond.from_flows(f) for f in fls_mem]
    B_mem = fast.Batch((fbs_mem * (n_batch // len(fbs_mem) + 1))[:n_batch])
    curr_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del bonds_mem, fls_mem, fbs_mem, B_mem

    res["memory"] = {
        "tracemalloc_current_mb": curr_bytes / (1024.0 * 1024.0),
        "tracemalloc_peak_mb": peak_bytes / (1024.0 * 1024.0),
        "batch_1m_arrays_mb": batch_1m_bytes / (1024.0 * 1024.0),
        "process_max_rss_mb": _max_rss_mb(),
    }

    # 4. Parity audit vs 50-digit reference (random subset, includes all conventions)
    idx = random.Random(seed + 2).sample(range(len(fbs)), n_parity)
    worst_p = worst_r = 0.0
    for i in idx:
        yref = Decimal(repr(ys[i]))
        pr = float(reference.clean_price(fls[i], yref))
        worst_p = max(worst_p, abs(pr - fast.clean_from_yield(fbs[i], ys[i])) / max(1.0, abs(pr)))
        rr, rf = reference.risk(fls[i], yref), fast.risk(fbs[i], ys[i])
        worst_r = max(worst_r, *(abs(float(rr[k]) - rf[k]) / max(1.0, abs(float(rr[k]))) for k in rr))
    res["parity_samples"] = n_parity
    res["parity_max_rel_err_price"] = worst_p
    res["parity_max_rel_err_risk"] = worst_r
    return res
