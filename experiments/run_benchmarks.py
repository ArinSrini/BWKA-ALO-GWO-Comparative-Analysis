"""Run the benchmark study and save every run.

Examples
--------
Paper protocol (D = 30, 30 agents, 500 iterations, 30 independent runs)::

    python experiments/run_benchmarks.py --suite standard --out results/standard

Robustness study with the optimum moved away from the origin::

    python experiments/run_benchmarks.py --suite shifted --out results/shifted

Quick smoke test::

    python experiments/run_benchmarks.py --runs 2 --iters 50 --functions F1 F10 --out /tmp/smoke

Outputs (in ``--out``):

* ``runs.csv``    one row per (function, algorithm, run): final best fitness,
                  function evaluations, wall time, hybrid switch iteration
* ``curves.npz``  best-so-far curve of every run, key ``"F1|BWKA"`` ->
                  array ``(runs, iters)``; ``"F1|BWKA|nfe"`` -> NFE axis
* ``config.json`` the exact settings, seeds and shift vectors used
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from metaheuristics import ALGORITHMS, BENCHMARKS, get_function  # noqa: E402
from metaheuristics.bwka import bwka  # noqa: E402

VARIANTS = dict(ALGORITHMS)
VARIANTS["BWKA-vector"] = partial(bwka, cauchy="vector")

SUITE_ID = {"standard": 1, "shifted": 2}


def shift_vector(fname: str, dim: int) -> np.ndarray:
    """Fixed random optimum location inside the central 60 % of the box."""
    b = BENCHMARKS[fname]
    idx = list(BENCHMARKS).index(fname)
    rng = np.random.default_rng(2025 + idx)
    return rng.uniform(0.6 * b.lb, 0.6 * b.ub, dim)


def seed_for(suite: str, fname: str, run: int) -> int:
    # Same seed for every algorithm on a given (function, run): common random numbers
    return 100_000 * SUITE_ID[suite] + 1_000 * list(BENCHMARKS).index(fname) + run


def one_run(suite, fname, alg, run, dim, pop, iters):
    shift = shift_vector(fname, dim) if suite == "shifted" else None
    lb, ub, d, fobj = get_function(fname, dim, shift=shift)
    seed = seed_for(suite, fname, run)
    t0 = time.perf_counter()
    res = VARIANTS[alg](pop, iters, lb, ub, d, fobj, seed=seed)
    dt = time.perf_counter() - t0
    return dict(suite=suite, function=fname, algorithm=alg, run=run, seed=seed,
                best=float(res.best_fitness), nfe=int(res.nfe[-1]), time_s=dt,
                switch_iter=res.info.get("switch_iter", ""),
                switch_reason=res.info.get("switch_reason", "")), \
        res.curve.astype(np.float64), res.nfe.astype(np.int32)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=list(SUITE_ID), default="standard")
    ap.add_argument("--algorithms", nargs="+", default=["BWKA", "GWO", "ALO", "PSO", "BWKA-PSO"],
                    choices=list(VARIANTS))
    ap.add_argument("--functions", nargs="+", default=list(BENCHMARKS), choices=list(BENCHMARKS))
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--pop", type=int, default=30)
    ap.add_argument("--dim", type=int, default=30)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    tasks = [(args.suite, f, a, r, args.dim, args.pop, args.iters)
             for f in args.functions for a in args.algorithms for r in range(args.runs)]
    # Longest jobs (ALO) first for better load balancing
    tasks.sort(key=lambda t: t[2] != "ALO")

    rows, curves, nfes = [], {}, {}
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one_run, *t) for t in tasks]
        for k, fut in enumerate(as_completed(futs), 1):
            row, curve, nfe = fut.result()
            rows.append(row)
            key = f"{row['function']}|{row['algorithm']}"
            curves.setdefault(key, {})[row["run"]] = curve
            nfes[key] = nfe
            if k % 50 == 0 or k == len(futs):
                print(f"[{k}/{len(futs)}] {time.time() - t_start:6.0f}s", flush=True)

    rows.sort(key=lambda r: (list(BENCHMARKS).index(r["function"]), r["algorithm"], r["run"]))
    import csv
    with open(os.path.join(args.out, "runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    arrays = {}
    for key, d in curves.items():
        arrays[key] = np.stack([d[r] for r in sorted(d)])
        arrays[key + "|nfe"] = nfes[key]
    np.savez_compressed(os.path.join(args.out, "curves.npz"), **arrays)

    config = vars(args) | {
        "seeds": "100000*suite_id + 1000*function_index + run (shared across algorithms)",
        "numpy": np.__version__,
    }
    if args.suite == "shifted":
        config["shifts"] = {f: shift_vector(f, args.dim).round(6).tolist() for f in args.functions}
    with open(os.path.join(args.out, "config.json"), "w") as fh:
        json.dump(config, fh, indent=2)
    print(f"done in {time.time() - t_start:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
