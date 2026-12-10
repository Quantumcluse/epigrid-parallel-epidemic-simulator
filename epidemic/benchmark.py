"""
Performance evaluation: speedup, efficiency, Karp-Flatt serial fraction,
throughput, and a correctness check against the sequential engine.

    python -m epidemic.benchmark --size 2000 --steps 30 --workers 1 2 4 6
    python -m epidemic.benchmark --scaling weak      # weak-scaling experiment

Writes results/benchmark_<timestamp>.csv and .png (speedup/efficiency charts).
"""
from __future__ import annotations

import argparse
import csv
import os
import time

from .engines import ENGINES, create_engine
from .model import Params, checksum


def time_engine(key, P, workers, steps, warmup=2):
    t_setup = time.perf_counter()
    eng = create_engine(key, P, workers)
    setup = time.perf_counter() - t_setup
    try:
        eng.step(warmup)                    # JIT / caches / page faults
        t0 = time.perf_counter()
        eng.step(steps)
        elapsed = time.perf_counter() - t0
        return {"time": elapsed, "setup": setup, "checksum": checksum(eng.grid()),
                "workers": eng.workers, "counts": eng.counts().tolist()}
    finally:
        eng.close()


def karp_flatt(speedup, p):
    if p <= 1 or speedup <= 0:
        return None
    return (1 / speedup - 1 / p) / (1 - 1 / p)


def run_benchmark(size=1500, steps=30, engines=None, worker_counts=(1, 2, 4),
                  seed=42, scaling="strong", progress=None, cancel=None):
    """Strong scaling: fixed grid, more workers.
    Weak scaling: grid rows grow with the worker count (constant work per worker)."""
    engines = [e for e in (engines or list(ENGINES)) if ENGINES[e].available()[0]]
    plan = []
    for key in engines:
        ws = worker_counts if ENGINES[key].parallel else [1]
        plan += [(key, w) for w in ws]
    if scaling == "weak":
        # sequential baseline needed per problem size
        plan = [("sequential", w) for w in worker_counts] + \
               [(k, w) for k, w in plan if k != "sequential"]
    elif "sequential" not in engines:
        plan = [("sequential", 1)] + plan

    results, base, one = [], {}, {}
    for i, (key, w) in enumerate(plan):
        if cancel and cancel():
            break
        H = size * w if scaling == "weak" else size
        P = Params(width=size, height=H, seed=seed)
        if progress:
            progress(i, len(plan), f"{ENGINES[key].label} · {w} worker(s) · {H}x{size}")
        r = time_engine(key, P, w, steps)
        if key == "sequential":
            base[H] = r
        ref = base.get(H)
        cells = P.width * P.height * steps
        row = {
            "engine": key, "label": ENGINES[key].label, "workers": r["workers"],
            "grid": f"{H}x{size}", "steps": steps,
            "time_s": round(r["time"], 4), "setup_s": round(r["setup"], 3),
            "ms_per_step": round(1000 * r["time"] / steps, 2),
            "mcells_per_s": round(cells / r["time"] / 1e6, 2),
            "checksum": r["checksum"],
            "correct": (ref is None) or (r["checksum"] == ref["checksum"]),
        }
        p = r["workers"]
        if ref:
            # absolute speedup vs the sequential NumPy baseline (in weak scaling the
            # baseline runs on the SAME larger grid -> scaled speedup, Gustafson)
            row["speedup"] = round(ref["time"] / r["time"], 3)
        # relative speedup vs the same engine with 1 worker -> efficiency, Karp-Flatt
        if scaling == "strong":
            if p == 1:
                one[key] = r["time"]
            if key in one:
                rel = one[key] / r["time"]
                row["rel_speedup"] = round(rel, 3)
                row["efficiency"] = round(rel / p, 3)
                kf = karp_flatt(rel, p)
                row["serial_fraction"] = round(kf, 4) if kf is not None else None
        else:  # weak: efficiency = T(1 worker, 1 unit) / T(p workers, p units)
            if p == 1:
                one[key] = r["time"]
            if key in one:
                row["efficiency"] = round(one[key] / r["time"], 3)
        results.append(row)
    if progress:
        progress(len(plan), len(plan), "done")
    return results


def save_results(results, outdir="results", tag=""):
    os.makedirs(outdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(outdir, f"benchmark{tag}_{stamp}.csv")
    keys = sorted({k for r in results for k in r}, key=lambda k: list(results[0]).index(k)
                  if k in results[0] else 99)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(results)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
        engines = [k for k in dict.fromkeys(r["engine"] for r in results) if k != "sequential"]
        maxp = max(r["workers"] for r in results)
        for k in engines:
            rs = [r for r in results if r["engine"] == k and "speedup" in r]
            if not rs:
                continue
            a1.plot([r["workers"] for r in rs], [r["speedup"] for r in rs], "o-", label=rs[0]["label"])
            a2.plot([r["workers"] for r in rs], [r["efficiency"] for r in rs], "o-", label=rs[0]["label"])
        a1.plot([1, maxp], [1, maxp], "k--", lw=1, label="ideal (linear)")
        a1.set(xlabel="workers", ylabel="speedup vs sequential", title="Speedup")
        a2.axhline(1, color="k", ls="--", lw=1)
        a2.set(xlabel="workers", ylabel="efficiency = S/p", title="Parallel efficiency", ylim=(0, 1.3))
        for a in (a1, a2):
            a.grid(alpha=.3)
        a1.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(path.replace(".csv", ".png"), dpi=130)
    except Exception as e:  # pragma: no cover
        print("chart skipped:", e)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, os.cpu_count() or 4])
    ap.add_argument("--engines", nargs="+", default=None, choices=list(ENGINES))
    ap.add_argument("--scaling", choices=["strong", "weak"], default="strong")
    args = ap.parse_args()
    ws = sorted(set(args.workers))
    res = run_benchmark(args.size, args.steps, args.engines, ws, scaling=args.scaling,
                        progress=lambda i, n, m: print(f"[{i}/{n}] {m}", flush=True))
    print()
    nan = float("nan")
    hdr = (f"{'engine':18s}{'p':>3s}{'grid':>12s}{'ms/step':>10s}{'Mcell/s':>9s}"
           f"{'vs seq':>8s}{'vs p=1':>8s}{'eff':>7s}{'KF e':>8s}  ok")
    print(hdr)
    print("-" * len(hdr))
    for r in res:
        kf = r.get("serial_fraction")
        print(f"{r['engine']:18s}{r['workers']:>3d}{r['grid']:>12s}{r['ms_per_step']:>10.1f}"
              f"{r['mcells_per_s']:>9.1f}{r.get('speedup', nan):>8.2f}{r.get('rel_speedup', nan):>8.2f}"
              f"{r.get('efficiency', nan):>7.2f}{(kf if kf is not None else nan):>8.3f}"
              f"  {'yes' if r['correct'] else 'NO'}")
    print("\nsaved:", save_results(res, tag="_" + args.scaling))


if __name__ == "__main__":
    main()
