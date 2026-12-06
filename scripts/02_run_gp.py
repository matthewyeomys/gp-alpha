"""Penalty x seed sweep, run in parallel across CPU cores.

Run from the project root:
    caffeinate -i uv run python scripts/02_run_gp.py

Each (penalty, seed) run is independent, so several run at once, one per core.
Each run is saved to results/sweep/pen<penalty>_seed<seed>.csv as soon as it
finishes, so the script can be stopped and restarted without redoing runs.
"""
import os, sys, copy, itertools, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[1]   # gp-alpha/
sys.path.insert(0, str(ROOT))                # so "import src" works
os.chdir(ROOT)                               # so config.yaml and data/ paths work

import pandas as pd
from src.utils import load_config, get_split
from src.data import load_panels
from src.fitness import fitness
from src.evolve import build_pset, make_toolbox, run_tracked, INPUTS

PENALTIES = [0.0, 0.0001, 0.0002, 0.0003, 0.0005]
SEEDS = [42, 7, 123]
OUT = "results/sweep"
MAX_WORKERS = max(1, (os.cpu_count() or 2) - 1)   # leave one core free


def load_data(cfg):
    """Train and validation inputs. Last row of each split dropped (its forward
    return reaches into the next period)."""
    panels = load_panels(cfg["data"]["processed_dir"])
    keys = INPUTS + ["fwd_returns"]
    train = {k: get_split(panels[k], cfg, "train").iloc[:-1] for k in keys}
    val = {k: get_split(panels[k], cfg, "validation").iloc[:-1] for k in keys}
    return train, val


def run_one(p, seed):
    """One complete GP run in its own process. Loads its own data, so nothing
    large has to be sent between processes; returns only the small history."""
    cfg = load_config()
    cfg["gp"]["complexity_penalty"] = p
    cfg["gp"]["seed"] = seed
    train, val = load_data(cfg)
    pset = build_pset()
    tb = make_toolbox(pset, [train[k] for k in INPUTS], train["fwd_returns"], cfg)
    _, _, hist = run_tracked(tb, cfg, [val[k] for k in INPUTS], val["fwd_returns"], verbose=False)
    path = f"{OUT}/pen{p}_seed{seed}.csv"
    hist.to_csv(path, index=False)
    return p, seed, path


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = list(itertools.product(PENALTIES, SEEDS))
    todo = [(p, s) for p, s in jobs if not os.path.exists(f"{OUT}/pen{p}_seed{s}.csv")]
    print(f"{len(jobs) - len(todo)} runs already done, {len(todo)} to run on {MAX_WORKERS} cores")

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(run_one, p, s): (p, s) for p, s in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            p, s = futures[fut]
            try:
                fut.result()
                print(f"[{i}/{len(todo)}] done  penalty={p} seed={s}  ({time.time() - t0:.0f}s)")
            except Exception as e:
                print(f"[{i}/{len(todo)}] FAILED penalty={p} seed={s}: {e!r}")

    # summary over every finished run
    cfg = load_config()
    _, val = load_data(cfg)
    bench_val = fitness(-val["returns"], val["fwd_returns"])
    rows = []
    for p, s in jobs:
        path = f"{OUT}/pen{p}_seed{s}.csv"
        if not os.path.exists(path):
            continue
        last = pd.read_csv(path).iloc[-1]
        rows.append({"penalty": p, "seed": s,
                     "train_ic": last["train"], "val_ic": last["val"],
                     "val_minus_bench": last["val"] - bench_val,
                     "size": last["size"], "formula": last["formula"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(f"{OUT}/summary.csv", index=False)
    print(f"\nbenchmark (val): {bench_val:.4f}")
    print(summary.groupby("penalty")[["val_ic", "val_minus_bench", "size"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":   # required: worker processes re-import this file
    main()
