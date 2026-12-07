"""Orthogonal alpha search: can evolution find signals beyond intraday reversal?

Run from the project root:
    caffeinate -i uv run python scripts/07_orthogonal_gp.py
    uv run python scripts/07_orthogonal_gp.py --smoke      # tiny run to check it works

Fitness scores only the part of each formula's signal that is NOT explained by the
reference signal (high + low) / close (see src.fitness.neutralize). Rediscovering
reversal therefore earns nothing.

Grid: pset (basic, extended) x seed, complexity penalty 0.0002, 1-day target.
TRAIN and VALIDATION only; the test (2021 to 2025) and holdout (2026) are untouched.
"""
import os, sys, itertools, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import pandas as pd
from src.utils import load_config, get_split
from src.data import load_panels
from src.fitness import fitness, neutralize, daily_ic
from src.evolve import build_pset, make_toolbox, run_tracked, inputs_for

SMOKE = "--smoke" in sys.argv
PSETS = ["basic", "extended"]
SEEDS = [42] if SMOKE else [42, 7, 123]
COMPLEXITY = 0.0002
OUT = "results/orthogonal_smoke" if SMOKE else "results/orthogonal"
MAX_WORKERS = max(1, (os.cpu_count() or 2) - 1)


def reference(d):
    """The signal to be orthogonal to: where the close sits in today's range."""
    return (d["high"] + d["low"]) / d["close"]


def load_data(cfg, names):
    """Train/validation panels; last row of each split dropped (its forward
    return reaches into the next period)."""
    panels = load_panels(cfg["data"]["processed_dir"])
    keys = sorted(set(names) | {"fwd_returns", "high", "low", "close", "overnight"})
    train = {k: get_split(panels[k], cfg, "train").iloc[:-1] for k in keys}
    val = {k: get_split(panels[k], cfg, "validation").iloc[:-1] for k in keys}
    return train, val


def run_one(kind, seed):
    cfg = load_config()
    cfg["gp"].update(complexity_penalty=COMPLEXITY, seed=seed, turnover_penalty=0.0)
    if SMOKE:
        cfg["gp"].update(population=20, generations=2)
    names = inputs_for(kind)
    train, val = load_data(cfg, names)
    pset = build_pset(kind)
    assert pset.arguments == names, "pset inputs and panel order must match"

    tb = make_toolbox(pset, [train[k] for k in names], train["fwd_returns"], cfg,
                      train_ref=reference(train))
    _, hof, hist = run_tracked(tb, cfg, [val[k] for k in names], val["fwd_returns"],
                               verbose=False, val_fwd1=val["fwd_returns"],
                               val_ref=reference(val))
    hist.to_csv(f"{OUT}/{kind}_seed{seed}.csv", index=False)

    # how similar is the final formula to the reference? (validation, rank correlation)
    with np.errstate(all="ignore"):
        sig = tb.compile(expr=hof[0])(*[val[k] for k in names]).replace([np.inf, -np.inf], np.nan)
    return daily_ic(sig, reference(val)).mean()


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = list(itertools.product(PSETS, SEEDS))
    print(f"{len(jobs)} runs on {MAX_WORKERS} cores{' (SMOKE TEST)' if SMOKE else ''}")

    sims, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(run_one, *j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            kind, seed = futures[fut]
            try:
                sims[(kind, seed)] = fut.result()
                print(f"[{i}/{len(jobs)}] done  {kind} seed={seed}  ({time.time() - t0:.0f}s)")
            except Exception as e:
                print(f"[{i}/{len(jobs)}] FAILED {kind} seed={seed}: {e!r}")

    # hand-picked benchmark from the screen: overnight reversal beyond the reference
    cfg = load_config()
    _, val = load_data(cfg, [])
    bench = fitness(neutralize(-val["overnight"], reference(val)), val["fwd_returns"])

    rows = []
    for kind, seed in jobs:
        path = f"{OUT}/{kind}_seed{seed}.csv"
        if not os.path.exists(path):
            continue
        last = pd.read_csv(path).iloc[-1]
        rows.append({"pset": kind, "seed": seed,
                     "train_orth_ic": last["train"], "val_orth_ic": last["val"],
                     "val_raw_ic": last["val_raw"],
                     "sim_to_ref": sims.get((kind, seed), np.nan),
                     "size": last["size"], "formula": last["formula"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(f"{OUT}/summary.csv", index=False)

    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90)
    print(f"\nbenchmark: -overnight beyond reference (val orthogonal IC): {bench:.4f}")
    print(summary.groupby("pset")[["train_orth_ic", "val_orth_ic", "val_raw_ic", "sim_to_ref", "size"]]
          .mean().round(4))
    print()
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
