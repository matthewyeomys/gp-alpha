"""Basic vs extended building blocks: does a richer vocabulary find anything new?

Run from the project root:
    caffeinate -i uv run python scripts/06_pset_compare.py

Grid: pset (basic, extended) x seed, complexity penalty 0.0002, 1-day target.
TRAIN and VALIDATION only. The test (2021 to 2025) and holdout (2026) periods
are not touched.

Besides validation IC, it reports how similar each final formula is to known
intraday reversal: the average daily rank correlation between the formula's
signal and -intraday on the validation period. Near 1 = a rediscovery of
reversal; near 0 = genuinely different information.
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
from src.fitness import fitness, daily_ic
from src.evolve import build_pset, make_toolbox, run_tracked, inputs_for

PSETS = ["basic", "extended"]
SEEDS = [42, 7, 123]
COMPLEXITY = 0.0002
OUT = "results/pset_compare"
MAX_WORKERS = max(1, (os.cpu_count() or 2) - 1)


def load_data(cfg, names):
    """Train/validation panels; last row of each split dropped (its forward
    return reaches into the next period)."""
    panels = load_panels(cfg["data"]["processed_dir"])
    keys = sorted(set(names) | {"fwd_returns", "intraday"})
    train = {k: get_split(panels[k], cfg, "train").iloc[:-1] for k in keys}
    val = {k: get_split(panels[k], cfg, "validation").iloc[:-1] for k in keys}
    return train, val


def run_one(kind, seed):
    cfg = load_config()
    cfg["gp"].update(complexity_penalty=COMPLEXITY, seed=seed, turnover_penalty=0.0)
    names = inputs_for(kind)
    train, val = load_data(cfg, names)
    pset = build_pset(kind)
    assert pset.arguments == names, "pset inputs and panel order must match"

    tb = make_toolbox(pset, [train[k] for k in names], train["fwd_returns"], cfg)
    _, hof, hist = run_tracked(tb, cfg, [val[k] for k in names], val["fwd_returns"],
                               verbose=False, val_fwd1=val["fwd_returns"])
    hist.to_csv(f"{OUT}/{kind}_seed{seed}.csv", index=False)

    # similarity of the best formula to intraday reversal (validation period)
    best = hof[0]
    with np.errstate(all="ignore"):
        sig = tb.compile(expr=best)(*[val[k] for k in names]).replace([np.inf, -np.inf], np.nan)
    sim = daily_ic(sig, -val["intraday"]).mean()
    return kind, seed, sim


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = list(itertools.product(PSETS, SEEDS))
    print(f"{len(jobs)} runs on {MAX_WORKERS} cores")

    sims, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(run_one, *j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            kind, seed = futures[fut]
            try:
                _, _, sim = fut.result()
                sims[(kind, seed)] = sim
                print(f"[{i}/{len(jobs)}] done  {kind} seed={seed}  ({time.time() - t0:.0f}s)")
            except Exception as e:
                print(f"[{i}/{len(jobs)}] FAILED {kind} seed={seed}: {e!r}")

    cfg = load_config()
    _, val = load_data(cfg, ["returns"])
    bench_val = fitness(-val["intraday"], val["fwd_returns"])

    rows = []
    for kind, seed in jobs:
        path = f"{OUT}/{kind}_seed{seed}.csv"
        if not os.path.exists(path):
            continue
        last = pd.read_csv(path).iloc[-1]
        rows.append({"pset": kind, "seed": seed, "train_ic": last["train"], "val_ic": last["val"],
                     "val_minus_bench": last["val"] - bench_val,
                     "sim_to_reversal": sims.get((kind, seed), np.nan),
                     "val_net_sharpe": last["val_net_sharpe"],
                     "size": last["size"], "formula": last["formula"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(f"{OUT}/summary.csv", index=False)

    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90)
    print(f"\nbenchmark -intraday (val IC): {bench_val:.4f}")
    print(summary.groupby("pset")[["train_ic", "val_ic", "val_minus_bench", "sim_to_reversal", "size"]]
          .mean().round(4))
    print()
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
