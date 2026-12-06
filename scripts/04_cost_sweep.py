"""Cost-aware sweep: does rewarding low turnover / longer horizons give tradeable signals?

Run from the project root (after rerunning 01_get_data.py so fwd_returns_5 exists):
    caffeinate -i uv run python scripts/04_cost_sweep.py

Grid: target horizon (1 or 5 days) x turnover penalty x seed, complexity penalty fixed
at 0.0002 (the knee from the penalty sweep). Evaluated on TRAIN and VALIDATION only.
The 2021 to 2025 test set has already been looked at, so it must not be used to pick
between these variants. A fresh holdout is needed for the final verdict.
"""
import os, sys, itertools, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pandas as pd
from src.utils import load_config, get_split
from src.data import load_panels
from src.evolve import build_pset, make_toolbox, run_tracked, INPUTS

HORIZONS = [1, 5]
TURNOVER_PENALTIES = [0.0, 0.005, 0.01, 0.02]
SEEDS = [42, 7, 123]
COMPLEXITY = 0.0002
OUT = "results/cost_sweep"
MAX_WORKERS = max(1, (os.cpu_count() or 2) - 1)


def target_key(h):
    return "fwd_returns" if h == 1 else f"fwd_returns_{h}"


def load_data(cfg, h):
    """Train/validation data for horizon h. The last h rows of each split are dropped:
    their h-day forward returns reach into the next period."""
    panels = load_panels(cfg["data"]["processed_dir"])
    keys = INPUTS + ["fwd_returns", target_key(h)]
    train = {k: get_split(panels[k], cfg, "train").iloc[:-h] for k in keys}
    val = {k: get_split(panels[k], cfg, "validation").iloc[:-h] for k in keys}
    return train, val


def run_one(h, lam, seed):
    cfg = load_config()
    cfg["gp"].update(target_horizon=h, turnover_penalty=lam, complexity_penalty=COMPLEXITY, seed=seed)
    train, val = load_data(cfg, h)
    tb = make_toolbox(build_pset(), [train[k] for k in INPUTS], train[target_key(h)], cfg)
    _, _, hist = run_tracked(tb, cfg, [val[k] for k in INPUTS], val[target_key(h)],
                             verbose=False, val_fwd1=val["fwd_returns"])
    hist.to_csv(f"{OUT}/h{h}_to{lam}_seed{seed}.csv", index=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = list(itertools.product(HORIZONS, TURNOVER_PENALTIES, SEEDS))
    path = lambda h, l, s: f"{OUT}/h{h}_to{l}_seed{s}.csv"
    todo = [j for j in jobs if not os.path.exists(path(*j))]
    print(f"{len(jobs) - len(todo)} runs already done, {len(todo)} to run on {MAX_WORKERS} cores")

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(run_one, *j): j for j in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            h, l, s = futures[fut]
            try:
                fut.result()
                print(f"[{i}/{len(todo)}] done  h={h} turnover_penalty={l} seed={s}  ({time.time() - t0:.0f}s)")
            except Exception as e:
                print(f"[{i}/{len(todo)}] FAILED h={h} turnover_penalty={l} seed={s}: {e!r}")

    rows = []
    for h, l, s in jobs:
        if os.path.exists(path(h, l, s)):
            last = pd.read_csv(path(h, l, s)).iloc[-1]
            rows.append({"horizon": h, "turnover_penalty": l, "seed": s,
                         "val_ic": last["val"], "val_turnover": last["val_turnover"],
                         "val_net_sharpe": last["val_net_sharpe"],
                         "size": last["size"], "formula": last["formula"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(f"{OUT}/summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.groupby(["horizon", "turnover_penalty"])
          [["val_ic", "val_turnover", "val_net_sharpe", "size"]].mean().round(4))


if __name__ == "__main__":
    main()
