"""Final evaluation: backtest the frozen formula and the benchmark in every period.

Run from the project root:
    uv run python scripts/03_evaluate.py

The formula below is FROZEN: it was chosen using train and validation only
(the most frequent result of the penalty sweep). The test period is reported
once; do not change the formula or settings after looking at test results.
"""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import matplotlib
matplotlib.use("Agg")                      # save charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import load_config, get_split
from src.data import load_panels
from src.fitness import fitness
from src.backtest import backtest, summarize

FORMULA_TEXT = "div(add(high, low), close)"   # frozen final formula


def signals(p):
    return {
        "gp: (high+low)/close": (p["high"] + p["low"]) / p["close"],
        "benchmark: -returns": -p["returns"],
    }


def main():
    cfg = load_config()
    bt_cfg = cfg["backtest"]
    panels = load_panels(cfg["data"]["processed_dir"])
    os.makedirs("results", exist_ok=True)

    sigs = signals(panels)
    rows, curves = [], {}
    for period in ["train", "validation", "test"]:
        # last row dropped: its forward return reaches into the next period
        fwd = get_split(panels["fwd_returns"], cfg, period).iloc[:-1]
        for name, sig in sigs.items():
            s = sig.loc[fwd.index]
            ic = fitness(s, fwd)
            for delay in [0, 1]:
                bt = backtest(s, fwd, bt_cfg["quantile"], bt_cfg["cost_bps"], delay=delay)
                rows.append({"period": period, "signal": name, "delay": delay, "ic": ic, **summarize(bt)})
                if period == "test" and delay == 0:
                    curves[name] = bt

    table = pd.DataFrame(rows)
    table.to_csv("results/backtest_summary.csv", index=False)

    pd.set_option("display.width", 200)
    show = table.copy()
    for c in ["gross_ann_return", "net_ann_return", "net_max_drawdown", "ann_vol", "avg_daily_turnover"]:
        show[c] = (show[c] * 100).round(1).astype(str) + "%"
    for c in ["ic", "gross_sharpe", "net_sharpe", "breakeven_cost_bps"]:
        show[c] = show[c].round(3 if c == "ic" else 2)
    print(f"Frozen formula: {FORMULA_TEXT}")
    print(f"Long top / short bottom {bt_cfg['quantile']:.0%}, costs {bt_cfg['cost_bps']} bps per unit turnover\n")
    print(show.to_string(index=False))

    # test-period equity curves, gross and net
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (name, bt) in enumerate(curves.items()):
        ax.plot((1 + bt["gross"]).cumprod(), c=f"C{i}", ls="--", alpha=0.6, label=f"{name} (gross)")
        ax.plot((1 + bt["net"]).cumprod(), c=f"C{i}", label=f"{name} (net of costs)")
    ax.axhline(1, c="grey", lw=0.8)
    ax.set_title("Test period (2021 to 2025): growth of $1, long-short, delay 0")
    ax.set_ylabel("value of $1"); ax.legend(); fig.tight_layout()
    fig.savefig("results/test_equity.png", dpi=150)
    print("\nSaved results/backtest_summary.csv and results/test_equity.png")


if __name__ == "__main__":
    main()
