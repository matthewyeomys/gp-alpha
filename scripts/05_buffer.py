"""Buffered portfolio experiment: can holding positions longer make reversal tradeable?

Run from the project root:
    uv run python scripts/05_buffer.py

Signal: the frozen formula (high + low) / close. Enter the top/bottom 20%; exit only
when a stock leaves the top/bottom `exit` fraction. Pre-chosen setting: exit = 0.4.
The other exit levels are a sensitivity check, not a search. TRAIN and VALIDATION only:
the 2021 to 2025 test set has already been seen.
"""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pandas as pd
from src.utils import load_config, get_split
from src.data import load_panels
from src.backtest import backtest, summarize

PRIMARY_EXIT = 0.4
EXITS = [0.2, 0.3, 0.4, 0.5]          # 0.2 = no buffer (the original portfolio)


def main():
    cfg = load_config()
    q, cost = cfg["backtest"]["quantile"], cfg["backtest"]["cost_bps"]
    p = load_panels(cfg["data"]["processed_dir"])
    signal = (p["high"] + p["low"]) / p["close"]

    rows = []
    for period in ["train", "validation"]:
        fwd = get_split(p["fwd_returns"], cfg, period).iloc[:-1]
        sig = signal.loc[fwd.index]
        for ex in EXITS:
            for delay in [0, 1]:
                bt = backtest(sig, fwd, q, cost, delay=delay, exit_quantile=ex)
                rows.append({"period": period, "exit": ex, "delay": delay, **summarize(bt)})

    t = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    t.to_csv("results/buffer_summary.csv", index=False)
    cols = ["period", "exit", "delay", "avg_daily_turnover", "gross_ann_return", "gross_sharpe",
            "net_ann_return", "net_sharpe", "breakeven_cost_bps"]
    pd.set_option("display.width", 200)
    print(f"Signal: (high + low) / close | enter top/bottom {q:.0%} | cost {cost} bps | primary exit {PRIMARY_EXIT}\n")
    print(t[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
