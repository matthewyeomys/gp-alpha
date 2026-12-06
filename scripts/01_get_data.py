import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pandas as pd
from src.utils import load_config
from src.data import download_prices, to_panels, clean_panels, add_returns, add_features, save_panels

universe = None
if Path("universe.csv").exists():
    universe = pd.read_csv("universe.csv")["ticker"].tolist()
    print(f"Using frozen universe: {len(universe)} tickers from universe.csv")
else:
    print("No universe.csv: selecting tickers by missing-data rule")

cfg = load_config()
d = cfg["data"]

raw = download_prices(d["tickers"], d["start"], d["end"], d["raw_dir"])
panels = to_panels(raw)
panels, dropped = clean_panels(panels, d["max_missing_frac"], universe = universe)
panels = add_returns(panels)
panels = add_features(panels)
save_panels(panels, d["processed_dir"])

print(f"Dropped {len(dropped)} tickers: {dropped}")
print(f"Saved {len(panels)} panels of shape {panels['close'].shape}")