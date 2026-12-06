import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.utils import load_config
from src.data import download_prices, to_panels, clean_panels, add_returns, save_panels

cfg = load_config()
d = cfg["data"]

raw = download_prices(d["tickers"], d["start"], d["end"], d["raw_dir"])
panels = to_panels(raw)
panels, dropped = clean_panels(panels, d["max_missing_frac"])
panels = add_returns(panels)
save_panels(panels, d["processed_dir"])

print(f"Dropped {len(dropped)} tickers: {dropped}")
print(f"Saved {len(panels)} panels of shape {panels['close'].shape}")