import os
import pandas as pd
import yfinance as yf

FIELDS = ["open", "high", "low", "close", "volume"]

def download_prices(tickers, start, end, raw_dir = "data/raw", force = False) -> pd.DataFrame:
    """Download daily OHLCV for all tickers, caching the result in raw_dir."""
    path = os.path.join(raw_dir, f"prices_{start}_{end}.parquet")

    if os.path.exists(path) and not force:
        return pd.read_parquet(path)

    raw = yf.download(
        tickers,
        start = start,
        end = end,
        auto_adjust = True,
        group_by = "column",
        progress = True,
        threads = True,
    )

    close = raw["Close"]
    failed = close.columns[close.isna().all()].tolist()
    if failed:
        print(f"Warning: no data for {failed}")

    os.makedirs(raw_dir, exist_ok = True)
    raw.to_parquet(path)
    return raw

def to_panels(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """ Split the raw download into {field: date x ticker DataFrame}. """
    return {f: raw[f.capitalize()].sort_index(axis = 1) for f in FIELDS}

def clean_panels(
        panels: dict[str, pd.DataFrame],
        max_missing_frac: float = 0.05,
        ffill_limit: int = 5,
        universe = None
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """ Clean OHLCV panels. """
    close = panels["close"]

    if universe is not None:
        keep = pd.Index(sorted(universe))
        missing = keep.difference(close.columns)
        if len(missing):
            raise ValueError(f"universe tickers missing from download: {list(missing)}")
        dropped = sorted(close.columns.difference(keep))
    else:
        missing_frac = close.isna().mean()
        dropped = missing_frac[missing_frac > max_missing_frac].index.tolist()
        keep = close.columns.difference(dropped)

    cleaned = {f: p[keep] for f, p in panels.items()}

    has_data = cleaned["close"].notna().any(axis = 1)
    cleaned = {f: p.loc[has_data] for f, p in cleaned.items()}

    for f in ["open", "high", "low", "close"]:
        cleaned[f] = cleaned[f].ffill(limit = ffill_limit)

    return cleaned, dropped

def add_returns(panels: dict[str, pd.DataFrame], horizons=(5,)) -> dict[str, pd.DataFrame]:
    """Add daily returns and forward returns.

    returns[t]         = close[t] / close[t - 1] - 1   (known at close of day t)
    fwd_returns[t]     = close[t + 1] / close[t] - 1   (known only at close of day t + 1)
    fwd_returns_h[t]   = close[t + h] / close[t] - 1   (h-day forward return, for each h in horizons)

    fwd_* panels are answer keys: used to score signals, never as inputs to them.
    """
    out = dict(panels)
    close = panels["close"]

    out["returns"] = close.pct_change(fill_method=None)
    out["fwd_returns"] = out["returns"].shift(-1)          # pull tomorrow's return up to today
    for h in horizons:
        out[f"fwd_returns_{h}"] = close.shift(-h) / close - 1
    return out

def add_features(panels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Add overnight, intraday and dollar volume.
    
        overnight[t]            = open[t] / close[t - 1] - 1
        intraday[t]             = close[t] / open[t] - 1   
        dollar_volume[t]        = close[t] * volume[t]   
    """
    out = dict(panels)
    opn, close = panels["open"], panels["close"]
    volume = panels["volume"]

    out["overnight"] = opn / close.shift(1) - 1
    out["intraday"] = close / opn - 1
    out["dollar_volume"] = close * volume
    return out


def save_panels(panels: dict[str, pd.DataFrame], folder: str) -> None:
    """Save each panel as folder/<field>.parquet"""
    os.makedirs(folder, exist_ok = True)
    for name, df in panels.items():
        df.to_parquet(os.path.join(folder, f"{name}.parquet"))

def load_panels(folder: str) -> dict[str, pd.DataFrame]:
    """Load each <field>.parquet in folder back into a dict."""
    panels = {}
    for file in sorted(os.listdir(folder)):
        if file.endswith(".parquet"):
            name = file.removesuffix(".parquet")
            panels[name] = pd.read_parquet(os.path.join(folder, file))
    return panels
