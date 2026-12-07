import numpy as np
import pandas as pd
from src.fitness import _zscore_rows


def fama_macbeth(fwd: pd.DataFrame, factors: dict[str, pd.DataFrame],
                 min_stocks: int = 20) -> pd.DataFrame:
    """Average daily cross-sectional regression slopes of z-scored next-day returns
    on z-scored factors. Returns a table of mean weight, t-stat and days used."""
    names = list(factors)
    zf = {k: _zscore_rows(v.replace([np.inf, -np.inf], np.nan)) for k, v in factors.items()}
    zy = _zscore_rows(fwd)

    betas = []
    for day in fwd.index:
        X = np.column_stack([zf[k].loc[day].to_numpy() for k in names])
        y = zy.loc[day].to_numpy()
        ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y)     # stocks with every value present
        if ok.sum() < min_stocks:
            continue
        b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
        betas.append(b)

    B = np.array(betas)
    mean, se = B.mean(axis=0), B.std(axis=0, ddof=1) / np.sqrt(len(B))
    return pd.DataFrame({"weight": mean, "t_stat": mean / se, "days": len(B)}, index=names)


def combine(factors: dict[str, pd.DataFrame], weights: pd.Series) -> pd.DataFrame:
    """Weighted sum of z-scored factors: the combined signal."""
    out = None
    for k, v in factors.items():
        z = _zscore_rows(v.replace([np.inf, -np.inf], np.nan)) * weights[k]
        out = z if out is None else out.add(z, fill_value=0)
    return out