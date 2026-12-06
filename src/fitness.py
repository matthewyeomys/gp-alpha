import numpy as np
import pandas as pd

def daily_ic(signal, fwd_returns, min_stocks=20):
    mask = signal.notna() & fwd_returns.notna()
    s = signal.where(mask).rank(axis=1)
    r = fwd_returns.where(mask).rank(axis=1)
    s = s.sub(s.mean(axis=1), axis=0)          # demean each day
    r = r.sub(r.mean(axis=1), axis=0)
    num = (s * r).sum(axis=1)
    den = np.sqrt((s**2).sum(axis=1) * (r**2).sum(axis=1))
    ic = num / den.where(den > 0)              # constant days -> NaN
    return ic.where(mask.sum(axis=1) >= min_stocks)

BAD_SCORE = -1.0

def fitness(
        signal: pd.DataFrame, 
        fwd_returns: pd.DataFrame, 
        min_days: int = 250, 
        min_stocks: int = 20, 
        use_abs: bool = False
    ) -> float:
    """Mean daily IC. Returns a very bad score for broken formulas"""

    if not isinstance(signal, pd.DataFrame) or signal.shape != fwd_returns.shape:
        return BAD_SCORE
    
    signal = signal.replace([np.inf, -np.inf], np.nan)
    ic = daily_ic(signal, fwd_returns, min_stocks).dropna()
    if len(ic) < min_days:
        return BAD_SCORE

    score = ic.mean()
    return abs(score) if use_abs else score