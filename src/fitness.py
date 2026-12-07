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

def _zscore_rows(x: pd.DataFrame) -> pd.DataFrame:
    """Standardise each day across stocks; NaN on days where all values are equal."""
    std = x.std(axis=1)
    return x.sub(x.mean(axis=1), axis=0).div(std.where(std > 0), axis=0)


def neutralize(signal: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Remove the part of `signal` that is explained by `ref`, separately each day.

    Both are first converted to cross-sectional ranks, then z-scored, and the
    signal's ranks are regressed on ref's ranks:
        beta     = sum(s * r) / sum(r * r)
        residual = s - beta * r
    The residual is uncorrelated with ref's ranking on every day: it is the
    signal's information beyond ref.

    Why ranks: fitness is a RANK correlation. Neutralising raw values only removes
    the linear (Pearson) relationship, so a heavy-tailed transform of ref (e.g. a
    cube) leaves a residual whose ranking is still mostly ref, and fitness would
    reward rediscovering ref. Working in rank space closes that loophole.
    """
    signal = signal.replace([np.inf, -np.inf], np.nan)
    ref = ref.replace([np.inf, -np.inf], np.nan)
    mask = signal.notna() & ref.notna()               # same stocks for both, each day
    s = _zscore_rows(signal.where(mask).rank(axis=1))
    r = _zscore_rows(ref.where(mask).rank(axis=1))
    beta = (s * r).sum(axis=1) / (r * r).sum(axis=1)  # one regression slope per day
    return s.sub(r.mul(beta, axis=0))
