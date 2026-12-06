import numpy as np
import pandas as pd

# ---------- time-series operators (look backwards along each column) ----------

def delay(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Value of x from d days ago."""
    return x.shift(d)

def delta(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Change in x over the last d days."""
    return x - delay(x, d)

def ts_mean(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling mean over the last d days (including today)."""
    return x.rolling(d, min_periods=d).mean()

def ts_std(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling standard deviation over the last d days."""
    return x.rolling(d).std()

def ts_max(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling max over the last d days (including today)."""
    return x.rolling(d, min_periods=d).max()

def ts_min(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling min over the last d days (including today)."""
    return x.rolling(d, min_periods=d).min()

def ts_rank(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling rank over the last d days (including today)."""
    return x.rolling(d, min_periods=d).rank(pct = True)

def ts_corr(x: pd.DataFrame, y: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling correlation between x and y over the last d days for each stock."""
    c = x.rolling(d, min_periods=d).corr(y)
    c = c.replace([np.inf, -np.inf], np.nan)
    return c.clip(-1, 1)

# ---------- element-wise operator ----------
def abs_(x: pd.DataFrame) -> pd.DataFrame:
    """Absolute Value of x"""
    return x.abs()

def log_(x: pd.DataFrame) -> pd.DataFrame:
    """Natural Logarithm of x"""
    return np.sign(x) * np.log1p(np.abs(x))

def sign(x: pd.DataFrame) -> pd.DataFrame:
    """Sign of x"""
    return np.sign(x)

# ---------- cross-sectional operator (compares stocks on the same day) ----------

def rank(x: pd.DataFrame) -> pd.DataFrame:
    """Percentile rank of each stock among all stocks, per day (0 to 1)."""
    return x.rank(axis=1, pct=True)

def zscore(x: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score: (value - day's mean) / day's std, across stocks."""
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    std = std.where(std > 0)                      # all stocks equal that day -> NaN
    return x.sub(mean, axis=0).div(std, axis=0)

# ---------- arithmetic ----------

def add(a, b): return a + b
def sub(a, b): return a - b
def mul(a, b): return a * b

def div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Protected division: return NaN where b is (nearly) zero."""
    return a / b.where(b.abs() > 1e-8)