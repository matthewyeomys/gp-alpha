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

# ---------- cross-sectional operator (compares stocks on the same day) ----------

def rank(x: pd.DataFrame) -> pd.DataFrame:
    """Percentile rank of each stock among all stocks, per day (0 to 1)."""
    return x.rank(axis=1, pct=True)

# ---------- arithmetic ----------

def add(a, b): return a + b
def sub(a, b): return a - b
def mul(a, b): return a * b

def div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Protected division: return NaN where b is (nearly) zero."""
    return a / b.where(b.abs() > 1e-8)