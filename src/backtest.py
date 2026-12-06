"""Long-short backtest of a signal, with transaction costs.

Conventions
- Signal on day t is known at the close of day t.
- Positions chosen from the day-t signal earn fwd_returns[t] (close t -> close t+1).
  delay=1 trades one day later instead (a robustness check: can the signal survive
  not being traded at the exact close it was computed from?).
- Dollar-neutral: long leg weights sum to +gross/2, short leg to -gross/2.
  With gross=1, $1 of capital holds $0.50 long and $0.50 short.
- Rebalanced daily; turnover = sum of |change in weights|; cost = turnover x cost_bps.
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def long_short_weights(signal: pd.DataFrame, quantile: float = 0.2, gross: float = 1.0) -> pd.DataFrame:
    """Equal-weight long the top `quantile` of stocks, short the bottom `quantile`, each day."""
    pct = signal.rank(axis=1, pct=True)                  # NaN signals stay NaN -> never selected
    long = (pct > 1 - quantile).astype(float)
    short = (pct <= quantile).astype(float)
    n_long = long.sum(axis=1).replace(0, np.nan)
    n_short = short.sum(axis=1).replace(0, np.nan)
    w = long.div(n_long, axis=0) * (gross / 2) - short.div(n_short, axis=0) * (gross / 2)
    return w.fillna(0.0)


def buffered_weights(signal: pd.DataFrame, enter: float = 0.2, exit: float = 0.4,
                     gross: float = 1.0) -> pd.DataFrame:
    """Long-short weights with a buffer (hysteresis) to cut turnover.

    A stock ENTERS the long side when it reaches the top `enter` fraction, and is only
    sold when it falls out of the top `exit` fraction (exit >= enter). The short side
    mirrors this at the bottom. With exit == enter this equals long_short_weights.

    Intuition: a stock that drifts from rank 15% to 25% is still a decent buy; selling
    it and buying its neighbour costs money for almost no change in expected return.
    """
    if not (enter <= exit <= 0.5):
        raise ValueError("need enter <= exit <= 0.5 so long and short sides never overlap")
    pct = signal.rank(axis=1, pct=True).to_numpy()
    n_days, n_stocks = pct.shape
    long = np.zeros(n_stocks, dtype=bool)
    short = np.zeros(n_stocks, dtype=bool)
    w = np.zeros((n_days, n_stocks))

    for t in range(n_days):                              # positions depend on yesterday's
        p = pct[t]
        valid = ~np.isnan(p)
        long = (long & valid & (p > 1 - exit)) | (valid & (p > 1 - enter))
        short = (short & valid & (p <= exit)) | (valid & (p <= enter))
        if long.any():
            w[t, long] = (gross / 2) / long.sum()
        if short.any():
            w[t, short] = -(gross / 2) / short.sum()

    return pd.DataFrame(w, index=signal.index, columns=signal.columns)


def backtest(signal: pd.DataFrame, fwd_returns: pd.DataFrame, quantile: float = 0.2,
             cost_bps: float = 10, delay: int = 0, gross: float = 1.0,
             exit_quantile: float | None = None) -> pd.DataFrame:
    """Daily gross return, turnover, cost and net return of the long-short portfolio.

    exit_quantile=None: plain daily top/bottom `quantile` portfolio.
    exit_quantile=x:    buffered portfolio, enter at `quantile`, exit beyond x.
    """
    if exit_quantile is None:
        w = long_short_weights(signal, quantile, gross)
    else:
        w = buffered_weights(signal, quantile, exit_quantile, gross)
    w = w.shift(delay).fillna(0.0)
    gross_ret = (w * fwd_returns.fillna(0.0)).sum(axis=1)

    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()             # day 1: building the portfolio
    cost = turnover * cost_bps / 1e4

    return pd.DataFrame({"gross": gross_ret, "turnover": turnover,
                         "cost": cost, "net": gross_ret - cost})


def metrics(r: pd.Series) -> dict:
    """Annualised return, volatility, Sharpe ratio and maximum drawdown of daily returns."""
    ann_ret = r.mean() * TRADING_DAYS
    ann_vol = r.std() * np.sqrt(TRADING_DAYS)
    equity = (1 + r).cumprod()
    max_dd = (equity / equity.cummax() - 1).min()
    return {"ann_return": ann_ret, "ann_vol": ann_vol,
            "sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan,
            "max_drawdown": max_dd}


def summarize(bt: pd.DataFrame) -> dict:
    """Gross and net metrics, turnover, and the cost level at which the edge disappears."""
    g, n = metrics(bt["gross"]), metrics(bt["net"])
    avg_turnover = bt["turnover"].mean()
    breakeven_bps = bt["gross"].mean() / avg_turnover * 1e4 if avg_turnover > 0 else np.nan
    return {"gross_ann_return": g["ann_return"], "gross_sharpe": g["sharpe"],
            "net_ann_return": n["ann_return"], "net_sharpe": n["sharpe"],
            "net_max_drawdown": n["max_drawdown"], "ann_vol": n["ann_vol"],
            "avg_daily_turnover": avg_turnover, "breakeven_cost_bps": breakeven_bps}
