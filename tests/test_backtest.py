import numpy as np
import pandas as pd
from src.backtest import long_short_weights, backtest


def make(n_days=50, n_stocks=10, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n_days)
    cols = [f"S{i}" for i in range(n_stocks)]
    return pd.DataFrame(rng.normal(0, 0.01, (n_days, n_stocks)), index=idx, columns=cols)


def test_weights_are_dollar_neutral():
    w = long_short_weights(make(), quantile=0.2, gross=1.0)
    assert np.allclose(w.sum(axis=1), 0.0)                 # long = short
    assert np.allclose(w.abs().sum(axis=1), 1.0)           # gross exposure 1
    assert ((w > 0).sum(axis=1) == 2).all()                # top 20% of 10 stocks


def test_perfect_signal_makes_money_before_costs():
    fwd = make()
    bt = backtest(fwd, fwd, cost_bps=0)
    assert (bt["gross"] > 0).all()


def test_constant_signal_has_no_turnover_after_day_one():
    fwd = make()
    const_rank = pd.DataFrame(np.tile(np.arange(10.0), (50, 1)), index=fwd.index, columns=fwd.columns)
    bt = backtest(const_rank, fwd, cost_bps=10)
    assert bt["turnover"].iloc[1:].abs().max() < 1e-12
    assert abs(bt["turnover"].iloc[0] - 1.0) < 1e-12       # building the portfolio once


from src.backtest import buffered_weights


def test_buffer_with_no_gap_equals_plain_weights():
    sig = make()
    pd.testing.assert_frame_equal(buffered_weights(sig, 0.2, 0.2), long_short_weights(sig, 0.2))


def test_buffer_cuts_turnover_and_stays_neutral():
    sig = make(n_days=200, n_stocks=40)
    plain = long_short_weights(sig, 0.2)
    buf = buffered_weights(sig, 0.2, 0.4)
    assert np.allclose(buf.sum(axis=1), 0.0)
    assert buf.diff().abs().sum(axis=1).mean() < plain.diff().abs().sum(axis=1).mean()
