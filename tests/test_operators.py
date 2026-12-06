import numpy as np
import pandas as pd
from src.operators import delay, delta, ts_mean, ts_std, rank, div

def make_panel():
    dates = pd.date_range("2020-01-01", periods=30)
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(30, 4)), index=dates, columns=list("ABCD"))

def test_no_lookahead():
    """Changing the future must not change today's output."""
    x = make_panel()
    t = 15
    for op in [lambda v: delay(v, 3), lambda v: delta(v, 3),
               lambda v: ts_mean(v, 5), lambda v: ts_std(v, 5), rank]:
        before = op(x).iloc[t]
        x_changed = x.copy()
        x_changed.iloc[t + 1:] = 999.0
        after = op(x_changed).iloc[t]
        pd.testing.assert_series_equal(before, after)

def test_ts_mean_by_hand():
    x = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0]})
    out = ts_mean(x, 3)
    assert out["A"].isna().iloc[:2].all()   # first 2 rows: window not full
    assert out["A"].iloc[-1] == 4.0         # (3+4+5)/3

def test_div_by_zero_is_nan():
    a = pd.DataFrame({"A": [1.0, 1.0]})
    b = pd.DataFrame({"A": [0.0, 2.0]})
    out = div(a, b)
    assert np.isnan(out["A"].iloc[0]) and out["A"].iloc[1] == 0.5