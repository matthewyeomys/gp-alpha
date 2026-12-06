import numpy as np
import pandas as pd
from src.operators import (
    delay, delta, ts_mean, ts_std, ts_max, ts_min, ts_rank, ts_corr,
    abs_, sign, log_, rank, zscore, div,
)

def make_panel():
    dates = pd.date_range("2020-01-01", periods=30)
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(30, 4)), index=dates, columns=list("ABCD"))

def series(values):
    """A one-stock panel with a date index, for hand-checked tests."""
    idx = pd.date_range("2020-01-01", periods=len(values))
    return pd.DataFrame({"A": [float(v) for v in values]}, index=idx)

def test_no_lookahead():
    """Changing the future must not change today's output."""
    x = make_panel()
    t = 15
    ops = [
        lambda v: delay(v, 3), lambda v: delta(v, 3),
        lambda v: ts_mean(v, 5), lambda v: ts_std(v, 5),
        lambda v: ts_max(v, 5), lambda v: ts_min(v, 5), lambda v: ts_rank(v, 5),
        lambda v: ts_corr(v, v.shift(1), 5),
        abs_, sign, log_, rank, zscore,
    ]
    for op in ops:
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

def test_ts_max_min_by_hand():
    x = series([1, 5, 3, 2, 4])
    assert ts_max(x, 3)["A"].tolist()[2:] == [5.0, 5.0, 4.0]
    assert ts_min(x, 3)["A"].tolist()[2:] == [1.0, 2.0, 2.0]
    assert ts_max(x, 3)["A"].isna().iloc[:2].all()


def test_ts_rank_by_hand():
    x = series([1, 5, 3])
    out = ts_rank(x, 3)
    assert out["A"].isna().iloc[:2].all()
    assert np.isclose(out["A"].iloc[-1], 2 / 3)          # 3 is 2nd of [1, 5, 3]
    assert np.isclose(ts_rank(series([1, 2, 9]), 3)["A"].iloc[-1], 1.0)   # newest is the max


def test_ts_corr_by_hand():
    out = ts_corr(series([1, 2, 3, 4, 5]), series([2, 4, 6, 8, 10]), 3)
    assert out["A"].iloc[:2].isna().all()                # window not full yet
    assert np.allclose(out["A"].iloc[2:], 1.0)           # perfectly correlated


def test_ts_corr_constant_is_not_inf():
    out = ts_corr(series([3, 3, 3, 3, 3]), series([1, 2, 3, 4, 5]), 3)
    assert not np.isinf(out.to_numpy()).any()


def test_ts_corr_stays_in_range():
    x = make_panel()
    out = ts_corr(x, x ** 2, 10).to_numpy()
    out = out[~np.isnan(out)]
    assert (out >= -1).all() and (out <= 1).all()

# ---------- element-wise operators ----------

def test_abs_and_sign():
    x = series([-2, 0, 3])
    assert abs_(x)["A"].tolist() == [2.0, 0.0, 3.0]
    assert sign(x)["A"].tolist() == [-1.0, 0.0, 1.0]


def test_log_handles_all_signs():
    out = log_(series([-10, -1, 0, 1, 10]))
    assert not out.isna().any().any()          # defined everywhere
    assert out["A"].is_monotonic_increasing    # keeps order
    assert out["A"].iloc[2] == 0.0             # log_(0) == 0

# ---------- cross-sectional operators ----------

def test_rank_is_percentile_per_day():
    x = pd.DataFrame([[10.0, 30.0, 20.0, 40.0]])
    assert rank(x).iloc[0].tolist() == [0.25, 0.75, 0.5, 1.0]


def test_zscore_rows_are_standardised():
    rng = np.random.default_rng(0)
    z = zscore(pd.DataFrame(rng.normal(5, 3, size=(10, 6))))
    assert np.allclose(z.mean(axis=1), 0)
    assert np.allclose(z.std(axis=1), 1)


def test_zscore_constant_day_is_nan():
    z = zscore(pd.DataFrame([[2.0, 2.0, 2.0], [1.0, 2.0, 3.0]]))
    assert z.iloc[0].isna().all()
    assert not z.iloc[1].isna().any()


# ---------- arithmetic ----------

def test_div_by_zero_is_nan():
    a = pd.DataFrame({"A": [1.0, 1.0]})
    b = pd.DataFrame({"A": [0.0, 2.0]})
    out = div(a, b)
    assert np.isnan(out["A"].iloc[0]) and out["A"].iloc[1] == 0.5