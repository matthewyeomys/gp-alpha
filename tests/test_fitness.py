import numpy as np
import pandas as pd
from src.fitness import daily_ic, fitness, BAD_SCORE


def make_pair(n_days=300, n_stocks=40, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n_days)
    cols = [f"S{i}" for i in range(n_stocks)]
    sig = pd.DataFrame(rng.normal(size=(n_days, n_stocks)), index=idx, columns=cols)
    ret = 0.1 * sig + pd.DataFrame(rng.normal(size=(n_days, n_stocks)), index=idx, columns=cols)
    sig.iloc[::7, ::5] = np.nan          # scattered gaps in both
    ret.iloc[::11, ::3] = np.nan
    return sig, ret


def test_fast_ic_matches_scipy_spearman():
    """The vectorised daily_ic must equal pandas' Spearman (which uses SciPy)."""
    sig, ret = make_pair()
    mask = sig.notna() & ret.notna()
    ref = sig.where(mask).corrwith(ret.where(mask), axis=1, method="spearman")
    fast = daily_ic(sig, ret, min_stocks=1)
    pd.testing.assert_series_equal(fast, ref, check_names=False, atol=1e-10)


def test_answer_key_scores_one():
    _, ret = make_pair()
    assert abs(fitness(ret, ret) - 1.0) < 1e-12


def test_constant_signal_is_bad():
    _, ret = make_pair()
    const = ret * 0 + 1.0
    assert fitness(const, ret) == BAD_SCORE
