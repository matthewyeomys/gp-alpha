import numpy as np
import pandas as pd
from src.fitness import daily_ic, fitness, neutralize, BAD_SCORE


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


def test_neutralize_ref_against_itself_leaves_nothing():
    sig, _ = make_pair()
    resid = neutralize(sig, sig)
    assert np.nanmax(np.abs(resid.to_numpy())) < 1e-10


def test_neutralize_residual_is_uncorrelated_with_ref():
    rng = np.random.default_rng(101)        # different seed from make_pair
    ref, _ = make_pair(seed=1)
    noise = pd.DataFrame(rng.normal(size=ref.shape), index=ref.index, columns=ref.columns)
    sig = 2.0 * ref + noise                          # mostly ref, plus something new
    resid = neutralize(sig, ref)
    r = ref.where(resid.notna()).rank(axis=1)
    corr = resid.corrwith(r, axis=1)                 # uncorrelated with ref's RANKING
    assert np.nanmax(np.abs(corr.to_numpy())) < 1e-10


def test_neutralize_closes_heavy_tail_loophole():
    """A cube of ref has the same ranking as ref, so nothing new must survive."""
    ref, _ = make_pair(seed=3)
    resid = neutralize(ref ** 3, ref)
    assert np.nanmax(np.abs(resid.to_numpy())) < 1e-10


def test_neutralize_keeps_independent_information():
    rng = np.random.default_rng(202)        # different seed from make_pair
    ref, _ = make_pair(seed=2)
    new = pd.DataFrame(rng.normal(size=ref.shape), index=ref.index, columns=ref.columns)
    resid = neutralize(new, ref)                     # unrelated signal: mostly survives
    corr = resid.corrwith(new.where(resid.notna()), axis=1)
    assert corr.mean() > 0.9
