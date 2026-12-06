import pandas as pd
import numpy as np

def test_overnight_and_intraday_compose_to_daily_return():
    from src.data import add_returns, add_features
    idx = pd.date_range("2020-01-01", periods=4)
    p = {"open":   pd.DataFrame({"A": [10.0, 11.0, 12.0, 11.5]}, index=idx),
         "close":  pd.DataFrame({"A": [10.5, 11.5, 11.8, 12.0]}, index=idx),
         "volume": pd.DataFrame({"A": [100.0, 200.0, 150.0, 120.0]}, index=idx)}
    p = add_features(add_returns(p))
    composed = (1 + p["overnight"]) * (1 + p["intraday"]) - 1
    assert np.allclose(composed.iloc[1:], p["returns"].iloc[1:])