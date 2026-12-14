import numpy as np
import pandas as pd
import pytest

from scripts.summarize_data import summarize
from src.features import build_features
from src.model import train_baseline


def make_prices(n=400, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    return pd.DataFrame({
        "Date": pd.bdate_range("2020-01-01", periods=n),
        "Open": close, "High": close, "Low": close, "Close": close,
        "Adj Close": close, "Volume": rng.integers(1_000_000, 2_000_000, n),
    })


def test_features_have_target_and_no_nans():
    feats = build_features(make_prices())
    assert "target_next_close" in feats.columns
    assert not feats.isna().any().any()


def test_target_is_next_close():
    prices = make_prices()
    feats = build_features(prices)
    first = feats.index[0]
    pos = prices.index[prices["Date"] == first][0]
    assert feats.loc[first, "target_next_close"] == pytest.approx(prices.loc[pos + 1, "Adj Close"])


def test_chronological_split_and_metrics():
    feats = build_features(make_prices())
    _, metrics, results = train_baseline(feats)
    assert set(metrics) == {"MAE", "RMSE", "R2"}
    assert results.index.is_monotonic_increasing
    # test rows must all come after training rows
    assert results.index.min() > feats.index[int(len(feats) * 0.8) - 1]


def test_too_little_data_raises():
    with pytest.raises(ValueError):
        train_baseline(build_features(make_prices(n=40)))


def test_summary_text():
    text = summarize(make_prices())
    assert "Rows: 400" in text and "Date range" in text
