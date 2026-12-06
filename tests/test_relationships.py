import numpy as np
import pandas as pd
import pytest

from maia.analytics.relationships import (
    Pair,
    _dtw_loops,
    beta,
    correlation,
    dtw,
    dtw_distance,
    dtw_distance_numpy,
    minmax,
    returns,
)
from maia.universe import AssetType

from conftest import wave

FX = AssetType("FX", "FX", "pct", "%")
RATES = AssetType("RATES", "Rates", "diff", "bp", diff_scale=100)


def _naive_dtw(a, b):
    n, m = len(a), len(b)
    acc = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1))
    acc[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d, s = min([(acc[i - 1, j - 1], steps[i - 1, j - 1]), (acc[i - 1, j], steps[i - 1, j]),
                        (acc[i, j - 1], steps[i, j - 1])], key=lambda t: t[0])
            acc[i, j] = abs(a[i - 1] - b[j - 1]) + d
            steps[i, j] = s + 1
    return acc[n, m] / steps[n, m]


def test_fast_dtw_matches_naive():
    rng = np.random.default_rng(0)
    for _ in range(100):
        a, b = rng.normal(size=rng.integers(1, 20)), rng.normal(size=rng.integers(1, 20))
        expected = _naive_dtw(a, b)
        assert dtw_distance(a, b) == pytest.approx(expected)        # compiled (numba) when installed
        assert dtw_distance_numpy(a, b) == pytest.approx(expected)  # fallback
        assert _dtw_loops(a, b) == pytest.approx(expected)          # uncompiled loop


def test_dtw_identical_and_shifted():
    x = np.sin(np.linspace(0, 6, 80))
    assert dtw_distance(x, x) == 0
    shifted = np.sin(np.linspace(0.4, 6.4, 80))
    noise = np.random.default_rng(1).normal(size=80)
    assert dtw_distance(x, shifted) < dtw_distance(x, noise)  # warping absorbs a lag


def test_returns_by_type():
    px = pd.Series([100.0, 101.0])
    assert returns(px, FX).iloc[1] == pytest.approx(np.log(1.01) * 100)
    assert returns(pd.Series([4.00, 4.05]), RATES).iloc[1] == pytest.approx(5.0)   # bp
    assert returns(pd.Series([-0.1, 0.2]), RATES).iloc[1] == pytest.approx(30.0)    # crosses zero fine


def test_correlation_and_beta():
    x = wave(seed=1, base=1300)
    y = 2 * x                          # same % moves -> corr 1, beta 1 (log returns)
    assert correlation(x, y, FX, FX) == pytest.approx(1.0)
    assert beta(x, y, FX, FX) == pytest.approx(1.0)
    inv = 1 / x                        # opposite % moves -> corr -1, beta -1
    assert correlation(x, inv, FX, FX) == pytest.approx(-1.0)
    assert beta(x, inv, FX, FX) == pytest.approx(-1.0)
    r = wave(seed=2, base=4)
    rr = 4 + (r - 4) * 3               # 3x the bp moves
    assert beta(r, rr, RATES, RATES) == pytest.approx(3.0)


def test_correlation_uses_shared_rows_beta_forward_fills():
    idx = pd.date_range("2024-01-01", periods=60, freq="B")
    x = pd.Series(np.cumsum(np.random.default_rng(3).normal(size=60)) + 100, index=idx)
    y = x.copy()
    y.iloc[::3] = np.nan               # y misses every third day
    assert correlation(x, y.dropna(), FX, FX) == pytest.approx(1.0)  # shared rows only
    assert beta(x, y.dropna(), FX, FX) < 1.0                          # ffilled gaps damp y's moves


def test_window_start_and_min_obs():
    x, y = wave(seed=1, base=100), wave(seed=2, base=50)
    pair = Pair(x, y, FX, FX)
    late = x.index[-5]
    assert np.isnan(pair.correlation(late))   # only 4 returns < ANALYTICS_MIN_OBS
    mid = x.index[-100]
    assert pair.correlation(mid) == pytest.approx(correlation(x[x.index >= mid], y[y.index >= mid], FX, FX))


def test_dtw_thins_long_windows():
    x = wave(n=2000, seed=1)
    y = wave(n=2000, seed=2)
    assert np.isfinite(dtw(x, y, max_points=200))


def test_minmax():
    assert minmax([2.0, 4.0, np.nan, 3.0])[:2] == [0.0, 1.0]
    assert np.isnan(minmax([2.0, 4.0, np.nan])[2])
    assert minmax([5.0, 5.0]) == [0.0, 0.0]
