"""compute_signals on a [start, end] window: signals see only the window's data."""

import pandas as pd
import pytest

from maia.signals.build import compute_signals

from conftest import wave


def test_window_limits_every_signal(universe):
    prices = {stem: wave(seed=i, base=4 + i) for i, stem in enumerate(universe.assets)}
    prices["USD_2s10s"] = prices["USD_10Y"] - prices["USD_2Y"]
    full = compute_signals(universe, "daily", prices)
    s = prices["USDKRW"]
    start, end = s.index[50], s.index[250]
    cut = compute_signals(universe, "daily", prices, start=start, end=end).set_index("stem")

    assert cut.loc["USDKRW", "last"] == pytest.approx(s.loc[end])
    # z-score over 126 bars ending at `end`, from the window's data only
    tail = s.loc[start:end].iloc[-126:]
    assert cut.loc["USDKRW", "z_6m"] == pytest.approx((tail.iloc[-1] - tail.mean()) / tail.std())
    # 1y z needs 252 bars; the 201-bar window cannot provide them
    assert pd.isna(cut.loc["USDKRW", "z_1y"])
    # feed health (last_time / stale) is about the unsliced data
    assert cut.loc["USDKRW", "last_time"] == full.set_index("stem").loc["USDKRW", "last_time"]


def test_intraday_window_cuts_daily_columns_to_same_dates(universe):
    bars = {stem: wave(n=600, seed=i, start="2025-01-01", freq="30min", tz="UTC") for i, stem in
            enumerate(universe.assets)}
    daily = {stem: wave(seed=i, start="2024-01-01") for i, stem in enumerate(universe.assets)}
    start = pd.Timestamp("2025-01-03 00:00", tz="UTC")
    end = pd.Timestamp("2025-01-10 23:30", tz="UTC")
    df = compute_signals(universe, "30min", bars, daily, start=start, end=end).set_index("stem")
    d = daily["USDKRW"]
    in_window = d[(d.index >= "2025-01-03") & (d.index <= "2025-01-10")]
    # 1D change is computed from the daily series cut to the window's dates
    expected = (in_window.iloc[-1] / in_window.iloc[-2] - 1) * 100
    assert df.loc["USDKRW", "chg_1d"] == pytest.approx(expected)
