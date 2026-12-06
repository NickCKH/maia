import numpy as np
import pandas as pd
import pytest

from maia.analytics.flag import LABELS, analyse_flag

T = np.arange(160)
IDX = pd.bdate_range("2025-01-01", periods=len(T))


def series(y) -> pd.Series:
    return pd.Series(y, index=IDX)


def wave(period, trend=0.0, amp=1.0):
    return series(100 + trend * T + amp * np.sin(2 * np.pi * T / period))


@pytest.mark.parametrize("period, expected", [(6, "Strong Bull"), (7, "Strong Bull"), (10, "Weak Bull")])
def test_choppy_uptrend_is_a_bull_flag(period, expected):
    r = analyse_flag(wave(period, trend=0.08))
    assert r.label == expected
    assert r.up_crosses >= (3 if expected.startswith("Strong") else 2)
    assert "lows ↑" in r.detail


@pytest.mark.parametrize("period, expected", [(7, "Strong Bear"), (10, "Weak Bear")])
def test_choppy_downtrend_is_a_bear_flag(period, expected):
    r = analyse_flag(wave(period, trend=-0.08))
    assert r.label == expected and r.detail.startswith(f"{r.down_crosses} down-crosses · highs ↓")


def test_ascending_triangle_flat_highs_rising_lows_is_strong_bull():
    amp = np.where(T > 100, 1.5 - 0.02 * (T - 100), 1.5)
    r = analyse_flag(series(101 - amp + amp * np.sin(2 * np.pi * T / 7)))
    assert r.label == "Strong Bull" and "highs →→" in r.detail


def test_flat_chop_and_smooth_trend_are_none():
    flat = analyse_flag(wave(7))
    assert flat.label == "None" and flat.crosses >= 2  # crossing a lot, but lows and highs flat
    smooth = analyse_flag(series(100 + 0.1 * T))
    assert smooth.label == "None" and smooth.crosses == 0 and "0 MACD crosses" in smooth.detail


def test_one_cross_is_none():
    y = np.r_[np.linspace(100, 90, 120), np.linspace(90, 95, 40)]  # one turn -> a single cross near the end
    r = analyse_flag(series(y))
    assert r.label == "None" and r.crosses <= 1


@pytest.mark.parametrize("lows, highs, level", [
    ([0, 1.5, 3.0], [10, 10, 10.5], 2),   # 3 higher lows, highs flat/higher       -> Strong
    ([0, 1.5, 3.0], [10, 8.5, 7.0], 1),   # highs slightly lower (-15% steps)      -> Weak
    ([0, 1.5, 3.0], [10, 7.0, 4.0], 0),   # highs falling hard (-30% steps)        -> no bull flag
    ([0, 1.5, 1.2], [10, 10, 10], 1),     # 2 of 3 lows higher, last above first   -> Weak
    ([0, 1.5], [10, 10], 1),              # only 2 crosses                         -> Weak
    ([0, 0.5, 0.8], [10, 10, 10], 0),     # lows roughly the same (+5%, +3%)       -> none
])
def test_bull_side_levels(lows, highs, level):
    from maia.analytics.flag import _side

    assert _side(lows, highs, rng=10.0, flat=0.10, slight=0.25)[0] == level


def test_not_enough_data_is_blank():
    r = analyse_flag(series(100 + T * 0.1).iloc[:40])
    assert r.label == "" and r.label not in LABELS


def test_works_in_rates_units():
    # Same shape at a rates level (percent): the tolerance is relative to the swing range, not the price
    r = analyse_flag(series(4.0 + 0.0008 * T + 0.01 * np.sin(2 * np.pi * T / 7)))
    assert r.label == "Strong Bull"
