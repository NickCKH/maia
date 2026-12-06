import numpy as np
import pandas as pd
import pytest

from maia.analytics import momentum
from maia.analytics.macd import compute_macd, detect_crossovers
from maia.analytics.spread import compute_combo
from maia.analytics.stats import change_last, zscore_last
from maia.universe import AssetType

from conftest import wave

FX = AssetType("FX", "FX", "pct", "%")
RATES = AssetType("RATES", "Rates", "diff", "bp", diff_scale=100)


def test_crossover_requires_strict_sign_flip():
    hist = pd.Series([1.0, 0.0, -1.0, -2.0, 0.0, 0.0, 3.0, 2.0])
    crosses = detect_crossovers(hist)
    # equality bars (0) are not crosses; the cross lands on the bar where the sign actually flips
    assert crosses.to_dict() == {2: -1, 6: 1}


def test_touch_without_flip_is_not_a_cross():
    hist = pd.Series([1.0, 0.0, 1.0, 2.0])
    assert detect_crossovers(hist).empty


def test_macd_columns():
    m = compute_macd(wave())
    assert list(m.columns) == ["macd", "signal", "hist"]
    assert np.allclose(m["hist"], m["macd"] - m["signal"])


@pytest.mark.parametrize("give_back,periods,expected", [
    (0.0, 10, 60), (0.25, 10, 55), (0.5, 10, 50), (0.88, 10, 27.2), (1.0, 10, 20), (2.0, 10, 0),
    (0.0, 1, 48),  # fresh cross (< 3 bars): x 0.8
])
def test_retracement_new_extreme_scores_by_give_back(give_back, periods, expected):
    assert momentum.score_retracement(True, give_back, np.nan, periods) == pytest.approx(expected)


@pytest.mark.parametrize("progress,expected", [(0.0, 20), (0.5, 35), (0.99, 49.7), (-0.5, 5), (-1.0, 0)])
def test_retracement_not_beyond_scores_by_progress(progress, expected):
    assert momentum.score_retracement(False, np.nan, progress, 10) == pytest.approx(expected)


def _legs(points, n=15, tail=()) -> pd.Series:
    """Straight-line legs between turning points (n bars each), then extra closing prices."""
    ys = np.concatenate([np.linspace(a, b, n, endpoint=False) for a, b in zip(points[:-1], points[1:], strict=False)]
                        + [[points[-1]], list(tail)])
    return pd.Series(ys, index=pd.bdate_range("2025-01-01", periods=len(ys)))


def test_new_low_beyond_previous_bear_leg_scores_max_retracement():
    # up to 120, previous bear leg down to 110, up to 118 (launch), current bear leg to 104 < 110
    s = momentum.analyse(_legs([100, 120, 110, 118, 104]), FX)
    assert s.direction == -1 and s.new_extreme and s.give_back == pytest.approx(0)
    assert s.score_retrace == pytest.approx(60)
    assert s.ratio < -1  # the old ratio rule would have scored this 0


def test_not_yet_beyond_previous_leg_scores_by_progress():
    s = momentum.analyse(_legs([100, 120, 110, 118, 113]), FX)
    assert s.direction == -1 and s.new_extreme is False
    assert s.progress == pytest.approx((118 - 113) / (118 - 110))
    assert s.score_retrace == pytest.approx(20 + 30 * s.progress)


def test_bounce_after_new_low_gives_back_score():
    at_low = momentum.analyse(_legs([100, 120, 110, 118, 104]), FX).score_retrace
    bounced = momentum.analyse(_legs([100, 120, 110, 118, 104], tail=[107, 110, 112]), FX)
    assert bounced.direction == -1 and bounced.new_extreme  # MACD still bearish, low was made
    assert bounced.give_back == pytest.approx((112 - 104) / (118 - 104))
    assert bounced.score_retrace < at_low and 40 < bounced.score_retrace < 50


BEAR_TO_104 = [100, 120, 110, 118, 104]  # bear leg 118 -> 104 (a new low below 110), then a base at 104


def test_unconfirmed_opposite_cross_keeps_the_prior_trend():
    # MACD crosses bullish on a small bounce: only 14% of the 118 -> 104 bear leg retraced (< 25%)
    s = momentum.analyse(_legs(BEAR_TO_104, tail=[104] * 6 + [105, 106]), FX)
    assert s.direction == +1 and s.periods_since_cross == 0      # Cross column: the latest MACD cross
    assert s.trend == -1 and s.trend_confirmed is False and s.trend_label == "Bear ⚠"
    assert "unconfirmed: 14%" in s.trend_note and "needs 25%" in s.trend_note
    assert s.new_extreme and s.score_retrace > 55                 # graded as the (intact) bear move
    assert s.trend_since > 15 and s.grade > 90


def test_confirmed_cross_takes_over_the_trend():
    s = momentum.analyse(_legs(BEAR_TO_104, tail=[104] * 6 + [105, 106, 108, 110]), FX)  # 43% retraced
    assert s.direction == +1 and s.trend == +1 and s.trend_confirmed and s.trend_label == "Bull"
    assert s.progress == pytest.approx((110 - 104) / (118 - 104))
    assert s.trend_since < 3  # fresh cross: x 0.8
    assert s.score_retrace == pytest.approx((20 + 30 * s.progress) * 0.8) and s.grade < 60
    assert s.trend_note.startswith("Bull trend since the MACD crossed bullish")


def test_drop_whipsaws_removes_crosses_reversed_within_3_bars():
    pos = np.array([10, 30, 31, 32, 50, 51])   # 30->31 reversed in 1 bar; 50->51 likewise
    dirs = np.array([1, -1, 1, -1, 1, -1])
    keep = momentum.drop_whipsaws(pos, dirs)
    assert list(pos[keep]) == [10, 32]           # pairs go together, so kept crosses still alternate
    assert list(dirs[keep]) == [1, -1]
    assert list(momentum.drop_whipsaws(np.array([10, 40]), np.array([1, -1]))) == [0, 1]
    assert list(momentum.drop_whipsaws(np.array([10, 40, 41]), np.array([1, -1, 1]))) == [0]  # latest kept if alone


def test_whipsaw_crosses_do_not_create_fake_legs():
    # Bear trend to 104 (a new low), then MACD whipsaws on tiny bounces/dips while price stays near the
    # low. Each opposite phase retraces far less than 25% of the 118 -> 104 leg, so the bear trend holds.
    tail = [104] * 6 + [105, 106] + [105.5, 104.5, 104.2, 104.0] + [105, 105.6]
    s = momentum.analyse(_legs(BEAR_TO_104, tail=tail), FX)
    assert s.trend == -1 and s.new_extreme
    assert s.trend_since > 20                     # still the bear trend from the original cross
    assert s.give_back < 0.15 and s.score_retrace > 50 and s.grade > 85
    if s.direction == +1:                         # latest MACD cross bullish -> pending, flagged
        assert s.trend_label == "Bear ⚠" and "unconfirmed" in s.trend_note


@pytest.mark.parametrize("periods,expected", [(0, 0), (3, 5), (10, 15), (15, 17.5), (20, 20), (50, 20)])
def test_periods_schema(periods, expected):
    assert momentum.score_periods(periods) == pytest.approx(expected)


def test_cross_angle_is_the_step_into_the_cross_bar():
    rng = np.random.default_rng(1)
    macd = pd.Series(rng.normal(0, 0.1, 40))
    macd.iloc[25:] += 1.0  # MACD jumps between bar 24 (pre cross) and bar 25 (cross bar)
    d = macd.diff()
    expected = np.degrees(np.arctan(d.iloc[25] / d.iloc[6:26].std(ddof=1)))
    angle = momentum.cross_angle(macd, 25, +1)
    assert angle == pytest.approx(expected) and angle > 20
    assert momentum.cross_angle(macd, 25, -1) == pytest.approx(-expected)  # same step against a bearish cross
    later = macd.copy()
    later.iloc[26:] -= 5.0  # what happens after the cross does not change the angle at the cross
    assert momentum.cross_angle(later, 25, +1) == pytest.approx(angle)
    assert momentum.cross_angle(macd * 1000, 25, +1) == pytest.approx(angle)  # unit-free
    assert np.isnan(momentum.cross_angle(macd, 10, +1))  # fewer than 20 changes before the cross


@pytest.mark.parametrize("angle,expected", [(-60, 0), (-45, 0), (-20, 3.5), (0, 10), (5, 11.5), (45, 20), (80, 20)])
def test_gradient_schema(angle, expected):
    assert momentum.score_gradient(angle) == pytest.approx(expected)


def test_analyse_produces_full_grade():
    stats = momentum.analyse(wave(), FX)
    assert stats.direction in (1, -1)
    assert 0 <= stats.grade <= 100
    assert stats.grade == pytest.approx(stats.score_retrace + stats.score_periods + stats.score_gradient)
    assert stats.periods_prec > 0


def test_analyse_short_history_is_unscored():
    assert np.isnan(momentum.analyse(wave(n=20), FX).grade)


def test_zscore_and_change():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 10.0])
    assert zscore_last(s, 5) == pytest.approx((10 - 4) / s.std())
    assert np.isnan(zscore_last(s, 6))
    assert change_last(pd.Series([4.0, 4.1]), 1, RATES) == pytest.approx(10.0)
    assert change_last(pd.Series([100.0, 101.0]), 1, FX) == pytest.approx(1.0)


def test_compute_combo_inner_join():
    a = pd.Series([1.0, 2.0, 3.0], index=[1, 2, 3])
    b = pd.Series([0.5, 0.5], index=[2, 3])
    out = compute_combo({"a": a, "b": b}, [("a", 1), ("b", -1)])
    assert out.to_dict() == {2: 1.5, 3: 2.5}
