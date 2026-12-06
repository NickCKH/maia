import numpy as np
import pandas as pd
import pytest

from maia.analytics import momentum
from maia.backtest.psmmt import (
    EXIT_BELOW,
    EXIT_DROP,
    EXIT_FLIP,
    BacktestParams,
    asset_table,
    grade_history,
    max_drawdown,
    positions,
    run_backtest,
    section_summary,
    sharpe,
    simulate,
    trade_signals,
    with_lag,
)
from maia.backtest.report import build_report, usd
from maia.universe import AssetType

from conftest import wave

RATES = AssetType(key="RATES", label="Rates", change_mode="diff", unit="bp", decimals=3, diff_scale=100)
CURVE = AssetType(key="CURVE", label="Curve", change_mode="diff", unit="bp", decimals=2, diff_scale=1)
FX = AssetType(key="FX", label="FX", change_mode="pct", unit="%", decimals=4)
INDEX = AssetType(key="INDEX", label="Index", change_mode="pct", unit="%", decimals=2)
P = BacktestParams(entry="level", drop=None)  # the original rule: hold while >= 80, reverse on a flip


def sig(prices, grades, trends) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=len(prices), freq="B").as_unit("ns")
    return pd.DataFrame({"price": prices, "grade": grades, "trend": trends}, index=idx)


# --------------------------------------------------------------------------------------------- rules
def test_level_rule_positions_with_lag():
    s = sig([1] * 6, [70, 85, 90, 79, 95, np.nan], [1, 1, -1, -1, -1, 1])
    assert positions(s, P).tolist() == [0, 1, -1, 0, -1, 0]
    assert positions(s, BacktestParams(entry="level", drop=None, lag=1)).tolist() == [0, 0, 1, -1, 0, -1]


def test_cross_rule_entries_and_cuts():
    cross = BacktestParams()  # the default: open on a cross of 80, cut below 80 or 10 off the peak
    assert cross.entry == "cross" and cross.drop == 10
    #            0   1   2   3   4   5   6   7   8   9   10  11
    grades = [85, 90, 70, 82, 95, 86, 84, 81, 79, 83, 88, 90]
    trends = [1,  1,  1,  1,  1,  1,  1,  1,  1, -1, -1, 1]
    ts = trade_signals(sig([1] * 12, grades, trends), cross)
    # day 0 is already above 80 but did not cross; day 3 crosses -> long; peak 95 on day 4; day 5 (86)
    # is 9 below -> hold; day 6 (84) is 11 below -> cut although still above 80; days 7-8 no new cross;
    # day 9 crosses with a Bear trend -> short; day 11 the trend flips -> cut, no reversal
    assert ts["want"].tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0, -1, -1, 0]
    assert ts["exit_reason"].tolist()[6] == EXIT_DROP and ts["exit_reason"].tolist()[11] == EXIT_FLIP
    below = trade_signals(sig([1] * 4, [70, 85, 78, 90], [1, 1, 1, 1]), cross)
    assert below["want"].tolist() == [0, 1, 0, 1] and below["exit_reason"].iat[2] == EXIT_BELOW
    # drop off: only the threshold and the flip cut
    assert trade_signals(sig([1] * 12, grades, trends), BacktestParams(drop=None))["want"].tolist()[6] == 1


def test_cross_rule_trades_carry_exit_reasons():
    s = sig([4.00, 4.01, 4.03, 4.06, 4.02, 4.00], [70, 85, 95, 84, 60, 60], [1, 1, 1, 1, 1, 1])
    trades, daily = simulate("X", "X", "RATES", RATES, s, BacktestParams())
    assert len(trades) == 1 and trades["exit_reason"].iat[0] == EXIT_DROP
    assert trades["entry_date"].iat[0] == s.index[1] and trades["exit_date"].iat[0] == s.index[3]
    assert trades["pnl"].iat[0] == pytest.approx(5 * 10_000) and daily.sum() == pytest.approx(50_000)
    lagged, _ = simulate("X", "X", "RATES", RATES, s, BacktestParams(lag=1))
    assert lagged["entry_date"].iat[0] == s.index[2] and lagged["exit_reason"].iat[0] == EXIT_DROP


def test_simulate_rates_trades_flip_and_open_position():
    # day: 0     1     2     3     4     5     6
    px = [4.00, 4.02, 4.05, 4.04, 4.01, 3.98, 3.95]
    g = [50, 85, 85, 82, 81, 60, 90]
    tr = [1, 1, 1, -1, -1, -1, -1]
    s = sig(px, g, tr)
    trades, daily = simulate("X", "X", "RATES", RATES, s, P)
    assert trades[["side", "days", "open"]].values.tolist() == [["Long", 2, False], ["Short", 2, False],
                                                                 ["Short", 0, True]]
    # long from 4.02 (day 1) to the flip close 4.04 (day 3): +2bp x 10k; short 4.04 -> 3.98 (day 5): +6bp x 10k
    assert trades["pnl"].tolist() == pytest.approx([20_000, 60_000, 0.0])
    assert trades["entry_date"].iloc[1] == trades["exit_date"].iloc[0]  # closed and reversed at the same close
    assert daily.sum() == pytest.approx(trades["pnl"].sum())
    assert daily.iloc[2] == pytest.approx(30_000)  # day 2 mark: 4.02 -> 4.05 long


def test_curve_uses_its_own_bp_scale():
    s = sig([10.0, 12.5], [90, 50], [1, 1])
    trades, _ = simulate("C", "C", "CURVE", CURVE, s, P)
    assert trades["pnl"].iloc[0] == pytest.approx(2.5 * 10_000)


def test_fx_points_and_index_pnl():
    s = sig([1300.0, 1313.0, 1313.0], [90, 50, 50], [1, 1, 1])
    fx, _ = simulate("USDKRW", "USDKRW", "FX", FX, s, P)
    assert fx["pnl"].iloc[0] == pytest.approx(100e6 * (1 - 1300 / 1313))      # USD P&L of long $100mm
    short = sig([1300.0, 1313.0], [90, 50], [-1, -1])
    assert simulate("USDKRW", "USDKRW", "FX", FX, short, P)[0]["pnl"].iloc[0] < 0

    pts = sig([-160.0, -150.0], [90, 50], [1, 1])
    spot = pd.Series([7.80, 7.82], index=pts.index)
    fp, _ = simulate("HKD1X3", "HKD1X3", "FX_POINTS", FX, pts, P, spot)
    assert fp["pnl"].iloc[0] == pytest.approx(100e6 * 1e-4 * 10 / 7.82)

    ix = sig([5000.0, 5100.0], [90, 50], [-1, -1])
    assert simulate("SP", "S&P", "INDEX", INDEX, ix, P)[0]["pnl"].iloc[0] == pytest.approx(-100e6 * 0.02)


def test_grade_history_is_point_in_time():
    price = wave(n=420, seed=5, base=4.0)
    start = price.index[300]
    g = grade_history(price, RATES, start)
    t = price.index[350]
    window = price[(price.index >= t - pd.DateOffset(years=1)) & (price.index <= t)]
    expected = momentum.analyse(window, RATES)
    assert g.at[t, "grade"] == pytest.approx(expected.grade, nan_ok=True) and g.at[t, "trend"] == expected.trend
    shocked = price.copy()
    shocked.iloc[351:] += 1.0
    g2 = grade_history(shocked, RATES, start)
    pd.testing.assert_frame_equal(g.loc[:t], g2.loc[:t])


# -------------------------------------------------------------------------------------------- metrics
def test_sharpe_and_drawdown():
    d = pd.Series([1.0, -1.0, 2.0, -3.0, 1.0])
    assert sharpe(d) == pytest.approx(d.mean() / d.std() * np.sqrt(252))
    assert np.isnan(sharpe(pd.Series([0.0, 0.0])))
    assert max_drawdown(pd.Series([1.0, 2.0, -4.0, 1.0])) == -4.0
    assert max_drawdown(pd.Series([-1.0, -1.0])) == -2.0  # losing from the start counts from zero
    assert usd(1_234_567) == "+$1.23mm" and usd(-2500) == "−$2k" and usd(np.nan) == "–"


# ----------------------------------------------------------------------------------------- end to end
def _prices(universe):
    return {"USDKRW": wave(n=520, seed=1, base=1300), "USD_2Y": wave(n=520, seed=2, base=4),
            "USD_10Y": wave(n=520, seed=3, base=4.3)}


def test_run_backtest_report_and_lag(universe):
    prices = _prices(universe)
    prices["USD_2s10s"] = prices["USD_10Y"] - prices["USD_2Y"]  # synthetic, loaded like the store would
    params = BacktestParams(years=0.6)
    res = run_backtest(universe, prices, params)
    assert set(res.assets) == {"USDKRW", "USD_2Y", "USD_10Y", "USD_2s10s"}
    assert {a.section for a in res.assets.values()} == {"Rates", "FX"}
    assert len(res.trades) > 0 and res.trades["entry_date"].min() >= res.start
    rates = section_summary(res, "Rates")
    assert rates["assets"] == 3 and rates["total_pnl"] == pytest.approx(res.daily("Rates").sum().sum())
    assert rates["trades"] == len(res.trades[res.trades["section"] == "Rates"])
    tab = asset_table(res, "FX")
    assert list(tab["stem"]) == ["USDKRW"] and 0 <= tab["time_in_market"].iloc[0] <= 1

    lagged = with_lag(res, 1, universe, prices)
    assert lagged.params.lag == 1
    a0, a1 = res.assets["USD_2Y"], lagged.assets["USD_2Y"]
    pd.testing.assert_frame_equal(a0.signals[["grade", "trend"]], a1.signals[["grade", "trend"]])
    assert a1.signals["position"].tolist() == a0.signals["position"].shift(1).fillna(0).astype(int).tolist()

    html_ = build_report(res, lagged)
    assert "<h2>Rates</h2>" in html_ and "<h2>FX</h2>" in html_ and "Equity" not in html_.split("<main>")[1][:200]
    assert "Rules and assumptions" in html_ and html_.count("plotly") > 0


def test_cli_backtest(universe, config_dir, tmp_path, monkeypatch, capsys):
    from maia import cli, settings
    from maia.data import store

    data = tmp_path / "data"
    monkeypatch.setattr(settings, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(settings, "DATA_DIR", data)
    monkeypatch.setattr(cli, "setup_logging", lambda name: None)
    for stem, s in _prices(universe).items():
        store.write_series(s, stem, "daily", data)
    out = tmp_path / "bt"
    assert cli.main(["backtest", "psmmt", "--years", "0.6", "--out", str(out), "--no-open"]) == 0
    files = sorted(p.name for p in out.iterdir())
    assert len(files) == 3 and files[0].endswith(".html")
    assert any(f.endswith("_trades.parquet") for f in files) and any(f.endswith("_daily.parquet") for f in files)
    assert "Report:" in capsys.readouterr().out
    # with no data the command ends with a one-line hint, not a traceback
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path / "empty")
    assert cli.main(["backtest", "psmmt", "--out", str(out), "--no-open"]) == 1
    assert "maia refresh" in capsys.readouterr().out
