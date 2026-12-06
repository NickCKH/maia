import numpy as np
import pandas as pd
import pytest

from maia.backtest.flies import (
    FlyData,
    FlyParams,
    event_count,
    half_life,
    nss_sensitivities,
    simulate,
    summary,
)
from maia.backtest.fly_report import build_report, build_text

POINTS = ["1y1y", "2y1y", "3y1y", "4y1y", "5y1y"]
PAIRS = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]


def test_half_life_of_ar1():
    rng = np.random.default_rng(0)
    rho = 0.5 ** (1 / 5)  # half-life 5 days
    v = np.zeros(5000)
    for t in range(1, len(v)):
        v[t] = rho * v[t - 1] + rng.normal()
    hl, r, mu = half_life(v)
    assert hl == pytest.approx(5, rel=0.15) and r == pytest.approx(rho, abs=0.02) and abs(mu) < 0.5
    assert half_life(np.cumsum(rng.normal(size=500)))[0] > 50 or np.isinf(half_life(np.arange(50.0))[0])
    assert np.isinf(half_life(np.array([1.0, 2.0]))[0])


def test_nss_sensitivities_level_moves_all_forwards_equally():
    params = pd.DataFrame([[3.8, -0.6, 1.2, 0.9, 1.4, 9.0]], columns=["b0", "b1", "b2", "b3", "tau1", "tau2"])
    S = nss_sensitivities(params, PAIRS)
    assert S.shape == (1, 5, 2)
    # +1 in b0 lifts every forward by the same amount: ~1.03, not 1, because b0 is a continuous zero rate
    # and forwards are quoted annual act/360
    assert np.ptp(S[0, :, 0]) < 0.005 and 1.0 < S[0, 0, 0] < 1.05
    assert (np.diff(S[0, :, 1]) < 0).all()                           # b1 matters most at the front


def synthetic_data(n_days=600, spike_day=500, seed=0) -> FlyData:
    """Forwards = common level + slope moves (fully hedged by both schemes) + noisy, mean-reverting point
    residuals; on spike_day the 3y1y belly gets a +20bp dislocation that decays with a ~2 day half-life."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n_days, freq="B").as_unit("ns")
    n = len(POINTS)
    level = np.cumsum(rng.normal(0, 0.03, n_days))
    slope = np.cumsum(rng.normal(0, 0.01, n_days))
    shape_l, shape_s = np.ones(n), np.linspace(-1, 1, n)
    resid = np.zeros((n_days, n))
    for t in range(1, n_days):
        resid[t] = 0.5 * resid[t - 1] + rng.normal(0, 1.0, n)        # bp, half-life ~1 day
    resid[spike_day:spike_day + 8, 2] += 20 * 0.7 ** np.arange(8)
    fwd = 4.0 + np.outer(level, shape_l) + np.outer(slope, shape_s) + resid / 100
    z = pd.DataFrame(resid).apply(lambda s: (s - s.rolling(261, min_periods=60).mean())
                                  / s.rolling(261, min_periods=60).std()).to_numpy()
    L = np.column_stack([shape_l / np.linalg.norm(shape_l), shape_s / np.linalg.norm(shape_s)])
    eig = np.repeat(L[None], n_days, axis=0)
    par = pd.DataFrame(4.0 + np.zeros((n_days, 6)), index=dates, columns=[f"{y}Y" for y in range(1, 7)])
    return FlyData(dates=dates, points=POINTS, pairs=PAIRS, fwd=fwd, resid=resid, z=z, eig=eig, nss_sens=eig.copy(),
                   par=par, years=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])


def test_simulate_trades_the_dislocated_belly():
    data = synthetic_data()
    res = simulate(data, FlyParams(years=2, z_entry=5, max_half_life=15))
    t = res.trades
    hit = t[(t["fly"] == "2y1y/3y1y/4y1y") & (t["signal_date"] == data.dates[500])]
    assert len(hit) == 2 and set(hit["scheme"]) == {"pca", "nss"}    # both schemes, same signal
    row = hit.iloc[0]
    assert row["side"] == "Receive belly" and row["pnl"] > 0 and row["w_left"] < 0 and row["w_right"] < 0
    assert row["half_life"] < 15 and row["exit_reason"] in {"reverted", "time"}
    # the fly is level/slope-neutral, so the common moves do not leak into the P&L
    w = np.zeros(5)
    w[1:4] = [row["w_left"], 1, row["w_right"]]
    assert abs(w @ data.eig[0][:, 0]) < 1e-9 and abs(w @ data.eig[0][:, 1]) < 1e-9
    assert "net@0.2bp" in t and event_count(t) >= 1
    s = summary(res, "pca")
    assert s["trades"] == len(t[t["scheme"] == "pca"]) and s["total_pnl"] == pytest.approx(res.daily["pca"].sum())


def test_half_life_filter_and_lag():
    data = synthetic_data()
    strict = simulate(data, FlyParams(years=2, z_entry=5, max_half_life=0.01))
    assert strict.trades.empty and len(strict.candidates) and not strict.candidates["entered"].any()
    lag1 = simulate(data, FlyParams(years=2, z_entry=5, lag=1))
    t = lag1.trades
    assert (t["entry_date"] > t["signal_date"]).all()


def test_report_builds():
    data = synthetic_data()
    res = simulate(data, FlyParams(years=2))
    lag = simulate(data, FlyParams(years=2, lag=1))
    text = build_report(res, lag, None)
    assert "PCA-weighted" in text and "NSS-weighted" in text and "Read this first" in text
    plain = build_text(res, lag, None)
    assert "RESULTS" in plain and "Trade log:" in plain and plain.isascii()
