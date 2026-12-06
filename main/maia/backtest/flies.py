"""Forward-fly backtest: NSS-residual signals, PCA- or NSS-weighted (levered) flies, half-life filter.

Data (point-in-time, no hindsight): the raw SOFR par panel through ratesrv.data.realtime_filter, then
* forwards on the node grid (1y1y .. 25y5y) bootstrapped from it,
* an NSS curve fitted each day to that day's zeros -> NSS fair forwards -> residual = actual - fair (bp),
* each point's residual z-score vs its own trailing history (z_window, z_min_obs),
* a rolling PCA of the forwards (pca.window) -> each day's raw eigenvectors.

Flies: every three adjacent forward points (left wing, belly, right wing). Belly +1 unit of DV01, wings
sized so the fly has no exposure to
* "pca": the day's raw PC1 and PC2 (rolling PCA eigenvectors), or
* "nss": the NSS level and slope factors (b0, b1): d(forward)/d(b) from the day's fitted curve.

Entry on day t (both schemes use the same signal): score = z_belly - z_left - z_right, |score| >= z_entry
(a cheap belly with rich wings scores high). Then the half-life test: with the weights of day t held fixed,
the fly's residual value w . resid over the trailing `hl_window` days is fitted with an AR(1),
v_s = a + rho v_{s-1}; half-life = ln 2 / -ln rho. Enter only if 0 < rho < 1 and half-life <= max_half_life,
and the wings hedge (sum |w| <= max_leverage). Direction: score > 0 -> receive the belly (pay wings).

Exit at the first close where the fly's residual value (entry weights) is back at its trailing mean, or
after min(max_hold, ceil(2 x half-life)) days. P&L from the actual forward-rate moves with the entry
weights, per belly DV01: pnl = -dir x dv01 x sum_i w_i (F_i,t - F_i,entry) x 100. One trade per fly and
scheme at a time. No carry or roll; costs are shown separately (par-swap equivalent legs x bid/offer).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from maia.analytics import nss
from maia.analytics.curve_pca import rolling_pca
from maia.analytics.flies import fly_weights, zscore
from maia.analytics.forwards import forward_panel, forward_rate
from maia.ratesrv.config import RatesRVConfig
from maia.ratesrv.data import read_panel, realtime_filter

logger = logging.getLogger(__name__)

SCHEMES = {"pca": "PCA-weighted (PC1/PC2-neutral)", "nss": "NSS-weighted (level/slope-neutral)"}


@dataclass(frozen=True)
class FlyParams:
    years: float = 5.0
    z_entry: float = 5.0             # |z_belly - z_left - z_right| needed to enter
    max_half_life: float = 15.0      # days; None = no half-life filter
    hl_window: int = 261             # trailing days for the AR(1) half-life fit
    hl_min_obs: int = 120
    max_hold: int = 30               # days, cap on 2 x half-life
    max_leverage: float = 10.0       # sum |weights|; above this the wings barely hedge
    dv01: float = 10_000.0           # USD per bp on the belly
    lag: int = 0                     # closes between the signal and the entry (0 = the signal day's close)
    par_costs: tuple[float, ...] = (0.1, 0.2)  # bp bid/offer per unit of par-swap DV01, round trip


@dataclass
class FlyData:
    """Everything the simulation needs, all point-in-time."""
    dates: pd.DatetimeIndex
    points: list[str]
    pairs: list[tuple[int, int]]
    fwd: np.ndarray        # (T, N) forwards, percent
    resid: np.ndarray      # (T, N) NSS residual, bp
    z: np.ndarray          # (T, N) residual z-scores
    eig: np.ndarray        # (T, N, 2) raw PC1, PC2 (NaN before the first PCA window)
    nss_sens: np.ndarray   # (T, N, 2) d forward / d (b0, b1)
    par: pd.DataFrame      # filtered par panel (for cost Jacobians)
    years: list[float]     # par tenors in years


def nss_sensitivities(params: pd.DataFrame, pairs: list[tuple[int, int]], h: float = 0.01) -> np.ndarray:
    """(T, N, 2): change in each forward (percent) per 1 unit (percent) of NSS b0 and b1, from each day's
    fitted curve (finite differences on the discount factors)."""
    horizon = max(b for _, b in pairs)
    T_ = np.arange(1, horizon + 1, dtype=float)
    P = params[nss.PARAMS].to_numpy()
    out = np.empty((len(P), len(pairs), 2))
    for d, row in enumerate(P):
        B = nss.basis(T_, row[4], row[5])
        z = B @ row[:4]
        D = np.exp(-z * T_ / 100)[None, :]
        base = np.array([forward_rate(D, a, b)[0] for a, b in pairs])
        for m in (0, 1):
            Db = np.exp(-(z + h * B[:, m]) * T_ / 100)[None, :]
            out[d, :, m] = (np.array([forward_rate(Db, a, b)[0] for a, b in pairs]) - base) / h
    return out


def prepare(cfg: RatesRVConfig, curve: str = "USD_SOFR", data_dir=None) -> FlyData:
    spec = cfg.curves[curve]
    raw = read_panel(curve, data_dir, "raw")
    if raw.empty:
        raise ValueError(f"no raw panel for {curve}: run `maia ratesrv build`")
    par, _ = realtime_filter(raw, cfg.panel)
    pairs = cfg.forward_pairs(curve)
    fwd = forward_panel(par, spec.years, pairs)
    fit = nss.fit_curve(par, spec.years, cfg.fair_value.nss)
    fair = np.column_stack([forward_rate(fit.discount, a, b) for a, b in pairs])
    resid = (fwd.to_numpy() - fair) * 100
    rdf = pd.DataFrame(resid, index=fwd.index, columns=fwd.columns)
    z = rdf.apply(lambda s: zscore(s, cfg.pca.z_window, cfg.pca.z_min_obs)).to_numpy()
    pca = rolling_pca(fwd, window=cfg.pca.window, n_factors=cfg.pca.n_factors, z_window=cfg.pca.z_window,
                      z_min_obs=cfg.pca.z_min_obs, maturities=cfg.maturities(curve, "fwd"))
    eig = np.full((len(fwd), len(pairs), 2), np.nan)
    wide = pca.eig[pca.eig["pc"].isin(["PC1", "PC2"])].pivot_table(index="date", columns=["pc", "tenor"],
                                                                     values="loading")
    pos = fwd.index.get_indexer(wide.index)
    for m, pc in enumerate(["PC1", "PC2"]):
        eig[pos, :, m] = wide[pc].reindex(columns=list(fwd.columns)).to_numpy()
    return FlyData(dates=fwd.index, points=list(fwd.columns), pairs=pairs, fwd=fwd.to_numpy(), resid=resid, z=z,
                   eig=eig, nss_sens=nss_sensitivities(fit.params, pairs), par=par, years=list(spec.years))


def half_life(v: np.ndarray) -> tuple[float, float, float]:
    """(half-life in days, rho, mean) from an AR(1) fit v_s = a + rho v_{s-1}. inf if not mean-reverting."""
    v = v[np.isfinite(v)]
    if len(v) < 10:
        return np.inf, np.nan, np.nan
    x, y = v[:-1], v[1:]
    rho, a = np.polyfit(x, y, 1)
    if not 0 < rho < 1:
        return np.inf, float(rho), float(v.mean())
    return float(math.log(2) / -math.log(rho)), float(rho), float(a / (1 - rho))


def _weights(data: FlyData, scheme: str, t: int, i: int, j: int, k: int) -> np.ndarray:
    L = data.eig[t] if scheme == "pca" else data.nss_sens[t]
    if not np.isfinite(L[[i, j, k]]).all():
        return np.full(len(data.points), np.nan)
    return fly_weights(L, i, j, k)


def par_legs(data: FlyData, t: int, w: np.ndarray, h: float = 1e-4) -> float:
    """Sum of |par-swap DV01| needed to replicate the forward fly w (per unit belly DV01) on day t."""
    row = data.par.iloc[t].to_numpy()
    cols = data.par.columns
    base = forward_panel(pd.DataFrame([row], columns=cols), data.years, data.pairs).to_numpy()[0]
    J = np.empty((len(data.pairs), len(row)))
    for n in range(len(row)):
        b = row.copy()
        b[n] += h
        J[:, n] = (forward_panel(pd.DataFrame([b], columns=cols), data.years, data.pairs).to_numpy()[0] - base) / h
    return float(np.abs(w @ J).sum())


@dataclass
class FlyResult:
    params: FlyParams
    start: pd.Timestamp
    end: pd.Timestamp
    trades: pd.DataFrame
    daily: pd.DataFrame          # date x scheme, daily P&L (USD, gross)
    candidates: pd.DataFrame     # every day/fly/scheme where |score| >= z_entry, with its half-life and outcome
    notes: list[str] = field(default_factory=list)


def simulate(data: FlyData, params: FlyParams, schemes=("pca", "nss")) -> FlyResult:
    dates = data.dates
    end = dates[-1]
    start = end - pd.DateOffset(months=round(params.years * 12))
    t0 = int(dates.searchsorted(start))
    n_days, n = len(dates), len(data.points)
    flies = [(i, i + 1, i + 2) for i in range(n - 2)]
    trades, cands = [], []
    daily = {s: np.zeros(n_days) for s in schemes}
    for scheme in schemes:
        for i, j, k in flies:
            name = f"{data.points[i]}/{data.points[j]}/{data.points[k]}"
            t = t0
            while t < n_days - 1:
                zb, zl, zr = data.z[t, j], data.z[t, i], data.z[t, k]
                score = zb - zl - zr
                if not np.isfinite(score) or abs(score) < params.z_entry:
                    t += 1
                    continue
                w = _weights(data, scheme, t, i, j, k)
                lev = float(np.abs(w).sum()) if np.isfinite(w).all() else np.inf
                lo = max(0, t - params.hl_window + 1)
                hist = data.resid[lo:t + 1] @ w if np.isfinite(w).all() else np.array([])
                hl, rho, mu = half_life(hist) if len(hist) >= params.hl_min_obs else (np.inf, np.nan, np.nan)
                ok_hl = params.max_half_life is None or hl <= params.max_half_life
                ok = np.isfinite(lev) and lev <= params.max_leverage and np.isfinite(mu) and ok_hl
                cands.append({"scheme": scheme, "fly": name, "date": dates[t], "score": score, "half_life": hl,
                              "rho": rho, "leverage": lev, "entered": bool(ok)})
                if not ok:
                    t += 1
                    continue
                d = 1 if score > 0 else -1                   # +1: belly cheap -> receive belly, pay wings
                hold_max = int(min(params.max_hold, max(1, math.ceil(2 * hl)))) if np.isfinite(hl) \
                    else params.max_hold
                e = t + params.lag                           # entry close (weights and signal from day t)
                if e >= n_days - 1:
                    break
                x = e + 1
                while x < n_days - 1:
                    v = data.resid[x] @ w
                    if d * (v - mu) <= 0 or x - e >= hold_max:
                        break
                    x += 1
                path = -d * params.dv01 * ((data.fwd[e:x + 1] - data.fwd[e]) @ w) * 100
                daily[scheme][e + 1:x + 1] += np.diff(path)
                reason = "reverted" if d * (data.resid[x] @ w - mu) <= 0 else \
                    ("time" if x - e >= hold_max else "end of data")
                trades.append({"scheme": scheme, "fly": name, "side": "Receive belly" if d > 0 else "Pay belly",
                               "signal_date": dates[t], "entry_date": dates[e], "exit_date": dates[x],
                               "days": int(x - e), "score": score, "half_life": hl, "w_left": w[i], "w_right": w[k],
                               "leverage": lev, "signal_value_bp": float(data.resid[t] @ w),
                               "entry_value_bp": float(data.resid[e] @ w), "mean_bp": mu,
                               "exit_value_bp": float(data.resid[x] @ w), "pnl": float(path[-1]),
                               "exit_reason": reason, "par_legs": par_legs(data, e, w)})
                t = x + 1
    tr = pd.DataFrame(trades)
    for c in params.par_costs:
        if len(tr):
            tr[f"net@{c:g}bp"] = tr["pnl"] - c * tr["par_legs"] * params.dv01
    dd = pd.DataFrame(daily, index=dates).iloc[t0:]
    return FlyResult(params=params, start=dates[t0], end=end, trades=tr, daily=dd, candidates=pd.DataFrame(cands))


# --------------------------------------------------------------------------------------------- metrics
def summary(res: FlyResult, scheme: str) -> dict:
    tr = res.trades[res.trades["scheme"] == scheme] if len(res.trades) else res.trades
    d = res.daily[scheme] if scheme in res.daily else pd.Series(dtype=float)
    cum = d.cumsum()
    sd = d.std(ddof=1)
    out = {
        "scheme": SCHEMES[scheme], "trades": len(tr), "total_pnl": float(tr["pnl"].sum()) if len(tr) else 0.0,
        "hit_rate": float((tr["pnl"] > 0).mean()) if len(tr) else np.nan,
        "avg_trade": float(tr["pnl"].mean()) if len(tr) else np.nan,
        "avg_days": float(tr["days"].mean()) if len(tr) else np.nan,
        "avg_half_life": float(tr["half_life"].mean()) if len(tr) else np.nan,
        "sharpe": float(d.mean() / sd * np.sqrt(252)) if len(d) > 1 and sd > 0 else np.nan,
        "max_dd": float((cum - cum.cummax().clip(lower=0)).min()) if len(cum) else 0.0,
        "avg_par_legs": float(tr["par_legs"].mean()) if len(tr) else np.nan,
        "reverted": float((tr["exit_reason"] == "reverted").mean()) if len(tr) else np.nan,
    }
    for c in res.params.par_costs:
        col = f"net@{c:g}bp"
        out[col] = float(tr[col].sum()) if len(tr) and col in tr else np.nan
    cand = res.candidates[res.candidates["scheme"] == scheme] if len(res.candidates) else res.candidates
    out["signals"] = int(len(cand))
    return out


def sensitivity(data: FlyData, base: FlyParams, z_levels=(3.0, 4.0, 5.0, 6.0), hl_caps=(15.0, None),
                lags=(0, 1, 2)) -> pd.DataFrame:
    """Total P&L, trades and hit rate per scheme over a grid of entry threshold x half-life cap x lag."""
    rows = []
    net = f"net@{base.par_costs[-1]:g}bp"
    for zl in z_levels:
        for cap in hl_caps:
            for lag in lags:
                p = FlyParams(**{**base.__dict__, "z_entry": zl, "max_half_life": cap, "lag": lag})
                r = simulate(data, p)
                for s in SCHEMES:
                    sm = summary(r, s)
                    rows.append({"z_entry": zl, "max_half_life": "none" if cap is None else f"{cap:g}d", "lag": lag,
                                 "scheme": s, "trades": sm["trades"], "total_pnl": sm["total_pnl"],
                                 "hit_rate": sm["hit_rate"], "sharpe": sm["sharpe"], net: sm[net]})
    return pd.DataFrame(rows)


def event_count(trades: pd.DataFrame) -> int:
    """Distinct signal dates: adjacent flies share points, so one dislocated point can trigger several."""
    return int(trades["signal_date"].nunique()) if len(trades) else 0
