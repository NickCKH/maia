"""PSMMT momentum-grade backtest.

Signal (point-in-time, no look-ahead): on each day t, the screener's momentum grade and trend for the
asset, computed by maia.analytics.momentum.analyse on the daily closes in [t - lookback, t]. That is
exactly what the PSMMT table showed on day t with its default 1-year time slicer.

Rule (default, entry="cross", drop=10): open a trade at a close where the grade crosses the threshold
(previous close below it), long if the trend is Bull, short if Bear. Cut it at the first close where the
grade is below the threshold, or 10+ points below its highest close since entry, or the trend has flipped.
A new trade needs a fresh cross. The original rule (entry="level", drop=None) holds a position whenever
the grade is at or above the threshold and closes-and-reverses on a trend flip. See trade_signals.
The position decided at the close of day t is executed at the close of day t + lag (0 = that close).

Sizing and P&L (USD, no costs, no carry):
* RATES, CURVE   10k DV01 per bp of the series: pnl = dir x dv01 x (x_t - x_entry) x diff_scale
                 (rates are stored in percent -> diff_scale 100; curves are already in bp). Long =
                 positioned for the series to rise (for a rate: pay fixed).
* FX             USD notional N against the local currency (all pairs are USDxxx, incl. outright
                 forwards): pnl = dir x N x (1 - S_entry / S_t), the local P&L converted at S_t.
* FX_POINTS      forward points in pips on USD notional N: pnl = dir x N x pip x (p_t - p_entry) / spot_t,
                 spot = the USD<ccy> spot in the universe (e.g. HKD1X3 -> USDHKD).
* INDEX, COMDTY  USD notional N, currency-hedged: pnl = dir x N x (P_t / P_entry - 1).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from maia.analytics import momentum
from maia.universe import AssetType, Universe

logger = logging.getLogger(__name__)

SECTIONS = {"RATES": "Rates", "CURVE": "Rates", "FX": "FX", "FX_POINTS": "FX",
            "INDEX": "Equity & commodity", "COMDTY": "Equity & commodity"}
SECTION_ORDER = ["Rates", "FX", "Equity & commodity"]
TRADING_DAYS = 252


@dataclass(frozen=True)
class BacktestParams:
    years: float = 2.0             # backtest window, ending on the latest stored close
    threshold: float = 80.0        # momentum grade that opens a trade
    entry: str = "cross"           # "cross": the grade crosses the threshold at a close; "level": it is at/above it
    drop: float | None = 10.0      # cut when the grade is this far below its peak since entry (None = off)
    lookback_years: int = 1        # grade window, as the screener's default time slicer
    lag: int = 0                   # 0 = trade at the signal day's close, 1 = the next close
    rates_dv01: float = 10_000.0   # USD per bp
    fx_notional: float = 100e6     # USD
    other_notional: float = 100e6  # USD, equity indices and commodities
    pip: float = 1e-4              # FX_POINTS: one point in currency units


@dataclass
class AssetResult:
    stem: str
    name: str
    type: str
    section: str
    signals: pd.DataFrame   # date x [price, grade, trend, signal]
    trades: pd.DataFrame
    daily: pd.Series        # daily P&L, USD, over the backtest window (0 when flat)


@dataclass
class BacktestResult:
    params: BacktestParams
    start: pd.Timestamp
    end: pd.Timestamp
    assets: dict[str, AssetResult] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)  # not backtested, with the reason
    notes: dict[str, str] = field(default_factory=dict)    # backtested, with a caveat

    @property
    def trades(self) -> pd.DataFrame:
        frames = [a.trades for a in self.assets.values() if len(a.trades)]
        return pd.concat(frames, ignore_index=True) if frames else empty_trades()

    def daily(self, section: str | None = None) -> pd.DataFrame:
        """date x stem daily P&L (0 when flat or when the asset did not trade that day)."""
        cols = {s: a.daily for s, a in self.assets.items() if section is None or a.section == section}
        return pd.DataFrame(cols).fillna(0.0).sort_index() if cols else pd.DataFrame()


def empty_trades() -> pd.DataFrame:
    return pd.DataFrame(columns=["stem", "name", "type", "section", "side", "entry_date", "exit_date", "entry_px",
                                 "exit_px", "entry_grade", "days", "pnl", "open", "exit_reason"])


# ------------------------------------------------------------------------------------------- signals
def grade_history(price: pd.Series, atype: AssetType, start: pd.Timestamp, lookback_years: int = 1) -> pd.DataFrame:
    """Point-in-time grade and trend for every close from `start`: on day t, momentum.analyse on the
    closes in [t - lookback, t] (the screener's default window)."""
    price = price.dropna().astype(float).sort_index()
    idx = price.index
    rows = []
    for t in idx[idx >= start]:
        lo = idx.searchsorted(t - pd.DateOffset(years=lookback_years), side="left")
        hi = idx.searchsorted(t, side="right")
        m = momentum.analyse(price.iloc[lo:hi], atype)
        rows.append((t, float(price.loc[t]), m.grade, m.trend))
    return pd.DataFrame(rows, columns=["date", "price", "grade", "trend"]).set_index("date")


EXIT_BELOW, EXIT_DROP, EXIT_FLIP, EXIT_NOGRADE = "below threshold", "fell from peak", "trend flip", "no grade"


def trade_signals(sig: pd.DataFrame, params: BacktestParams) -> pd.DataFrame:
    """The position wanted after each close (+1 / -1 / 0) and, on exit closes, why the trade was cut.

    entry "cross": open only on a close where the grade crosses the threshold (previous close below it,
                   or no grade); "level": whenever the grade is at or above it (the original rule).
    Cut at the first close where the grade is below the threshold, or `drop` points below its highest
    close since entry (drop None = off), or the trend no longer matches the trade. In "level" mode a cut
    on a trend flip with the grade still high reopens the other way at the same close; in "cross" mode a
    new trade always needs a fresh cross."""
    g = sig["grade"].to_numpy(dtype=float)
    tr = sig["trend"].to_numpy()
    thr, drop = params.threshold, params.drop
    want = np.zeros(len(g), dtype=int)
    why = np.full(len(g), "", dtype=object)
    held, peak = 0, np.nan
    for t in range(len(g)):
        gt = g[t]
        if held:
            if not np.isfinite(gt):
                why[t] = EXIT_NOGRADE
            elif gt < thr:
                why[t] = EXIT_BELOW
            elif drop is not None and gt <= peak - drop:
                why[t] = EXIT_DROP
            elif tr[t] != held:
                why[t] = EXIT_FLIP
            else:
                peak = max(peak, gt)
            if why[t]:
                held = 0
        # A cut close can reopen only in "level" mode after a trend flip (the original close-and-reverse)
        if not held and (not why[t] or (params.entry == "level" and why[t] == EXIT_FLIP)):
            above = np.isfinite(gt) and gt >= thr and tr[t] != 0
            crossed = t > 0 and not (np.isfinite(g[t - 1]) and g[t - 1] >= thr)
            if above and (params.entry == "level" or crossed):
                held, peak = int(tr[t]), gt
        want[t] = held
    return pd.DataFrame({"want": want, "exit_reason": why}, index=sig.index)


def positions(sig: pd.DataFrame, params: BacktestParams) -> pd.Series:
    """Position held from each close to the next, executed `params.lag` closes after the signal."""
    return trade_signals(sig, params)["want"].shift(params.lag).fillna(0).astype(int)


# ------------------------------------------------------------------------------------------------ P&L
def pnl_path(kind: str, px: np.ndarray, entry_px: float, direction: int, params: BacktestParams,
             atype: AssetType, spot: np.ndarray | None = None) -> np.ndarray:
    """Mark-to-market P&L (USD) of one position at each close in `px`, opened at `entry_px`."""
    if kind in ("RATES", "CURVE"):
        return direction * params.rates_dv01 * (px - entry_px) * atype.diff_scale
    if kind == "FX":
        return direction * params.fx_notional * (1.0 - entry_px / px)
    if kind == "FX_POINTS":
        if spot is None:
            raise ValueError("FX_POINTS needs a spot series")
        return direction * params.fx_notional * params.pip * (px - entry_px) / spot
    return direction * params.other_notional * (px / entry_px - 1.0)


def simulate(stem: str, name: str, kind: str, atype: AssetType, sig: pd.DataFrame, params: BacktestParams,
             spot: pd.Series | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """(trades, daily P&L) for one asset from its point-in-time signals."""
    ts = trade_signals(sig, params)
    reasons = ts["exit_reason"].to_numpy()
    pos = ts["want"].shift(params.lag).fillna(0).astype(int)
    px = sig["price"].to_numpy()
    sp = spot.reindex(sig.index).ffill().bfill().to_numpy() if spot is not None else None
    n = len(sig)
    mtm_change = np.zeros(n)
    trades = []
    p = pos.to_numpy()
    t = 0
    while t < n:
        d = p[t]
        if d == 0:
            t += 1
            continue
        a = t
        while t + 1 < n and p[t + 1] == d:
            t += 1
        b = t                           # held from close a through the close of b ...
        x = b + 1 if b + 1 < n else b   # ... closed at the close of b + 1 (or marked at the last close)
        open_ = b + 1 >= n
        path = pnl_path(kind, px[a:x + 1], px[a], int(d), params, atype, sp[a:x + 1] if sp is not None else None)
        mtm_change[a + 1:x + 1] += np.diff(path)
        trades.append({"stem": stem, "name": name, "type": kind, "section": SECTIONS.get(kind, "Other"),
                       "side": "Long" if d > 0 else "Short", "entry_date": sig.index[a], "exit_date": sig.index[x],
                       "entry_px": px[a], "exit_px": px[x], "entry_grade": sig["grade"].iat[a - params.lag]
                       if a - params.lag >= 0 else np.nan, "days": int(x - a), "pnl": float(path[-1]),
                       "open": open_, "exit_reason": "open" if open_ else (reasons[x - params.lag] or "")})
        t = b + 1
    tr = pd.DataFrame(trades) if trades else empty_trades()
    return tr, pd.Series(mtm_change, index=sig.index, name=stem)


def _spot_for(stem: str, universe: Universe) -> str | None:
    """USD<ccy> spot for an FX_POINTS stem named after its currency (HKD1X3 -> USDHKD)."""
    cand = f"USD{stem[:3].upper()}"
    return cand if cand in universe.stems else None


def run_backtest(universe: Universe, prices: dict[str, pd.Series], params: BacktestParams = BacktestParams(),
                 end: pd.Timestamp | None = None) -> BacktestResult:
    """Backtest every universe asset whose type has a section. `prices` are daily closes."""
    latest = max((s.index.max() for s in prices.values() if len(s)), default=None)
    if latest is None:
        raise ValueError("no price data")
    end = pd.Timestamp(end) if end is not None else latest
    start = end - pd.DateOffset(months=round(params.years * 12))  # fractional years allowed (0.5 = 6 months)
    res = BacktestResult(params=params, start=start, end=end)
    for stem in universe.stems:
        kind = universe.spec(stem).type
        if kind not in SECTIONS:
            res.skipped[stem] = f"type {kind} has no sizing"
            continue
        price = prices.get(stem, pd.Series(dtype=float)).loc[:end].dropna()
        if price.empty:
            res.skipped[stem] = "no data"
            continue
        if price.index.min() > start - pd.DateOffset(years=params.lookback_years):
            res.notes[stem] = (f"history starts {price.index.min():%d %b %Y}: early grades use less than "
                               f"{params.lookback_years}y of data (as the screener would)")
        spot = None
        if kind == "FX_POINTS":
            spot_stem = _spot_for(stem, universe)
            if spot_stem is None:
                res.skipped[stem] = "no USD spot series to convert points"
                continue
            spot = prices[spot_stem]
        atype = universe.type_of(stem)
        sig = grade_history(price, atype, start, params.lookback_years)
        if sig.empty:
            res.skipped[stem] = "no closes in the window"
            continue
        trades, daily = simulate(stem, universe.name(stem), kind, atype, sig, params, spot)
        res.assets[stem] = AssetResult(stem=stem, name=universe.name(stem), type=kind, section=SECTIONS[kind],
                                       signals=sig.assign(position=positions(sig, params)),
                                       trades=trades, daily=daily)
        logger.info("%s: %d trades, P&L %s", stem, len(trades), f"{daily.sum():+,.0f}")
    return res


def with_lag(res: BacktestResult, lag: int, universe: Universe, prices: dict[str, pd.Series]) -> BacktestResult:
    """The same backtest executed `lag` closes after each signal. Reuses the stored grades (only the
    trades change), so it is cheap."""
    params = BacktestParams(**{**res.params.__dict__, "lag": lag})
    out = BacktestResult(params=params, start=res.start, end=res.end, skipped=dict(res.skipped),
                         notes=dict(res.notes))
    for stem, a in res.assets.items():
        sig = a.signals[["price", "grade", "trend"]]
        spot = prices[_spot_for(stem, universe)] if a.type == "FX_POINTS" else None
        trades, daily = simulate(stem, a.name, a.type, universe.type_of(stem), sig, params, spot)
        out.assets[stem] = AssetResult(stem=stem, name=a.name, type=a.type, section=a.section,
                                       signals=sig.assign(position=positions(sig, params)),
                                       trades=trades, daily=daily)
    return out


# -------------------------------------------------------------------------------------------- metrics
def sharpe(daily: pd.Series) -> float:
    """Annualised Sharpe of a daily P&L series (flat days count as 0). NaN without variation."""
    sd = daily.std(ddof=1)
    return float(daily.mean() / sd * np.sqrt(TRADING_DAYS)) if len(daily) > 1 and sd > 0 else np.nan


def max_drawdown(daily: pd.Series) -> float:
    """Largest peak-to-trough fall of cumulative P&L (a negative number, USD)."""
    cum = daily.cumsum()
    return float((cum - cum.cummax().clip(lower=0)).min()) if len(cum) else 0.0


def trade_stats(tr: pd.DataFrame) -> dict:
    wins, losses = tr.loc[tr["pnl"] > 0, "pnl"], tr.loc[tr["pnl"] < 0, "pnl"]
    return {
        "trades": len(tr),
        "hit_rate": float((tr["pnl"] > 0).mean()) if len(tr) else np.nan,
        "avg_trade": float(tr["pnl"].mean()) if len(tr) else np.nan,
        "avg_win": float(wins.mean()) if len(wins) else np.nan,
        "avg_loss": float(losses.mean()) if len(losses) else np.nan,
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else np.nan,
        "avg_days": float(tr["days"].mean()) if len(tr) else np.nan,
        "best": float(tr["pnl"].max()) if len(tr) else np.nan,
        "worst": float(tr["pnl"].min()) if len(tr) else np.nan,
        "long_pnl": float(tr.loc[tr["side"] == "Long", "pnl"].sum()),
        "short_pnl": float(tr.loc[tr["side"] == "Short", "pnl"].sum()),
        **{f"exit_{k}": int((tr["exit_reason"] == r).sum()) if "exit_reason" in tr else 0
           for k, r in (("below", EXIT_BELOW), ("drop", EXIT_DROP), ("flip", EXIT_FLIP), ("open", "open"))},
    }


def asset_table(res: BacktestResult, section: str) -> pd.DataFrame:
    rows = []
    for a in res.assets.values():
        if a.section != section:
            continue
        d = a.daily.loc[res.start:]
        in_mkt = float((a.signals["position"].loc[res.start:] != 0).mean()) if len(a.signals) else np.nan
        rows.append({"stem": a.stem, "name": a.name, "type": a.type, "pnl": float(d.sum()), "sharpe": sharpe(d),
                     "max_dd": max_drawdown(d), "time_in_market": in_mkt, **trade_stats(a.trades)})
    return pd.DataFrame(rows).sort_values("pnl", ascending=False, ignore_index=True) if rows else pd.DataFrame()


def section_summary(res: BacktestResult, section: str) -> dict:
    daily = res.daily(section).loc[res.start:]
    tab = asset_table(res, section)
    tr = res.trades
    tr = tr[tr["section"] == section] if len(tr) else tr
    total = daily.sum(axis=1) if len(daily) else pd.Series(dtype=float)
    traded = tab[tab["trades"] > 0] if len(tab) else tab
    return {
        "section": section,
        "assets": len(tab),
        "assets_traded": len(traded),
        "total_pnl": float(total.sum()) if len(total) else 0.0,
        "avg_sharpe": float(traded["sharpe"].mean()) if len(traded) else np.nan,
        "portfolio_sharpe": sharpe(total) if len(total) else np.nan,
        "max_dd": max_drawdown(total) if len(total) else 0.0,
        "avg_time_in_market": float(tab["time_in_market"].mean()) if len(tab) else np.nan,
        **trade_stats(tr),
    }
