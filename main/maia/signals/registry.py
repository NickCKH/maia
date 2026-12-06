"""Signal registry: each signal declares the screener columns it produces and a function that
computes them for one asset. The screener table is built from these declarations, so adding a
signal means registering it here (calculation lives in maia.analytics)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from maia import settings
from maia.analytics import flag, momentum
from maia.analytics.stats import change_last, zscore_last
from maia.universe import AssetType

# Column kinds drive formatting in the dashboard:
#   price  - column decimals         move  - value + per-row unit (% / bp / pts)
#   z, num - fixed decimals          int   - whole number
#   grade  - 0-100 with heat colour  text  - as is
#   angle  - signed degrees, green (+) / red (-)
KINDS = {"price", "move", "z", "num", "int", "grade", "text", "angle"}


@dataclass(frozen=True)
class Column:
    field: str
    header: str
    kind: str
    decimals: int = 2
    tooltip: str = ""
    hidden: bool = False  # computed and stored, but not shown as a table column


@dataclass(frozen=True)
class SignalContext:
    stem: str
    atype: AssetType
    price: pd.Series   # series at the frequency being screened
    daily: pd.Series   # daily series (z-scores and fixed-period changes always use daily)


@dataclass(frozen=True)
class Signal:
    name: str
    columns: tuple[Column, ...]
    compute: Callable[[SignalContext], dict]


SIGNALS: list[Signal] = []


def register(signal: Signal) -> Signal:
    for c in signal.columns:
        if c.kind not in KINDS:
            raise ValueError(f"{signal.name}.{c.field}: unknown column kind {c.kind!r}")
    SIGNALS[:] = [s for s in SIGNALS if s.name != signal.name] + [signal]
    return signal


def columns() -> list[Column]:
    return [c for s in SIGNALS for c in s.columns]


# --- Built-in signals -------------------------------------------------------------------------

def _levels(ctx: SignalContext) -> dict:
    out = {"last": float(ctx.price.dropna().iloc[-1]) if ctx.price.notna().any() else np.nan}
    for field, bars in settings.CHANGE_WINDOWS.items():
        out[field] = change_last(ctx.daily, bars, ctx.atype)
    return out


register(Signal("levels", (
    Column("last", "Last", "price", 2, tooltip="Latest price at the active timeframe"),
    Column("chg_1d", "1D", "move", tooltip="Change over 1 daily bar (% or bp/pts by asset type)"),
    Column("chg_1w", "1W", "move", tooltip="Change over 5 daily bars"),
    Column("chg_1m", "1M", "move", tooltip="Change over 21 daily bars"),
), _levels))


def _zscores(ctx: SignalContext) -> dict:
    return {field: zscore_last(ctx.daily, n) for field, n in settings.ZSCORE_WINDOWS.items()}


register(Signal("zscore", (
    Column("z_6m", "6m Z", "z", tooltip="Price z-score vs trailing 126 daily bars"),
    Column("z_1y", "1y Z", "z", tooltip="Price z-score vs trailing 252 daily bars"),
), _zscores))


def _macd_momentum(ctx: SignalContext) -> dict:
    m = momentum.analyse(ctx.price, ctx.atype).to_dict()
    m["cross"] = {1: "Bull", -1: "Bear"}.get(m.pop("direction"), "")
    m["trend_dir"] = m["trend"]        # +1 / -1
    m["trend"] = m.pop("trend_label")  # "Bull" / "Bear", "Bull ⚠" while an opposite cross is unconfirmed
    return m


register(Signal("macd_momentum", (
    Column("trend", "Trend", "text",
           tooltip="The move the grade describes. A new MACD cross takes over once its move has retraced "
                   f"{momentum.TREND_CONFIRM:.0%} of the prior leg; until then the prior move stays the trend "
                   "(⚠ = an opposite cross is not confirmed yet). Hover a cell for details"),
    Column("trend_note", "Trend note", "text", hidden=True),
    Column("trend_confirmed", "Trend confirmed", "text", hidden=True),
    Column("trend_since", "Trend bars", "int", hidden=True),
    Column("cross", "Cross", "text", tooltip="Direction of the most recent MACD crossover"),
    Column("trend_dir", "Trend dir", "int", hidden=True),
    Column("periods_since_cross", "Since Cross", "int", tooltip="Bars since the most recent crossover"),
    Column("gradient", "Gradient", "angle", 1,
           tooltip="Angle of the MACD line at the cross (bar before -> cross bar), in degrees, normalised "
                   "by its trailing 20-bar volatility. + = MACD moving with the cross"),
    Column("curr_move", "Curr Move", "move",
           tooltip="From the preceding move's extremum (this move's launch point) to the latest bar"),
    Column("prec_move", "Prec Move", "move", tooltip="Prior cross-to-cross move, extremum to extremum"),
    Column("periods_prec", "Prec Bars", "int", tooltip="Bar count of the prior move", hidden=True),
    Column("grade", "Grade", "grade", 0, tooltip="Momentum score 0-100"),
    Column("ratio", "Ratio", "num", 2, hidden=True),
    Column("new_extreme", "New extreme", "text", hidden=True),
    Column("give_back", "Given back", "num", 2, hidden=True),
    Column("progress", "Progress", "num", 2, hidden=True),
    Column("score_retrace", "Retracement", "num", 1, hidden=True),
    Column("score_periods", "Periods", "num", 1, hidden=True),
    Column("score_gradient", "Gradient score", "num", 1, hidden=True),
), _macd_momentum))


def _flag(ctx: SignalContext) -> dict:
    r = flag.analyse_flag(ctx.daily)  # always daily bars, whatever the screened timeframe
    return {"flag": r.label, "flag_crosses": r.crosses, "flag_detail": r.detail}


register(Signal("flag", (
    Column("flag", "Flag", "text",
           tooltip=f"Bull / bear flag on the daily MACD over the last {settings.FLAG_WINDOW} bars. Strong Bull: "
                   ">= 3 bullish crosses with each low higher and highs flat or higher; Weak Bull: 2 crosses, or "
                   "only most lows higher, or highs slightly lower. Bear = mirror. < 2 crosses = None. "
                   "Hover a cell for the swing detail"),
    Column("flag_crosses", "Flag crosses", "int", hidden=True),
    Column("flag_detail", "Flag detail", "text", hidden=True),
), _flag))
