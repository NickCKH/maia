"""Trend legs from MACD crossovers, and the 0-100 momentum grade of the current trend.

Whipsaws:
    A MACD cross reversed by the next cross within WHIPSAW_BARS (3) bars is noise: both are dropped
    before the moves are built (the latest cross is never dropped on its own, its phase is running).

Moves: the remaining crosses at bars c[-3], c[-2], c[-1] split the history into
    ... | before-prior move [c[-3], c[-2]] | prior move [c[-2], c[-1]] | current move [c[-1], now]
Each move's extremum is the max (bullish move) or min (bearish move) price inside its segment.

Trend (the active move) and confirmation:
    The latest cross starts a new move only once it is confirmed: its move has retraced at least
    TREND_CONFIRM (25%) of the prior move (or already made a new extreme). Until then the prior move
    is still the active one, graded through to now, and the trend is shown with ⚠.
    `direction`, `periods_since_cross` and `gradient` always describe the latest raw MACD cross (the
    Cross / Since Cross / Gradient columns); `trend` and `trend_*` describe the active move.

* curr_move:  from the active move's launch point (the prior move's extremum) to the latest price
* prec_move:  from the before-prior move's extremum to the prior move's extremum
* moves are in the asset type's convention: % for prices, scaled differences for rates/curves

Grade = retracement (0-60) + periods since cross (0-20) + gradient (0-20) of the ACTIVE move, each a
fixed mapping (no historical ranking); periods and gradient are measured at the cross that started it:
* retracement: is the move beyond the most recent move in the same direction? That move's extremum
  (a low for a bearish move, a high for a bullish one) is the level to beat. The move runs from its
  launch point (the prior move's extremum); its best level is the furthest it has reached in its own
  direction since then.
  - new extreme (best level beyond that leg's extremum, e.g. a lower low in a bearish move):
    scored on how much of the move has been given back from its best level,
    give_back = (best - now) / (best - launch): 0 -> 60, 50% -> 50, 100% -> 20, 167%+ -> 0.
  - not beyond yet: progress = (now - launch) / (previous leg size), the share of the previous
    opposite leg retraced so far: 20 + 30 * progress (0 -> 20, just short of breaking -> 50),
    down to 0 if price runs back past the launch point.
  - a cross less than 3 bars old: x 0.8.
  `ratio` (= curr_move / prec_move) is still reported, but no longer scored.
* periods since cross: piecewise linear 0->0, 3->5, 10->15, 20+->20.
* gradient: the angle of the MACD line AT the crossover, i.e. the step from macd[t-1] (last bar
  before the cross) to macd[t] (the cross bar, first bar after it). The step is signed so positive =
  moving in the crossed direction, divided by the std of the 20 one-bar MACD changes ending at t
  (so it is unit-free and comparable across assets), converted to degrees with arctan, and mapped
  <=-45->0, -20->3.5, -5->8.5, +5->11.5, +20->15.5, >=+45->20, linear in between.
  It is fixed for the life of the move: it describes how decisively the cross happened.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from maia import settings
from maia.analytics.macd import compute_macd, detect_crossovers
from maia.universe import AssetType

RETRACE_MAX, PERIODS_MAX, GRADIENT_MAX = 60.0, 20.0, 20.0
SHORT_MOVE_BARS = 3
SHORT_MOVE_PENALTY = 0.2
# Retracement: past the previous same-direction extreme -> by the share given back from the best level
GIVE_BACK_X, GIVE_BACK_Y = [0.0, 0.5, 1.0, 5 / 3], [60.0, 50.0, 20.0, 0.0]
# ... not past it yet -> 20 + 30 x progress toward it (clipped to 0..50)
PROGRESS_BASE, PROGRESS_SPAN = 20.0, 30.0
# A new MACD cross takes over as the trend once its move has retraced this share of the prior leg
TREND_CONFIRM = 0.25
# A MACD cross reversed within this many bars is a whipsaw: it and its reversal are ignored for the trend
WHIPSAW_BARS = 3
PERIODS_X, PERIODS_Y = [0, 3, 10, 20], [0, 5, 15, 20]
ANGLE_X = [-45, -20, -5, 5, 20, 45]
ANGLE_Y = [0, 3.5, 8.5, 11.5, 15.5, 20]
# Sign applied to the MACD step at the cross: +1 makes "MACD moving with the cross" positive.
GRADIENT_SIGN = {+1: +1.0, -1: -1.0}
_SIDE = {1: "Bull", -1: "Bear"}


@dataclass
class MoveStats:
    # The latest MACD cross (Cross / Since Cross / Gradient columns)
    direction: int = 0                 # +1 last cross bullish, -1 bearish, 0 no cross
    periods_since_cross: float = np.nan
    gradient: float = np.nan           # MACD angle at the cross, degrees (+ = with the cross)
    # The active move (Trend): the latest cross's move once confirmed, else the prior move
    trend: int = 0                     # +1 bull, -1 bear
    trend_confirmed: bool | None = None  # False = an opposite MACD cross is not confirmed yet
    trend_label: str = ""              # "Bull" / "Bear", with " ⚠" while an opposite cross is unconfirmed
    trend_note: str = ""               # hover text
    trend_since: float = np.nan        # bars since the active move's cross
    curr_move: float = np.nan
    prec_move: float = np.nan
    periods_prec: float = np.nan
    ratio: float = np.nan
    new_extreme: bool | None = None    # active move beyond the previous same-direction leg's extremum
    give_back: float = np.nan          # share of the active move given back from its best level
    progress: float = np.nan           # share of the prior (opposite) move retraced so far
    score_retrace: float = np.nan
    score_periods: float = np.nan
    score_gradient: float = np.nan
    grade: float = np.nan

    def to_dict(self) -> dict:
        return asdict(self)


def score_retracement(new_extreme: bool, give_back: float, progress: float, periods_since_cross: float) -> float:
    """0-60. New extreme: by the share given back from the best level. Otherwise: by progress toward
    the previous same-direction extreme. A cross under SHORT_MOVE_BARS old is scaled down."""
    if new_extreme:
        if not np.isfinite(give_back):
            return np.nan
        score = float(np.interp(give_back, GIVE_BACK_X, GIVE_BACK_Y))
    else:
        if not np.isfinite(progress):
            return np.nan
        score = float(np.clip(PROGRESS_BASE + PROGRESS_SPAN * progress, 0.0, PROGRESS_BASE + PROGRESS_SPAN))
    if periods_since_cross < SHORT_MOVE_BARS:
        score *= 1.0 - SHORT_MOVE_PENALTY
    return score


def score_periods(periods: float) -> float:
    return float(np.interp(periods, PERIODS_X, PERIODS_Y)) if np.isfinite(periods) else np.nan


def cross_angle(macd: pd.Series, cross_pos: int, direction: int,
                window: int = settings.GRADIENT_VOL_WINDOW) -> float:
    """Angle (degrees) of the MACD step from the bar before the cross to the cross bar, normalised
    by the std of the `window` one-bar MACD changes ending at the cross bar."""
    d = macd.diff()
    start = cross_pos - window + 1
    if direction == 0 or start < 1:  # d[0] is NaN: need `window` real changes
        return np.nan
    vol = d.iloc[start:cross_pos + 1].std(ddof=1)
    if not vol > 0:
        return np.nan
    return float(np.degrees(np.arctan(GRADIENT_SIGN[direction] * d.iloc[cross_pos] / vol)))


def score_gradient(angle: float) -> float:
    return float(np.interp(angle, ANGLE_X, ANGLE_Y)) if np.isfinite(angle) else np.nan


def _extremum(seg: pd.Series, bullish: bool) -> float:
    return float(seg.max() if bullish else seg.min())


def drop_whipsaws(pos: np.ndarray, dirs: np.ndarray, min_bars: int = WHIPSAW_BARS) -> np.ndarray:
    """Indices of the crosses to keep: a cross reversed by the next cross within `min_bars` bars is
    MACD noise, and both are dropped (pairs go together, so the kept crosses still alternate). The
    latest cross is never dropped on its own: its phase is still running."""
    keep, i = [], 0
    while i < len(pos):
        if i + 1 < len(pos) and pos[i + 1] - pos[i] < min_bars:
            i += 2
            continue
        keep.append(i)
        i += 1
    return np.array(keep, dtype=int)


def _move(price: pd.Series, atype: AssetType, macd: pd.Series, pos: np.ndarray, dirs: np.ndarray, k: int) -> dict:
    """Stats and scores of the move started by cross k (pos[k]), running through to the latest bar."""
    last = len(price) - 1
    d = int(dirs[k])
    ck = pos[k]
    out = {"trend": d, "trend_cross": ck, "trend_since": float(last - ck), "angle": cross_angle(macd, ck, d)}
    out["score_periods"] = score_periods(out["trend_since"])
    out["score_gradient"] = score_gradient(out["angle"])
    if k < 1:
        return out
    c0 = pos[k - 1]
    prior_bullish = d == -1  # the prior move ran opposite to this one
    prior = price.iloc[c0:ck + 1].to_numpy()
    launch_pos = c0 + int(np.argmax(prior) if prior_bullish else np.argmin(prior))
    launch = float(price.iloc[launch_pos])
    before_start = pos[k - 2] if k >= 2 else 0
    before_ext = _extremum(price.iloc[before_start:c0 + 1], not prior_bullish)  # the level to beat
    now = float(price.iloc[-1])
    out["curr_move"] = float(atype.move(launch, now))
    out["prec_move"] = float(atype.move(before_ext, launch))
    out["periods_prec"] = float(ck - c0)
    if out["prec_move"] and np.isfinite(out["prec_move"]):
        out["ratio"] = out["curr_move"] / out["prec_move"]
    # Distances in the move's direction (price units; only ratios of them are used)
    best = _extremum(price.iloc[launch_pos:], d > 0)
    run_best, run_now = d * (best - launch), d * (now - launch)
    prior_size = abs(launch - before_ext)
    out["new_extreme"] = bool(d * (best - before_ext) > 0)
    out["give_back"] = float((run_best - run_now) / run_best) if run_best > 0 else 0.0
    out["progress"] = float(run_now / prior_size) if prior_size > 0 else 0.0
    out["score_retrace"] = score_retracement(out["new_extreme"], out["give_back"], out["progress"],
                                             out["trend_since"])
    return out


def _when(ts: pd.Timestamp) -> str:
    if ts.tzinfo is not None:
        return ts.tz_convert(settings.DISPLAY_TZ).strftime(f"%d %b %H:%M {settings.DISPLAY_TZ_LABEL}")
    return ts.strftime("%d %b")


def analyse(price: pd.Series, atype: AssetType, macd_df: pd.DataFrame | None = None) -> MoveStats:
    price = price.dropna().astype(float)
    out = MoveStats()
    if len(price) < settings.MACD_SLOW + settings.MACD_SIGNAL:
        return out
    macd_df = compute_macd(price) if macd_df is None else macd_df
    crosses = detect_crossovers(macd_df["hist"])
    if crosses.empty:
        return out

    pos = price.index.get_indexer(crosses.index)
    dirs = crosses.to_numpy()
    k = len(pos) - 1
    out.direction = int(dirs[k])
    out.periods_since_cross = float(len(price) - 1 - pos[k])
    out.gradient = cross_angle(macd_df["macd"], pos[k], out.direction)

    # Trend legs come from the crosses that are not whipsaws; Cross / Since Cross / Gradient (above)
    # still show the latest raw cross.
    kept = drop_whipsaws(pos, dirs)
    tp, td = pos[kept], dirs[kept]
    if len(tp) == 0:  # every cross was a whipsaw pair
        tp, td = pos[-1:], dirs[-1:]
    j = len(tp) - 1
    latest = _move(price, atype, macd_df["macd"], tp, td, j)
    progress = latest.get("progress", np.nan)
    confirmed = bool(latest.get("new_extreme")) or not np.isfinite(progress) or progress >= TREND_CONFIRM or j < 2
    active = latest if confirmed else _move(price, atype, macd_df["macd"], tp, td, j - 1)

    d = int(active["trend"])
    out.trend = d
    out.trend_confirmed = confirmed
    out.trend_since = active["trend_since"]
    out.trend_label = _SIDE[d] + ("" if confirmed else " ⚠")
    side = _SIDE[d].lower()
    cross_when, latest_when = _when(price.index[tp[j]]), _when(price.index[pos[k]])
    started = _when(price.index[active["trend_cross"]])
    ignored = int(np.sum((pos > active["trend_cross"]) & ~np.isin(pos, tp)))  # whipsaws since the trend began
    if confirmed:
        note = f"{_SIDE[d]} trend since the MACD crossed {side}ish on {started}"
        if np.isfinite(progress):
            note += f" ({progress:.0%} of the prior leg retraced)"
    else:
        note = (f"MACD crossed {_SIDE[td[j]].lower()}ish on {cross_when}, unconfirmed: {progress:.0%} of the "
                f"{side} leg retraced (needs {TREND_CONFIRM:.0%}). Graded as the {side} move since {started}")
    if ignored:
        note += (f". Ignored {ignored} short-lived cross{'es' if ignored != 1 else ''} (reversed within "
                 f"{WHIPSAW_BARS} bars); latest raw cross: {_SIDE[out.direction].lower()}ish on {latest_when}")
    out.trend_note = note
    for field in ("curr_move", "prec_move", "periods_prec", "ratio", "new_extreme", "give_back", "progress",
                  "score_retrace", "score_periods", "score_gradient"):
        if field in active:
            setattr(out, field, active[field])

    parts = (out.score_retrace, out.score_periods, out.score_gradient)
    if all(np.isfinite(p) for p in parts):
        out.grade = float(sum(parts))
    return out
