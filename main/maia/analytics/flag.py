"""Bull / bear flag detection on the daily MACD: is the price chopping in a flag before a breakout?

Window: the last `FLAG_WINDOW` daily bars (~1 month). Fewer than 2 MACD crosses in it -> "None".

Swing points are tied to the MACD swings:
* Bull side: every bullish cross (MACD over signal) in the window marks a LOW = the lowest price while
  MACD was below the signal, just before that cross. The HIGH that goes with it is the highest price
  from that cross to the next cross (or to now).
* Bear side: mirror image. Every bearish cross marks a HIGH = the highest price while MACD was above
  the signal; the LOW is the lowest price from that cross to the next one (or now).
A swing's lookback before a cross is capped at `FLAG_WINDOW` bars.

Steps between consecutive swing points are measured as a share of the price range over all the
swings (so % / bp / pts assets compare alike): a step > FLAG_FLAT_TOL is up, < -FLAG_FLAT_TOL down,
anything in between "roughly the same". "Slightly lower" highs = down by at most FLAG_SLIGHT_TOL.

Strong Bull: >= 3 bullish crosses, every low higher than the one before, highs flat or higher.
Weak Bull:   >= 2 bullish crosses, the last low above the first, at least half the low-to-low steps
             up (e.g. 2 of 3 lows rising, or just 2 crosses), highs at most slightly lower.
Strong / Weak Bear: the same with highs and lows swapped (lower highs, lows flat or lower).
If both sides qualify the stronger label wins (then the bigger net move); a tie is "None".
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from maia import settings
from maia.analytics.macd import compute_macd, detect_crossovers

LABELS = ("None", "Weak Bull", "Strong Bull", "Weak Bear", "Strong Bear")


@dataclass
class FlagResult:
    label: str = ""        # "" = not enough data
    crosses: int = 0       # MACD crosses (both ways) in the window
    up_crosses: int = 0
    down_crosses: int = 0
    detail: str = ""       # human-readable reason, e.g. "3 up-crosses · lows ↑↑ · highs →↑"

    def to_dict(self) -> dict:
        return asdict(self)


def _arrows(steps: np.ndarray, flat: float) -> str:
    return "".join("↑" if d > flat else "↓" if d < -flat else "→" for d in steps) or "-"


def _side(lows: list[float], highs: list[float], rng: float, flat: float, slight: float) -> tuple[int, float, str]:
    """Score one side written as a bull case (the bear side passes negated highs / lows).
    Returns (level 0 none / 1 weak / 2 strong, net move of the lows as a share of the range, arrows)."""
    if len(lows) < 2 or rng <= 0:
        return 0, 0.0, ""
    ld = np.diff(lows) / rng
    hd = np.diff(highs) / rng if len(highs) > 1 else np.array([])
    net = (lows[-1] - lows[0]) / rng
    arrows = f"lows {_arrows(ld, flat)} · highs {_arrows(hd, flat)}"
    if len(lows) >= 3 and (ld > flat).all() and (hd >= -flat).all():
        return 2, net, arrows
    if net > flat and (ld > flat).sum() >= math.ceil(len(ld) / 2) and (hd >= -slight).all():
        return 1, net, arrows
    return 0, net, arrows


def _bear_arrows(arrows: str) -> str:
    """Arrows of a bear case scored on negated prices, flipped back to price direction (and the
    highs listed first, since they lead a bear flag)."""
    flipped = arrows.translate(str.maketrans("↑↓", "↓↑"))
    lows, highs = flipped.replace("lows ", "").split(" · highs ")
    return f"highs {lows} · lows {highs}"


def analyse_flag(price: pd.Series, window: int = settings.FLAG_WINDOW, flat: float = settings.FLAG_FLAT_TOL,
                 slight: float = settings.FLAG_SLIGHT_TOL) -> FlagResult:
    """Flag label for a daily price series (see the module docstring)."""
    p = price.dropna().astype(float)
    if len(p) < settings.MACD_SLOW + settings.MACD_SIGNAL + window:
        return FlagResult()
    crosses = detect_crossovers(compute_macd(p)["hist"])
    cpos = p.index.get_indexer(crosses.index)
    cdir = crosses.to_numpy()
    vals = p.to_numpy()
    n, w0 = len(vals), len(vals) - window
    in_win = cpos >= w0
    n_cross, n_up, n_dn = int(in_win.sum()), int((in_win & (cdir > 0)).sum()), int((in_win & (cdir < 0)).sum())
    base = FlagResult(label="None", crosses=n_cross, up_crosses=n_up, down_crosses=n_dn)
    if n_cross < 2:
        base.detail = f"{n_cross} MACD cross{'es' if n_cross != 1 else ''} in the last {window} bars"
        return base

    def before(k: int) -> tuple[int, int]:  # the swing that ends at cross k: [start, cross bar)
        start = cpos[k - 1] if k > 0 else 0
        return max(start, cpos[k] - window), cpos[k]

    def after(k: int) -> tuple[int, int]:   # the swing from cross k to the next cross (or now)
        return cpos[k], cpos[k + 1] if k + 1 < len(cpos) else n

    ups = [k for k in range(len(cpos)) if in_win[k] and cdir[k] > 0]
    dns = [k for k in range(len(cpos)) if in_win[k] and cdir[k] < 0]
    first = min([before(k)[0] for k in ups + dns])
    rng = float(vals[first:].max() - vals[first:].min())

    bull_lows = [vals[slice(*before(k))].min() for k in ups]
    bull_highs = [vals[slice(*after(k))].max() for k in ups]
    bear_highs = [vals[slice(*before(k))].max() for k in dns]
    bear_lows = [vals[slice(*after(k))].min() for k in dns]

    bull = _side(bull_lows, bull_highs, rng, flat, slight)
    bear = _side([-v for v in bear_highs], [-v for v in bear_lows], rng, flat, slight)

    if (bull[0], bull[1]) > (bear[0], bear[1]) and bull[0] > 0:
        level, side, arrows, count = bull[0], "Bull", bull[2], f"{n_up} up-crosses"
    elif (bear[0], bear[1]) > (bull[0], bull[1]) and bear[0] > 0:
        level, side, arrows, count = bear[0], "Bear", _bear_arrows(bear[2]), f"{n_dn} down-crosses"
    else:
        parts = [f"{n_cross} crosses"]
        if bull[2]:
            parts.append(f"bull: {bull[2]}")
        if bear[2]:
            parts.append(f"bear: {_bear_arrows(bear[2])}")
        base.detail = " · ".join(parts)
        return base
    base.label = f"{'Strong' if level == 2 else 'Weak'} {side}"
    base.detail = f"{count} · {arrows}"
    return base
