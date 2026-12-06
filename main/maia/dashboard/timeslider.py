"""Time slicer: a two-knob RangeSlider over the active timeframe's data.

Slider values are minutes since the Unix epoch (UTC), so one integer scale serves both daily bars
(step = 1 day) and 30-minute bars (step = 30 min). Daily dates are treated as UTC midnight.
Knob tooltips are formatted in the browser by window.dccFunctions (assets/slider.js).
"""

from __future__ import annotations

import pandas as pd

from maia import settings

_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
STEP_MINUTES = {"daily": 24 * 60, "30min": 30}
TOOLTIP_FN = {"daily": "maiaDay", "30min": "maiaSgt"}


def to_minutes(ts: pd.Timestamp) -> int:
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return int((ts - _EPOCH) // pd.Timedelta(minutes=1))


def from_minutes(value: int | float, freq: str) -> pd.Timestamp:
    ts = _EPOCH + pd.Timedelta(minutes=int(value))
    return ts.tz_localize(None).normalize() if freq == "daily" else ts


def window_from_value(value, freq: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    if not value or len(value) != 2 or any(v is None for v in value):
        return None
    lo, hi = sorted(value)
    return from_minutes(lo, freq), from_minutes(hi, freq)


def follow_latest(value: list[int], old_max: int, new_max: int) -> list[int]:
    """When new bars arrive: an end knob that was at the latest bar moves to the new latest bar;
    any other window is left as the user set it."""
    lo, hi = sorted(value)
    return [lo, new_max if hi >= old_max else hi]


def _marks(first: pd.Timestamp, last: pd.Timestamp, freq: str, max_marks: int = 10) -> dict:
    lo, hi = to_minutes(first), to_minutes(last)
    utc_first = pd.Timestamp(first).tz_localize("UTC") if pd.Timestamp(first).tzinfo is None else first
    utc_last = pd.Timestamp(last).tz_localize("UTC") if pd.Timestamp(last).tzinfo is None else last
    months = pd.date_range(utc_first.normalize(), utc_last, freq="MS")
    stride = next((k for k in (1, 2, 3, 6, 12, 24) if len(months) / k <= max_marks), 24)
    if stride >= 12:
        months = months[months.month == 1]
        stride = max(1, stride // 12)
    marks = {}
    for m in months[::stride]:
        v = to_minutes(m)
        if lo <= v <= hi:
            marks[v] = {"label": m.strftime("%b %y"), "style": {"fontSize": "10px", "whiteSpace": "nowrap"}}
    return marks


def slider_props(first: pd.Timestamp, last: pd.Timestamp, window: tuple[pd.Timestamp, pd.Timestamp],
                 freq: str) -> dict:
    """min / max / step / marks / value / tooltip for the RangeSlider."""
    return {
        "min": to_minutes(first),
        "max": to_minutes(last),
        "step": STEP_MINUTES[freq],
        "marks": _marks(first, last, freq),
        "value": [to_minutes(window[0]), to_minutes(window[1])],
        "tooltip": {"placement": "top", "always_visible": True, "transform": TOOLTIP_FN[freq]},
    }


def describe(window: tuple[pd.Timestamp, pd.Timestamp], freq: str) -> str:
    fmt = "%d %b %Y" if freq == "daily" else "%d %b %Y %H:%M"
    s, e = window
    if freq != "daily":
        s, e = (t.tz_convert(settings.DISPLAY_TZ) for t in (s, e))
    suffix = "" if freq == "daily" else f" {settings.DISPLAY_TZ_LABEL}"
    return f"{s.strftime(fmt)} → {e.strftime(fmt)}{suffix}"
