"""Compute every registered signal for every asset.

`compute_signals` works on in-memory series and an optional [start, end] window: every signal sees
only the data inside the window (the dashboard's time slicer). `build_signals` runs it over the full
stored history and saves one table per frequency (`maia signals`).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from maia.data import store
from maia.signals.registry import SIGNALS, SignalContext
from maia.universe import Universe

logger = logging.getLogger(__name__)


def as_daily_bound(ts: pd.Timestamp | None) -> pd.Timestamp | None:
    """A window bound expressed on the daily (naive date) index."""
    if ts is None:
        return None
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.normalize()


def as_bound(ts: pd.Timestamp | None, freq: str) -> pd.Timestamp | None:
    """A window bound expressed on `freq`'s index: naive dates for daily, UTC for intraday."""
    if ts is None:
        return None
    if freq == "daily":
        return as_daily_bound(ts)
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def slice_series(s: pd.Series, start=None, end=None) -> pd.Series:
    if s.empty:  # may carry a non-datetime index (e.g. a missing asset's placeholder)
        return s
    if start is not None:
        s = s[s.index >= start]
    if end is not None:
        s = s[s.index <= end]
    return s


def compute_signals(universe: Universe, freq: str, prices: dict[str, pd.Series],
                    daily: dict[str, pd.Series] | None = None,
                    start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per asset. Signals see only data in [start, end] (both inclusive, None = unbounded);
    daily-based columns use the daily series cut to the same dates. `last_time` and `stale` describe
    the unsliced data (feed health, independent of the window)."""
    daily = prices if (daily is None or freq == "daily") else daily
    s, e = as_bound(start, freq), as_bound(end, freq)
    ds, de = as_daily_bound(start), as_daily_bound(end)

    rows = []
    for stem in universe.stems:
        atype = universe.type_of(stem)
        full = prices.get(stem, pd.Series(dtype=float))
        row = {"stem": stem, "name": universe.name(stem), "type": universe.spec(stem).type,
               "type_label": atype.label, "unit": atype.unit, "decimals": atype.decimals,
               "last_time": full.index.max() if len(full) else pd.NaT}
        price = slice_series(full, s, e)
        if len(price):
            day = slice_series(daily.get(stem, pd.Series(dtype=float)), ds, de)
            ctx = SignalContext(stem=stem, atype=atype, price=price, daily=day)
            for sig in SIGNALS:
                try:
                    row.update(sig.compute(ctx))
                except Exception:  # noqa: BLE001 - one bad asset/signal must not sink the table
                    logger.exception("Signal %s failed for %s (%s)", sig.name, stem, freq)
        rows.append(row)

    df = pd.DataFrame(rows)
    stale = store.freshness(dict(zip(df["stem"], df["last_time"], strict=True)), freq)
    df["stale"] = df["stem"].map(stale)
    for c in (c for s_ in SIGNALS for c in s_.columns):
        if c.field not in df:
            df[c.field] = "" if c.kind == "text" else np.nan
    return df


def build_signals(universe: Universe, freq: str, data_dir: Path | str | None = None,
                  write: bool = True) -> pd.DataFrame:
    """Signals over the full stored history, saved to data/signals/signals_<freq>.parquet."""
    prices = store.load_prices(universe, freq, data_dir=data_dir)
    daily = prices if freq == "daily" else store.load_prices(universe, "daily", data_dir=data_dir)
    df = compute_signals(universe, freq, prices, daily)
    if write:
        path = store.signals_path(freq, data_dir)
        store.write_frame_atomic(df, path)
        logger.info("Wrote %d %s signal rows to %s", len(df), freq, path)
    return df
