"""Read-side helpers for the dashboard.

* prices(freq):          every asset's series, held in memory and reloaded only when a parquet
                         file changes (so the 60s refresh interval is cheap)
* signals(freq, s, e):   the screener table computed on the [s, e] window, cached per window
* default_window(freq):  the initial time-slicer range (same as the chart's default lookback)
"""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache

import pandas as pd

from maia import settings
from maia.data import store
from maia.signals.build import as_bound, compute_signals
from maia.universe import Universe, load_universe

_price_cache: dict[str, tuple[tuple, dict[str, pd.Series]]] = {}
_window_cache: OrderedDict[tuple, pd.DataFrame] = OrderedDict()
_WINDOW_CACHE_SIZE = 32


@lru_cache(maxsize=1)
def universe() -> Universe:
    return load_universe()


def _signature(freq: str) -> tuple:
    """Changes whenever any of the frequency's parquet files is added, removed or rewritten."""
    out = []
    for stem in universe().assets:
        p = store.path_for(stem, freq)
        out.append((str(p), p.stat().st_mtime if p.exists() else 0.0))
    return tuple(out)


def prices(freq: str) -> dict[str, pd.Series]:
    sig = _signature(freq)
    cached = _price_cache.get(freq)
    if cached is None or cached[0] != sig:
        _price_cache[freq] = (sig, store.load_prices(universe(), freq))
    return _price_cache[freq][1]


def data_bounds(freq: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """(earliest, latest) timestamp across all assets at this frequency."""
    series = [s for s in prices(freq).values() if len(s)]
    if not series:
        return None
    return min(s.index.min() for s in series), max(s.index.max() for s in series)


def default_window(freq: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    bounds = data_bounds(freq)
    if bounds is None:
        return None
    first, last = bounds
    return max(first, last - settings.CHART_LOOKBACK[freq]), last


def signals(freq: str, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Screener table for the window (None bound = unbounded), cached until the data changes."""
    start, end = as_bound(start, freq), as_bound(end, freq)
    daily_sig = _signature("daily") if freq != "daily" else ()
    key = (freq, start, end, _signature(freq), daily_sig)
    if key in _window_cache:
        _window_cache.move_to_end(key)
        return _window_cache[key]
    daily = prices("daily") if freq != "daily" else None
    df = compute_signals(universe(), freq, prices(freq), daily, start=start, end=end)
    _window_cache[key] = df
    while len(_window_cache) > _WINDOW_CACHE_SIZE:
        _window_cache.popitem(last=False)
    return df


def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe records (NaN/NaT -> None, timestamps -> ISO strings)."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].map(lambda t: None if pd.isna(t) else t.isoformat())
    out = out.astype(object).where(out.notna(), None)
    return out.to_dict("records")
