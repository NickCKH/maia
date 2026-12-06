"""Payload for the Analytics window: the selected asset against every basket member.

For each basket member and each lookback window (1M/3M/6M daily, 3D/1W/1M intraday) ending at the
time slicer's end: beta, correlation and DTW vs the selected asset (maia.analytics.relationships).
DTW is then min-max normalised per window across ALL compared assets (0 = closest shape, 1 = furthest),
so a DTW column ranks the whole universe. Results are cached per (asset, timeframe, window, data).
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd

from maia import settings
from maia.analytics.relationships import Pair, minmax
from maia.dashboard import data_access as data
from maia.signals.build import as_bound, slice_series

SUMMARY_FIELDS = ("name", "type_label", "unit", "grade", "last", "chg_1d", "chg_1w", "chg_1m")
METRICS = ("beta", "corr", "dtw")
_TOLERANCE = {"daily": pd.Timedelta(days=1), "30min": pd.Timedelta(hours=1)}

_cache: OrderedDict[tuple, dict] = OrderedDict()
_CACHE_SIZE = 16


def _summary(sig: pd.DataFrame, stem: str) -> dict:
    row = {"stem": stem}
    rec = sig.loc[stem] if stem in sig.index else None
    for f in SUMMARY_FIELDS:
        v = None if rec is None else rec.get(f)
        row[f] = None if v is None or (isinstance(v, float) and np.isnan(v)) else v
    return row


def build_payload(stem: str, freq: str, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    start, end = as_bound(start, freq), as_bound(end, freq)
    key = (stem, freq, start, end, data._signature(freq))
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]

    u = data.universe()
    prices = data.prices(freq)
    sig = data.signals(freq, start, end).set_index("stem")
    windows = settings.ANALYTICS_WINDOWS[freq]
    xtype = u.type_of(stem)
    x_all = slice_series(prices.get(stem, pd.Series(dtype=float)), start, end)

    # Which lookbacks fit inside the slicer window (a lookback reaching before its start is blank)
    usable = {lbl: (end - off) for lbl, off in windows.items()
              if start is None or start <= (end - off) + _TOLERANCE[freq]}

    baskets = []
    for b in u.baskets:
        rows = []
        for m in u.basket_members(b):
            if m == stem:
                continue
            row = _summary(sig, m)
            ytype = u.type_of(m)
            y_all = slice_series(prices.get(m, pd.Series(dtype=float)), start, end)
            pair = Pair(x_all, y_all, xtype, ytype) if len(x_all) and len(y_all) else None
            for lbl in windows:
                ws = usable.get(lbl)
                if ws is None or pair is None:
                    row[f"beta_{lbl}"] = row[f"corr_{lbl}"] = row[f"dtw_{lbl}"] = None
                    continue
                row[f"beta_{lbl}"] = pair.beta(ws)
                row[f"corr_{lbl}"] = pair.correlation(ws)
                row[f"dtw_{lbl}"] = pair.dtw(ws)
            rows.append(row)
        baskets.append({"name": b.name, "rows": rows})

    # DTW: rank across every compared asset, per window
    all_rows = [r for b in baskets for r in b["rows"]]
    for lbl in windows:
        normed = minmax([np.nan if r[f"dtw_{lbl}"] is None else r[f"dtw_{lbl}"] for r in all_rows])
        for r, v in zip(all_rows, normed, strict=True):
            r[f"dtw_{lbl}"] = None if not np.isfinite(v) else v
    for r in all_rows:  # JSON-safe
        for k, v in r.items():
            if isinstance(v, float) and not np.isfinite(v):
                r[k] = None

    payload = {"selected": _summary(sig, stem), "freq": freq, "windows": list(windows),
               "start": start, "end": end, "baskets": baskets,
               "skipped_windows": [w for w in windows if w not in usable]}
    _cache[key] = payload
    while len(_cache) > _CACHE_SIZE:
        _cache.popitem(last=False)
    return payload
