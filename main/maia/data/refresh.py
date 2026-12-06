"""Incremental refresh of the parquet store from the data sources.

For each asset and frequency:
* no file yet      -> pull the full default history and save it
* file exists      -> pull from the last saved point onwards (the last point is re-pulled because
                      it may have been saved mid-day / mid-bar) and merge it in
* backfill=True    -> also pull anything before the first saved point back to `start`
An asset that fails is logged and skipped; the rest still update.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import pandas as pd

from maia import settings
from maia.data import store
from maia.data.sources import get_source
from maia.universe import AssetSpec, Universe

logger = logging.getLogger(__name__)


def default_window(freq: str, now: pd.Timestamp | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    now = now or pd.Timestamp.now(tz="UTC")
    if freq == "daily":
        end = now.tz_localize(None).normalize() if now.tzinfo else now.normalize()
        return end - pd.DateOffset(years=settings.DAILY_HISTORY_YEARS), end
    return now - pd.DateOffset(months=settings.INTRADAY_HISTORY_MONTHS), now


def refresh(universe: Universe, freq: str, start: pd.Timestamp | None = None,
            end: pd.Timestamp | None = None, backfill: bool = False, use_cache: bool = True,
            stems: list[str] | None = None, data_dir: Path | str | None = None,
            source_getter=get_source) -> pd.DataFrame:
    """Bring the store up to date for one frequency. Returns a per-asset summary."""
    d_start, d_end = default_window(freq)
    start = pd.Timestamp(start) if start is not None else d_start
    end = pd.Timestamp(end) if end is not None else d_end
    if freq != "daily":
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")

    assets = [universe.assets[s] for s in (stems or universe.assets)]
    stored = {a.stem: store.read_series(a.stem, freq, data_dir) for a in assets}

    # (source, field-or-bar_type, s, e) -> [assets]; grouped so daily pulls share one request
    requests: dict[tuple, list[AssetSpec]] = defaultdict(list)
    for a in assets:
        have = stored[a.stem]
        opt = a.daily_field if freq == "daily" else a.bar_type
        if use_cache and not have.empty:
            first, last = have.index.min(), have.index.max()
            if backfill and start < first:
                requests[(a.source, opt, start, first)].append(a)
            if end >= last:
                requests[(a.source, opt, last, end)].append(a)
        else:
            requests[(a.source, opt, start, end)].append(a)

    status: dict[str, str] = {a.stem: "up to date" for a in assets}
    for (src_name, opt, s, e), group in requests.items():
        logger.info("Pulling %s %s %s -> %s for %d asset(s)", src_name, freq, s, e, len(group))
        try:
            source = source_getter(src_name)
        except Exception as exc:  # noqa: BLE001 - e.g. no terminal: skip, don't crash the batch
            logger.error("Source %s unavailable: %r", src_name, exc)
            for a in group:
                status[a.stem] = f"source unavailable: {exc!r}"
            continue
        pulled = _fetch(source, freq, opt, group, s, e, status)
        for stem, new in pulled.items():
            old = stored[stem]
            combined = new if old.empty else pd.concat([old, new])
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
            stored[stem] = combined
            store.write_series(combined, stem, freq, data_dir)
            status[stem] = "updated"

    rows = []
    for a in assets:
        s_ = stored[a.stem]
        rows.append({"stem": a.stem, "rows": len(s_),
                     "first": s_.index.min() if len(s_) else None,
                     "last": s_.index.max() if len(s_) else None,
                     "status": status[a.stem]})
    summary = pd.DataFrame(rows).set_index("stem")
    missing = summary.index[summary["rows"] == 0].tolist()
    if missing:
        logger.warning("No %s data for %s", freq, missing)
    return summary


def _fetch(source, freq, opt, group, s, e, status) -> dict[str, pd.Series]:
    """Fetch one request group -> {stem: series}. Failures are recorded in `status`."""
    out: dict[str, pd.Series] = {}
    if freq == "daily":
        by_ticker = {a.ticker_daily: a for a in group}
        try:
            got = source.fetch_daily(list(by_ticker), opt, s, e)
        except Exception:  # noqa: BLE001 - retry one at a time so one bad ticker can't block the rest
            got = {}
            for t in by_ticker:
                try:
                    got.update(source.fetch_daily([t], opt, s, e))
                except Exception as exc:  # noqa: BLE001
                    logger.error("Failed %s (%s): %r", by_ticker[t].stem, t, exc)
                    status[by_ticker[t].stem] = f"failed: {exc!r}"
        for t, series in got.items():
            out[by_ticker[t].stem] = series
    else:
        interval = settings.INTRADAY_MINUTES[freq]
        for a in group:
            try:
                series = source.fetch_bars(a.ticker_intraday, interval, opt, s, e)
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed %s (%s): %r", a.stem, a.ticker_intraday, exc)
                status[a.stem] = f"failed: {exc!r}"
                continue
            if series is not None and not series.empty:
                out[a.stem] = series
    return out
