"""Pull the seasonality store and build the seasonality tables.

Store:  data/seasonality/daily/<stem>.parquet  (daily only, `store_years` of history)
Output: data/seasonality/seasonality.parquet        one row per stem x season x period (grade, components,
                                                    stats); season "month" (12 periods) and "half" (24)
        data/seasonality/seasonality_years.parquet  one row per stem x season x period x year (the moves)
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from maia import settings
from maia.analytics.seasonality import SEASONS, analyse
from maia.data import store
from maia.data.refresh import refresh
from maia.data.sources import get_source
from maia.seasonality.config import SeasonalityConfig, season_universe
from maia.universe import Universe

logger = logging.getLogger(__name__)


def seas_dir(data_dir: Path | str | None = None) -> Path:
    return Path(data_dir or settings.SEAS_DATA_DIR)


def summary_path(data_dir: Path | str | None = None) -> Path:
    return seas_dir(data_dir) / "seasonality.parquet"


def detail_path(data_dir: Path | str | None = None) -> Path:
    return seas_dir(data_dir) / "seasonality_years.parquet"


def refresh_store(universe: Universe, cfg: SeasonalityConfig, backfill: bool = False,
                  stems: list[str] | None = None, data_dir: Path | str | None = None,
                  now: pd.Timestamp | None = None, source_getter=get_source) -> pd.DataFrame:
    """Bring the seasonality store up to date: a new asset gets `store_years` of daily history,
    an existing one only what is missing (plus earlier history with backfill=True)."""
    end = (now or pd.Timestamp.today()).normalize()
    start = end - pd.DateOffset(years=cfg.store_years)
    return refresh(season_universe(universe, cfg), "daily", start=start, end=end, backfill=backfill,
                   stems=stems, data_dir=seas_dir(data_dir), source_getter=source_getter)


def build_seasonality(universe: Universe, cfg: SeasonalityConfig, data_dir: Path | str | None = None,
                      asof: pd.Timestamp | str | None = None,
                      write: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Grade every universe stem. Returns (summary, detail)."""
    su = season_universe(universe, cfg)
    root = seas_dir(data_dir)
    asof_day = (pd.Timestamp(asof) if asof is not None else pd.Timestamp.today()).normalize()
    prices = store.load_prices(su, "daily", stems=su.stems, data_dir=root)

    summaries, details = [], []
    for stem in universe.stems:
        atype = universe.type_of(stem)
        bench = cfg.benchmark_for(stem, universe)
        meta = {"stem": stem, "name": universe.name(stem), "type": universe.spec(stem).type,
                "type_label": atype.label, "unit": atype.unit, "bench": bench or "",
                "bench_name": su.name(bench) if bench else ""}
        price = prices.get(stem, pd.Series(dtype=float))
        b = prices.get(bench) if bench else None
        if bench and (b is None or b.empty):
            logger.warning("%s: benchmark %s has no data; graded without it", stem, bench)
        first = price.index.min() if len(price) else pd.NaT
        last = price.index.max() if len(price) else pd.NaT
        for season in SEASONS:
            try:
                res = analyse(price, atype, b, su.type_of(bench) if bench else None, asof=asof_day,
                              params=cfg.params, season=season)
            except Exception:  # noqa: BLE001 - one bad asset must not sink the table
                logger.exception("Seasonality (%s) failed for %s", season, stem)
                continue
            summaries.append(res.summary.reset_index().assign(**meta, first_date=first, last_date=last,
                                                              asof=asof_day))
            details.append(res.detail.assign(stem=stem))

    summary = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    detail = pd.concat(details, ignore_index=True) if details else pd.DataFrame()
    if not summary.empty:
        lead = ["stem", "name", "type", "type_label", "unit", "bench", "bench_name", "season", "period",
                "month", "half", "label"]
        summary = summary[lead + [c for c in summary.columns if c not in lead]]
    if write:
        store.write_frame_atomic(summary, summary_path(data_dir))
        store.write_frame_atomic(detail, detail_path(data_dir))
        graded = summary.loc[summary["grade"].notna(), "season"].value_counts().to_dict() if not summary.empty else {}
        logger.info("Wrote seasonality for %d assets (graded: %s) to %s",
                    summary["stem"].nunique() if not summary.empty else 0, graded, summary_path(data_dir))
    return summary, detail
