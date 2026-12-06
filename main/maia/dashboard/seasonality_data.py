"""Read-side helpers for the Seasonality page: the tables written by `maia seasonality build` and
prices from the seasonality store. Tables are re-read only when their file changes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from maia.dashboard import data_access
from maia.data import store
from maia.seasonality.build import detail_path, seas_dir, summary_path
from maia.seasonality.config import SeasonalityConfig, load_config, season_universe

_cache: dict[Path, tuple[float, pd.DataFrame]] = {}
_cfg: dict[int, SeasonalityConfig] = {}


def _read(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    hit = _cache.get(path)
    if hit is None or hit[0] != mtime:
        _cache[path] = (mtime, pd.read_parquet(path))
    return _cache[path][1]


def summary() -> pd.DataFrame | None:
    """One row per stem x month (None if `maia seasonality build` has not run yet)."""
    return _read(summary_path())


def detail() -> pd.DataFrame | None:
    """One row per stem x month x year."""
    return _read(detail_path())


def grades(season: str, period: int) -> dict[str, float]:
    """{stem: grade} for one season period (empty if the tables are missing or out of date)."""
    df = summary()
    if df is None or df.empty or "season" not in df:
        return {}
    rows = df[(df["season"] == season) & (df["period"] == period)]
    return dict(zip(rows["stem"], rows["grade"], strict=True))


def config() -> SeasonalityConfig:
    u = data_access.universe()
    if id(u) not in _cfg:
        _cfg.clear()
        _cfg[id(u)] = load_config(u)
    return _cfg[id(u)]


def price(stem: str) -> pd.Series:
    """Daily series from the seasonality store (pulled, synthetic or benchmark-only stem)."""
    su = season_universe(data_access.universe(), config())
    if stem not in su.stems:
        return pd.Series(dtype=float)
    return store.load_series(su, stem, "daily", data_dir=seas_dir())
