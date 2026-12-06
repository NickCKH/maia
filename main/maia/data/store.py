"""The local parquet store: one file per asset per frequency, data/<freq>/<stem>.parquet.

Each file holds a single float column; the index is `date` (naive) for daily and `time` (UTC)
for intraday. Writes go to a temp file first and are swapped in atomically, so a reader never
sees a half-written file.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from maia import settings
from maia.analytics.spread import compute_combo
from maia.universe import Universe


def _root(data_dir: Path | str | None) -> Path:
    return Path(data_dir or settings.DATA_DIR)


def path_for(stem: str, freq: str, data_dir: Path | str | None = None) -> Path:
    return _root(data_dir) / freq / f"{stem}.parquet"


def signals_path(freq: str, data_dir: Path | str | None = None) -> Path:
    return _root(data_dir) / "signals" / f"signals_{freq}.parquet"


def read_series(stem: str, freq: str, data_dir: Path | str | None = None) -> pd.Series:
    """Stored series for one asset (empty Series if there is no file yet)."""
    p = path_for(stem, freq, data_dir)
    if not p.exists():
        idx = pd.DatetimeIndex([], tz="UTC" if freq != "daily" else None).as_unit("ns")
        return pd.Series(dtype=float, index=idx, name=stem)
    s = pd.read_parquet(p).iloc[:, 0].astype(float)
    s.index = s.index.as_unit("ns")
    return s.rename(stem).sort_index()


def write_series(s: pd.Series, stem: str, freq: str, data_dir: Path | str | None = None) -> Path:
    p = path_for(stem, freq, data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    frame = s.astype(float).rename(stem).to_frame()
    frame.index.name = "date" if freq == "daily" else "time"
    write_frame_atomic(frame, p)
    return p


def write_frame_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp)
    os.replace(tmp, path)


def load_series(universe: Universe, stem: str, freq: str,
                data_dir: Path | str | None = None) -> pd.Series:
    """Series for any stem, pulled or synthetic."""
    if stem in universe.synthetics:
        spec = universe.synthetics[stem]
        legs = {leg: read_series(leg, freq, data_dir) for leg, _ in spec.legs}
        return compute_combo(legs, spec.legs).rename(stem)
    return read_series(stem, freq, data_dir)


def load_prices(universe: Universe, freq: str, stems: list[str] | None = None,
                data_dir: Path | str | None = None) -> dict[str, pd.Series]:
    """{stem: series} for the requested stems (default: the whole universe)."""
    return {s: load_series(universe, s, freq, data_dir) for s in (stems or universe.stems)}


def freshness(last_times: dict[str, pd.Timestamp | None], freq: str) -> dict[str, bool]:
    """{stem: is_stale}: stale when its last bar lags the newest bar in the set by more than the
    frequency tolerance, or when it has no data at all."""
    valid = [t for t in last_times.values() if t is not None and not pd.isna(t)]
    if not valid:
        return {s: True for s in last_times}
    newest = max(valid)
    tol = settings.STALE_TOLERANCE[freq]
    return {s: (t is None or pd.isna(t) or newest - t > tol) for s, t in last_times.items()}
