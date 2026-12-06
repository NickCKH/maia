"""Rates RV data engine: pull the curve-tenor store and turn it into one clean panel per curve.

Store:  data/ratesrv/daily/<CURVE>_<TENOR>.parquet   raw closes per tenor (percent), via maia's refresh()
Output: data/ratesrv/curves/<CURVE>_raw.parquet      date x tenor panel (percent) as known on each day:
                                                     complete rows only, columns sorted by maturity, bad
                                                     prints left in. FOR BACKTESTS (with realtime_filter)
        data/ratesrv/curves/<CURVE>.parquet          the same with confirmed bad prints replaced (see
                                                     below). FOR DISPLAY: the PCA, forwards and dashboard
        data/ratesrv/curves/<CURVE>_qc.parquet       one row per tenor: coverage, filled days, dropped days
        data/ratesrv/curves/<CURVE>_events.parquet   QC events on the raw panel: large jumps and bad prints
        data/ratesrv/curves/<CURVE>_fwd.parquet      date x forward panel (percent), bootstrapped from the
                                                     display par panel (when forwards are enabled)

Panel rules (backward-looking):
* A day is a trading day if at least `min_print_share` of the tenors printed. Other days (one stray
  print on a US holiday, say) are dropped.
* A tenor gap of up to `max_fill_days` consecutive trading days carries the last close forward. Longer
  gaps are not filled at all, and their days are dropped from the panel.
* The panel starts on the first day every tenor has data. The tenor that sets that date is reported.

Bad prints. A "spike" event is a tenor that moves more than `spike_bp` away from its neighbours' move
and reverses at least half of it the next day. Forwards magnify these about 5x, so:
* the display panel replaces each spike with the previous close plus the day's move of its nearest
  non-spike neighbours (the tenor moves with the curve around it). Confirming a spike needs the next
  day, so the display history uses one day of hindsight;
* backtests use the raw panel through realtime_filter(), which decides on day t with data up to t only.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from maia import settings
from maia.analytics.forwards import forward_panel
from maia.data import store
from maia.data.refresh import refresh
from maia.data.sources import get_source
from maia.ratesrv.config import CurveSpec, PanelParams, RatesRVConfig, rv_universe
from maia.universe import Universe

logger = logging.getLogger(__name__)

BP = 100.0  # rates are stored in percent


def rv_dir(data_dir: Path | str | None = None) -> Path:
    return Path(data_dir or settings.RATESRV_DATA_DIR)


def panel_path(curve: str, data_dir: Path | str | None = None, view: str = "par") -> Path:
    """The display par panel is <CURVE>.parquet; other views ("raw" par as known on each day, "fwd"
    forwards) are <CURVE>_<view>.parquet."""
    name = curve if view == "par" else f"{curve}_{view}"
    return rv_dir(data_dir) / "curves" / f"{name}.parquet"


def qc_path(curve: str, data_dir: Path | str | None = None) -> Path:
    return rv_dir(data_dir) / "curves" / f"{curve}_qc.parquet"


def events_path(curve: str, data_dir: Path | str | None = None) -> Path:
    return rv_dir(data_dir) / "curves" / f"{curve}_events.parquet"


# --------------------------------------------------------------------------------------------- store
def refresh_store(universe: Universe, cfg: RatesRVConfig, backfill: bool = False,
                  curves: list[str] | None = None, data_dir: Path | str | None = None,
                  now: pd.Timestamp | None = None, source_getter=get_source) -> pd.DataFrame:
    """Bring the tenor store up to date: a new tenor gets `store_years` of daily history, an existing
    one only what is missing (plus earlier history with backfill=True). Returns maia's refresh summary."""
    end = (now or pd.Timestamp.today()).normalize()
    start = end - pd.DateOffset(years=cfg.store_years)
    return refresh(rv_universe(universe, cfg, curves), "daily", start=start, end=end, backfill=backfill,
                   data_dir=rv_dir(data_dir), source_getter=source_getter)


def load_raw(curve: CurveSpec, data_dir: Path | str | None = None) -> pd.DataFrame:
    """Stored closes as a date x tenor frame (outer join, NaN where a tenor did not print)."""
    cols = {t.label: store.read_series(curve.stem(t.label), "daily", rv_dir(data_dir)) for t in curve.tenors}
    raw = pd.DataFrame(cols).sort_index()
    raw.index.name = "date"
    return raw[curve.labels]


# --------------------------------------------------------------------------------------------- panel
@dataclass
class CurvePanel:
    curve: str
    panel: pd.DataFrame                 # date x tenor, percent, complete rows
    qc: pd.DataFrame                    # per tenor
    events: pd.DataFrame                # date, tenor, kind, change_bp, vs_neighbours_bp
    info: dict = field(default_factory=dict)


def _fill_short_gaps(s: pd.Series, limit: int) -> pd.Series:
    """Carry the last value over runs of at most `limit` missing points. Longer runs stay NaN in full
    (pandas' ffill(limit=) would half-fill them with stale values)."""
    if limit <= 0:
        return s
    missing = s.isna()
    run_id = (~missing).cumsum()
    run_len = missing.groupby(run_id).transform("sum")
    return s.where(~(missing & (run_len <= limit)), s.ffill())


def clean_panel(raw: pd.DataFrame, params: PanelParams) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """raw date x tenor closes -> (panel, per-tenor qc, info). See the module docstring for the rules."""
    n = raw.shape[1]
    if raw.empty or raw.notna().sum().min() == 0:
        empty_qc = pd.DataFrame(index=pd.Index(raw.columns, name="tenor"))
        return raw.iloc[0:0], empty_qc, {"rows": 0, "start": None, "end": None, "binding_tenor": None,
                                         "missing_tenors": raw.columns[raw.notna().sum() == 0].tolist()}

    need = max(1, math.ceil(params.min_print_share * n))
    trading = raw.notna().sum(axis=1) >= need
    x = raw[trading]
    filled = x.apply(_fill_short_gaps, limit=params.max_fill_days)
    was_filled = x.isna() & filled.notna()

    firsts = x.apply(pd.Series.first_valid_index)
    start = firsts.max()
    binding = firsts.idxmax()
    after = filled.loc[start:]
    complete = after.notna().all(axis=1)
    panel = after[complete]
    incomplete = after[~complete]

    qc = pd.DataFrame({
        "first": firsts,
        "last": x.apply(pd.Series.last_valid_index),
        "obs": x.notna().sum(),
        "filled_days": was_filled.loc[start:].sum(),
        "dropped_days": incomplete.isna().sum(),  # panel days lost because this tenor had a long gap
        "binding_start": [c == binding for c in raw.columns],
    })
    qc.index.name = "tenor"
    info = {"rows": len(panel), "start": panel.index.min() if len(panel) else None,
            "end": panel.index.max() if len(panel) else None, "binding_tenor": binding,
            "non_trading_days_dropped": int((~trading).sum()), "incomplete_days_dropped": int(len(incomplete)),
            "missing_tenors": []}
    return panel, qc, info


def _neighbour_ref(move: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """For every tenor, the average move of its nearest non-bad tenor on each side (excluding itself)."""
    good = np.flatnonzero(~bad)
    ref = np.zeros(len(move))
    for j in range(len(move)):
        sides = [good[good < j][-1:], good[good > j][:1]]
        picks = [move[s[0]] for s in sides if len(s)]
        ref[j] = float(np.mean(picks)) if picks else 0.0
    return ref


def suspects(move: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Tenors whose move is out of line with their neighbours': (mask, move vs neighbours). The worst
    offender is flagged first and the rest are re-checked against their nearest unflagged neighbours,
    so one big bad print does not drag its innocent neighbours in with it."""
    bad = np.zeros(len(move), dtype=bool)
    while True:
        rel = move - _neighbour_ref(move, bad)
        rel_open = np.where(bad, 0.0, np.abs(rel))
        j = int(np.argmax(rel_open))
        if rel_open[j] <= threshold or bad.sum() >= len(move) - 2:
            return bad, rel
        bad[j] = True


def qc_events(panel: pd.DataFrame, params: PanelParams) -> pd.DataFrame:
    """Large daily moves ('jump') and suspected bad prints ('spike'): a tenor that moves more than
    `spike_bp` away from its neighbours' move (see suspects) and reverses at least half of that the next
    day."""
    cols = ["date", "tenor", "kind", "change_bp", "vs_neighbours_bp"]
    if len(panel) < 3:
        return pd.DataFrame(columns=cols)
    d = panel.diff() * BP
    arr = d.to_numpy()
    flag = np.zeros_like(arr, dtype=bool)
    rel_arr = np.full_like(arr, np.nan)
    for p in range(1, len(arr)):
        flag[p], rel_arr[p] = suspects(arr[p], params.spike_bp)
    rel_full = pd.DataFrame(rel_arr, index=d.index, columns=d.columns)
    nxt = rel_full.shift(-1)
    rel = rel_full.where(flag, 0.0)  # only flagged tenors can be spikes
    spike = (rel.abs() > params.spike_bp) & (np.sign(nxt) == -np.sign(rel)) & (nxt.abs() >= 0.5 * rel.abs())
    jump = d.abs() > params.jump_bp

    rows = []
    for kind, mask in (("spike", spike), ("jump", jump)):
        for i, j in np.argwhere(mask.to_numpy()):
            rows.append({"date": d.index[i], "tenor": d.columns[j], "kind": kind, "change_bp": arr[i, j],
                         "vs_neighbours_bp": rel_full.iat[i, j]})
    return pd.DataFrame(rows, columns=cols).sort_values(["date", "tenor"], ignore_index=True)


# ----------------------------------------------------------------------------------------- bad prints
def _neighbour_moves(move: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """For each bad position, the average move of its nearest good tenor on each side (one side at the
    ends of the curve; 0 if every tenor is bad)."""
    good = np.flatnonzero(~bad)
    out = np.zeros(int(bad.sum()))
    for n, j in enumerate(np.flatnonzero(bad)):
        sides = [good[good < j][-1:], good[good > j][:1]]
        picks = [move[s[0]] for s in sides if len(s)]
        out[n] = float(np.mean(picks)) if picks else 0.0
    return out


def replace_prints(panel: pd.DataFrame, cells) -> tuple[pd.DataFrame, int]:
    """Replace (date, tenor) cells with the previous close plus the day's move of their nearest
    unreplaced neighbours. Returns (new panel, number of cells replaced). The first row is never
    replaced (it has no previous close)."""
    vals = panel.to_numpy(dtype=float).copy()
    cols = {c: j for j, c in enumerate(panel.columns)}
    by_row: dict[int, set[int]] = {}
    for date, tenor in cells:
        if date in panel.index and tenor in cols:
            p = panel.index.get_loc(date)
            if p > 0:
                by_row.setdefault(p, set()).add(cols[tenor])
    for p in sorted(by_row):
        bad = np.zeros(vals.shape[1], dtype=bool)
        bad[list(by_row[p])] = True
        move = vals[p] - vals[p - 1]
        vals[p, bad] = vals[p - 1, bad] + _neighbour_moves(move, bad)
    return pd.DataFrame(vals, index=panel.index, columns=panel.columns), sum(len(v) for v in by_row.values())


def clean_spikes(panel: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Display panel: every confirmed spike in `events` replaced (uses one day of hindsight)."""
    if events.empty:
        return panel.copy(), 0
    sp = events[events["kind"] == "spike"]
    return replace_prints(panel, zip(sp["date"], sp["tenor"], strict=True))


def realtime_filter(panel: pd.DataFrame, params: PanelParams) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bad-print filter for backtests, using on day t only data up to t.

    A tenor whose move since yesterday's filtered close differs from its neighbours' average move by
    more than `spike_bp` is treated as a suspect print: it is moved with its nearest unsuspected
    neighbours instead. It can be suppressed for one day at most: if the level is still there the next
    day it is accepted as real (so a genuine dislocation costs one day of delay, not a missed move).
    Returns (filtered panel, date x tenor mask of suppressed cells)."""
    vals = panel.to_numpy(dtype=float)
    out = vals.copy()
    mask = np.zeros_like(vals, dtype=bool)
    thr = params.spike_bp / BP
    for p in range(1, len(vals)):
        move = vals[p] - out[p - 1]
        sus = suspects(move, thr)[0] & ~mask[p - 1]
        if sus.any():
            out[p, sus] = out[p - 1, sus] + _neighbour_moves(move, sus)
            mask[p] = sus
    return (pd.DataFrame(out, index=panel.index, columns=panel.columns),
            pd.DataFrame(mask, index=panel.index, columns=panel.columns))


# --------------------------------------------------------------------------------------------- build
def build_curve(curve: CurveSpec, params: PanelParams, data_dir: Path | str | None = None) -> CurvePanel:
    raw = load_raw(curve, data_dir)
    panel, qc, info = clean_panel(raw, params)
    if info["missing_tenors"]:
        logger.warning("%s: no stored data for %s; run `maia ratesrv refresh`", curve.key, info["missing_tenors"])
    return CurvePanel(curve=curve.key, panel=panel, qc=qc, events=qc_events(panel, params), info=info)


def build_curves(cfg: RatesRVConfig, curves: list[str] | None = None, data_dir: Path | str | None = None,
                 write: bool = True) -> dict[str, CurvePanel]:
    """Clean panel + QC for every configured curve (or the listed ones), written under data/ratesrv/curves/."""
    out: dict[str, CurvePanel] = {}
    for key in curves or cfg.curves:
        res = build_curve(cfg.curves[key], cfg.panel, data_dir)
        out[key] = res
        if not write:
            continue
        if res.panel.empty:
            logger.warning("%s: empty panel, nothing written", key)
            continue
        display, n_fixed = clean_spikes(res.panel, res.events)
        store.write_frame_atomic(res.panel, panel_path(key, data_dir, "raw"))
        store.write_frame_atomic(display, panel_path(key, data_dir))
        store.write_frame_atomic(res.qc, qc_path(key, data_dir))
        store.write_frame_atomic(res.events, events_path(key, data_dir))
        if cfg.forwards.enabled:
            fwd = forward_panel(display, cfg.curves[key].years, cfg.forward_pairs(key))
            store.write_frame_atomic(fwd, panel_path(key, data_dir, "fwd"))
            logger.info("%s: forward panel %s", key, list(fwd.columns))
        i = res.info
        logger.info("%s: %d days %s -> %s (start set by %s); dropped %d non-trading and %d incomplete days; "
                    "%d filled cells; %d jumps; %d bad prints replaced in the display panel",
                    key, i["rows"], i["start"].date(), i["end"].date(), i["binding_tenor"],
                    i["non_trading_days_dropped"], i["incomplete_days_dropped"], int(res.qc["filled_days"].sum()),
                    int((res.events["kind"] == "jump").sum()), n_fixed)
    return out


def read_panel(curve: str, data_dir: Path | str | None = None, view: str = "par") -> pd.DataFrame:
    """The built panel for one curve and view (empty frame if it has not been built). Views: "par"
    (display, bad prints replaced), "raw" (as known on each day, for backtests), "fwd" (forwards)."""
    p = panel_path(curve, data_dir, view)
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df.index = df.index.as_unit("ns")
    return df
