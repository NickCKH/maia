"""Read-side helpers for the RatesRV page: the curve panels, the fair-value model (NSS by default) and
the rolling PCA written by `maia ratesrv build`, for each view ("par" swaps or "fwd" forwards). Files
are re-read only when they change."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from maia.analytics import flies
from maia.analytics.curve_pca import loadings_on
from maia.analytics.forwards import parse_fwd
from maia.dashboard import data_access
from maia.ratesrv.config import VIEWS, RatesRVConfig, load_config
from maia.ratesrv.data import panel_path
from maia.ratesrv.fair import fair_path
from maia.ratesrv.pca import pca_path

_cache: dict[Path, tuple[float, pd.DataFrame]] = {}
_cfg: dict[int, RatesRVConfig] = {}

COMPARE = {"1W": pd.DateOffset(weeks=1), "1M": pd.DateOffset(months=1), "3M": pd.DateOffset(months=3),
           "1Y": pd.DateOffset(years=1)}
MODEL_LABEL = {"nss": "NSS", "pca": "3-PC"}


def _read(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    hit = _cache.get(path)
    if hit is None or hit[0] != mtime:
        df = pd.read_parquet(path)
        if isinstance(df.index, pd.DatetimeIndex):
            df.index = df.index.as_unit("ns")
        _cache[path] = (mtime, df)
    return _cache[path][1]


def config() -> RatesRVConfig:
    u = data_access.universe()
    if id(u) not in _cfg:
        _cfg.clear()
        _cfg[id(u)] = load_config(u)
    return _cfg[id(u)]


def model_label() -> str:
    return MODEL_LABEL.get(config().fair_value.model, config().fair_value.model)


def curve_keys() -> list[str]:
    return list(config().curves)


def view_options() -> list[dict]:
    return [{"label": VIEWS[v], "value": v} for v in config().views]


def panel(curve: str, view: str = "par") -> pd.DataFrame | None:
    return _read(panel_path(curve, view=view))


def model(curve: str, kind: str, view: str = "par") -> pd.DataFrame | None:
    """The fair-value model's output: kind = fair / resid / z (or nss = NSS parameters)."""
    return _read(fair_path(curve, kind, view=view))


def pca(curve: str, kind: str, view: str = "par") -> pd.DataFrame | None:
    """The rolling PCA's output: kind = scores / explained / loadings / eig."""
    return _read(pca_path(curve, kind, view=view))


def dates(curve: str, view: str = "par") -> pd.DatetimeIndex:
    resid = model(curve, "resid", view)
    return resid.index if resid is not None else pd.DatetimeIndex([])


def on_or_before(index: pd.DatetimeIndex, when) -> pd.Timestamp | None:
    """The last date in `index` at or before `when` (None if there is none)."""
    if when is None or not len(index):
        return index[-1] if len(index) else None
    pos = index.searchsorted(pd.Timestamp(when), side="right") - 1
    return index[pos] if pos >= 0 else None


def point_years(curve: str, view: str, labels) -> list[float | None]:
    """x position of each point in years: the tenor for par, the forward start for forwards."""
    if view == "fwd":
        return [float(parse_fwd(lbl)[0]) for lbl in labels]
    spec = config().curves.get(curve)
    years = dict(zip(spec.labels, spec.years, strict=True)) if spec else {}
    return [years.get(lbl) for lbl in labels]


def snapshot(curve: str, asof, view: str = "par") -> pd.DataFrame:
    """One row per point on `asof` (or the last date before it): rate, fair value, residual, z, the
    residual's 1-week change, its range over the z window, and the PCA loadings (when available)."""
    resid, z, fair, pan = (model(curve, "resid", view), model(curve, "z", view), model(curve, "fair", view),
                           panel(curve, view))
    if resid is None or z is None or fair is None or pan is None or resid.empty:
        return pd.DataFrame()
    day = on_or_before(resid.index, asof)
    if day is None:
        return pd.DataFrame()
    pos = resid.index.get_loc(day)
    week = on_or_before(resid.index, day - pd.DateOffset(weeks=1))
    has_week = week is not None and week != day
    hist = resid.iloc[max(0, pos - config().pca.z_window + 1):pos + 1]
    out = pd.DataFrame({
        "tenor": resid.columns,
        "years": point_years(curve, view, resid.columns),
        "rate": pan.loc[day, resid.columns].to_numpy(),
        "fair": fair.loc[day].to_numpy(),
        "resid": resid.loc[day].to_numpy(),
        "z": z.loc[day].to_numpy(),
        "resid_chg_1w": (resid.loc[day] - resid.loc[week]).to_numpy() if has_week else None,
        "z_1w": z.loc[week].to_numpy() if has_week else None,
        "resid_lo": hist.min().to_numpy(),
        "resid_hi": hist.max().to_numpy(),
    })
    lo = pca(curve, "loadings", view)
    if lo is not None:
        wide = loadings_on(lo, day)
        for pc in wide.columns:
            out[pc] = wide[pc].reindex(out["tenor"]).to_numpy()
    out.attrs["date"] = day
    return out


def compare_curve(curve: str, day: pd.Timestamp, choice: str | None,
                  view: str = "par") -> tuple[pd.Series | None, str]:
    """The actual curve `choice` (1W / 1M / 3M / 1Y) before `day`, with its label."""
    pan = panel(curve, view)
    if not choice or choice not in COMPARE or pan is None or pan.empty:
        return None, ""
    then = on_or_before(pan.index, day - COMPARE[choice])
    if then is None:
        return None, ""
    return pan.loc[then], f"{choice} ago ({then:%d %b %y})"


def fly(curve: str, view: str, left: str, belly: str, right: str) -> pd.DataFrame:
    """PCA-weighted fly on the fair-value residuals, day by day, with its z-score (empty if unavailable)."""
    resid, eig = model(curve, "resid", view), pca(curve, "eig", view)
    if resid is None or eig is None or len({left, belly, right}) < 3 \
            or not {left, belly, right} <= set(resid.columns):
        return pd.DataFrame()
    s = flies.fly_series(resid, eig, left, belly, right)
    p = config().pca
    # Days where the wings barely hedge each other give exploding weights, not dislocations: they are kept
    # (the ticket warns) but left out of the history and of the z-score.
    s["hidden"] = s["leverage"] > flies.MAX_LEVERAGE
    s["z"] = flies.zscore(s["value"].where(~s["hidden"]), p.z_window, p.z_min_obs)
    return s


def default_fly(rows: list[dict]) -> tuple[str, str, str] | None:
    """Neighbouring points around the point with the largest |z| (the belly), within the curve."""
    names = [r["tenor"] for r in rows]
    if len(names) < 3:
        return None
    scored = [(abs(r["z"]), n) for n, r in enumerate(rows) if r.get("z") is not None]
    j = max(scored)[1] if scored else 1
    j = min(max(j, 1), len(names) - 2)
    return names[j - 1], names[j], names[j + 1]
