"""Pairwise relationships between two assets: correlation, beta and dynamic time warping.

Each metric deliberately uses a different recipe, so they complement rather than duplicate each other:

* correlation - align the two price series on their SHARED timestamps (rows where both have a
                price), take returns, Pearson correlation. Range -1 .. +1.
* beta        - forward-fill both prices on the union of timestamps, take returns, OLS slope
                beta = cov(x, y) / var(x), with the compared asset as y and the selected asset as x.
                Unbounded, can be negative, not symmetric.
* dtw         - forward-fill, z-score each price series, then the length-normalised dynamic time
                warping distance (accumulated cost / optimal path length = average per-step cost).
                Lower = more similar shape. Pure numpy. Windows longer than DTW_MAX_POINTS bars
                (long intraday lookbacks) are thinned evenly first.

Returns depend on the asset type: log returns x 100 (%) for price-like types ("pct" change mode),
plain differences x diff_scale (bp / points) for rates, curves and points ("diff"), because those
can cross zero where a log return is undefined. A beta therefore reads "y units per 1 x unit"
(e.g. bp per 1% move).

`Pair` aligns two series once; every lookback window and metric then slices plain numpy arrays,
which keeps a full basket comparison (dozens of assets x 3 windows x 3 metrics) fast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from maia import settings
from maia.universe import AssetType


def _returns(px: np.ndarray, atype: AssetType) -> np.ndarray:
    if atype.change_mode == "pct":
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.diff(np.log(np.where(px > 0, px, np.nan))) * 100.0
    else:
        r = np.diff(px) * atype.diff_scale
    r[~np.isfinite(r)] = np.nan
    return r


def returns(price: pd.Series, atype: AssetType) -> pd.Series:
    """Returns in the asset type's convention (first value NaN), as a Series."""
    r = _returns(price.to_numpy(float), atype)
    return pd.Series(np.r_[np.nan, r], index=price.index)


def _dtw_loops(a: np.ndarray, b: np.ndarray) -> float:
    """Plain-loop DTW (cost / steps of the optimal path). Compiled to machine code by numba when it
    is installed (~100x faster than the numpy version below); ties prefer diagonal, then up."""
    n, m = a.shape[0], b.shape[0]
    prev = np.full(m + 1, np.inf)
    prev[0] = 0.0
    prev_s = np.zeros(m + 1)
    cur = np.empty(m + 1)
    cur_s = np.empty(m + 1)
    for i in range(n):
        cur[0] = np.inf
        cur_s[0] = 0.0
        ai = a[i]
        for j in range(1, m + 1):
            d, u, left = prev[j - 1], prev[j], cur[j - 1]
            if d <= u and d <= left:
                best, s = d, prev_s[j - 1]
            elif u <= left:
                best, s = u, prev_s[j]
            else:
                best, s = left, cur_s[j - 1]
            cur[j] = abs(ai - b[j - 1]) + best
            cur_s[j] = s + 1.0
        prev, cur = cur, prev
        prev_s, cur_s = cur_s, prev_s
    return prev[m] / prev_s[m]


try:  # optional speed-up; everything works (slower) without it
    from numba import njit

    _dtw_compiled = njit(cache=True, nogil=True)(_dtw_loops)
except ImportError:  # pragma: no cover
    _dtw_compiled = None


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Length-normalised DTW distance between two 1-D arrays (|a_i - b_j| step cost): the optimal
    path's accumulated cost divided by its number of steps. Uses the numba-compiled loop when
    available, otherwise the vectorised numpy version."""
    a, b = np.ascontiguousarray(a, float), np.ascontiguousarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    if _dtw_compiled is not None:
        return float(_dtw_compiled(a, b))
    return dtw_distance_numpy(a, b)


def dtw_distance_numpy(a: np.ndarray, b: np.ndarray) -> float:
    """Same result in numpy, no compiler needed. Row-by-row, vectorised within a row: entering row
    i at column k (from the diagonal or from above) costs a_k = c_ik + min(D[i-1,k-1], D[i-1,k]);
    moving right adds c_il, so with C = cumsum(c_i):  D[i,j] = C_j + min_{k<=j}(a_k - C_k)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return np.nan
    cols = np.arange(m)
    prev = np.full(m + 1, np.inf)       # D[i-1, 0..m]; D[0,0] = 0
    prev[0] = 0.0
    prev_steps = np.zeros(m + 1)
    for i in range(n):
        c = np.abs(a[i] - b)
        diag, up = prev[:-1], prev[1:]
        use_diag = diag <= up                       # ties prefer the diagonal
        enter = c + np.where(use_diag, diag, up)
        enter_steps = np.where(use_diag, prev_steps[:-1], prev_steps[1:]) + 1
        csum = np.cumsum(c)
        vals = enter - csum
        run = np.minimum.accumulate(vals)
        k = np.maximum.accumulate(np.where(vals <= run, cols, 0))   # where the best path entered
        cur = np.empty(m + 1)
        cur[0], cur[1:] = np.inf, csum + run
        steps = np.empty(m + 1)
        steps[0], steps[1:] = 0.0, enter_steps[k] + (cols - k)
        prev, prev_steps = cur, steps
    return float(prev[m] / prev_steps[m])


def _thin_index(n: int, max_points: int) -> np.ndarray:
    """At most `max_points` evenly spaced positions out of n (first and last always kept)."""
    if n <= max_points:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_points).round().astype(int))


def _zscore(v: np.ndarray) -> np.ndarray | None:
    sd = v.std(ddof=1)
    return (v - v.mean()) / sd if sd > 0 else None


class Pair:
    """Two price series aligned once: shared rows for correlation, forward-filled union for beta/DTW."""

    def __init__(self, x: pd.Series, y: pd.Series, xtype: AssetType, ytype: AssetType):
        self.xtype, self.ytype = xtype, ytype
        union = pd.concat([x.rename("x"), y.rename("y")], axis=1).sort_index()
        raw = union.to_numpy(float)
        self.t = union.index.asi8  # ns since epoch (same unit for every series in the store)
        both = np.isfinite(raw).all(axis=1)
        self.shared_t, self.shared = self.t[both], raw[both]
        filled = union.ffill().to_numpy(float)
        ok = np.isfinite(filled).all(axis=1)
        self.filled_t, self.filled = self.t[ok], filled[ok]

    @staticmethod
    def _since(t: np.ndarray, start) -> slice:
        if start is None:
            return slice(None)
        return slice(int(np.searchsorted(t, pd.Timestamp(start).as_unit("ns").value)), None)

    def correlation(self, start=None, min_obs: int = settings.ANALYTICS_MIN_OBS) -> float:
        px = self.shared[self._since(self.shared_t, start)]
        if len(px) < 2:
            return np.nan
        rx, ry = _returns(px[:, 0], self.xtype), _returns(px[:, 1], self.ytype)
        ok = np.isfinite(rx) & np.isfinite(ry)
        rx, ry = rx[ok], ry[ok]
        if len(rx) < min_obs or rx.std() == 0 or ry.std() == 0:
            return np.nan
        return float(np.corrcoef(rx, ry)[0, 1])

    def beta(self, start=None, min_obs: int = settings.ANALYTICS_MIN_OBS) -> float:
        px = self.filled[self._since(self.filled_t, start)]
        if len(px) < 2:
            return np.nan
        rx, ry = _returns(px[:, 0], self.xtype), _returns(px[:, 1], self.ytype)
        ok = np.isfinite(rx) & np.isfinite(ry)
        rx, ry = rx[ok], ry[ok]
        if len(rx) < min_obs:
            return np.nan
        var = rx.var(ddof=1)
        if not var > 0:
            return np.nan
        return float(np.cov(rx, ry, ddof=1)[0, 1] / var)

    def dtw(self, start=None, min_obs: int = settings.ANALYTICS_MIN_OBS,
            max_points: int = settings.DTW_MAX_POINTS) -> float:
        px = self.filled[self._since(self.filled_t, start)]
        if len(px) < min_obs:
            return np.nan
        px = px[_thin_index(len(px), max_points)]  # long intraday windows: shape only, not every bar
        za, zb = _zscore(px[:, 0]), _zscore(px[:, 1])
        if za is None or zb is None:
            return np.nan
        return dtw_distance(za, zb)


# Convenience one-shot versions (whole series, no window)
def correlation(x, y, xtype, ytype, min_obs: int = settings.ANALYTICS_MIN_OBS) -> float:
    return Pair(x, y, xtype, ytype).correlation(min_obs=min_obs)


def beta(x, y, xtype, ytype, min_obs: int = settings.ANALYTICS_MIN_OBS) -> float:
    return Pair(x, y, xtype, ytype).beta(min_obs=min_obs)


def dtw(x, y, xtype=None, ytype=None, min_obs: int = settings.ANALYTICS_MIN_OBS,
        max_points: int = settings.DTW_MAX_POINTS) -> float:
    dummy = AssetType("_", "_", "diff", "")
    return Pair(x, y, xtype or dummy, ytype or dummy).dtw(min_obs=min_obs, max_points=max_points)


def minmax(values: list[float]) -> list[float]:
    """Min-max normalise (NaNs kept): 0 = smallest, 1 = largest. All equal -> 0."""
    arr = np.asarray(values, float)
    ok = np.isfinite(arr)
    if not ok.any():
        return arr.tolist()
    lo, hi = arr[ok].min(), arr[ok].max()
    out = np.where(ok, (arr - lo) / (hi - lo) if hi > lo else 0.0, np.nan)
    return out.tolist()
