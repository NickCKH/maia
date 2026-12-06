"""PCA-weighted ("levered") butterflies.

A fly on three curve points (left wing i, belly j, right wing k) holds +1 unit of belly DV01 and wing
DV01s w_i, w_k chosen so the fly has no exposure to PC1 and PC2 of that day's rolling PCA (the raw
eigenvectors, as desks quote PCA flies):

    [L_i1 L_k1] [w_i]     [L_j1]
    [L_i2 L_k2] [w_k] = - [L_j2]

The fly then moves only with PC3 and beyond, i.e. with curvature and point-specific dislocation.
"Levered" because the wings are generally not the 50/50 of a DV01-neutral fly.

Sign convention: weights are per unit of belly DV01 on the "receive" side. A fly value of
w . x (x = rates, or residuals) that is high means the belly is high (cheap) against the wings. To
fade it: receive the belly and pay the wings in the stated ratios.

When the two wings load almost the same way on PC1 and PC2, the 2x2 system is close to singular and
the wings blow up (one fly reached 200x before). `leverage` (sum of |weights|) flags that.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MAX_LEVERAGE = 10.0  # sum of |weights| above this = the wings barely hedge each other


def fly_weights(L2: np.ndarray, i: int, j: int, k: int) -> np.ndarray:
    """(N,) weights: belly j = +1, wings i and k neutralising the two columns of L2 (N, 2); 0 elsewhere.
    NaN if the wings cannot hedge PC1 and PC2 (singular system)."""
    A = np.array([[L2[i, 0], L2[k, 0]], [L2[i, 1], L2[k, 1]]])
    w = np.zeros(L2.shape[0])
    try:
        wi, wk = np.linalg.solve(A, -L2[j, :2])
    except np.linalg.LinAlgError:
        return np.full(L2.shape[0], np.nan)
    w[i], w[j], w[k] = wi, 1.0, wk
    return w


def eig_by_date(eig_long: pd.DataFrame, columns: list[str], k: int = 3) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Long raw-eigenvector table (date, tenor, pc, loading) -> (dates, array (days, N, k))."""
    pcs = [f"PC{n + 1}" for n in range(k)]
    sub = eig_long[eig_long["pc"].isin(pcs)]
    wide = sub.pivot_table(index="date", columns=["pc", "tenor"], values="loading", aggfunc="first")
    dates = pd.DatetimeIndex(wide.index)
    arr = np.stack([wide[pc].reindex(columns=columns).to_numpy() for pc in pcs], axis=2)
    return dates, arr


def fly_series(resid: pd.DataFrame, eig_long: pd.DataFrame, left: str, belly: str, right: str) -> pd.DataFrame:
    """Day-by-day PCA fly on the residuals: weights from each day's eigenvectors (point-in-time).

    Columns: w_left, w_right (per unit belly DV01), value (fly residual, bp), pc3 (the fly's PC3
    exposure per unit belly DV01), leverage (sum of |weights|)."""
    cols = list(resid.columns)
    i, j, k = cols.index(left), cols.index(belly), cols.index(right)
    dates, E = eig_by_date(eig_long, cols, 3)
    R = resid.reindex(dates).to_numpy(dtype=float)
    rows = np.full((len(dates), 5), np.nan)
    for d in range(len(dates)):
        w = fly_weights(E[d, :, :2], i, j, k)
        if np.isnan(w).any():
            continue
        rows[d] = [w[i], w[k], w @ R[d], w @ E[d, :, 2], np.abs(w).sum()]
    return pd.DataFrame(rows, index=dates, columns=["w_left", "w_right", "value", "pc3", "leverage"])


def zscore(series: pd.Series, window: int, min_obs: int) -> pd.Series:
    roll = series.rolling(window, min_periods=min_obs)
    sd = roll.std()
    return (series - roll.mean()) / sd.where(sd > 1e-9)
