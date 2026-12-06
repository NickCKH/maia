"""Rolling PCA of a yield curve: fit, level/slope/curvature factors, k-factor rebuild, point-in-time residuals.

On each day t, with the curve panel r (date x tenor, percent):
1. Fit:      over the `window` days ending on t (inclusive), r_bar = mean per tenor,
             cov = X'X / (W-1) with X = window - r_bar, eigen-decomposed, PCs sorted by variance.
2. Align:    raw eigenvectors make poor labels: their signs are arbitrary, and when level and slope
             (or slope and curvature) carry similar variance, each eigenvector is a mix of both and
             the labels swap from one day to the next (seen in SOFR forwards in 2022). So the top-k
             subspace is rotated onto fixed reference shapes on log maturity (align_factors): PC1 =
             level (flat), PC2 = slope (rising), PC3 = curvature (hump). Level up = rates up; slope
             up = steeper; curvature up = belly up. The subspace, and so the fair value and residuals,
             is exactly the PCA's; only the axes inside it are chosen for meaning and stability. Each
             factor's "explained" share is its own variance; the three still sum to the PCA's total.
3. Rebuild:  scores y = L_k' (r_t - r_bar); fair r_hat = r_bar + L_k y; residual = r_t - r_hat.
             Positive residual = the tenor's rate is above its fair value = cheap. Negative = rich.
4. z-score:  each tenor's residual against the history of residuals *as computed on each past day*
             (never re-computed with today's PCA), over `z_window` days.

All outputs on day t use data up to and including t only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BP = 100.0  # panel is in percent; residuals and scores are reported in bp


@dataclass(frozen=True)
class PCAFit:
    mean: np.ndarray         # (N,) window mean per tenor, percent
    loadings: np.ndarray     # (N, N) orthonormal columns: level, slope, curvature, then eigenvectors
    eigenvalues: np.ndarray  # (N,) each column's variance, percent^2 (sums to the total variance)
    eigvecs: np.ndarray | None = None  # (N, N) raw eigenvectors by variance (PC1 first), largest entry +;
    #                                    used for hedge ratios, which only depend on the span of PC1, PC2

    @property
    def explained(self) -> np.ndarray:
        total = self.eigenvalues.sum()
        return self.eigenvalues / total if total > 0 else np.zeros_like(self.eigenvalues)


def reference_shapes(maturities, k: int = 3) -> np.ndarray:
    """(N, min(k, 3)) unit reference shapes on log maturity: level (flat), slope (rising), curvature
    (hump: belly up, wings down). Each is orthogonal to the ones before it."""
    x = np.log(np.asarray(maturities, dtype=float))
    x = (x - x.mean()) / (x.std() or 1.0)
    raw = [np.ones_like(x), x, -(x ** 2)]
    out = []
    for v in raw[:min(k, 3)]:
        for u in out:
            v = v - (v @ u) * u
        out.append(v / np.linalg.norm(v))
    return np.column_stack(out)


WEAK_SHAPE = 0.1    # less of a reference shape than this in the subspace: the shape sets no sign
CLEAR_SHAPE = 0.3   # ... at least this much: the shape overrides yesterday's sign if they disagree
CONTINUOUS = 0.9    # |cosine| with yesterday's factor at or above this = the same factor


def _sign(v: np.ndarray, shape_norm: float, from_shape: bool, prev: np.ndarray | None) -> float:
    """+1/-1 for an aligned factor `v` (already signed by its shape when `from_shape`).

    With hysteresis, so a factor whose shape fades and returns does not flip: while the factor is
    continuous with yesterday's, it keeps yesterday's sign unless its shape is clearly present
    (>= CLEAR_SHAPE) and says otherwise. A new factor takes the shape's sign when the shape is at least
    WEAK_SHAPE present, else yesterday's; with no yesterday, the shape's sign (or largest entry +)."""
    if prev is not None:
        d = float(v @ prev)
        if abs(d) >= CONTINUOUS:
            return 1.0 if (d > 0 or (from_shape and shape_norm >= CLEAR_SHAPE)) else -1.0
        if not (from_shape and shape_norm >= WEAK_SHAPE) and d != 0:
            return 1.0 if d > 0 else -1.0
    if from_shape:
        return 1.0
    return 1.0 if v[np.argmax(np.abs(v))] > 0 else -1.0


def align_factors(top: np.ndarray, maturities=None, prev: np.ndarray | None = None) -> np.ndarray:
    """Rotate an orthonormal basis of the top-k PCA subspace (N, k) onto level / slope / curvature.

    Factor j is the part of reference shape j that lies in the subspace, minus what factors 0..j-1
    already cover, normalised (Gram-Schmidt in the order level, slope, curvature). The result spans the
    same subspace as `top` (so fair values and residuals are unchanged), is orthonormal, and is signed
    by construction: each factor has a positive inner product with its reference shape. Because the
    reference shapes are fixed, the factors move smoothly as the subspace drifts; they cannot swap
    labels or flip sign the way raw eigenvectors can when two of them are mixtures of level and slope.
    Factors beyond the third, or a reference shape with no room left in the subspace, fall back to the
    remaining eigen-directions in variance order.

    When less than WEAK_SHAPE of a reference shape lies in the subspace (forwards can have almost no
    hump in their top three factors), that factor is effectively "what is left" and its inner product
    with the shape is near zero, so the shape cannot set its sign. It then takes the sign that agrees
    with `prev` (yesterday's factor in the same slot), so it does not flip at random."""
    n, k = top.shape
    T = reference_shapes(maturities if maturities is not None else np.arange(1, n + 1), k)
    P = top @ top.T  # projector onto the subspace
    out: list[np.ndarray] = []
    for j in range(k):
        cands = ([P @ T[:, j]] if j < T.shape[1] else []) + [top[:, i] for i in range(k)]
        for c, v in enumerate(cands):
            for u in out:
                v = v - (v @ u) * u
            norm = np.linalg.norm(v)
            if norm > 1e-6:
                v = v / norm  # from a shape: v @ shape = norm > 0, i.e. signed by the shape
                out.append(v * _sign(v, norm, j < T.shape[1] and c == 0,
                                     prev[:, j] if prev is not None and j < prev.shape[1] else None))
                break
    return np.column_stack(out)


def fit_pca(window: np.ndarray, n_track: int = 3, maturities=None, prev: np.ndarray | None = None) -> PCAFit:
    """PCA on rate levels over one window (rows = days, columns = points, no NaN). The first `n_track`
    columns of the loadings are the top-`n_track` subspace rotated onto level / slope / curvature (see
    align_factors), with `maturities` (years per column) shaping the reference shapes and `prev`
    (yesterday's loadings) only breaking sign ties. Their "eigenvalues" are each factor's variance;
    the rest are the remaining eigenvectors by variance."""
    window = np.asarray(window, dtype=float)
    mean = window.mean(axis=0)
    X = window - mean
    cov = X.T @ X / (len(window) - 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], 0.0, None)
    evecs = evecs[:, order]
    k = max(1, min(n_track, evecs.shape[1]))
    F = align_factors(evecs[:, :k], maturities, prev)
    rest = evecs[:, k:] * np.where(evecs[np.argmax(np.abs(evecs[:, k:]), axis=0), np.arange(k, evecs.shape[1])]
                                   < 0, -1.0, 1.0)
    var_f = np.einsum("ij,ik,kj->j", F, cov, F).clip(0.0)
    raw = evecs * np.where(evecs[np.argmax(np.abs(evecs), axis=0), np.arange(evecs.shape[1])] < 0, -1.0, 1.0)
    return PCAFit(mean=mean, loadings=np.column_stack([F, rest]), eigenvalues=np.concatenate([var_f, evals[k:]]),
                  eigvecs=raw)


def rebuild(rates: np.ndarray, fit: PCAFit, n_factors: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(scores, fair, residual) for one curve: scores (k,), fair and residual (N,), all in percent."""
    Lk = fit.loadings[:, :n_factors]
    scores = Lk.T @ (np.asarray(rates, dtype=float) - fit.mean)
    fair = fit.mean + Lk @ scores
    return scores, fair, rates - fair


@dataclass
class RollingPCA:
    fair: pd.DataFrame       # date x tenor, percent
    resid: pd.DataFrame      # date x tenor, bp (positive = cheap)
    z: pd.DataFrame          # date x tenor, residual z-score vs its own point-in-time history
    scores: pd.DataFrame     # date x PC1..PCk, bp, relative to the window mean
    explained: pd.DataFrame  # date x PC1..PC5, share of variance
    loadings: pd.DataFrame   # long: date, pc, tenor, loading (level / slope / curvature, aligned)
    eig: pd.DataFrame | None = None  # long: date, pc, tenor, loading (raw top eigenvectors, for hedges)


def _long(dates: pd.DatetimeIndex, tenors: list[str], arr: np.ndarray) -> pd.DataFrame:
    """(date, tenor, pc) array -> long frame. C-order flattening walks pc fastest, then tenor, then date."""
    m, n, k = arr.shape
    return pd.DataFrame({
        "date": np.repeat(dates.to_numpy(), n * k),
        "tenor": np.tile(np.repeat(tenors, k), m),
        "pc": np.tile(pc_names(k), m * n),
        "loading": arr.reshape(m * n * k),
    })


def pc_names(k: int) -> list[str]:
    return [f"PC{i + 1}" for i in range(k)]


def rolling_pca(panel: pd.DataFrame, window: int = 261, n_factors: int = 3, z_window: int = 261,
                z_min_obs: int = 60, maturities=None) -> RollingPCA:
    """Fit every day from the first full window on. `panel` must be complete (no NaN). `maturities`:
    years per column for the factor reference shapes (default 1, 2, 3, ... in column order)."""
    if panel.isna().any().any():
        raise ValueError("panel has missing values; build it with maia.ratesrv.data.clean_panel")
    n_days, n = panel.shape
    if n_factors >= n:
        raise ValueError(f"n_factors={n_factors} needs more than {n} tenors")
    tenors = list(panel.columns)
    dates = panel.index[window - 1:] if n_days >= window else panel.index[:0]
    m = len(dates)
    vals = panel.to_numpy(dtype=float)
    n_exp = min(5, n)
    fair = np.empty((m, n))
    resid = np.empty((m, n))
    scores = np.empty((m, n_factors))
    explained = np.empty((m, n_exp))
    loads = np.empty((m, n, n_factors))
    eigs = np.empty((m, n, n_factors))
    prev = None
    for i in range(m):
        t = window - 1 + i
        fit = fit_pca(vals[t - window + 1:t + 1], n_track=n_factors, maturities=maturities, prev=prev)
        prev = fit.loadings
        y, f, e = rebuild(vals[t], fit, n_factors)
        fair[i], resid[i], scores[i] = f, e * BP, y * BP
        explained[i] = fit.explained[:n_exp]
        loads[i] = fit.loadings[:, :n_factors]
        eigs[i] = fit.eigvecs[:, :n_factors]

    pcs = pc_names(n_factors)
    resid_df = pd.DataFrame(resid, index=dates, columns=tenors)
    roll = resid_df.rolling(z_window, min_periods=z_min_obs)
    sd = roll.std()
    z = (resid_df - roll.mean()) / sd.where(sd > 1e-9)
    long = _long(dates, tenors, loads)
    return RollingPCA(
        fair=pd.DataFrame(fair, index=dates, columns=tenors),
        resid=resid_df,
        z=z,
        scores=pd.DataFrame(scores, index=dates, columns=pcs),
        explained=pd.DataFrame(explained, index=dates, columns=pc_names(n_exp)),
        loadings=long,
        eig=_long(dates, tenors, eigs),
    )


def loadings_on(long: pd.DataFrame, date) -> pd.DataFrame:
    """tenor x PC loadings for one date from the long loadings table (empty if the date is missing)."""
    day = long[long["date"] == pd.Timestamp(date)]
    if day.empty:
        return pd.DataFrame()
    wide = day.pivot(index="tenor", columns="pc", values="loading")
    return wide.reindex(index=list(dict.fromkeys(day["tenor"])))
