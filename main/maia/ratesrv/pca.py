"""Run the rolling PCA on each built curve panel (par and, when enabled, forwards) and store the results.

Output, per curve and view, in data/ratesrv/pca/ (<NAME> = <CURVE> for par, <CURVE>_fwd for forwards):
  <NAME>_fair.parquet       date x point, 3-PC fair value (percent)
  <NAME>_resid.parquet      date x point, residual = actual - fair (bp, + = cheap), point-in-time
  <NAME>_z.parquet          date x point, residual z-score vs its own point-in-time history
  <NAME>_scores.parquet     date x PC, factor scores (bp vs the window mean)
  <NAME>_explained.parquet  date x PC1..PC5, share of variance
  <NAME>_loadings.parquet   long: date, tenor, pc, loading (level / slope / curvature, aligned)
  <NAME>_eig.parquet        long: date, tenor, pc, loading (raw top-3 eigenvectors: PCA fly hedge ratios)
The PCA's own fair value / residual / z are kept here; the dashboard's fair value is the model chosen by
`fair_value.model` (NSS by default), written by maia.ratesrv.fair to data/ratesrv/fair/.
"""

from __future__ import annotations

import logging
from pathlib import Path

from maia.analytics.curve_pca import RollingPCA, rolling_pca
from maia.data import store
from maia.ratesrv.config import RatesRVConfig
from maia.ratesrv.data import read_panel, rv_dir

logger = logging.getLogger(__name__)

KINDS = ("fair", "resid", "z", "scores", "explained", "loadings", "eig")


def pca_path(curve: str, kind: str, data_dir: Path | str | None = None, view: str = "par") -> Path:
    name = curve if view == "par" else f"{curve}_{view}"
    return rv_dir(data_dir) / "pca" / f"{name}_{kind}.parquet"


def build_pca(cfg: RatesRVConfig, curves: list[str] | None = None, data_dir: Path | str | None = None,
              write: bool = True) -> dict[tuple[str, str], RollingPCA]:
    """Rolling PCA for every curve x view. Returns {(curve, view): result}."""
    out: dict[tuple[str, str], RollingPCA] = {}
    p = cfg.pca
    for key in curves or cfg.curves:
        for view in cfg.views:
            panel = read_panel(key, data_dir, view)
            if len(panel) < p.window:
                logger.warning("%s %s: %d panel days, need %d for one PCA window; skipped", key, view, len(panel),
                               p.window)
                continue
            res = rolling_pca(panel, window=p.window, n_factors=p.n_factors, z_window=p.z_window,
                              z_min_obs=p.z_min_obs, maturities=cfg.maturities(key, view))
            out[(key, view)] = res
            if write:
                for kind in KINDS:
                    store.write_frame_atomic(getattr(res, kind), pca_path(key, kind, data_dir, view))
                last = res.explained.iloc[-1]
                logger.info("%s %s: PCA %s -> %s (%d fits); latest variance explained %s", key, view,
                            res.resid.index[0].date(), res.resid.index[-1].date(), len(res.resid),
                            ", ".join(f"{k} {v:.1%}" for k, v in last.iloc[:p.n_factors].items()))
    return out
